from __future__ import annotations

import asyncio
import contextlib
import copy
import os
import time
from typing import Any, Awaitable, Callable, Optional

import httpx

from ..coords import AffineMap
from ..types import Action, BBox, Point
from .native_common import fit_image_for_api

BeforeActionFn = Callable[[dict[str, Any]], Any]


class OpenAIComputerCodec:
    """Pure codec for OpenAI Responses `computer` tool calls.

    Official direct loop:
      tools=[{"type":"computer"}]
      output items include {"type":"computer_call","call_id":"...","actions":[...],
                            "status":"completed", "pending_safety_checks":[...]?}
      return input=[{"type":"computer_call_output","call_id":..., "output":{
          "type":"computer_screenshot","image_url":"data:image/png;base64,...","detail":"original"
      }}] with previous_response_id=response.id.
    """

    def __init__(self, screen_w: int = 1280, screen_h: int = 800, detail: str = "original", max_long_edge: int = 4096, max_pixels: int = 20_000_000):
        self.detail = detail
        self.max_long_edge = max_long_edge
        self.max_pixels = max_pixels
        self.last_map = AffineMap(0.0, 0.0, screen_w, screen_h, screen_w, screen_h)

    def tools(self) -> list[dict[str, Any]]:
        return [{"type": "computer"}]

    def action_to_ours(self, a: dict[str, Any]) -> list[Action]:
        t = str(a.get("type", ""))
        if t in ("click", "double_click"):
            x, y = float(a.get("x", 0)), float(a.get("y", 0))
            sp = self.last_map.model_to_screen(x, y, "pixels")
            btn = str(a.get("button", "left"))
            kind = "double_click" if t == "double_click" else ("right_click" if btn == "right" else "click")
            act = Action(kind, x=sp.x, y=sp.y, button=btn)
            mods = tuple(k for k in (a.get("keys") or []) if k)
            return [Action("key_down", keys=mods), act, Action("key_up", keys=mods)] if mods else [act]
        if t == "move":
            sp = self.last_map.model_to_screen(float(a.get("x", 0)), float(a.get("y", 0)), "pixels")
            return [Action("move", x=sp.x, y=sp.y)]
        if t == "drag":
            path = a.get("path") or []
            if len(path) >= 2:
                p0, p1 = path[0], path[-1]
                s0 = self.last_map.model_to_screen(float(p0["x"]), float(p0["y"]), "pixels")
                s1 = self.last_map.model_to_screen(float(p1["x"]), float(p1["y"]), "pixels")
                return [Action("drag", x=s0.x, y=s0.y, end_x=s1.x, end_y=s1.y)]
            sp = self.last_map.model_to_screen(float(a.get("x", 0)), float(a.get("y", 0)), "pixels")
            ep = self.last_map.model_to_screen(float(a.get("end_x", a.get("x", 0))), float(a.get("end_y", a.get("y", 0))), "pixels")
            return [Action("drag", x=sp.x, y=sp.y, end_x=ep.x, end_y=ep.y)]
        if t == "scroll":
            # Official Responses computer scroll actions carry scroll_x / scroll_y (CSS pixel deltas)
            sx = float(a.get("scroll_x", a.get("delta_x", 0)) or 0)
            sy = float(a.get("scroll_y", a.get("delta_y", 0)) or 0)
            if sx == 0 and sy == 0 and "direction" in a:
                d = a["direction"]
                amt = float(a.get("amount", 300))
                dx = amt if d == "right" else (-amt if d == "left" else 0.0)
                dy = amt if d == "down" else (-amt if d == "up" else 0.0)
            else:
                dx, dy = sx, sy
            acts = []
            if a.get("x") is not None and a.get("y") is not None:
                sp = self.last_map.model_to_screen(float(a["x"]), float(a["y"]), "pixels")
                acts.append(Action("move", x=sp.x, y=sp.y))
            direction = "down" if abs(dy) >= abs(dx) and dy >= 0 else ("up" if abs(dy) >= abs(dx) else ("right" if dx >= 0 else "left"))
            acts.append(Action("scroll", direction=direction, amount=max(abs(dx), abs(dy))))
            return acts
        if t == "keypress":
            keys = tuple(a.get("keys") or ([a["key"]] if a.get("key") else []))
            return [Action("key", keys=keys)]
        if t == "type":
            return [Action("type", text=str(a.get("text", "")))]
        if t == "wait":
            return [Action("wait", duration_ms=float(a.get("duration_ms", a.get("ms", 500)) or 500))]
        if t == "screenshot":
            return [Action("screenshot")]
        raise ValueError(f"Unknown Responses computer action type: {t}")

    def build_screenshot_output(self, call_id: str, png_bytes: bytes, ack_safety: Optional[list[dict]] = None) -> dict[str, Any]:
        b64, media, amap, _ = fit_image_for_api(png_bytes, self.max_long_edge, self.max_pixels, "png")
        # Update full screenshot map to returned screenshot's coordinate space
        self.last_map = AffineMap(0.0, 0.0, amap.source_w, amap.source_h, amap.image_w, amap.image_h)
        out_obj: dict[str, Any] = {
            "type": "computer_screenshot",
            "image_url": f"data:{media};base64,{b64}",
            "detail": self.detail,
        }
        item: dict[str, Any] = {"type": "computer_call_output", "call_id": call_id, "output": out_obj}
        if ack_safety:
            item["acknowledged_safety_checks"] = ack_safety
        return item


async def run_openai_computer_loop(
    task: str,
    api_key: Optional[str] = None,
    model: str = "gpt-6.2-sol",
    base_url: str = "https://api.openai.com/v1",
    execute_action_fn: Optional[Callable[[Action, dict], Awaitable[None]]] = None,
    screenshot_png_fn: Optional[Callable[[], Awaitable[bytes]]] = None,
    before_action: Optional[BeforeActionFn] = None,
    safety_check_handler: Optional[Callable[[list[dict]], Awaitable[list[dict]]]] = None,
    codec: Optional[OpenAIComputerCodec] = None,
    max_turns: int = 20,
    store: bool = False,
    client: Optional[httpx.AsyncClient] = None,
) -> dict[str, Any]:
    key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise ValueError("OPENAI_API_KEY is required")
    if execute_action_fn is None or screenshot_png_fn is None:
        raise ValueError("execute_action_fn and screenshot_png_fn are required")
    codec = codec or OpenAIComputerCodec()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    usage = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}
    total_calls = 0

    async with (httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=15.0)) if client is None else contextlib.nullcontext(client)) as client:
        resp = await client.post(base_url.rstrip("/") + "/responses", headers=headers, json={
            "model": model, "tools": codec.tools(), "input": task, "store": store,
        })
        for turn in range(max_turns):
            if resp.status_code != 200:
                return {"ok": False, "error": f"HTTP {resp.status_code}: {resp.text[:500]}", "turns": turn + 1}
            d = resp.json()
            u = d.get("usage") or {}
            usage["input_tokens"] += int(u.get("input_tokens") or 0)
            usage["output_tokens"] += int(u.get("output_tokens") or 0)
            usage["cached_tokens"] += int(((u.get("input_tokens_details") or {}).get("cached_tokens")) or 0)
            output_items = d.get("output") or []
            calls = [x for x in output_items if x.get("type") == "computer_call"]
            if not calls:
                txt = "".join(
                    c.get("text", "") for x in output_items if x.get("type") == "message"
                    for c in (x.get("content") or []) if isinstance(c, dict)
                )
                return {"ok": True, "final_text": txt or d.get("output_text", ""), "turns": turn + 1, "usage": usage, "computer_calls": total_calls}

            next_input: list[dict[str, Any]] = []
            for call in calls:
                total_calls += 1
                call_id = call["call_id"]
                # Pending safety checks: never auto-acknowledge without handler approval
                pending = call.get("pending_safety_checks") or []
                ack_safety: Optional[list[dict]] = None
                if pending:
                    if safety_check_handler is None:
                        shot = await screenshot_png_fn()
                        out = codec.build_screenshot_output(call_id, shot)
                        # Do NOT acknowledge pending checks; surface safely and stop
                        return {"ok": False, "stopped_reason": "pending_safety_checks_require_approval", "safety_checks": pending, "turns": turn + 1, "usage": usage}
                    ack_safety = await safety_check_handler(pending)
                    if ack_safety is None:
                        return {"ok": False, "stopped_reason": "safety_checks_rejected", "turns": turn + 1, "usage": usage}

                failed = False
                for a in call.get("actions") or []:
                    if failed:
                        break  # stop executing subsequent actions after first failure
                    # before_action fires on EVERY primitive right before execution (official PickupDriver pattern)
                    if before_action is not None:
                        chk = before_action(a)
                        if asyncio.iscoroutine(chk):
                            chk = await chk
                        ok = chk if isinstance(chk, bool) else (bool(chk[0]) if isinstance(chk, tuple) else False)
                        if not ok:
                            failed = True
                            break
                    try:
                        for ours in codec.action_to_ours(a):
                            await execute_action_fn(ours, {"turn": turn, "call_id": call_id, "raw_action": a})
                    except Exception:
                        failed = True
                        break
                    await asyncio.sleep(0.03)

                shot = await screenshot_png_fn()
                next_input.append(codec.build_screenshot_output(call_id, shot, ack_safety))

            resp = await client.post(base_url.rstrip("/") + "/responses", headers=headers, json={
                "model": model, "tools": codec.tools(), "input": next_input,
                "previous_response_id": d["id"], "store": store,
            })

    return {"ok": False, "error": "max_turns_reached", "turns": max_turns, "usage": usage, "computer_calls": total_calls}
