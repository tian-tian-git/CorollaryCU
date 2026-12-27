import base64
import io
import json
import pytest
import httpx
from PIL import Image

from corollary_cu.models.anthropic_cu import AnthropicComputerCodec, run_anthropic_computer_loop, HALT_TEXT, COMPUTER_MEMBERS
from corollary_cu.models.openai_cu import OpenAIComputerCodec, run_openai_computer_loop
from corollary_cu.cognition.router import OpenAIDecisionsRouter, SystemOneRouter
from corollary_cu.models.openai_compat import parse_point_from_text
from corollary_cu.types import Action, BBox


def png_bytes(color=(255, 255, 255), w=1920, h=1080):
    im = Image.new("RGB", (w, h), color)
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def test_qwen_official_output_parser():
    p, src = parse_point_from_text('<points x1="785" y1="655" alt="the blue SAVE button">the blue SAVE button</points>', 640, 400, "norm1000")
    assert p is not None and abs(p[0] - 502.4) < 0.1 and abs(p[1] - 262.0) < 0.1
    p2, _ = parse_point_from_text('```json\n[{"point_2d": [759, 658], "label": "SAVE"}]\n```', 640, 400, "norm1000")
    assert p2 is not None and abs(p2[0] - 485.76) < 0.1
    p3, s3 = parse_point_from_text('{"bbox_2d": [615, 558, 945, 745]}', 640, 400, "norm1000")
    assert s3 == "bbox_2d_center" and p3 is not None


def test_anthropic_codec_17_members_and_coord_scaling():
    c = AnthropicComputerCodec(display_w=1920, display_h=1080)
    assert len(COMPUTER_MEMBERS) == 17
    assert c.tools_entry()["type"] == "computer_toolset_20260801"
    # Simulate returned full screenshot resized to 1280x720
    c.last_full_map = c.last_full_map.__class__(0, 0, 1920, 1080, 1280, 720)
    acts = c.member_to_actions("left_click", {"coordinate": [640, 360]})
    assert len(acts) == 1 and abs(acts[0].x - 960) < 1e-3 and abs(acts[0].y - 540) < 1e-3
    # Zoom does NOT change coordinate space of subsequent clicks
    c.member_to_actions("zoom", {"region": [100, 100, 300, 300]})
    acts2 = c.member_to_actions("left_click", {"coordinate": [640, 360]})
    assert abs(acts2[0].x - 960) < 1e-3
    for m in COMPUTER_MEMBERS:
        sample_in = {
            "screenshot": {}, "zoom": {"region": [0, 0, 100, 100]}, "left_click": {"coordinate": [10, 10]},
            "right_click": {}, "middle_click": {}, "double_click": {}, "triple_click": {},
            "left_click_drag": {"start_coordinate": [1, 2], "coordinate": [20, 30]},
            "mouse_move": {"coordinate": [10, 10]}, "left_mouse_down": {}, "left_mouse_up": {},
            "cursor_position": {}, "scroll": {"scroll_direction": "down", "scroll_amount": 3},
            "type": {"text": "hi"}, "key": {"text": "ctrl+s", "repeat": 2}, "hold_key": {"text": "a", "duration": 0.5},
            "wait": {"duration": 1},
        }[m]
        out = c.member_to_actions(m, sample_in)
        assert isinstance(out, list), m
    assert len(c.member_to_actions("key", {"text": "enter", "repeat": 3})) == 3


def test_anthropic_history_pruning_and_cache_budget():
    c = AnthropicComputerCodec(keep_screenshots=3, prune_every_turns=5)
    messages = [{"role": "user", "content": [{"type": "text", "text": "task"}]}]
    for i in range(30):
        messages.append({"role": "assistant", "content": [{"type": "thinking", "thinking": f"step {i}"}, {"type": "tool_use", "id": f"t{i}", "name": "left_click", "toolset_name": "computer", "input": {"coordinate": [1, 1]}}]})
        messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "toolset_name": "computer", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]}]})

    out_think, body, beta = c.apply_history_management(messages, turn_idx=5, thinking_enabled=True)
    # Only last 3 tool_result images remain
    imgs = sum(1 for m in out_think for b in m["content"] for sub in (b.get("content") if isinstance(b.get("content"), list) else []) if isinstance(sub, dict) and sub.get("type") == "image")
    assert imgs == 12  # force-prune branch (>20 images) caps down to 12 for API image limit
    assert body["thinking"]["block_binding"]["prefix_mismatch_behavior"] == "drop_block"
    assert beta == "thinking-binding-controls-2026-08-01"
    # <=3 message breakpoints (plus toolset's 1 = <=4 total)
    bps = sum(1 for m in out_think if isinstance(m.get("content"), list) for b in m["content"] if isinstance(b, dict) and "cache_control" in b)
    assert bps <= 3
    # All tool_use IDs still paired with tool_result IDs
    tuses = {b["id"] for m in out_think if m["role"] == "assistant" for b in m["content"] if b.get("type") == "tool_use"}
    tres = {b["tool_use_id"] for m in out_think if m["role"] == "user" for b in m["content"] if b.get("type") == "tool_result"}
    assert tuses == tres

    # Regular cadence branch (<=20 images) prunes to exact keep_screenshots=3
    m_small = messages[:17]  # 1 initial user + 8 assistant/user pairs = 8 images
    out_small, _, _ = c.apply_history_management(m_small, turn_idx=5, thinking_enabled=False)
    imgs_small = sum(1 for m in out_small for b in m["content"] for sub in (b.get("content") if isinstance(b.get("content"), list) else []) if isinstance(sub, dict) and sub.get("type") == "image")
    assert imgs_small == 3, imgs_small
    # thinking disabled path strips thinking after first pruned message (official fallback)
    out_nothink, _, beta2 = c.apply_history_management(messages, turn_idx=5, thinking_enabled=False)
    assert beta2 is None
    assert all(b.get("type") != "thinking" for m in out_nothink if m["role"] == "assistant" for b in m["content"])


@pytest.mark.asyncio
async def test_anthropic_loop_mock_batch_halt_and_pairing():
    turn = {"n": 0}
    tool_results_seen = []

    def handler(req):
        body = json.loads(req.content.decode())
        turn["n"] += 1
        if turn["n"] == 1:
            content = [
                {"type": "tool_use", "id": "a1", "name": "left_click", "toolset_name": "computer", "input": {"coordinate": [100, 100]}},
                {"type": "tool_use", "id": "a2", "name": "type", "toolset_name": "computer", "input": {"text": "hello"}},
                {"type": "tool_use", "id": "a3", "name": "screenshot", "toolset_name": "computer", "input": {}},
            ]
            return httpx.Response(200, json={"id": "m1", "type": "message", "role": "assistant", "stop_reason": "tool_use", "content": content, "usage": {"input_tokens": 100, "output_tokens": 30}})
        # Verify single user message contains all 3 tool_results with toolset_name
        last_user = body["messages"][-1]
        assert last_user["role"] == "user"
        trs = [b for b in last_user["content"] if b.get("type") == "tool_result"]
        assert {r["tool_use_id"] for r in trs} == {"a1", "a2", "a3"}
        assert all(r.get("toolset_name") == "computer" for r in trs)
        # Find a2 is_error and a3 exact halt text
        r2 = next(r for r in trs if r["tool_use_id"] == "a2")
        r3 = next(r for r in trs if r["tool_use_id"] == "a3")
        assert r2.get("is_error") is True
        assert r3.get("is_error") is True and r3["content"] == HALT_TEXT
        tool_results_seen.append(trs)
        return httpx.Response(200, json={"id": "m2", "type": "message", "role": "assistant", "stop_reason": "end_turn", "content": [{"type": "text", "text": "Done inspecting"}], "usage": {"input_tokens": 120, "output_tokens": 10}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    failed_once = {"done": False}

    async def exec_fn(action, meta):
        if action.kind == "type" and not failed_once["done"]:
            failed_once["done"] = True
            raise RuntimeError("input rejected")
        return "OK", png_bytes()

    res = await run_anthropic_computer_loop("test", api_key="fake", model="claude-test", execute_action_fn=exec_fn, client=client, attach_end_screenshot=False)
    await client.aclose()
    assert res["ok"] is True and res["turns"] == 2
    assert len(tool_results_seen) == 1  # turn 2 passed assertions inside handler


@pytest.mark.asyncio
async def test_openai_pending_safety_checks_never_auto_ack():
    executed = []

    def handler(req):
        body = json.loads(req.content.decode())
        return httpx.Response(200, json={
            "id": "resp_1", "status": "completed",
            "output": [{
                "type": "computer_call", "call_id": "c1", "status": "completed",
                "pending_safety_checks": [{"id": "sc1", "code": "action_confirmation", "message": "Confirm payment?"}],
                "actions": [{"type": "click", "x": 10, "y": 20, "button": "left"}],
            }],
            "usage": {"input_tokens": 50, "output_tokens": 10},
        })

    async def exec_fn(a, meta):
        executed.append(a)

    async def shot_fn():
        return png_bytes()

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    res = await run_openai_computer_loop("pay", api_key="fake", execute_action_fn=exec_fn, screenshot_png_fn=shot_fn, client=client)
    await client.aclose()
    assert res["ok"] is False and res["stopped_reason"] == "pending_safety_checks_require_approval"
    assert executed == []  # click blocked because safety check not acknowledged by human


def test_decisions_and_systemone_request_schemas():
    r = OpenAIDecisionsRouter(api_key="test")
    body = r.build_request("dialog with Accept visible", [("B1", "click Accept"), ("B2", "scroll down")], [b"\x89PNG\r\n\x1a\n"])
    assert body["model"] == "gpt-6-luna"
    q = body["questions"][0]
    assert q["type"] == "choice" and q["name"] == "branch"
    vals = [c["value"] for c in q["choices"]]
    assert vals == ["B1", "B2", "NONE"]
    # Cache breakpoint ONLY in shared input, NOT question instructions
    bp_input = body["input"][0]["content"][0].get("prompt_cache_breakpoint")
    assert bp_input == {"mode": "explicit"}
    raw_q = json.dumps(q)
    assert "prompt_cache_breakpoint" not in raw_q

    s = SystemOneRouter("http://127.0.0.1:8080/v1")
    sb = s.build_request("state text", [("B1", "first")], [b"img"])
    assert sb["questions"]["branch"]["criteria"]["NONE"]
    assert sb["images"][0].startswith("data:image/")
