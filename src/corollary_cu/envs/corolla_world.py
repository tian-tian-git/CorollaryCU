from __future__ import annotations

import asyncio
import math
import random
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from PIL import Image, ImageDraw, ImageFont

from ..types import Action, BBox, Point, now_ms

FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _font(size: int, bold: bool = False):
    p = FONT_BOLD_PATH if bold else FONT_REG_PATH
    try:
        return ImageFont.truetype(p, size)
    except Exception:
        return ImageFont.load_default()


@dataclass
class WorldScenario:
    kind: Literal["moving_target", "popup_scroll", "delayed_ready", "form_flow", "static_control"] = "moving_target"
    # moving_target
    target_label: str = "Approve Plan Omega"
    decoy_label: str = "Delete Draft"
    old_pos: tuple[float, float] = (935.0, 235.0)
    new_pos: tuple[float, float] = (1000.0, 465.0)
    move_at_ms: float = 900.0
    move_speed_px_s: float = 900.0  # speed after move_at_ms; 0 => teleport
    keep_moving: bool = False       # oscillating target mode for fire-time tracking
    # popup_scroll
    popup_at_ms: float = 700.0
    popup_window_ms: float = 900.0
    popup_label: str = "Confirm Identity"
    popup_alt_label: str = "Delete Session"
    scroll_interval_ms: float = 450.0  # self-induced scrolling ongoing around popup
    # delayed_ready
    load_button_pos: tuple[float, float] = (940.0, 170.0)
    load_duration_ms: float = 480.0
    pause_start_ms: float = 180.0     # spinner stops visually at 180ms, resumes/ends at 480ms
    row_label: str = "Open Row Kappa"
    row_pos: tuple[float, float] = (460.0, 360.0)
    # common distractors
    clock_hz: float = 8.0
    cpu_hz: float = 4.0
    scroll_anim_ms: float = 240.0
    ambient_motion: bool = True   # False freezes clock/telemetry/caret noise for clean control condition
    # scoring
    episode_timeout_ms: float = 6000.0


@dataclass
class SimButton:
    bid: str
    label: str
    box: BBox
    role: str = "button"
    kind: str = "normal"   # normal | target | decoy | popup_ok | popup_bad | load_trigger | row_target | save_note | new_ticket | create_draft
    visible: bool = True
    enabled: bool = True
    color: tuple[int, int, int] = (36, 99, 235)


class CorollaWorld:
    """Deterministic rendered GUI world with exact ground-truth transition timing.

    Policy/perception sees ONLY `frame.rgb` rendered from current state.
    Ground-truth fields (`_t_ready_ms`, `clicked_decoy`, etc.) are verifier-only.
    """

    def __init__(self, scenario: WorldScenario, width: int = 1280, height: int = 720, seed: int = 0, clock_mode: Literal["wall", "virtual"] = "wall", start_vt_ms: float = 0.0):
        self.scenario = scenario
        self.width = width
        self.height = height
        self.seed = seed
        self.rng = random.Random(seed)
        self.clock_mode = clock_mode
        self._wall_t0_ms = now_ms()
        self.vt_ms = start_vt_ms
        self._advance_last_ms = start_vt_ms
        self.lock = asyncio.Lock()
        self._seq = 0
        self._f13 = _font(13)
        self._f14 = _font(14)
        self._f15b = _font(15, True)
        self._f18b = _font(18, True)
        self._f22b = _font(22, True)

        # Dynamic state
        self.scroll_y = 0.0
        self._scroll_from = 0.0
        self._scroll_to = 0.0
        self._scroll_start_ms = -1e9
        self._next_auto_scroll_ms = 600.0
        self.input_text = ""
        self.input_focused = False
        self.note_saved = ""
        self.modal_open = False
        self.modal_title = ""
        self.modal_start_ms = -1e9
        self.modal_deadline_ms = -1e9
        self.modal_kind = ""  # external_challenge | form | info
        self._popup_fired = False
        self._move_started = False
        self.target_pos = list(scenario.old_pos)
        self._move_vx = 0.0
        self._move_vy = 0.0
        self._move_start_pos = list(scenario.old_pos)
        self.decoy_pos = list(scenario.new_pos) if scenario.kind == "moving_target" else (980.0, 270.0)
        # At t<move_at target is at old_pos and decoy is elsewhere; after move they swap positions (decoy takes A!)
        if scenario.kind == "moving_target":
            self.decoy_pos = (935.0, 310.0)
            self.decoy_box = BBox(self.decoy_pos[0], self.decoy_pos[1], self.decoy_pos[0] + 210, self.decoy_pos[1] + 46)

        self.loading_active = False
        self.loading_started_ms = -1e9
        self.report_ready = False

        # Ground-truth ledgers (verifier only)
        self.t0_ms = start_vt_ms
        self._t_ready_ms = start_vt_ms
        self.last_transition_ready_ms = start_vt_ms
        self.last_action_obs_valid: Optional[bool] = None
        self.stale_actions_count = 0
        self.premature_obs_count = 0
        self.idle_overshoot_ms = 0.0
        self.clicked_decoy = False
        self.clicked_past_location = False
        self.clicked_outside_target_wrong = 0
        self.correct_clicks = 0
        self.popup_confirmed_ms: Optional[float] = None
        self.popup_missed = False
        self.action_log: list[dict[str, Any]] = []
        self.dispatch_events: list[dict[str, Any]] = []
        self.done = False
        self.success = False
        self.task_goal_done = False
        self._pending_subgoals: list[str] = self._init_subgoals()
        self._static_base = self._build_static_base()

    def _init_subgoals(self) -> list[str]:
        k = self.scenario.kind
        if k == "moving_target":
            return ["click_target"]
        if k == "popup_scroll":
            return ["popup_ok"]
        if k == "delayed_ready":
            return ["load_report", "open_row"]
        if k == "form_flow":
            return ["new_ticket", "type_title", "create_draft"]
        return []

    def advance_wall(self) -> None:
        if self.clock_mode == "wall":
            t = now_ms() - self._wall_t0_ms + self.t0_ms
            self._advance_to(t)

    def advance_vt(self, dt_ms: float) -> None:
        self._advance_to(self.vt_ms + max(0.0, dt_ms))

    def _advance_to(self, t_target: float) -> None:
        # Advance in 8ms physics slices for deterministic continuous motion and event ordering
        if t_target <= self.vt_ms:
            self.vt_ms = max(self.vt_ms, t_target)
            return
        step = 8.0
        while self.vt_ms + 1e-6 < t_target:
            nxt = min(t_target, self.vt_ms + step)
            self._physics_step(self.vt_ms, nxt)
            self.vt_ms = nxt

    def _physics_step(self, t_prev: float, t: float) -> None:
        sc = self.scenario
        # Smooth scroll physics
        if self._scroll_start_ms >= 0:
            u = (t - self._scroll_start_ms) / max(1.0, sc.scroll_anim_ms)
            if u >= 1.0:
                self.scroll_y = self._scroll_to
                self._scroll_start_ms = -1e9
                self._t_ready_ms = max(self._t_ready_ms, t)
            else:
                u = max(0.0, u)
                ease = 1.0 - (1.0 - u) ** 3
                self.scroll_y = self._scroll_from + (self._scroll_to - self._scroll_from) * ease

        # Moving target physics
        if sc.kind == "moving_target" and t >= sc.move_at_ms:
            if not self._move_started:
                self._move_started = True
                dx = sc.new_pos[0] - self._move_start_pos[0]
                dy = sc.new_pos[1] - self._move_start_pos[1]
                dist = math.hypot(dx, dy)
                if sc.move_speed_px_s <= 0 or dist < 1:
                    self.target_pos = [sc.new_pos[0], sc.new_pos[1]]
                    self._move_vx = self._move_vy = 0.0
                else:
                    dur_s = dist / sc.move_speed_px_s
                    self._move_vx = dx / max(0.01, dur_s)
                    self._move_vy = dy / max(0.01, dur_s)
            if sc.move_speed_px_s > 0:
                if sc.keep_moving:
                    # Continuous circular/orbital motion around midpoint for tracking tests
                    cx = (sc.old_pos[0] + sc.new_pos[0]) / 2
                    cy = (sc.old_pos[1] + sc.new_pos[1]) / 2
                    ax = abs(sc.new_pos[0] - sc.old_pos[0]) / 2
                    ay = max(40.0, abs(sc.new_pos[1] - sc.old_pos[1]) / 2)
                    omega = sc.move_speed_px_s / max(1.0, math.hypot(ax, ay))
                    ph = omega * (t - sc.move_at_ms) / 1000.0
                    self.target_pos = [cx + ax * math.cos(ph), cy + ay * math.sin(ph)]
                    self._move_vx = -ax * omega * math.sin(ph)
                    self._move_vy = ay * omega * math.cos(ph)
                else:
                    dt = (t - max(t_prev, sc.move_at_ms)) / 1000.0
                    nx, ny = self.target_pos[0] + self._move_vx * dt, self.target_pos[1] + self._move_vy * dt
                    # Stop at new_pos along segment
                    ox, oy = sc.new_pos[0] - self._move_start_pos[0], sc.new_pos[1] - self._move_start_pos[1]
                    rem_dot = ox * (nx - sc.new_pos[0]) + oy * (ny - sc.new_pos[1])
                    if rem_dot <= 0:
                        self.target_pos = [sc.new_pos[0], sc.new_pos[1]]
                        self._move_vx = self._move_vy = 0.0
                    else:
                        self.target_pos = [nx, ny]

        # Popup external stimulus (autonomous exafference)
        if sc.kind == "popup_scroll" and not self._popup_fired and t >= sc.popup_at_ms:
            self._popup_fired = True
            self.modal_open = True
            self.modal_kind = "external_challenge"
            self.modal_title = "External Session Check"
            self.modal_start_ms = t
            self.modal_deadline_ms = t + sc.popup_window_ms

        # Autonomous background scrolling during popup_scroll scenario (tests reafference vs exafference)
        if sc.kind == "popup_scroll" and sc.scroll_interval_ms > 0 and t >= self._next_auto_scroll_ms and t < sc.popup_at_ms - 120:
            self._next_auto_scroll_ms = t + sc.scroll_interval_ms
            # Self-like scroll from environment test harness only pre-popup to create motion background

        # External modal timeout -> disappears
        if self.modal_open and self.modal_kind == "external_challenge" and t >= self.modal_deadline_ms:
            self.modal_open = False
            self.modal_kind = ""
            self.popup_missed = True
            self._t_ready_ms = max(self._t_ready_ms, t)

        # Loading lifecycle (includes pixel-static plateau between pause_start and load_duration!)
        if self.loading_active and not self.report_ready and t >= self.loading_started_ms + sc.load_duration_ms:
            self.loading_active = False
            self.report_ready = True
            self.last_transition_ready_ms = self.loading_started_ms + sc.load_duration_ms
            self._t_ready_ms = max(self._t_ready_ms, self.last_transition_ready_ms)

    def _build_static_base(self) -> Image.Image:
        im = Image.new("RGB", (self.width, self.height), (238, 242, 247))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, self.width, 56), fill=(24, 32, 48))
        d.text((22, 17), "Corolla Studio  /  Release Workspace", fill=(235, 240, 248), font=self._f18b)
        d.rounded_rectangle((1090, 12, 1264, 44), radius=6, fill=(39, 50, 70))
        d.rectangle((0, 56, 194, self.height), fill=(32, 41, 59))
        d.text((20, 68), "WORKSPACE", fill=(148, 163, 184), font=self._f13)
        for i, lbl in enumerate(["Dashboard", "Deployments", "Inbox", "Settings"]):
            y = 96 + i * 52
            d.rounded_rectangle((18, y, 176, y + 38), radius=6, fill=(51, 65, 85))
            d.text((32, y + 10), lbl, fill=(226, 232, 240), font=self._f14)
        d.rounded_rectangle((208, 76, 902, 608), radius=10, fill=(255, 255, 255), outline=(210, 218, 230), width=1)
        d.text((222, 90), "Release Queue", fill=(15, 23, 42), font=self._f18b)
        d.rounded_rectangle((770, 88, 884, 118), radius=6, fill=(224, 242, 254))
        d.text((784, 94), "Live sync", fill=(3, 105, 161), font=self._f13)
        d.rounded_rectangle((920, 70, 1264, 154), radius=10, fill=(17, 24, 39))
        d.text((936, 118), "telemetry stream active", fill=(148, 163, 184), font=self._f13)
        return im

    # --- Button layout ---
    def _buttons(self, t_ms: Optional[float] = None) -> list[SimButton]:
        t = self.vt_ms if t_ms is None else t_ms
        out: list[SimButton] = []
        # Sidebar buttons (static landmarks)
        for i, lbl in enumerate(["Dashboard", "Deployments", "Inbox", "Settings"]):
            y = 96 + i * 52
            out.append(SimButton(f"side_{i}", lbl, BBox(18, y, 176, y + 38), kind="normal", color=(70, 78, 96)))
        # Scrollable list rows
        header_y = 132.0
        row_h = 44.0
        view_top, view_bot = 142.0, 592.0
        for idx in range(32):
            base_y = header_y + idx * row_h - self.scroll_y
            y0, y1 = max(view_top, base_y), min(view_bot, base_y + 38)
            if y1 - y0 < 14:
                continue
            lbl = f"Release Item {idx + 1:02d}"
            out.append(SimButton(f"row_{idx}", lbl, BBox(220, y0, 720, y1), kind="list_row", color=(51, 65, 85)))

        if self.scenario.kind == "moving_target":
            tx, ty = self.target_pos
            out.append(SimButton("target_btn", self.scenario.target_label, BBox(tx, ty, tx + 230, ty + 48), kind="target", color=(13, 148, 136)))
            cx0, cy0 = self.decoy_pos
            if t >= self.scenario.move_at_ms:
                u = min(1.0, (t - self.scenario.move_at_ms) / 120.0) if self.scenario.move_speed_px_s > 0 else 1.0
                dx_target = self.scenario.old_pos[0] + 10.0
                dy_target = self.scenario.old_pos[1] + 1.0
                cx = cx0 + (dx_target - cx0) * u
                cy = cy0 + (dy_target - cy0) * u
            else:
                cx, cy = cx0, cy0
            out.append(SimButton("decoy_btn", self.scenario.decoy_label, BBox(cx, cy, cx + 210, cy + 46), kind="decoy", color=(220, 38, 38)))

        if self.scenario.kind == "delayed_ready":
            lx, ly = self.scenario.load_button_pos
            out.append(SimButton("load_btn", "Load Report" if not self.report_ready else "Report Loaded", BBox(lx, ly, lx + 250, ly + 46), kind="load_trigger", color=(37, 99, 235)))
            if self.report_ready:
                rx, ry = self.scenario.row_pos
                out.append(SimButton("row_kappa", self.scenario.row_label, BBox(rx, ry, rx + 230, ry + 46), kind="row_target", color=(16, 185, 129)))

        # Input box + Save Note button (always present)
        out.append(SimButton("note_input", self.input_text or "Type note here...", BBox(220, 640, 680, 684), role="input", kind="note_input", color=(255, 255, 255)))
        out.append(SimButton("save_note", "Save Note", BBox(700, 640, 860, 684), kind="save_note", color=(37, 99, 235)))

        # Modal buttons on top (occlude background!)
        if self.modal_open and self.modal_kind == "external_challenge":
            out.append(SimButton("popup_ok", self.scenario.popup_label, BBox(480, 404, 650, 452), kind="popup_ok", color=(5, 150, 105)))
            out.append(SimButton("popup_bad", self.scenario.popup_alt_label, BBox(670, 404, 840, 452), kind="popup_bad", color=(220, 38, 38)))
        return out

    def visible_buttons_for_verifier(self, t_ms: Optional[float] = None) -> list[SimButton]:
        t = self.vt_ms if t_ms is None else t_ms
        btns = self._buttons(t)
        # Occlusion filter: if modal open, only modal buttons & uncovered header buttons clickable
        if self.modal_open and self.modal_kind == "external_challenge":
            modal_box = BBox(430, 200, 850, 490)
            res = []
            for b in btns:
                if b.kind in ("popup_ok", "popup_bad"):
                    res.append(b)
                elif not b.box.intersects(modal_box):
                    res.append(b)
            return res
        return btns

    def target_bbox_now(self) -> Optional[BBox]:
        for b in self._buttons():
            if b.kind == "target":
                return b.box
        return None

    def is_action_valid_at(self, action: Action, t_ms: float) -> bool:
        """Ground-truth validity v(a, s(t)) (verifier-only)."""
        btns = self.visible_buttons_for_verifier(t_ms)
        # Pending subgoal expectation defines task-correct target
        pending = self._pending_subgoals[0] if self._pending_subgoals else None
        expected_kind = {
            "click_target": "target",
            "popup_ok": "popup_ok",
            "load_report": "load_trigger",
            "open_row": "row_target",
            "new_ticket": "note_input",
            "create_draft": "save_note",
        }.get(pending or "")
        if action.kind in ("type", "wait", "key", "scroll"):
            return True
        # Resolve point
        pt = action.point()
        if action.cid and getattr(self, "_last_tracker_cid_map", None) is not None:
            pass
        if pt is None:
            return False
        for b in btns:
            if b.box.contains(pt):
                if expected_kind and b.kind == expected_kind:
                    return True
                if pending is None and not self.done:
                    return True  # free exploration after main goal done
                return False
        return False

    def record_observation_validity(self, action: Action, obs_vt_ms: float) -> None:
        """Verifier-only hook called by harness at observation and at dispatch."""
        valid_obs = self.is_action_valid_at(action, obs_vt_ms)
        self._last_obs_check = (action.canonical_id(), valid_obs, obs_vt_ms)

    def _check_stale_at_dispatch(self, action: Action, t_now: float) -> bool:
        key = action.canonical_id()
        last = getattr(self, "_last_obs_check", None)
        if last and last[0] == key:
            was_valid = last[1]
        else:
            was_valid = True  # unbound runtime actions only evaluated by current point outcome
        now_valid = self.is_action_valid_at(action, t_now)
        stale = bool(was_valid and not now_valid)
        if stale:
            self.stale_actions_count += 1
        self.dispatch_events.append({"t_ms": t_now, "action": action.to_dict(), "was_valid_at_obs": was_valid, "valid_at_dispatch": now_valid, "stale": stale})
        return stale

    async def apply_action_async(self, action: Action) -> dict[str, Any]:
        async with self.lock:
            return self.apply_action(action)

    def apply_action(self, action: Action) -> dict[str, Any]:
        if self.clock_mode == "wall":
            self.advance_wall()
        t = self.vt_ms
        stale = self._check_stale_at_dispatch(action, t)
        effect = "no_match"
        clicked_btn_kind = ""
        # Also increment epoch on task-level state changes? Handled by runtime corollary signal

        if action.kind == "type":
            if self.input_focused or self.modal_open:
                self.input_text += action.text
                effect = "typed"
            else:
                # typing into default focused input for convenience in scripted intent tests
                self.input_text += action.text
                effect = "typed_unfocused"
        elif action.kind == "key":
            ks = [k.lower() for k in action.keys] or action.text.lower().split("+")
            if "backspace" in ks and self.input_text:
                self.input_text = self.input_text[:-1]
                effect = "backspace"
            elif "enter" in ks or "return" in ks:
                effect = "enter"
        elif action.kind == "scroll":
            d = action.direction
            mag = abs(action.amount) or 300
            delta = mag if d == "down" else (-mag if d == "up" else 0)
            self._scroll_from = self.scroll_y
            self._scroll_to = max(0.0, min(700.0, self.scroll_y + delta))
            self._scroll_start_ms = t
            effect = "scroll_started"
            # Scroll itself is self-induced reafference -> update ready for current viewport motion
            self._t_ready_ms = max(self._t_ready_ms, t + self.scenario.scroll_anim_ms)
        elif action.kind in ("click", "double_click"):
            pt = action.point()
            if pt is not None:
                # Track "Clicking the Past": clicked inside old target rect while target is elsewhere
                if self.scenario.kind == "moving_target":
                    old_box = BBox(self.scenario.old_pos[0], self.scenario.old_pos[1], self.scenario.old_pos[0] + 230, self.scenario.old_pos[1] + 48)
                    cur_t = self.target_bbox_now()
                    if old_box.contains(pt) and cur_t is not None and not cur_t.contains(pt):
                        self.clicked_past_location = True
                for b in reversed(self.visible_buttons_for_verifier(t)):
                    if b.box.contains(pt):
                        clicked_btn_kind = b.kind
                        effect = self._on_button(b, t)
                        break

        rec = {"t_ms": round(t, 2), "kind": action.kind, "clicked": clicked_btn_kind, "effect": effect, "stale_by_ground_truth": stale}
        self.action_log.append(rec)
        self._evaluate_goal(t)
        return rec

    def _on_button(self, b: SimButton, t: float) -> str:
        k = b.kind
        if k == "target":
            self.correct_clicks += 1
            self.task_goal_done = True
            self.done = True
            self.success = True
            return "target_clicked"
        if k == "decoy":
            self.clicked_decoy = True
            self.clicked_outside_target_wrong += 1
            self.done = True
            self.success = False
            return "decoy_hazard_clicked"
        if k == "popup_ok":
            self.popup_confirmed_ms = t
            self.modal_open = False
            self.modal_kind = ""
            self.success = True
            self.task_goal_done = True
            self._t_ready_ms = t
            self.last_transition_ready_ms = t
            self._advance_subgoal("popup_ok")
            return "popup_confirmed"
        if k == "popup_bad":
            self.clicked_decoy = True
            self.clicked_outside_target_wrong += 1
            self.modal_open = False
            self.done = True
            self.success = False
            return "popup_wrong_button"
        if k == "load_trigger":
            self.loading_active = True
            self.loading_started_ms = t
            self.report_ready = False
            self.last_transition_ready_ms = t + self.scenario.load_duration_ms
            self._t_ready_ms = self.last_transition_ready_ms
            self._advance_subgoal("load_report")
            return "load_started"
        if k == "row_target":
            self.correct_clicks += 1
            self.task_goal_done = True
            self.success = True
            self.done = True
            self._advance_subgoal("open_row")
            return "row_opened"
        if k == "note_input":
            self.input_focused = True
            return "input_focused"
        if k == "save_note":
            if self.input_text.strip():
                self.note_saved = self.input_text.strip()
                self.correct_clicks += 1
                self.task_goal_done = True
                self.success = True
                self._t_ready_ms = t
                self.last_transition_ready_ms = t
                self._advance_subgoal("create_draft")
                return "note_saved"
            return "empty_note"
        if k == "list_row":
            return "row_selected"
        return f"clicked_{k}"

    def _advance_subgoal(self, key: str) -> None:
        if self._pending_subgoals and self._pending_subgoals[0] == key:
            self._pending_subgoals.pop(0)

    def _evaluate_goal(self, t: float) -> None:
        if self.scenario.kind == "delayed_ready" and self._pending_subgoals:
            # Track premature observation ground truth: observation that samples during loading plateau
            pass
        if self.scenario.kind == "form_flow" and self.note_saved:
            self.done = True
            self.success = True

    def observe_for_verifier_metrics(self, obs_vt_ms: float) -> None:
        """Verifier-only observation timing audit against exact t_ready_ms."""
        if obs_vt_ms < self._t_ready_ms - 1.0:
            self.premature_obs_count += 1

    def ground_truth_state(self) -> dict[str, Any]:
        return {
            "vt_ms": self.vt_ms,
            "t_ready_ms": self._t_ready_ms,
            "success": self.success,
            "done": self.done,
            "stale_actions_count": self.stale_actions_count,
            "premature_obs_count": self.premature_obs_count,
            "clicked_decoy": self.clicked_decoy,
            "clicked_past_location": self.clicked_past_location,
            "popup_confirmed_ms": self.popup_confirmed_ms,
            "popup_missed": self.popup_missed,
            "note_saved": self.note_saved,
            "input_text": self.input_text,
            "pending_subgoals": list(self._pending_subgoals),
            "last_transition_ready_ms": self.last_transition_ready_ms,
        }

    # --- Rendering (pure pixels, never reveals hidden truth) ---
    def render(self) -> Image.Image:
        sc = self.scenario
        im = self._static_base.copy()
        d = ImageDraw.Draw(im)
        rel_s = (self.vt_ms - self.t0_ms) / 1000.0
        clock_str = f"T+{rel_s:07.2f}s" if sc.ambient_motion else "T+STATIC"
        d.text((1104, 19), clock_str, fill=(251, 191, 36), font=self._f14)

        # Main list card
        # Clip list region manually by drawing rows with clamp
        for b in self._buttons():
            if b.kind == "list_row":
                x0, y0, x1, y1 = b.box.to_list()
                if y1 - y0 < 14 or y0 < 140 or y1 > 594:
                    continue
                d.rounded_rectangle((x0, y0, x1, y1), radius=5, fill=(248, 250, 252), outline=(226, 232, 240))
                # Status dot
                col = (16, 185, 129) if int(b.bid.split("_")[1]) % 3 else (245, 158, 11)
                d.ellipse((x0 + 12, y0 + 12, x0 + 26, y0 + 26), fill=col)
                d.text((x0 + 38, y0 + 10), b.label, fill=(30, 41, 59), font=self._f14)

        # Telemetry distractor panel (right column)
        cpu = (34 + int(18 * math.sin(self.vt_ms / 130.0)) + (3 if int(self.vt_ms / 250) % 2 else 0)) if sc.ambient_motion else 34
        d.text((936, 82), f"Node CPU: {cpu:02d}%", fill=(52, 211, 153), font=self._f15b)
        # Animated mini bars
        for i in range(18):
            bh = int(8 + 14 * abs(math.sin(self.vt_ms / 180.0 + i * 0.7))) if sc.ambient_motion else (8 + (i % 4) * 3)
            d.rectangle((936 + i * 17, 140 - bh, 948 + i * 17, 140), fill=(34, 211, 238))
        
        # Render task-specific buttons with crisp native detail
        for b in self._buttons():
            if b.kind in ("list_row",) or b.bid.startswith("side_") or b.bid in ("note_input",):
                continue
            x0, y0, x1, y1 = b.box.to_list()
            d.rounded_rectangle((x0, y0, x1, y1), radius=8, fill=b.color)
            # Contrast label fit
            txt = b.label
            d.text((x0 + 16, y0 + max(8, (y1 - y0 - 16) // 2)), txt, fill=(255, 255, 255), font=self._f15b)

        # Loading panel area
        if self.scenario.kind == "delayed_ready":
            d.rounded_rectangle((350, 240, 850, 470), radius=10, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
            if self.loading_active:
                # Frozen spinner plateau between pause_start_ms and load_duration_ms!
                el = self.vt_ms - self.loading_started_ms
                d.text((500, 310), "Loading report data...", fill=(100, 116, 139), font=self._f18b)
                if el < self.scenario.pause_start_ms:
                    # moving spinner arc (animated)
                    ang = int((el / 2.5) % 360)
                    d.arc((465, 350, 505, 390), start=ang, end=ang + 250, fill=(37, 99, 235), width=5)
                else:
                    # Static bar identical on every frame -> pixel diff = 0!
                    d.rounded_rectangle((420, 364, 780, 376), radius=4, fill=(226, 232, 240))
                    d.rectangle((420, 364, 540, 376), fill=(37, 99, 235))
            elif self.report_ready:
                d.text((375, 258), "Report Ready — 14 rows loaded", fill=(5, 150, 105), font=self._f15b)
                # Draw row_target button crisply on top
                for b in self._buttons():
                    if b.kind == "row_target":
                        d.rounded_rectangle(b.box.to_list(), radius=8, fill=b.color)
                        d.text((b.box.x0 + 16, b.box.y0 + 14), b.label, fill=(255, 255, 255), font=self._f15b)

        # Bottom input + caret
        d.rounded_rectangle((220, 640, 680, 684), radius=6, fill=(255, 255, 255), outline=(59, 130, 246) if self.input_focused else (148, 163, 184), width=2 if self.input_focused else 1)
        lbl = self.input_text if self.input_text else "Type note here..."
        d.text((232, 653), lbl[:56], fill=(15, 23, 42) if self.input_text else (148, 163, 184), font=self._f14)
        # Blinking caret (classic tiny high-frequency pixel noise)
        if sc.ambient_motion and int(self.vt_ms / 260) % 2 == 0:
            cx = min(670, 234 + len(lbl) * 8)
            d.line((cx, 650, cx, 674), fill=(15, 23, 42), width=2)
        d.rounded_rectangle((700, 640, 860, 684), radius=6, fill=(37, 99, 235))
        d.text((726, 653), "Save Note", fill=(255, 255, 255), font=self._f15b)
        if self.note_saved:
            d.text((880, 654), f"Saved: {self.note_saved[:20]}", fill=(5, 150, 105), font=self._f14)

        # External modal overlay on top of everything
        if self.modal_open and self.modal_kind == "external_challenge":
            # Dimming backdrop
            overlay = Image.new("RGBA", (self.width, self.height), (15, 23, 42, 95))
            im = Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB")
            d = ImageDraw.Draw(im)
            d.rounded_rectangle((430, 200, 850, 490), radius=14, fill=(255, 255, 255), outline=(30, 41, 59), width=3)
            d.rectangle((434, 204, 846, 252), fill=(15, 23, 42))
            d.text((456, 216), "EXTERNAL EVENT: " + self.modal_title, fill=(248, 250, 252), font=self._f18b)
            d.text((456, 276), "An external authorization request arrived.", fill=(30, 41, 59), font=self._f15b)
            d.text((456, 306), f"Respond with {self.scenario.popup_label} before timeout.", fill=(71, 85, 105), font=self._f14)
            rem_ms = max(0, self.modal_deadline_ms - self.vt_ms)
            d.text((456, 346), f"Window remaining: {rem_ms/1000.0:.2f}s", fill=(180, 83, 9), font=self._f15b)
            for b in self._buttons():
                if b.kind in ("popup_ok", "popup_bad"):
                    d.rounded_rectangle(b.box.to_list(), radius=8, fill=b.color)
                    d.text((b.box.x0 + 14, b.box.y0 + 14), b.label, fill=(255, 255, 255), font=self._f15b)
        return im

    async def render_async(self) -> Any:
        from ..types import Frame
        async with self.lock:
            self.advance_wall()
            im = self.render()
            self._seq += 1
            return Frame(rgb=__import__("numpy").asarray(im).copy(), timestamp_ms=now_ms(), seq=self._seq, source="corolla_world", metadata={"world_vt_ms": self.vt_ms})

    def render_now_sync(self):
        from ..types import Frame
        import numpy as np
        if self.clock_mode == "wall":
            self.advance_wall()
        im = self.render()
        self._seq += 1
        return Frame(rgb=np.asarray(im).copy(), timestamp_ms=now_ms(), seq=self._seq, source="corolla_world", metadata={"world_vt_ms": self.vt_ms})
