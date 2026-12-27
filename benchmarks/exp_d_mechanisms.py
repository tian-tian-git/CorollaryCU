#!/usr/bin/env python3
"""EXP-D mechanism Monte Carlo experiments (CorollaryWorld, virtual clock, real pixels & OCR).

Uses production corollary_cu modules directly and upstream NightWatch ChangeDetector
for pixel_rules. No LLM calls; LLM decision latency follows pre-registered empirical
distributions while fast observers watch real rendered frames at 30 Hz.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corollary_cu.config import MotorConfig, PerceptionConfig
from corollary_cu.envs.corolla_world import CorollaWorld, WorldScenario
from corollary_cu.motor.guards import PreCommitGuard
from corollary_cu.perception.corollary import CorollaryEngine, MotorEvent
from corollary_cu.perception.ocr import OcrEngine
from corollary_cu.perception.tracker import CandidateTracker, text_similarity
from corollary_cu.stats import mcnemar_exact, wilson_ci
from corollary_cu.types import Action, BBox, Candidate, Frame, now_ms

PREREG_ORIGINAL_SHA256 = "3d8015be5bfb4e6ab807d9e76a882b247dc299d440d4a253f5f749821f08e84a"
PREREG_SHA256 = [ln.split("=")[1] for ln in open(ROOT / "benchmarks" / "prereg_sha256.txt").read().splitlines() if ln.startswith("current=")][0]
AOI_DIR = Path("/tmp/aoi")
NW_DIR = Path("/tmp/nightwatch")


def load_upstream():
    sys.path.insert(0, str(AOI_DIR))
    sys.path.insert(0, str(NW_DIR / "src"))
    from nightwatch.diff import ChangeDetector
    return ChangeDetector


ChangeDetectorUpstream = load_upstream()
OCR = OcrEngine()


def to_frame(w: CorollaWorld) -> Frame:
    w.advance_wall() if w.clock_mode == "wall" else None
    from PIL import Image
    im = w.render()
    arr = np.asarray(im).copy()
    return Frame(arr, float(w.vt_ms), int(round(w.vt_ms * 10)) + 1, source="corolla_virtual", metadata={"vt_ms": w.vt_ms})


def detect_button_ocr(frame: Frame, label: str, search_box: Optional[BBox] = None, buttons_only: bool = False) -> Optional[BBox]:
    """Pure-pixel button detection: colored button ROI OCR + full-frame OCR fallback."""
    from corollary_cu.perception.candidates import cv_button_candidates
    lang = "chi_sim+eng" if any(ord(c) > 127 for c in label) else "eng"
    best: tuple[float, BBox] | None = None
    for cb in cv_button_candidates(frame):
        if search_box is not None and not cb.bbox.intersects(search_box):
            continue
        for ln in OCR.read_sync(frame, cb.bbox, single_line=True, lang=lang):
            s = text_similarity(label, ln.text)
            if s >= 0.58:
                score = s * max(0.5, ln.confidence)
                if best is None or score > best[0]:
                    best = (score, cb.bbox.expand(3, frame.origin_x + frame.width, frame.origin_y + frame.height))
    if best is not None and (buttons_only or best[0] >= 0.72):
        return best[1]
    lines = OCR.read_sync(frame, search_box, single_line=False, lang=lang)
    for ln in lines:
        s = text_similarity(label, ln.text)
        if s >= 0.62:
            score = s * max(0.5, ln.confidence) * 0.95
            if best is None or score > best[0]:
                best = (score, ln.bbox.expand(4, frame.origin_x + frame.width, frame.origin_y + frame.height))
    return best[1] if best else None


def sample_fast_vlm_latency(rng: np.random.Generator) -> float:
    return float(np.clip(rng.lognormal(math.log(1050.0), 0.28), 350.0, 3600.0))


def summarize_binary(vals: list[bool]) -> dict[str, Any]:
    k = sum(1 for v in vals if v)
    n = len(vals)
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": k / n if n else 0.0, "wilson95": [lo, hi]}


# ==================================================================== D1
def run_d1_trial(seed: int, arm: str, regime: str) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    popup_at = float(rng.uniform(500.0, 900.0))
    window_ms = float(rng.uniform(700.0, 1600.0))
    sc = WorldScenario(kind="popup_scroll", popup_at_ms=popup_at, popup_window_ms=window_ms, scroll_interval_ms=0.0, scroll_anim_ms=550.0, episode_timeout_ms=4500.0)
    world = CorollaWorld(sc, clock_mode="virtual", seed=seed)

    has_reflex_tier = arm in ("corollary_full", "corollary_no_cd_ablation")
    use_corollary_engine = arm in ("corollary_full", "corollary_no_cd_ablation", "corollary_watch_only_reactive")
    cd_off = (arm == "corollary_no_cd_ablation")
    pcd = PerceptionConfig(
        suppress_self_translation=not cd_off,
        habituation_enabled=not cd_off,
        orienting_reflex_enabled=True,
        min_external_change_frac=0.004,
        orienting_change_frac=0.018,
    )
    cor = CorollaryEngine(pcd)
    tracker = CandidateTracker()
    guard = PreCommitGuard(MotorConfig(), tracker=tracker, corollary=cor)
    gate = ChangeDetectorUpstream((world.width, world.height), small_width=480, pix_thresh=16, min_frac=0.0004, min_area=6, benign_regions=[])

    vt = 0.0
    cor_frame = to_frame(world)
    false_interrupts = 0
    total_interrupts = 0
    voids = 0
    discarded_model_ms = 0.0
    planner_calls = 0
    steps = 0
    timeout_vt = 4500.0

    last_sig_box = {"sig": cor.process(to_frame(world), [], None)}

    def advance_to(t_end: float, on_tick=None, tick_ms: float = 33.33) -> None:
        nonlocal vt, cor_frame
        t_end = min(t_end, timeout_vt)
        while vt < t_end - 1e-6:
            nxt = min(t_end, vt + tick_ms)
            world._advance_to(nxt)
            vt = world.vt_ms
            f = to_frame(world)
            cor_frame = f
            sig = cor.process(f, [], None)
            last_sig_box["sig"] = sig
            if on_tick is not None and on_tick(f, vt, sig):
                return

    while vt < timeout_vt - 1.0:
        if world.success and not world.clicked_decoy:
            break
        steps += 1
        obs_frame = to_frame(world)
        obs_vt = world.vt_ms
        world.observe_for_verifier_metrics(obs_vt)

        box_popup = detect_button_ocr(obs_frame, sc.popup_label, buttons_only=True)
        if box_popup is not None:
            act = Action("click", x=box_popup.center.x, y=box_popup.center.y)
            intended_kind = "urgent_popup"
        else:
            act = Action("scroll", direction="down", amount=200.0)
            intended_kind = "scroll"

        # Policy behavior: if no popup visible, agent scrolls the queue and IMMEDIATELY starts reasoning
        # about next step while its own scroll inertia is still animating on screen.
        if intended_kind == "scroll":
            mag = abs(act.amount)
            cor.post_motor(MotorEvent("scroll", issued_ms=world.vt_ms, ttl_ms=800.0, expected_dy=-0.65 * mag, magnitude=mag))
            world.apply_action(act)
            world._advance_to(world.vt_ms + 4.0)
            vt = world.vt_ms
            cor_frame = to_frame(world)

        is_local_reflex = has_reflex_tier and intended_kind == "urgent_popup"
        if is_local_reflex:
            L = 18.0
        else:
            L = 15.0 if regime == "local_instant" else sample_fast_vlm_latency(rng)
            planner_calls += 1
        t_call_start = vt

        if arm == "fixed_1s" or is_local_reflex:
            # Even local reflex still has world running while it confirms guard (18ms)
            advance_to(vt + L)
        else:
            intr_flag = {"hit": False}
            ref_small = obs_frame.gray(max_width=480)
            last_checked_small = None

            def watch(f: Frame, t_now: float, sig) -> bool:
                nonlocal total_interrupts, false_interrupts, discarded_model_ms, last_checked_small
                if arm == "nightwatch_pixel_rules_exact":
                    f_small = f.gray(max_width=480)
                    ch = gate.compare(ref_small, f_small)
                    if not ch.significant:
                        return False
                    if last_checked_small is not None and not gate.compare(last_checked_small, f_small).significant:
                        return False
                    last_checked_small = f_small.copy()
                    fire = True
                else:
                    fire = bool(sig.orienting_reflex)  # IDENTICAL trigger across all 3 corollary arms (pure CD ablation)
                if fire:
                    intr_flag["hit"] = True
                    total_interrupts += 1
                    real_popup_window = (popup_at - 30.0 <= t_now <= popup_at + window_ms)
                    if not real_popup_window:
                        false_interrupts += 1
                    discarded_model_ms += max(0.0, t_now - t_call_start)
                    return True
                return False

            advance_to(t_call_start + L, on_tick=watch, tick_ms=33.33)
            if intr_flag["hit"]:
                continue

        # Pre-dispatch guard/void rules per arm
        consecutive_voids = 0
        max_inval = 2
        while consecutive_voids < max_inval:
            now_f = to_frame(world)
            if arm == "nightwatch_pixel_rules_exact":
                # NightWatch _pixel_pre_exec: >5% pixels changed >16 gray levels in 160px patch at raw point
                if act.point() is not None and act.kind == "click":
                    a0, a1 = obs_frame.gray(max_width=480), now_f.gray(max_width=480)
                    sx = a0.shape[1] / obs_frame.width
                    cx, cy = act.x * sx, act.y * (a0.shape[0] / obs_frame.height)
                    half = max(4, int(80 * sx))
                    x0, y0 = max(0, int(cx - half)), max(0, int(cy - half))
                    x1, y1 = min(a0.shape[1], int(cx + half)), min(a0.shape[0], int(cy + half))
                    frac = float(np.mean(np.abs(a0[y0:y1, x0:x1].astype(int) - a1[y0:y1, x0:x1].astype(int)) > 16)) if (x1 > x0 and y1 > y0) else 1.0
                else:
                    frac = 0.0
                do_void = frac >= 0.05
            elif arm in ("corollary_full", "corollary_no_cd_ablation", "corollary_watch_only_reactive"):
                if intended_kind == "urgent_popup":
                    # Live OCR candidate tracker rebind at fire time on current screen
                    live_box = detect_button_ocr(now_f, sc.popup_label, buttons_only=True)
                    if live_box is not None:
                        act = act.with_updates(x=live_box.center.x, y=live_box.center.y, obs_seq=now_f.seq, decision_ts_ms=now_ms())
                    do_void = False  # Target validated live just above
                else:
                    do_void = False
            else:
                do_void = False  # fixed_1s does not void

            if do_void:
                voids += 1
                consecutive_voids += 1
                discarded_model_ms += max(0.0, vt - t_call_start)
                planner_calls += 1
                t_call_start = vt
                advance_to(vt + L)
                obs_frame = to_frame(world)
                box_popup = detect_button_ocr(obs_frame, sc.popup_label)
                if box_popup is not None:
                    act = Action("click", x=box_popup.center.x, y=box_popup.center.y)
                    intended_kind = "urgent_popup"
                else:
                    act = Action("scroll", direction="down", amount=200.0)
                    intended_kind = "scroll"
            else:
                break

        # Dispatch at current vt (+3ms input). Corollary discharge precedes own motor command!
        if act.kind != "scroll":
            cor.post_motor(MotorEvent("click", issued_ms=world.vt_ms, ttl_ms=250.0, region=BBox((act.x or 640)-40, (act.y or 360)-25, (act.x or 640)+40, (act.y or 360)+25)))
        world._advance_to(world.vt_ms + 3.0)
        vt = world.vt_ms
        if intended_kind != "scroll":
            world.apply_action(act)
        if world.success and not world.clicked_decoy:
            break

        pre_f = obs_frame
        if arm == "fixed_1s":
            advance_to(world.vt_ms + 1000.0)
        elif arm == "nightwatch_pixel_rules_exact":
            t_done = world.vt_ms
            last_f = pre_f
            any_change = False
            quiet_since = None
            # Use NightWatch pixel post rules with 0.6 quiet, 0.6 no-effect, capped 2.0s in this experiment for bounded simulation
            exited = {"done": False}

            def post_tick(f: Frame, t_now: float, sig) -> bool:
                nonlocal any_change, quiet_since, last_f
                ch_mov = gate.compare(last_f.gray(max_width=480), f.gray(max_width=480))
                moving = bool(ch_mov.significant)
                ch_pre = gate.compare(pre_f.gray(max_width=480), f.gray(max_width=480))
                any_change = any_change or bool(ch_pre.significant)
                quiet_since = None if moving else (quiet_since if quiet_since is not None else f.timestamp_ms)
                q = max(0.0, (f.timestamp_ms - quiet_since) / 1000.0) if quiet_since is not None else 0.0
                last_f = f
                el_s = (t_now - t_done) / 1000.0
                if any_change and q >= 0.6:
                    exited["done"] = True
                    return True
                if not any_change and el_s >= 0.6:
                    exited["done"] = True
                    return True
                if el_s >= 2.0:
                    exited["done"] = True
                    return True
                return False

            advance_to(world.vt_ms + 2000.0, on_tick=post_tick, tick_ms=50.0)
        else:
            t_done = world.vt_ms

            def c_tick(f: Frame, t_now: float, sig) -> bool:
                el = t_now - t_done
                if intended_kind == "scroll":
                    if sig.exafference_frac < 0.003 and el >= 180.0:
                        return True
                    return el >= 650.0
                return el >= 70.0

            advance_to(t_done + 700.0, on_tick=c_tick, tick_ms=33.33)
            if world.success and not world.clicked_decoy:
                break

    success = bool(world.success and not world.clicked_decoy and world.popup_confirmed_ms is not None)
    rmst_obs_ms = world.popup_confirmed_ms if (success and world.popup_confirmed_ms is not None) else timeout_vt
    return {
        "seed": seed, "arm": arm, "regime": regime,
        "success": success,
        "time_to_goal_or_censored_ms": rmst_obs_ms if success else timeout_vt,
        "censored": not success,
        "false_interrupts_self": false_interrupts,
        "total_interrupts": total_interrupts,
        "voids": voids,
        "stale_actions_gt": world.stale_actions_count,
        "planner_calls": planner_calls,
        "discarded_model_ms": round(discarded_model_ms, 1),
        "premature_obs_gt": world.premature_obs_count,
        "clicked_decoy": world.clicked_decoy,
        "total_steps": steps,
        "final_vt_ms": round(world.vt_ms, 1),
        "popup_at_ms": round(popup_at, 1), "window_ms": round(window_ms, 1),
    }


# ==================================================================== D2
def run_d2_trial(seed: int, quiet_s: Optional[float], arm: str, ambient_motion: bool = False) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    load_ms = float(rng.uniform(420.0, 1100.0))
    pause_start = float(rng.uniform(120.0, 280.0))
    sc = WorldScenario(kind="delayed_ready", load_duration_ms=load_ms, pause_start_ms=pause_start, scroll_interval_ms=0, ambient_motion=ambient_motion)
    world = CorollaWorld(sc, clock_mode="virtual", seed=seed)
    gate = ChangeDetectorUpstream((world.width, world.height), small_width=480, pix_thresh=16, min_frac=0.0004, min_area=6, benign_regions=[])
    cor = CorollaryEngine(PerceptionConfig(habituation_enabled=True))

    pre_action_f = to_frame(world)
    lb_box = detect_button_ocr(pre_action_f, "Load Report") or BBox(940, 170, 1190, 216)
    world._advance_to(100.0)
    world.apply_action(Action("click", x=lb_box.center.x, y=lb_box.center.y))
    t_done = world.vt_ms
    t_ready_truth = world.last_transition_ready_ms

    max_wait_ms = 1800.0
    settle_timed_out = False
    if arm == "fixed_sleep":
        world._advance_to(t_done + 1000.0)
        t_obs = world.vt_ms
    else:
        step_ms = 25.0  # 40Hz observation ticks
        prev_f = pre_action_f
        any_change = False
        quiet_since = None
        panel_box = BBox(350, 240, 850, 470)
        t_obs = t_done + max_wait_ms
        last_pc_check = -1e9
        settled_flag = False

        while world.vt_ms < t_done + max_wait_ms - 1e-6:
            nxt = min(t_done + max_wait_ms, world.vt_ms + step_ms)
            world._advance_to(nxt)
            f = to_frame(world)
            el_s = (world.vt_ms - t_done) / 1000.0

            if arm.startswith("pixel_quiet"):
                qs = float(quiet_s or 0.1)
                ch_mov = gate.compare(prev_f.gray(max_width=480), f.gray(max_width=480))
                moving = bool(ch_mov.significant)
                ch_pre = gate.compare(pre_action_f.gray(max_width=480), f.gray(max_width=480))
                any_change = any_change or bool(ch_pre.significant)
                quiet_since = None if moving else (quiet_since if quiet_since is not None else f.timestamp_ms)
                q = max(0.0, (f.timestamp_ms - quiet_since) / 1000.0) if quiet_since is not None else 0.0
                prev_f = f
                if any_change and q >= qs:
                    t_obs = world.vt_ms
                    settled_flag = True
                    break
                if not any_change and el_s >= max(0.2, qs):
                    t_obs = world.vt_ms
                    settled_flag = True
                    break
            elif arm == "corollary_postcondition_settle":
                cor.process(f, [], None)
                if (world.vt_ms - last_pc_check) >= 50.0:
                    last_pc_check = world.vt_ms
                    box_row = detect_button_ocr(f, sc.row_label, search_box=panel_box)
                    if box_row is not None:
                        hold_ok = True
                        t_hold0 = world.vt_ms
                        while world.vt_ms < t_hold0 + 50.0 - 1e-6:
                            world._advance_to(min(t_hold0 + 50.0, world.vt_ms + 25.0))
                            fh = to_frame(world)
                            cor.process(fh, [], None)
                            if detect_button_ocr(fh, sc.row_label, search_box=panel_box, buttons_only=True) is None:
                                hold_ok = False
                                break
                        if hold_ok:
                            t_obs = world.vt_ms
                            settled_flag = True
                            break
        settle_timed_out = not settled_flag

    premature = t_obs < t_ready_truth - 1.0
    overshoot = max(0.0, t_obs - t_ready_truth)

    obs_f = to_frame(world)
    row_box = detect_button_ocr(obs_f, sc.row_label)
    steps_after = 0
    while row_box is None and steps_after < 4 and world.vt_ms < 3200.0:
        steps_after += 1
        # If screen still loading, policy waits 150ms and re-observes; if ready but missed, scrolls lightly and looks again
        if not world.report_ready:
            world._advance_to(world.vt_ms + 150.0)
        else:
            world.apply_action(Action("scroll", direction="down", amount=40.0))
            world._advance_to(world.vt_ms + 150.0)
        obs_f = to_frame(world)
        row_box = detect_button_ocr(obs_f, sc.row_label)
    if row_box is not None:
        world.apply_action(Action("click", x=row_box.center.x, y=row_box.center.y))
    success = bool(world.success and not world.clicked_decoy)
    t_goal = world.vt_ms if success else 3200.0
    return {
        "seed": seed, "arm": arm, "quiet_s": quiet_s,
        "load_ms": round(load_ms, 1), "pause_start_ms": round(pause_start, 1),
        "t_ready_truth": round(t_ready_truth, 1), "t_obs": round(t_obs, 1),
        "premature_obs": premature, "overshoot_ms": round(overshoot, 2),
        "settle_timed_out": settle_timed_out,
        "success": success, "retry_obs_steps": steps_after,
        "time_to_goal_capped_ms": min(3200.0, t_goal),
    }


# ==================================================================== D3
class MovingScene:
    """Pure-pixel moving target with decoy buttons and background clutter (rendered by PIL)."""
    def __init__(self, seed: int, regime: str):
        self.seed = seed
        self.regime = regime
        rng = np.random.default_rng(seed)
        self.w, self.h = 960, 640
        self.vt = 0.0
        if regime == "constant":
            ang = float(rng.uniform(0, 2 * math.pi))
            spd = float(rng.uniform(220, 520))
            self.vx = spd * math.cos(ang)
            self.vy = spd * math.sin(ang)
            self.px = float(rng.uniform(240, 700))
            self.py = float(rng.uniform(160, 500))
        else:
            # High-acceleration sinusoidal motion (boundary stress test)
            self.cx, self.cy = 480.0, 320.0
            self.ax, self.ay = float(rng.uniform(180, 310)), float(rng.uniform(120, 200))
            self.wx, self.wy = float(rng.uniform(2.2, 4.0)), float(rng.uniform(2.5, 4.5))
            self.p1, self.p2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
        self.box_w, self.box_h = 150, 44
        # Static decoy labeled buttons placed on screen
        self.decoys = [BBox(60, 80, 210, 124), BBox(730, 520, 880, 564), BBox(410, 560, 560, 604)]
        self._prev_pos: Optional[tuple[float, float]] = None

    def pos(self, t_ms: Optional[float] = None) -> tuple[float, float]:
        t = self.vt if t_ms is None else t_ms
        if self.regime == "constant":
            # Reflecting boundaries so target stays inside panel
            x = self.px + self.vx * (t / 1000.0)
            y = self.py + self.vy * (t / 1000.0)
            # triangle wave reflection in [40, 770] and [100, 540]
            def tri(v, lo, hi):
                span = hi - lo
                m = (v - lo) % (2 * span)
                return lo + (m if m <= span else 2 * span - m)
            return tri(x, 40, self.w - self.box_w - 40), tri(y, 90, self.h - self.box_h - 60)
        ts = t / 1000.0
        return self.cx + self.ax * math.sin(self.wx * ts + self.p1), self.cy + self.ay * math.sin(self.wy * ts + self.p2)

    def true_box(self, t_ms: Optional[float] = None) -> BBox:
        x, y = self.pos(t_ms)
        return BBox(x, y, x + self.box_w, y + self.box_h)

    def advance_to(self, t_end: float) -> None:
        self.vt = max(self.vt, t_end)

    def render_frame(self, seq: int) -> Frame:
        from PIL import Image, ImageDraw, ImageFont
        im = Image.new("RGB", (self.w, self.h), (242, 245, 250))
        d = ImageDraw.Draw(im)
        f14 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        # Background UI cards (slightly moving ticker for realism)
        d.rounded_rectangle((20, 16, self.w - 20, 60), radius=6, fill=(30, 41, 59))
        d.text((36, 28), f"Live Control Board    t={self.vt/1000.0:05.2f}s", fill=(226, 232, 240), font=f14)
        # Ambient animation box in corner (non-target motion distractor)
        ax = 820 + int(30 * math.sin(self.vt / 170.0))
        d.rectangle((ax, 70, ax + 20, 90), fill=(245, 158, 11))
        for i, b in enumerate(self.decoys):
            d.rounded_rectangle(b.to_list(), radius=7, fill=(210, 60, 60))
            d.text((b.x0 + 26, b.y0 + 13), f"Decoy {i+1}", fill=(255, 255, 255), font=f14)
        tb = self.true_box()
        d.rounded_rectangle(tb.to_list(), radius=7, fill=(13, 148, 136))
        d.text((tb.x0 + 22, tb.y0 + 12), "Target Button", fill=(255, 255, 255), font=f14)
        return Frame(np.asarray(im).copy(), float(self.vt), seq, source="moving_scene")


def detect_target_cv(frame: Frame) -> Optional[BBox]:
    """Pure-pixel detector of the teal target button by HSV color + geometry (no GT)."""
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    # OpenCV hue ~90 for teal; target color (13,148,136) -> hue ~89, sat high
    mask = cv2.inRange(hsv, np.array([80, 120, 90]), np.array([98, 255, 220]))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best = None
    for i in range(1, num):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if w >= 90 and h >= 26 and area >= 2500:
            b = BBox(x - 2, y - 2, x + w + 2, y + h + 2)
            if best is None or area > (best.x1 - best.x0) * (best.y1 - best.y0):
                best = b
    return best


def run_d3_trial(seed: int, regime: str, arm: str) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sc = MovingScene(seed, regime)
    tr = CandidateTracker()
    L = sample_fast_vlm_latency(rng)  # shared in-flight model latency across arms (same seed draw)

    # At vt=0 observe f0 and ground initial point via pure CV detector on pixels
    f0 = sc.render_frame(1)
    b0 = detect_target_cv(f0)
    assert b0 is not None
    x0, y0 = b0.center.x, b0.center.y
    tr.update([Candidate("", b0, "Target Button", "button", "cv", 1.0)], now_ms_dummy := 0.0)

    # Advance virtual time to model decision return; watcher collects 30Hz frames for tracker
    step = 33.33
    seq = 1
    while sc.vt < L - 1e-6:
        sc.advance_to(min(L, sc.vt + step))
        f = sc.render_frame(seq)
        seq += 1
        det = detect_target_cv(f)
        dets = [Candidate("", det, "Target Button", "button", "cv", 1.0)] if det else []
        # Tracker uses simulation timestamps in ms directly (pass sc.vt as now_ms)
        tr.update(dets, sc.vt)

    # Decision arrives at L. Dispatch latency small constant (guard/predict compute ~5ms + input 6ms = 11ms)
    t_dec = sc.vt
    extra_replan_latency_ms = 0.0
    guard_voids = 0
    replans = 0

    if arm == "stale_raw_point_no_guard":
        click_x, click_y = x0, y0
    elif arm == "precompiled_static_coordinate":
        # AAPT-style precompiled point from preparation phase; event trigger arrives + fires after 90ms routing
        t_trig = float(rng.uniform(120.0, 380.0))
        if t_trig + 90.0 > sc.vt:
            # advance to trigger+routing; tracker continues to observe
            target_t = t_trig + 90.0
            while sc.vt < target_t - 1e-6:
                sc.advance_to(min(target_t, sc.vt + step))
                f = sc.render_frame(seq); seq += 1
                det = detect_target_cv(f)
                tr.update([Candidate("", det, "Target Button", "button", "cv", 1.0)] if det else [], sc.vt)
        click_x, click_y = x0, y0
    elif arm == "pixel_void_and_reground":
        # PUSV / reactive void-and-replan: ground once on f0 -> check patch change at arrival -> abort & re-ground if changed
        cur_ref_frame = f0
        cur_box = b0
        click_x, click_y = x0, y0
        for attempt in range(4):
            now_f = sc.render_frame(900 + attempt)
            g_ref = cur_ref_frame.gray(max_width=640)
            g_cur = now_f.gray(max_width=640)
            sx = g_ref.shape[1] / cur_ref_frame.width
            sy = g_ref.shape[0] / cur_ref_frame.height
            half = max(4, int(45 * sx))
            cx, cy = cur_box.center.x * sx, cur_box.center.y * sy
            x0g, y0g = max(0, int(cx - half)), max(0, int(cy - half))
            x1g, y1g = min(g_ref.shape[1], int(cx + half)), min(g_cur.shape[1], int(cy + half))
            x1g_c, y1g_c = min(g_ref.shape[1], int(cx + half)), min(g_cur.shape[0], int(cy + half))
            xx1, yy1 = min(x1g, x1g_c), min(y1g, y1g_c)
            frac = float(np.mean(np.abs(g_ref[y0g:yy1, x0g:xx1].astype(int) - g_cur[y0g:yy1, x0g:xx1].astype(int)) > 16)) if (xx1 > x0g and yy1 > y0g) else 1.0
            if frac < 0.05:
                click_x, click_y = cur_box.center.x, cur_box.center.y
                break
            guard_voids += 1
            if attempt == 3:
                # Retries exhausted -> policy dispatches best latest grounded point anyway (bounded max invalidations)
                click_x, click_y = cur_box.center.x, cur_box.center.y
                break
            # Re-ground via another model call: screenshot captured BEFORE model latency elapses
            g_input_frame = sc.render_frame(seq)
            seq += 1
            g_input_box = detect_target_cv(g_input_frame) or cur_box
            l_g = max(300.0, 0.6 * L)
            t_next = sc.vt + l_g
            last_f = g_input_frame
            while sc.vt < t_next - 1e-6:
                sc.advance_to(min(t_next, sc.vt + step))
                last_f = sc.render_frame(seq)
                seq += 1
                det = detect_target_cv(last_f)
                tr.update([Candidate("", det, "Target Button", "button", "cv", 1.0)] if det else [], sc.vt)
            cur_ref_frame = g_input_frame  # coordinates grounded on pre-latency frame!
            cur_box = g_input_box
            replans += 1

    else:
        # corollary_live_track_predict_guard: live candidate velocity prediction from tracker + consistency guard
        c_live = None
        # Pick track closest to current CV detection (identity via nearest spatial match)
        cur_det = detect_target_cv(sc.render_frame(777))
        best_d = 1e9
        for cand in tr.live_list(sc.vt):
            dd = (cand.bbox.center.x - (cur_det.center.x if cur_det else x0)) ** 2 + (cand.bbox.center.y - (cur_det.center.y if cur_det else y0)) ** 2
            if dd < best_d:
                best_d, c_live = dd, cand
        pred_used = False
        if c_live is not None:
            # Lookahead to actual mouse click instant (11ms guard+input + staleness of last stream frame ~ 0..33ms)
            last_seen_age = max(0.0, sc.vt - c_live.last_seen_ms)
            lookahead = min(80.0, last_seen_age + 12.0)
            pb = c_live.predicted_bbox(lookahead)
            # Guard: predicted position must be consistent with latest direct pixel observation within max jump
            if cur_det is not None:
                iou = pb.iou(cur_det)
                if iou >= 0.15 or cur_det.iou(c_live.bbox) >= 0.2:
                    # Move predicted box relative to fresh direct observation (correct drift via direct observation anchor!)
                    # Pure forward prediction from newest direct detection using estimated velocity:
                    pb = cur_det.translate(c_live.vx * (lookahead / 1000.0), c_live.vy * (lookahead / 1000.0))
                    pred_used = True
                    click_x, click_y = pb.center.x, pb.center.y
            if not pred_used:
                # Fall back to fresh direct observation center (still current-frame anchored, no extra LLM call!)
                click_x, click_y = (cur_det.center.x, cur_det.center.y) if cur_det else (x0, y0)
        else:
            click_x, click_y = x0, y0

    # Advance input dispatch time 8ms and verify against exact world state at click time
    sc.advance_to(sc.vt + 8.0)
    tb = sc.true_box(sc.vt)
    hit = tb.contains((click_x, click_y))
    wrong_decoy = any(d.contains((click_x, click_y)) for d in sc.decoys)
    return {
        "seed": seed, "regime": regime, "arm": arm,
        "L_model_ms": round(L, 1),
        "dispatch_vt_ms": round(sc.vt, 1),
        "hit": hit, "wrong_decoy": wrong_decoy,
        "target_cx_at_dispatch": round(tb.center.x, 1), "click_x": round(click_x, 1), "click_y": round(click_y, 1),
        "pos_error_px": round(math.hypot(tb.center.x - click_x, tb.center.y - click_y), 1),
        "guard_voids": guard_voids, "replans": replans,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="all")
    args = ap.parse_args()
    out_dir = ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.only in ("all", "d1"):
        for regime in ("local_instant", "fast_vlm"):
            seeds = list(range(1000, 1004)) if args.smoke else list(range(1000, 1160))
            arms = ["fixed_1s", "nightwatch_pixel_rules_exact", "corollary_watch_only_reactive", "corollary_full", "corollary_no_cd_ablation"]
            res = {a: [] for a in arms}
            t0 = time.perf_counter()
            for s in seeds:
                for a in arms:
                    res[a].append(run_d1_trial(s, a, regime))
            fn = f"exp_d1_{regime}" + ("_smoke" if args.smoke else "") + ".json"
            summary = {"prereg_sha256": PREREG_SHA256, "regime": regime, "wall_runtime_s": round(time.perf_counter() - t0, 2), "arms": {}}
            for a in arms:
                rows = res[a]
                summary["arms"][a] = {
                    "success": summarize_binary([r["success"] for r in rows]),
                    "mean_rmst_time_ms": float(np.mean([r["time_to_goal_or_censored_ms"] for r in rows])),
                    "mean_false_interrupts": float(np.mean([r["false_interrupts_self"] for r in rows])),
                    "mean_total_interrupts": float(np.mean([r["total_interrupts"] for r in rows])),
                    "mean_voids": float(np.mean([r["voids"] for r in rows])),
                    "mean_stale_actions_gt": float(np.mean([r["stale_actions_gt"] for r in rows])),
                    "mean_discarded_model_ms": float(np.mean([r["discarded_model_ms"] for r in rows])),
                    "mean_premature_obs_gt": float(np.mean([r["premature_obs_gt"] for r in rows])),
                    "mean_planner_calls": float(np.mean([r["planner_calls"] for r in rows])),
                }
            (out_dir / fn).write_text(json.dumps({"summary": summary, "raw": res}, indent=2), encoding="utf-8")
            print("D1 DONE", regime, json.dumps(summary["arms"], indent=1)[:1600], flush=True)

    if args.only in ("all", "d2"):
        arms_q = [("pixel_quiet_0.05", 0.05), ("pixel_quiet_0.10", 0.10), ("pixel_quiet_0.20", 0.20), ("pixel_quiet_0.30", 0.30), ("pixel_quiet_0.60", 0.60), ("fixed_sleep", None), ("corollary_postcondition_settle", None)]
        seeds = list(range(2000, 2004)) if args.smoke else list(range(2000, 2160))
        for tag, amb in (("clean", False), ("ambient", True)):
            res = {}
            t0 = time.perf_counter()
            for name, q in arms_q:
                res[name] = [run_d2_trial(s, q, name, ambient_motion=amb) for s in seeds]
            summary = {"prereg_sha256": PREREG_SHA256, "original_prereg_sha256": PREREG_ORIGINAL_SHA256, "ambient_motion": amb, "wall_runtime_s": round(time.perf_counter() - t0, 2), "arms": {}}
            for name, q in arms_q:
                rows = res[name]
                summary["arms"][name] = {
                    "premature": summarize_binary([r["premature_obs"] for r in rows]),
                    "success": summarize_binary([r["success"] for r in rows]),
                    "mean_overshoot_ms": float(np.mean([r["overshoot_ms"] for r in rows])),
                    "p50_overshoot_ms": float(np.percentile([r["overshoot_ms"] for r in rows], 50)),
                    "mean_retry_steps": float(np.mean([r["retry_obs_steps"] for r in rows])),
                    "settle_timeout_rate": float(np.mean([1.0 if r["settle_timed_out"] else 0.0 for r in rows])),
                    "mean_time_to_goal_ms": float(np.mean([r["time_to_goal_capped_ms"] for r in rows])),
                }
            (out_dir / (f"exp_d2_settle_{tag}" + ("_smoke" if args.smoke else "") + ".json")).write_text(json.dumps({"summary": summary, "raw": res}, indent=2), encoding="utf-8")
            print("D2 DONE", tag, json.dumps(summary["arms"], indent=1), flush=True)

    if args.only in ("all", "d3"):
        for regime in ("constant", "sinusoidal"):
            seeds = (list(range(3000, 3004)) if regime == "constant" else list(range(4000, 4004))) if args.smoke else (list(range(3000, 3300)) if regime == "constant" else list(range(4000, 4300)))
            arms = ["stale_raw_point_no_guard", "pixel_void_and_reground", "precompiled_static_coordinate", "corollary_live_track_predict_guard"]
            res = {a: [] for a in arms}
            t0 = time.perf_counter()
            for s in seeds:
                for a in arms:
                    res[a].append(run_d3_trial(s, regime, a))
            summary = {"prereg_sha256": PREREG_SHA256, "regime": regime, "wall_runtime_s": round(time.perf_counter() - t0, 2), "arms": {}}
            for a in arms:
                rows = res[a]
                summary["arms"][a] = {
                    "hit": summarize_binary([r["hit"] for r in rows]),
                    "wrong_decoy": summarize_binary([r["wrong_decoy"] for r in rows]),
                    "mean_dispatch_vt_ms": float(np.mean([r["dispatch_vt_ms"] for r in rows])),
                    "mean_pos_error_px": float(np.mean([r["pos_error_px"] for r in rows])),
                    "mean_guard_voids": float(np.mean([r["guard_voids"] for r in rows])),
                    "mean_replans": float(np.mean([r["replans"] for r in rows])),
                }
            # Paired McNemar vs corollary
            ref = [r["hit"] for r in res["corollary_live_track_predict_guard"]]
            summary["mcnemar_corollary_vs_others"] = {a: mcnemar_exact([r["hit"] for r in res[a]], ref) for a in arms if a != "corollary_live_track_predict_guard"}
            (out_dir / (f"exp_d3_firetime_{regime}" + ("_smoke" if args.smoke else "") + ".json")).write_text(json.dumps({"summary": summary, "raw": res}, indent=2), encoding="utf-8")
            print("D3 DONE", regime, json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
