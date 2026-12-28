#!/usr/bin/env python3
"""Record real CorollaryRuntime runs for offline replay + collect real benchmark summaries."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import time
from pathlib import Path

from PIL import Image

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corollary_cu.capture.synthetic import SyntheticCaptureSource
from corollary_cu.config import RuntimeConfig
from corollary_cu.envs.corolla_world import CorollaWorld, WorldScenario
from corollary_cu.envs.sim_driver import SimWorldDriver
from corollary_cu.perception.tracker import CandidateTracker
from corollary_cu.runtime import CorollaryRuntime
from corollary_cu.server import DemoScenarioPlanner
from corollary_cu.types import Frame

OUT = ROOT / "src" / "corollary_cu" / "web" / "console_data.json"


class FixedPlanner:
    def __init__(self, base, delay_ms):
        self.base = base
        self.delay_ms = delay_ms

    async def plan(self, task, memory, packet, crop_maps=None):
        if self.delay_ms > 0:
            await asyncio.sleep(self.delay_ms / 1000.0)
        return await self.base.plan(task, memory, packet, crop_maps)

    async def compile_contingency(self, *a, **kw):
        return None


async def record_one(label: str, scenario_key: str, policy_mode: str, seed: int, max_s: float = 9.0) -> dict:
    sc_map = {
        "moving_target": WorldScenario(kind="moving_target", move_at_ms=800.0, move_speed_px_s=380.0),
        "popup_scroll": WorldScenario(kind="popup_scroll", popup_at_ms=900.0, popup_window_ms=2200.0),
        "delayed_ready": WorldScenario(kind="delayed_ready", load_duration_ms=820.0, pause_start_ms=200.0),
    }
    sc = sc_map[scenario_key]
    world = CorollaWorld(sc, clock_mode="wall", seed=seed)
    cap = SyntheticCaptureSource(world, fps=30.0)
    drv = SimWorldDriver(world)
    cfg = RuntimeConfig()
    cfg.risk.mode = "sandbox"
    cfg.risk.sandbox_origin_allowlist = ("sim://",)
    cfg.perception.allow_dom_candidates = False
    cfg.motor.post_action_no_effect_ms = 140.0
    cfg.motor.post_action_max_wait_ms = 600.0
    if policy_mode == "vanilla_fixed":
        cfg.motor.use_fixed_sleep_instead_of_wake = True
        cfg.motor.fixed_sleep_ms = 1000.0
        cfg.perception.orienting_reflex_enabled = False
        cfg.contingency.enabled = False

    task_text = {
        "moving_target": "Click 'Approve Plan Omega'",
        "popup_scroll": "Monitor queue and handle session verification",
        "delayed_ready": "Load report and open Open Row Kappa",
    }[scenario_key]
    base_p = DemoScenarioPlanner(scenario_key, task_text)
    delay = 650 if policy_mode == "vanilla_fixed" else 60

    async def verify():
        return bool(world.success)

    rt = CorollaryRuntime(cap, drv, cfg, planner=FixedPlanner(base_p, delay), business_verifier=verify)
    base_p.bind_perception(rt.grounder, lambda: rt._last_frame)
    await rt.start()

    frames_out = []
    signals_out = []
    t0 = time.perf_counter()
    stop = False

    async def sample_loop():
        last_s = -1
        while not stop:
            t_rel = (time.perf_counter() - t0) * 1000.0
            f = rt._last_frame or (rt.hub.latest() if rt.hub else None)
            if f is not None and f.seq != last_s:
                last_s = f.seq
                im = Image.fromarray(f.rgb).resize((800, 450), Image.Resampling.BILINEAR)
                buf = io.BytesIO(); im.save(buf, format="JPEG", quality=68)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                sig = rt._last_signal
                cands = [
                    {"cid": c.cid, "bbox": [round(v, 1) for v in c.bbox.to_list()], "label": c.label[:24], "source": c.source, "vx": round(c.vx, 1), "vy": round(c.vy, 1)}
                    for c in rt.tracker.live_list(f.timestamp_ms)[:24]
                ]
                frames_out.append({"t_ms": round(t_rel, 1), "seq": f.seq, "w": f.width, "h": f.height, "jpg": b64, "cands": cands})
                signals_out.append({
                    "t_ms": round(t_rel, 1),
                    "ext": round(sig.exafference_frac, 5) if sig else 0.0,
                    "reaf": round(sig.reafferent_frac, 5) if sig else 0.0,
                    "raw": round(sig.raw_change_frac, 5) if sig else 0.0,
                    "orient": 1 if (sig and sig.orienting_reflex) else 0,
                    "shift": [round(x, 1) for x in (sig.global_shift_px if sig else (0, 0))],
                    "epoch": sig.epoch if sig else 0,
                    "ex_boxes": [b.to_list() for b in (sig.exafference_boxes[:4] if sig else [])],
                    "att_boxes": [b.to_list() for b in (sig.attention_boxes[:3] if sig else [])],
                    "ms": round(sig.processing_ms, 2) if sig else 0.0,
                })
            await asyncio.sleep(0.12)

    sampler = asyncio.create_task(sample_loop())
    from corollary_cu.types import now_ms as _now_ms
    wall_run_start_ms = _now_ms()
    t_run0 = time.perf_counter()
    try:
        summary = await asyncio.wait_for(rt.run(task_text, max_steps=12), timeout=max_s)
    except asyncio.TimeoutError:
        summary = {"status": "timeout_in_recording_cap", "success": False}
    stop = True
    try:
        await sampler
    except Exception:
        pass
    dur_ms = (time.perf_counter() - t_run0) * 1000.0

    events = []
    for e in rt.trace.snapshot(2000):
        kind = e.get("kind")
        if kind in ("decoupled_grounding", "grounding_failed", "action_voided", "void", "action_executed", "orienting_reflex", "planner_interrupted", "approval_requested", "run_finished"):
            events.append({k: v for k, v in e.items() if k in ("kind", "t", "target", "point", "method", "reason", "status", "evidence", "action")})
    # Normalize event timestamps relative to run start (events use now_ms() wall clock)
    raw_t0 = t0 if False else None
    # Map wall trace timestamps onto recording timeline using run end anchor: capture trace timestamps range
    wall_end = time.perf_counter() * 1000.0
    trace_all = rt.trace.snapshot(2000)
    trace_ts = [e["t"] for e in trace_all if "t" in e]
    first_ts = trace_ts[0] if trace_ts else wall_end
    offset = (dur_ms - (wall_end - first_ts))
    ev_clean = []
    for e in events:
        t_ev = e.get("t", first_ts)
        # Recompute relative ms: (event_wall_ms - first_event_wall_ms) + initial_offset
        rel = max(0.0, t_ev - wall_run_start_ms)
        d = {k: v for k, v in e.items() if k != "t"}
        d["t_ms"] = round(min(dur_ms, rel), 1)
        ev_clean.append(d)

    await rt.stop()
    return {
        "id": f"{scenario_key}_{policy_mode}_{seed}",
        "label": label,
        "scenario": scenario_key, "policy_mode": policy_mode, "seed": seed,
        "task": task_text, "duration_ms": round(dur_ms, 1),
        "summary": summary, "world_gt": world.ground_truth_state(),
        "frames": frames_out, "signals": signals_out, "events": ev_clean,
    }


def collect_benchmarks() -> dict:
    res_dir = ROOT / "benchmarks" / "results"
    out = {}
    for p in sorted(res_dir.glob("*.json")):
        if "smoke" in p.name or p.stem not in ('exp_a_capture', 'exp_b_video_vs_frames', 'exp_c_clicking_the_past', 'exp_d1_fast_vlm', 'exp_d1_local_instant', 'exp_d2_settle_clean', 'exp_d2_settle_ambient', 'exp_d3_firetime_constant', 'exp_d3_firetime_sinusoidal', 'exp_e_dynacu_bounded'):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            if "summary" in d:
                out[p.stem] = d["summary"]
            else:
                out[p.stem] = d
        except Exception:
            pass
    # Add compact per-task table for DynaCU if raw jsonl exists
    e_jsonl = res_dir / "exp_e_dynacu_raw.jsonl"
    if e_jsonl.exists():
        rows = []
        for line in e_jsonl.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                rows.append({k: r.get(k) for k in ("task_id", "subset", "arm", "success", "end_reason", "executed_steps", "vlm_calls_started", "interrupted_calls", "voided_actions", "wall_time_s", "non_reasoning_s")})
            except Exception:
                pass
        if rows:
            out["exp_e_tasks_compact"] = rows
    return out


async def main_async():
    specs = [
        ("移动目标 + 危险旧位置诱饵：完整 CorollaryCU", "moving_target", "corollary_full", 11),
        ("同一移动目标：固定睡眠 + 慢规划（基线对照）", "moving_target", "vanilla_fixed", 11),
        ("自我滚动中的外部弹窗：伴随放电抗干扰", "popup_scroll", "corollary_full", 23),
        ("加载停顿陷阱：后置条件语义就绪唤醒", "delayed_ready", "corollary_full", 37),
    ]
    replays = []
    for label, sk, pm, seed in specs:
        r = await record_one(label, sk, pm, seed)
        print(f"Recorded {r['id']}: success={r['summary'].get('success')} frames={len(r['frames'])} events={len(r['events'])} dur={r['duration_ms']:.0f}ms", flush=True)
        replays.append(r)

    data = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "note": "All replay frames, signals, candidate tracks and event logs below were recorded from real CorollaryRuntime executions (not scripted animations). Seed/scenario chosen in advance.",
        "prereg_sha256": (ROOT / "benchmarks" / "prereg_sha256.txt").read_text(encoding="utf-8").strip().splitlines()[-1].split("=")[1] if (ROOT / "benchmarks" / "prereg_sha256.txt").exists() else "",
        "benchmarks": collect_benchmarks(),
        "replays": replays,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size/1e6:.2f} MB), benchmark keys: {list(data['benchmarks'].keys())}", flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
