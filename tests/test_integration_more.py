import asyncio
import time
import pytest
import numpy as np
from playwright.async_api import async_playwright

from corollary_cu.capture.cdp_source import CdpScreencastSource
from corollary_cu.config import CaptureConfig, MotorConfig
from corollary_cu.motor.speculation import BrowserForkSpeculator
from corollary_cu.motor.verifier import SettleDetector
from corollary_cu.runtime import CorollaryRuntime
from corollary_cu.capture.synthetic import SyntheticCaptureSource
from corollary_cu.envs.corolla_world import CorollaWorld, WorldScenario
from corollary_cu.envs.sim_driver import SimWorldDriver
from corollary_cu.types import Action, RiskClass


@pytest.mark.asyncio
async def test_real_cdp_static_push_and_dom_mutation():
    async with async_playwright() as p:
        b = await p.chromium.launch(headless=True, args=["--no-sandbox"])
        page = await b.new_page(viewport={"width": 640, "height": 400})
        await page.set_content("<html><body><h1>Static</h1><button id='b'>Go</button></body></html>")
        src = CdpScreencastSource(page, CaptureConfig(backend="cdp", fps=60, jpeg_quality=80))
        await src.start()
        await page.wait_for_timeout(700)
        n1 = src.stats()["decoded_published"]
        assert n1 >= 1
        # Static page produces very few extra frames over next 700ms (not 40 fps backlog)
        await page.wait_for_timeout(700)
        n2 = src.stats()["decoded_published"]
        assert (n2 - n1) <= 3, (n1, n2)
        # One DOM edit produces new frame(s)
        await page.evaluate("document.getElementById('b').innerText='Done'")
        u = await src.next_frame(n2, timeout_ms=800)
        assert u.frame is not None
        assert u.frame.metadata.get("device_width", 640) >= 640
        await src.stop()
        await b.close()


@pytest.mark.asyncio
async def test_browser_fork_refuses_nonlocal_origin():
    fs = BrowserForkSpeculator(browser=None)
    with pytest.raises(PermissionError):
        await fs.speculate("https://real-bank.example.com", [])
    assert fs.forks_refused == 1


@pytest.mark.asyncio
async def test_settle_detector_holds_while_postcondition_false():
    sd = SettleDetector(quiet_ms=30, max_wait_ms=400, initial_grace_ms=10)
    t0 = time.perf_counter()
    state = {"ready_at": t0 + 0.18, "calls": 0}

    async def sample():
        return True, 1000.0  # pixels claim quiet from the very start!

    async def postcond():
        state["calls"] += 1
        return time.perf_counter() >= state["ready_at"]

    rep = await sd.wait(sample, postcondition_fn=postcond)
    dt = time.perf_counter() - t0
    assert rep.semantic_confirmed is True
    assert dt >= 0.17, f"Woke prematurely at {dt:.3f}s despite postcondition false"


@pytest.mark.asyncio
async def test_runtime_human_approval_future_blocks_and_releases():
    world = CorollaWorld(WorldScenario(kind="static_control"), clock_mode="wall")
    cap = SyntheticCaptureSource(world, fps=20.0)
    drv = SimWorldDriver(world)
    from corollary_cu.config import RuntimeConfig
    cfg = RuntimeConfig()
    cfg.risk.mode = "strict"
    cfg.motor.post_action_no_effect_ms = 40
    cfg.motor.post_action_max_wait_ms = 200
    rt = CorollaryRuntime(cap, drv, cfg)
    await rt.start()

    # Directly exercise approval request on a consequential action
    act = Action("click", x=100, y=200, text="Delete item", risk=RiskClass.EXTERNAL_WRITE)
    req = asyncio.create_task(rt.request_human_approval(act, None, "unit_test"))
    await asyncio.sleep(0.1)
    snap = rt.snapshot()
    assert len(snap["pending_approvals"]) == 1
    h = snap["pending_approvals"][0]["action_hash"]
    # Reject first: returns None token (no execution permission granted)
    assert rt.resolve_approval(h, False)
    tok = await asyncio.wait_for(req, timeout=2.0)
    assert tok is None
    # Second request approved -> returns valid token
    req2 = asyncio.create_task(rt.request_human_approval(act, None, "unit_test"))
    await asyncio.sleep(0.1)
    rt.resolve_approval(act.canonical_id(), True)
    tok2 = await asyncio.wait_for(req2, timeout=2.0)
    assert tok2 and rt.approvals.check(act, [tok2])[0]
    await rt.stop()


@pytest.mark.asyncio
async def test_sim_driver_wait_contract_virtual_clock():
    from corollary_cu.envs.sim_driver import SimWorldDriver
    world = CorollaWorld(WorldScenario(kind="static_control"), clock_mode="virtual")
    d = SimWorldDriver(world)
    t0 = world.vt_ms
    await d.execute(Action("wait", duration_ms=250))
    assert abs(world.vt_ms - (t0 + 250)) < 1e-6


def test_tracker_write_guard_rejects_slower_older_scan():
    from corollary_cu.runtime import CorollaryRuntime
    from corollary_cu.types import Candidate, BBox
    from corollary_cu.perception.tracker import CandidateTracker
    rt = CorollaryRuntime.__new__(CorollaryRuntime)
    rt.tracker = CandidateTracker()
    rt._last_roi_write_ts = -1e9
    rt.ocr_stale_dropped = 0
    c_new = [Candidate("", BBox(300, 300, 400, 340), "NewPos", "button", "ocr", 0.9)]
    assert rt._apply_tracker_scan(c_new, frame_ts_ms=200.0, full_frame=False)
    # Older ROI scan (same channel, 100ms earlier) must be rejected
    c_old = [Candidate("", BBox(0, 0, 50, 30), "OldPos", "button", "ocr", 0.9)]
    assert not rt._apply_tracker_scan(c_old, frame_ts_ms=100.0, full_frame=False)
    assert rt.ocr_stale_dropped == 1


@pytest.mark.asyncio
async def test_stale_candidate_label_does_not_click_decoy():
    from corollary_cu.cognition.grounding import DecoupledGrounder
    from corollary_cu.types import Candidate, BBox
    from corollary_cu.perception.ocr import OcrEngine
    sc = WorldScenario(kind="moving_target", move_at_ms=300.0, move_speed_px_s=0.0)
    w = CorollaWorld(sc, clock_mode="wall")
    w._advance_to(600.0)  # after target moved to B and decoy occupies A
    f = w.render_now_sync()
    # Inject stale registry candidate labeled with target at OLD position A
    ax, ay = sc.old_pos
    stale = Candidate("stale1", BBox(ax, ay, ax + 230, ay + 48), sc.target_label, "button", "ocr", 0.95, last_seen_ms=f.timestamp_ms - 100)
    eng = OcrEngine()
    g = DecoupledGrounder(ocr_engine=eng)
    gr = await g.ground_current(f, sc.target_label, "click", [stale])
    assert gr.point is not None
    # Point must land inside true current target bbox B, and NOT inside stale old box A
    cur_t = w.target_bbox_now()
    assert cur_t.contains((gr.point.x, gr.point.y)), (gr.point.to_list(), cur_t.to_list(), gr.method)
    assert not stale.bbox.contains((gr.point.x, gr.point.y))
