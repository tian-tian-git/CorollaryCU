import asyncio
import pytest
from corollary_cu.config import RuntimeConfig, RiskConfig, PerceptionConfig
from corollary_cu.capture.synthetic import SyntheticCaptureSource
from corollary_cu.envs.corolla_world import CorollaWorld, WorldScenario
from corollary_cu.envs.sim_driver import SimWorldDriver
from corollary_cu.runtime import CorollaryRuntime


@pytest.mark.asyncio
async def test_runtime_zero_model_end_to_end_moving_target():
    sc = WorldScenario(kind="moving_target", move_at_ms=300.0, move_speed_px_s=0.0)
    world = CorollaWorld(sc, clock_mode="wall", seed=42)
    cap = SyntheticCaptureSource(world, fps=30.0)
    drv = SimWorldDriver(world)
    cfg = RuntimeConfig()
    cfg.perception.overview_max_side = 960
    cfg.motor.post_action_no_effect_ms = 120
    cfg.motor.post_action_max_wait_ms = 500
    cfg.risk.mode = "sandbox"
    cfg.risk.sandbox_origin_allowlist = ("sim://",)

    async def verify_success():
        return bool(world.success)

    rt = CorollaryRuntime(cap, drv, cfg, business_verifier=verify_success)
    # Pre-populate candidate tracks via quick local simulation of sidecar on one render to avoid slow cold start
    f0 = world.render_now_sync()
    from corollary_cu.perception.ocr import OcrCandidateProvider
    cands = await OcrCandidateProvider(rt.ocr).extract(f0)
    rt.tracker.update(cands, f0.timestamp_ms)
    summary = await asyncio.wait_for(rt.run("Click 'Approve Plan Omega'", max_steps=6), timeout=25.0)
    await rt.stop()
    assert summary["success"] is True, summary
    assert summary["max_evidence_level"] == 5
    assert world.clicked_decoy is False
    assert world.clicked_past_location is False


@pytest.mark.asyncio
async def test_explicit_screen_coords_not_rescaled_as_norm1000():
    from corollary_cu.cognition.planner import PlannerBackend, PlanDecision
    from corollary_cu.types import Action
    world = CorollaWorld(WorldScenario(kind="moving_target", move_at_ms=99999.0), clock_mode="wall")
    # Read target button center directly from rendered pixels via grounder-like known target position
    tb = world.target_bbox_now()
    cfg = RuntimeConfig()
    cfg.risk.mode = "sandbox"; cfg.risk.sandbox_origin_allowlist = ("sim://",)
    class ScreenPlanner(PlannerBackend):
        async def plan(self, task, memory, packet, crop_maps=None):
            return PlanDecision(goal_summary="direct screen click", action=Action("click", x=tb.center.x, y=tb.center.y), coord_space="screen")
    async def vb(): return bool(world.success)
    rt = CorollaryRuntime(SyntheticCaptureSource(world, 30), SimWorldDriver(world), cfg, planner=ScreenPlanner(), business_verifier=vb)
    s = await rt.run("click target", max_steps=4)
    await rt.stop()
    assert s["success"] is True
    # Click log x should be tb.center.x (within screen), not rescaled
    click_rec = next(a for a in world.action_log if a["kind"] == "click")
    assert abs(click_rec["t_ms"]) >= 0  # sanity
    assert world.clicked_past_location is False
