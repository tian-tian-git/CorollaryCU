import asyncio
import time
import pytest
from corollary_cu.cognition.contingency import ContingencyGraph, BranchNode, GuardSpec, ParamSource, ContingencyRuntime
from corollary_cu.cognition.router import LocalRuleRouter
from corollary_cu.motor.skills import SkillLibrary, SkillStep
from corollary_cu.perception.tracker import CandidateTracker
from corollary_cu.types import Action, BBox, Candidate, Frame, RiskClass, now_ms
import numpy as np


def make_node(bid="B1", query="Accept", x=100, deadline=1000, risk="reversible", guard_kind="text_present"):
    return BranchNode(
        branch_id=bid, description=f"Branch {bid} for {query}",
        guard=GuardSpec(kind=guard_kind, query=query),
        action=Action("click"),
        param_source=ParamSource(mode="text_anchor", text_query=query),
        deadline_ms=deadline, risk=RiskClass(risk), confidence=0.9,
    )


def valid_graph():
    return ContingencyGraph(nodes=[make_node()], cover_ms=3000.0, goal="accept prompt")


def test_graph_validator_rejects_bad_structures():
    g = valid_graph()
    assert g.validate(min_cover_ms=1000).valid
    # Duplicate IDs
    assert not ContingencyGraph(nodes=[make_node("B1"), make_node("B1")], cover_ms=3000).validate().valid
    # Cycle
    n1, n2 = make_node("B1"), make_node("B2")
    n1.next_branch_id, n2.next_branch_id = "B2", "B1"
    assert not ContingencyGraph(nodes=[n1, n2], cover_ms=3000).validate().valid
    # Coverage too short (AAPT L_p95 + margin rule)
    assert not g.validate(min_cover_ms=5000).valid
    # Irreversible branch forbidden without explicit opt-in
    bad_irr = make_node("B2", risk="irreversible", query="Pay Now")
    assert not ContingencyGraph(nodes=[make_node(), bad_irr], cover_ms=3000).validate(allow_irreversible=False).valid
    # Dangerous action with 'always' guard
    bad_guard = BranchNode("B3", "Pay Now", GuardSpec("always"), Action("click"), deadline_ms=1000)
    assert not ContingencyGraph(nodes=[bad_guard], cover_ms=3000).validate().valid
    # Underdeclared risk
    under = make_node("B4", query="Pay Now", risk="reversible")
    assert not ContingencyGraph(nodes=[under], cover_ms=3000).validate().valid


@pytest.mark.asyncio
async def test_firetime_binding_uses_live_position_and_late_suppression():
    tr = CandidateTracker()
    t0 = now_ms()
    tr.update([Candidate("", BBox(100, 100, 200, 140), "Accept", "button", "ocr", 0.95)], t0)
    # Compiled graph when Accept was at (150,120), then it MOVES to (400,300) before fire!
    rt = ContingencyRuntime(min_guard_conf=0.4)
    g = valid_graph()
    assert rt.arm(g, seq=1, planner_p95_ms=500).valid
    tr.update([Candidate("", BBox(350, 280, 450, 320), "Accept", "button", "ocr", 0.95)], t0 + 100)
    f = Frame(np.zeros((600, 800, 3), dtype=np.uint8), now_ms(), 1)
    act, node, reason = await rt.select_and_bind(f, tr.live_list(now_ms()), tr, use_local_only=True)
    assert act is not None, reason
    assert abs(act.x - 400) < 2 and abs(act.y - 300) < 2, (act.x, act.y)
    assert act.cid is not None

    # Late router test: branch requires semantic non-local guard? Force router path with ambiguous guards
    class SlowRouter:
        async def choose(self, evidence_text, choices, max_tokens=64):
            await asyncio.sleep(0.15)
            from corollary_cu.cognition.router import RouterChoice
            return RouterChoice("B1", confidence=0.95)

    n = make_node("B1", deadline=50)
    # Make guard fail locally so local_route doesn't short-circuit
    n.guard = GuardSpec(kind="text_present", query="NonexistentLabel")
    # Even router path checks live guard; use always guard with 2 eligible ambiguous branches to reach router
    n1 = BranchNode("B1", "Branch one", GuardSpec("always"), Action("click"), deadline_ms=50, confidence=0.8)
    n2 = BranchNode("B2", "Branch two", GuardSpec("always"), Action("click"), deadline_ms=50, confidence=0.8)
    g2 = ContingencyGraph(nodes=[n1, n2], cover_ms=5000.0, goal="route")
    assert rt.arm(g2, seq=2, planner_p95_ms=10).valid
    # Note arm overwrites graph.created_ms=now, frame ts older so decision_age = t_after - t_obs > deadline 50
    f_old = Frame(np.zeros((100, 100, 3), dtype=np.uint8), now_ms() - 500, 3)
    act2, node2, why2 = await rt.select_and_bind(f_old, [], tr, router=SlowRouter())
    assert act2 is None and why2.startswith("suppressed_late"), (act2, why2)


@pytest.mark.asyncio
async def test_async_refresh_atomic_swap():
    rt = ContingencyRuntime()
    g1 = valid_graph()
    g1.version = 1
    assert rt.arm(g1, 1, planner_p95_ms=100).valid

    async def compiler():
        g2 = valid_graph()
        g2.version = 2
        g2.goal = "refreshed"
        return g2

    await rt.schedule_async_refresh(compiler, planner_p95_ms=100)
    if rt._refresh_task:
        await rt._refresh_task
    assert rt.stats["async_swaps"] == 1 and rt.graph.version == 2


def test_skill_promotion_gates_and_revocation():
    lib = SkillLibrary(promotion_min_success=2)
    steps = [SkillStep("click", anchor_query="Save Note")]
    # Unverified trajectories NEVER promote
    for _ in range(5):
        s = lib.record_trajectory("form", "form", steps, trajectory_verified_l4_l5=False, all_step_guards_passed=True)
    assert s.status == "candidate"
    assert lib.find_active("form") is None
    # 2 verified runs -> active
    lib.record_trajectory("form", "form", steps, True, True)
    s = lib.record_trajectory("form", "form", steps, True, True)
    assert s.status == "active" and lib.find_active("form") is not None
    # 2 consecutive failures -> quarantined & not selectable
    lib.report_execution(s.skill_id, False, False)
    lib.report_execution(s.skill_id, False, False)
    assert s.status == "quarantined"
    assert lib.find_active("form") is None
