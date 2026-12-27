from corollary_cu.perception.tracker import CandidateTracker
from corollary_cu.types import BBox, Candidate


def test_tracker_lookahead_non_mutating():
    tr = CandidateTracker()
    det = Candidate("x", BBox(100, 100, 200, 140), "btn", "button", "ocr", 0.95, last_seen_ms=1000.0, first_seen_ms=1000.0)
    tr.update([det], 1000.0)
    cid = next(iter(tr.candidates))
    tr.candidates[cid].vx = 100.0
    tr.candidates[cid].vy = 0.0
    x1 = tr.get(cid, 1000.0, lookahead_ms=100.0).bbox.center.x
    x2 = tr.get(cid, 1000.0, lookahead_ms=100.0).bbox.center.x
    stored = tr.candidates[cid].bbox.center.x
    assert abs(x1 - x2) < 1e-6, "Repeated lookahead reads must not compound drift"
    assert abs(stored - 150.0) < 1e-6, "Stored track position must remain unmodified"
    assert abs(x1 - (150.0 + 10.0)) < 1e-6
