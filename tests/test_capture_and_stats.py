import asyncio
import numpy as np
from corollary_cu.capture.mailbox import LatestOnlyMailbox
from corollary_cu.types import Frame
from corollary_cu.stats import mcnemar_exact, wilson_ci, bootstrap_ci


def make_frame(seq):
    return Frame(np.full((16, 16, 3), seq % 255, dtype=np.uint8), timestamp_ms=float(seq * 10), seq=seq)


def test_mailbox_latest_wins_no_fifo_backlog():
    mb = LatestOnlyMailbox()
    mb.put(make_frame(1))
    mb.put(make_frame(2))
    mb.put(make_frame(3))
    f, skipped, waited = mb._wait_new_sync(0, 10)
    assert f.seq == 3 and skipped == 2
    # Next call without newer frame must time out rather than serve seq1/seq2
    f2, _, _ = mb._wait_new_sync(3, 20)
    assert f2 is None


def test_stats_exactness():
    r = mcnemar_exact([False] * 10, [True] * 10)
    assert r["b_only"] == 10 and r["a_only"] == 0
    assert abs(r["p_exact"] - (2 / 1024)) < 1e-12
    lo, hi = wilson_ci(50, 100)
    assert lo < 0.5 < hi and lo > 0.35 and hi < 0.65
    b_lo, b_hi = bootstrap_ci([1.0] * 100, n_boot=200)
    assert b_lo == 1.0 and b_hi == 1.0
