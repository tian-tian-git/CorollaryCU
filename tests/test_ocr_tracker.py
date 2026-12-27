from PIL import Image, ImageDraw, ImageFont
import numpy as np
from corollary_cu.perception.ocr import OcrEngine
from corollary_cu.perception.tracker import CandidateTracker
from corollary_cu.types import Frame, BBox, Candidate


def test_persistent_ocr_and_dark_button_and_cache():
    eng = OcrEngine(prefer_lang="eng")
    im = Image.new("RGB", (600, 200), "white")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
    d.rectangle((30, 30, 280, 95), fill=(25, 95, 210))
    d.text((50, 47), "Accept", fill="white", font=font)
    d.text((320, 45), "Peak 87%", fill="black", font=font)
    arr = np.asarray(im)
    f = Frame(arr, 100.0, 1)
    lines1 = eng.read_sync(f, BBox(30, 30, 280, 95), single_line=True)
    assert any("Accept" in ln.text for ln in lines1), lines1
    b = eng.stats["cache_hits"]
    lines2 = eng.read_sync(f, BBox(30, 30, 280, 95), single_line=True)
    assert eng.stats["cache_hits"] == b + 1
    assert lines1[0].text == lines2[0].text


def test_tracker_association_remap_and_velocity():
    tr = CandidateTracker()
    t0 = 1000.0
    d1 = [Candidate("", BBox(100, 100, 200, 140), "Submit Order", "button", "ocr", 0.9)]
    tr.update(d1, t0)
    c1 = tr.live_list(t0)[0]
    cid = c1.cid
    # Frame shifted up by 20px (self scroll) -> remap immediately before new OCR
    tr.remap(0, -20, t0 + 50)
    assert c1.bbox.y0 == 80 and c1.cid == cid
    # New detection moved right 20px over 100ms -> velocity positive
    d2 = [Candidate("", BBox(120, 80, 220, 120), "Submit Order", "button", "ocr", 0.9)]
    tr.update(d2, t0 + 100)
    assert len([c for c in tr.candidates.values() if c.cid == cid]) == 1
    c = tr.get(cid, t0 + 100)
    assert c.vx > 0
    ahead = c.predicted_bbox(100)
    assert ahead.x0 > c.bbox.x0



def test_ocr_dedicated_pool_concurrent_stress_no_hang():
    import asyncio, time
    from corollary_cu.types import BBox, Frame
    from PIL import Image, ImageDraw, ImageFont

    async def run_stress():
        im = Image.new("RGB", (640, 360), "white")
        d = ImageDraw.Draw(im)
        fnt = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        for i in range(12):
            d.text((20 + (i % 3) * 200, 20 + (i // 3) * 80), f"Item Label {i}", fill="black", font=fnt)
        f = Frame(__import__("numpy").asarray(im), 1000.0, 1)
        eng = OcrEngine()
        boxes = [BBox(15 + (i % 3) * 200, 15 + (i // 3) * 80, 200 + (i % 3) * 200, 50 + (i // 3) * 80) for i in range(12)]
        t0 = time.perf_counter()
        for _ in range(12):
            res = await asyncio.gather(*[eng.read_async(f, b, single_line=True, timeout_s=3.0) for b in boxes])
            assert len(res) == 12
        el = time.perf_counter() - t0
        assert el < 5.0, f"OCR pool too slow or stalled: {el:.2f}s"
        eng.close()

    asyncio.run(run_stress())


def test_tracker_two_miss_hysteresis_no_flicker():
    from corollary_cu.perception.tracker import CandidateTracker
    from corollary_cu.types import BBox, Candidate
    tr = CandidateTracker(max_age_ms=3000)
    tr.update([Candidate("", BBox(50, 50, 150, 90), "Confirm", "button", "ocr", 0.9)], 1000.0)
    # First full scan misses -> still visible (miss_count=1)
    tr.update([], 1500.0, full_frame=True)
    assert len(tr.live_list(1500.0)) == 1
    # Second consecutive full scan misses -> now hidden
    tr.update([], 1800.0, full_frame=True)
    assert len(tr.live_list(1800.0)) == 0


def test_separate_channel_monotonic_guards():
    from corollary_cu.runtime import CorollaryRuntime
    rt = CorollaryRuntime.__new__(CorollaryRuntime)
    from corollary_cu.perception.tracker import CandidateTracker
    rt.tracker = CandidateTracker()
    rt._last_full_write_ts = -1e9; rt._last_roi_write_ts = -1e9; rt.ocr_stale_dropped = 0
    from corollary_cu.types import Candidate, BBox
    # Fast ROI writes at ts=500, then slower full scan from ts=450 must NOT be rejected by ROI channel
    assert rt._apply_tracker_scan([Candidate("", BBox(0, 0, 40, 30), "roi", "button", "ocr", 0.9)], 500.0, False)
    assert rt._apply_tracker_scan([Candidate("", BBox(50, 50, 90, 80), "full", "button", "ocr", 0.9)], 450.0, True)
