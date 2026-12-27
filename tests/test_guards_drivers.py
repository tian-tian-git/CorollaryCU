import asyncio
import pytest
from corollary_cu.motor.guards import PreCommitGuard
from corollary_cu.motor.desktop_driver import DesktopDriver
from corollary_cu.motor.playwright_driver import PlaywrightDriver
from corollary_cu.motor.driver import execute_batch, ActionDriver, DriverReceipt, BATCH_HALT_TEXT
from corollary_cu.perception.tracker import CandidateTracker
from corollary_cu.types import Action, BBox, Candidate, Frame, EvidenceLevel
import numpy as np


def frame_seq(seq, draw_rect=None):
    arr = np.full((400, 800, 3), 230, dtype=np.uint8)
    if draw_rect is not None:
        x0, y0, x1, y1, c = draw_rect
        arr[y0:y1, x0:x1] = c
    return Frame(arr, float(seq * 100), seq)


class FakeDriver(ActionDriver):
    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.executed = []

    async def execute(self, action, frame=None):
        self.executed.append(action.kind)
        if action.kind == self.fail_on:
            return DriverReceipt(False, False, error="boom")
        return DriverReceipt(True, True, True)


@pytest.mark.asyncio
async def test_batch_halt_and_all_results():
    d = FakeDriver(fail_on="type")
    acts = [Action("click", x=10, y=10), Action("type", text="abc"), Action("click", x=50, y=50)]
    outs = await execute_batch(acts, d, reference_frame=frame_seq(1))
    assert len(outs) == 3
    assert outs[0].ok
    assert outs[1].status == "failed"
    assert outs[2].status == "skipped"
    assert outs[2].reason == BATCH_HALT_TEXT
    assert d.executed == ["click", "type"]  # third never dispatched


@pytest.mark.asyncio
async def test_guard_validity_not_mere_age_and_motion_compensation():
    g = PreCommitGuard()
    f_old = frame_seq(1)
    # Age 3s on unchanged screen -> still valid, NOT rejected merely for age
    act_old = Action("click", x=100, y=100, decision_ts_ms=0.0)
    # Force reference timestamp consistent with now_ms clock for age calc
    from corollary_cu.types import now_ms
    now = now_ms()
    f_old = Frame(f_old.rgb, now - 3000, 1)
    act_old = Action("click", x=100, y=100, decision_ts_ms=now - 3000)
    d_ok = await g.check(act_old, f_old, reference_frame=f_old)
    assert d_ok.allowed, d_ok.reason

    # Target covered by overlay -> patch changed -> void
    f_cov = Frame(np.full((400, 800, 3), 20, dtype=np.uint8), now + 10, 2)
    d_bad = await g.check(act_old, f_cov, reference_frame=f_old)
    assert not d_bad.allowed and d_bad.status == "aborted_stale"

    # Candidate rebind updates position to live candidate center
    tr = CandidateTracker()
    t = now_ms()
    tr.update([Candidate("", BBox(300, 200, 400, 240), "Save", "button", "ocr", 0.9)], t)
    cid = tr.live_list(t)[0].cid
    g2 = PreCommitGuard(tracker=tr)
    d_reb = await g2.check(Action("click", cid=cid, x=1, y=1), f_old, reference_frame=f_old)
    assert d_reb.allowed and d_reb.action.cid == cid and abs(d_reb.action.x - 350) < 1


@pytest.mark.asyncio
async def test_pixel_void_rule_matches_nightwatch_threshold():
    g = PreCommitGuard()
    f0 = frame_seq(1)
    arr1 = f0.rgb.copy()
    # Change a 30x30 block (=900px) inside 160x160 patch (~1600 at 480 scale -> compute exact)
    # Better compute via known grid: patch at x=200,y=200 with half=80 on 480 scale for 800x400 frame -> half~48px, patch ~96x96=9216px
    arr1[190:210, 190:210] = 0  # 400 px (~4.3% of 9216 < 5%)
    f1 = Frame(arr1, 200.0, 2)
    void1, frac1 = await g.pixel_void_rule(Action("click", x=200, y=200), f0, f1)
    assert not void1, (frac1, void1)
    arr2 = f0.rgb.copy()
    arr2[160:240, 160:240] = 0  # large area > 5% inside patch
    f2 = Frame(arr2, 300.0, 3)
    void2, frac2 = await g.pixel_void_rule(Action("click", x=200, y=200), f0, f2)
    assert void2 and frac2 >= 0.05


class MockPG:
    def __init__(self, raise_on_key=None):
        self.calls = []
        self.raise_on_key = raise_on_key

    def size(self):
        return (1920, 1080)

    def scroll(self, v):
        self.calls.append(("scroll", v))

    def keyDown(self, k):
        self.calls.append(("down", k))
        if k == self.raise_on_key:
            raise RuntimeError("simulated OS keyDown failure")

    def keyUp(self, k):
        self.calls.append(("up", k))

    def click(self, **kw):
        self.calls.append(("click", kw))


@pytest.mark.asyncio
async def test_desktop_scroll_sign_and_modifier_exception_cleanup():
    pg = MockPG(raise_on_key="s")
    d = DesktopDriver(pg=pg, wheel_notch_px=120)
    await d.execute(Action("scroll", direction="down", amount=360))
    await d.execute(Action("scroll", direction="up", amount=240))
    assert ("scroll", -3) in pg.calls and ("scroll", 2) in pg.calls
    r = await d.execute(Action("key", keys=("ctrl", "s")))
    assert not r.dispatched  # error surfaced
    # Verify ctrl was released in finally even though 's' keyDown raised
    assert ("up", "ctrl") in pg.calls
    # Naive loop without try/finally would leave ctrl held (regression demonstration)
    naive_held = []
    try:
        for k in ["ctrl", "s"]:
            naive_held.append(k)
            if k == "s":
                raise RuntimeError("fail")
    except Exception:
        pass
    assert naive_held == ["ctrl", "s"]  # leaked ctrl in naive implementation


class FakeMouse:
    def __init__(self):
        self.events = []

    async def click(self, x, y, button="left"):
        self.events.append(("click", x, y, button))

    async def dblclick(self, x, y):
        self.events.append(("dbl", x, y))

    async def move(self, x, y, steps=None):
        self.events.append(("move", x, y))

    async def wheel(self, dx, dy):
        self.events.append(("wheel", dx, dy))

    async def down(self):
        self.events.append(("down",))

    async def up(self):
        self.events.append(("up",))


class FakeKeyboard:
    def __init__(self):
        self.keys = []

    async def type(self, text, delay=0):
        self.keys.append(("type", text))

    async def press(self, k):
        self.keys.append(("press", k))

    async def down(self, k):
        self.keys.append(("down", k))

    async def up(self, k):
        self.keys.append(("up", k))


class FakePage:
    def __init__(self):
        self.viewport_size = {"width": 1280, "height": 800}
        self.mouse = FakeMouse()
        self.keyboard = FakeKeyboard()


@pytest.mark.asyncio
async def test_playwright_dpr_and_scroll_sign():
    page = FakePage()
    d = PlaywrightDriver(page)
    # Frame 2x pixel size of CSS viewport -> x=1000 in 2560px frame maps to CSS x=500
    fr = Frame(np.zeros((1600, 2560, 3), dtype=np.uint8), 1000.0, 1)
    await d.execute(Action("click", x=1000, y=800), fr)
    assert page.mouse.events[-1] == ("click", 500.0, 400.0, "left")
    await d.execute(Action("scroll", direction="down", amount=300), fr)
    assert page.mouse.events[-1] == ("wheel", 0.0, 300.0)
    await d.execute(Action("key", keys=("ctrl", "Return")), fr)
    assert page.keyboard.keys[-1] == ("press", "Control+Enter")
