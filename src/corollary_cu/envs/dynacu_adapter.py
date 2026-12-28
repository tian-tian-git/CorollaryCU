from __future__ import annotations

import asyncio
import io
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
from PIL import Image

from ..types import Frame, now_ms

PINNED_AOI_COMMIT = "5ee56ceee768fe6a3f3cfa9aaab6c81dfa31407d"
PINNED_NIGHTWATCH_COMMIT = "60e47da9f00d6e4186fd9d6fb8348cd449d3c2dc"


def load_external_api(aoi_dir: str | Path, nightwatch_dir: str | Path) -> SimpleNamespace:
    """Load upstream AOI and NightWatch code from pinned external checkouts (unmodified)."""
    aoi_p, nw_p = Path(aoi_dir).resolve(), Path(nightwatch_dir).resolve()
    if not (aoi_p / "benchmark_env" / "browser_env.py").exists():
        raise FileNotFoundError(f"AOI checkout not found at {aoi_p}. Run scripts/setup_external_benchmarks.py")
    nw_src = nw_p / "src"
    if not (nw_src / "nightwatch" / "diff.py").exists():
        raise FileNotFoundError(f"NightWatch checkout not found at {nw_p}. Run scripts/setup_external_benchmarks.py")
    for s in (str(aoi_p), str(nw_src)):
        if s not in sys.path:
            sys.path.insert(0, s)

    import nightwatch.envs.dynacu as nw_dyn
    nw_dyn.AOI_DIR = aoi_p
    from nightwatch.diff import ChangeDetector
    from nightwatch.actions import parse_aoi_action
    from aoi.observation_record import ObservationRecord, TrajectoryStore, StepRecord
    from aoi.cu_model import _parse_output, NARRATION_INSTRUCTION, pil_to_base64
    from aoi.keyframe_extractor import KeyframeExtractor
    from dynacubench.tasks_v3 import DynaCUBenchV3

    return SimpleNamespace(
        DynaCUEnv=nw_dyn.DynaCUEnv,
        load_tasks=nw_dyn.load_tasks,
        ChangeDetector=ChangeDetector,
        parse_aoi_action=parse_aoi_action,
        ObservationRecord=ObservationRecord,
        TrajectoryStore=TrajectoryStore,
        StepRecord=StepRecord,
        parse_output=_parse_output,
        NARRATION_INSTRUCTION=NARRATION_INSTRUCTION,
        pil_to_base64=pil_to_base64,
        AOIKeyframeExtractor=KeyframeExtractor,
        DynaCUBenchV3=DynaCUBenchV3,
        aoi_dir=aoi_p,
        nightwatch_dir=nw_p,
    )


class DynaCUBrowserAdapter:
    """Async facade over NightWatch's DynaCUEnv (which runs UNMODIFIED AOI BrowserEnvironment).

    Pure-pixel / screenshot-only contract enforced:
      - gt_probe is forced False (no DOM ground-truth probe injected into page).
      - get_interactive_elements() is never called (dom_prompt_violations audited).
      - Policy receives screenshots and text context only; getTaskResult() is called
        exclusively by check_done() for verifier scoring, never to prompt the policy.
    """

    def __init__(self, api: SimpleNamespace, width: int = 1280, height: int = 720):
        self.api = api
        self.env = api.DynaCUEnv({"screen_size": [width, height]})
        self.env.gt_probe = False
        self.width = width
        self.height = height
        self._closed = False
        self.dom_prompt_violations = 0
        self.dom_element_calls_blocked = 0
        # Hard-disable DOM prompt channel on the environment object itself
        def _blocked_elements():
            self.dom_element_calls_blocked += 1
            self.dom_prompt_violations += 1
            raise PermissionError("DOM element prompt channel disabled in screenshot-only protocol")
        self._orig_elements = self.env.page_elements
        self.env.page_elements = _blocked_elements

    def _reset_sync(self, task: dict) -> None:
        self.env.reset(task)
        self.env.gt_probe = False
        # Never execute GT_PROBE script on page

    async def reset(self, task: dict, settle_s: float = 1.0) -> None:
        await asyncio.to_thread(self._reset_sync, task)
        # Upstream NightWatch dynacu.yaml: settle_after_reset_s = 1.0 (wall time AFTER reset)
        if settle_s > 0:
            await asyncio.sleep(settle_s)

    def grab_sync(self) -> Frame:
        t_start = now_ms()
        png, gt = self.env.grab()  # gt is always None because gt_probe=False
        t_end = now_ms()
        assert gt is None, "Ground-truth DOM probe unexpectedly active"
        im = Image.open(io.BytesIO(png)).convert("RGB")
        arr = np.asarray(im)
        return Frame(rgb=arr, timestamp_ms=t_end, seq=int(t_end * 1000), source="dynacu_png", metadata={"capture_start_ms": t_start, "png_bytes": len(png)})

    async def grab(self) -> Frame:
        f = await asyncio.to_thread(self.grab_sync)
        # Ensure monotonically increasing seq across frames even if timestamps close
        return f

    async def execute(self, action_text: str) -> dict[str, Any]:
        if "[PAGE ELEMENTS" in action_text:
            self.dom_prompt_violations += 1
        res = await asyncio.to_thread(self.env.execute, action_text)
        return res

    async def check_done(self) -> bool:
        # Authoritative verifier only; never feeds raw result_val into model context
        return bool(await asyncio.to_thread(self.env.check_done))

    def elapsed(self) -> float:
        return float(self.env.elapsed())

    @property
    def time_limit(self) -> float:
        return float(self.env.time_limit or 60.0)

    def close_sync(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            def _close():
                e = self.env._env
                if e is not None:
                    try:
                        if e._browser is not None:
                            e._browser.close()
                    except Exception:
                        pass
                    try:
                        if e._playwright is not None:
                            e._playwright.stop()
                    except Exception:
                        pass
                    self.env._env = None
            self.env._call(_close, timeout=20)
        except Exception:
            pass
        try:
            box: dict = {}
            done = threading.Event()
            self.env._q.put((None, box, done))
            done.wait(timeout=5.0)
        except Exception:
            pass

    async def close(self) -> None:
        await asyncio.to_thread(self.close_sync)


class StreamSourceFromAdapter:
    """CaptureSource-like adapter grabbing screenshots from DynaCUBrowserAdapter in a worker thread."""

    def __init__(self, adapter: DynaCUBrowserAdapter, fps: float = 10.0):
        self.adapter = adapter
        self.fps = fps
        self._latest: Optional[Frame] = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cond = threading.Condition()

    def start_thread(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="dynacu-screenshot-grabber")
        self._thread.start()

    def _loop(self) -> None:
        period = 1.0 / max(1.0, self.fps)
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                f = self.adapter.grab_sync()
                self._seq += 1
                f.seq = self._seq
                with self._cond:
                    self._latest = f
                    self._cond.notify_all()
            except Exception:
                pass
            dt = time.perf_counter() - t0
            self._stop.wait(max(0.0, period - dt))

    def stop_thread(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None

import re as _re

_AOI_CLICK_SCALE_RE = _re.compile(r"^(triple_click|double_click|click)\s*\(?\s*x?(\d+(?:\.\d+)?)[,\s]+y?(\d+(?:\.\d+)?)", _re.I)


def scale_aoi_action(action: str, sx: float, sy: float) -> str:
    """Scale pixel coordinates of an AOI click action from model image space to page viewport space.

    Text payloads (type("..."), fill(#id, "...")), keys, and scroll amounts are never touched.
    """
    a = str(action or "").strip().strip("`").strip()
    m = _AOI_CLICK_SCALE_RE.match(a)
    if m:
        kind, x, y = m.group(1), float(m.group(2)) * sx, float(m.group(3)) * sy
        return f"{kind}({x:.1f}, {y:.1f})"
    m2 = _re.match(r'^type_text_at\s*\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,', a, _re.I)
    if m2:
        x, y = float(m2.group(1)) * sx, float(m2.group(2)) * sy
        rest = a[m2.end():]
        return f'type_text_at({x:.1f}, {y:.1f}, {rest}'
    return a

