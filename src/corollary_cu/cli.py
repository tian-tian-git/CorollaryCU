from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def cmd_doctor(_args) -> int:
    import platform
    import importlib.util
    from .perception.ocr import find_tessdata, OcrEngine

    tess = find_tessdata()
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "display_env": os.environ.get("DISPLAY"),
        "ffmpeg": shutil.which("ffmpeg"),
        "llama_server_candidates": [
            str(p) for p in [
                Path(os.environ.get("COROLLARY_LLAMA_BIN", "/nonexistent")),
                Path.home() / ".cache" / "corollary_cu" / "bin" / "llama-server",
                Path("/tmp/llama_bin_build/llama-server"),
            ] if str(p) and p.exists()
        ],
        "tessdata_dir": tess,
        "chi_sim_available": bool(tess and (Path(tess) / "chi_sim.traineddata").exists()),
        "packages": {m: bool(importlib.util.find_spec(m)) for m in ["numpy", "cv2", "PIL", "httpx", "mss", "pyautogui", "tesserocr", "rapidocr_onnxruntime", "playwright", "fastapi", "uvicorn", "torch", "transformers"]},
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


async def _run_async(args) -> dict:
    from .config import RuntimeConfig
    from .runtime import CorollaryRuntime

    cfg = RuntimeConfig()
    cfg.risk.mode = args.risk_mode
    if args.risk_mode == "sandbox":
        cfg.risk.sandbox_origin_allowlist = ("http://127.0.0.1", "http://localhost", "file://", "sim://")
    cfg.perception.allow_dom_candidates = bool(args.dom_sideband)

    model = None
    planner = None
    cleanup_fns = []
    pw = browser = None

    if args.backend == "sim":
        from .capture.synthetic import SyntheticCaptureSource
        from .envs.corolla_world import CorollaWorld, WorldScenario
        from .envs.sim_driver import SimWorldDriver
        from .server import DemoScenarioPlanner

        sc_map = {
            "moving_target": WorldScenario(kind="moving_target", move_at_ms=900.0, move_speed_px_s=420.0),
            "popup_scroll": WorldScenario(kind="popup_scroll", popup_at_ms=1000.0, popup_window_ms=2500.0),
            "delayed_ready": WorldScenario(kind="delayed_ready"),
            "static_control": WorldScenario(kind="static_control"),
        }
        world = CorollaWorld(sc_map.get(args.scenario, sc_map["moving_target"]), clock_mode="wall")
        cap = SyntheticCaptureSource(world, fps=30.0)
        drv = SimWorldDriver(world)
        planner = DemoScenarioPlanner(args.scenario, args.task)
        business = lambda: _wrap_bool(world.success)
    elif args.backend == "browser":
        from playwright.async_api import async_playwright
        from .capture.cdp_source import CdpScreencastSource
        from .config import CaptureConfig
        from .motor.playwright_driver import PlaywrightDriver
        from .server import DemoScenarioPlanner

        pw = await async_playwright().start()
        exe = os.environ.get("COROLLARY_CHROMIUM")
        browser = await pw.chromium.launch(headless=args.headless, executable_path=exe or None, args=["--no-sandbox", "--disable-dev-shm-usage"])
        page = await (await browser.new_context(viewport={"width": 1280, "height": 720})).new_page()
        await page.goto(args.url)
        await page.wait_for_timeout(600)
        cap = CdpScreencastSource(page, CaptureConfig(backend="cdp", fps=60, jpeg_quality=82))
        drv = PlaywrightDriver(page)
        planner = DemoScenarioPlanner("browser_demo", args.task or "Export Report")

        async def verify_browser():
            return bool(await page.evaluate("window.getDemoDone ? window.getDemoDone() : false"))
        business = verify_browser

        async def close_pw():
            await browser.close()
            await pw.stop()
        cleanup_fns.append(close_pw)
    else:
        from .capture.mss_source import MssCaptureSource
        from .motor.desktop_driver import DesktopDriver
        from .cognition.planner import ReflexTaskPlanner

        cap = MssCaptureSource()
        drv = DesktopDriver()
        planner = ReflexTaskPlanner()
        business = None

    if args.model:
        from .models.openai_compat import OpenAICompatModel
        from .cognition.planner import OpenAIJSONPlanner
        model = OpenAICompatModel(args.base_url, args.model, api_key=os.environ.get("OPENAI_API_KEY", ""), stream=True)
        planner = OpenAIJSONPlanner(model)
        cleanup_fns.append(model.close)

    from .server import DemoScenarioPlanner as _  # noqa (ensures optional server deps degrade cleanly)

    class DelayedWrapper:
        def __init__(self, inner, ms):
            self.inner, self.ms = inner, ms
        async def plan(self, task, memory, packet, crop_maps=None):
            if self.ms > 0:
                await asyncio.sleep(self.ms / 1000.0)
            return await self.inner.plan(task, memory, packet, crop_maps)
        async def compile_contingency(self, *a, **kw):
            return None

    use_planner = DelayedWrapper(planner, args.planner_delay_ms) if planner is not None else planner
    if args.policy_mode == "vanilla_fixed":
        cfg.motor.use_fixed_sleep_instead_of_wake = True
        cfg.motor.fixed_sleep_ms = args.fixed_sleep_ms
        cfg.perception.orienting_reflex_enabled = False
        cfg.contingency.enabled = False

    rt = CorollaryRuntime(cap, drv, cfg, planner=use_planner, model=model, business_verifier=business)
    try:
        summary = await asyncio.wait_for(rt.run(args.task, max_steps=args.max_steps), timeout=args.timeout_s)
    finally:
        await rt.stop()
        for fn in cleanup_fns:
            try:
                await fn()
            except Exception:
                pass
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


async def _wrap_bool(v):
    return v


def cmd_run(args) -> int:
    summary = asyncio.run(_run_async(args))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary.get("success") or summary.get("status") in ("model_claimed_done_unverified", "max_steps_reached") else 1


def cmd_serve(args) -> int:
    import uvicorn
    from .server import create_app
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")
    return 0


def cmd_bench(args) -> int:
    root = Path(__file__).resolve().parents[2]
    bench_dir = root / "benchmarks"
    if not bench_dir.exists():
        bench_dir = Path.cwd() / "benchmarks"
    scripts = {
        "d": ["exp_d_mechanisms.py"],
        "a": ["exp_a_capture.py"],
        "bc": ["exp_bc_models.py"],
        "e": ["exp_e_dynacu.py"],
        "all": ["exp_a_capture.py", "exp_d_mechanisms.py", "exp_bc_models.py", "exp_e_dynacu.py"],
    }[args.suite]
    rc = 0
    for s in scripts:
        cmd = [sys.executable, str(bench_dir / s)]
        if args.smoke:
            cmd.append("--smoke")
        env = dict(os.environ, PYTHONPATH=str(root / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
        r = subprocess.run(cmd, cwd=root, env=env)
        rc = rc or r.returncode
        if r.returncode != 0:
            break
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="corollary-cu", description="CorollaryCU: biomimetic multi-clock computer-use runtime")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("doctor", help="Check local capabilities and dependencies")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("run", help="Run agent on sim, browser (CDP screencast), or desktop")
    p.add_argument("--backend", choices=["sim", "browser", "desktop"], default="sim")
    p.add_argument("--scenario", default="moving_target", choices=["moving_target", "popup_scroll", "delayed_ready", "static_control"])
    p.add_argument("--task", default="Click 'Approve Plan Omega'")
    p.add_argument("--url", default="http://127.0.0.1:8765/demo-page")
    p.add_argument("--headless", action="store_true", default=True)
    p.add_argument("--policy-mode", choices=["corollary_full", "vanilla_fixed"], default="corollary_full")
    p.add_argument("--planner-delay-ms", type=int, default=0)
    p.add_argument("--fixed-sleep-ms", type=int, default=1200)
    p.add_argument("--risk-mode", choices=["strict", "sandbox", "allow"], default="sandbox")
    p.add_argument("--dom-sideband", action="store_true", help="Explicitly enable DOM candidates (off by default)")
    p.add_argument("--model", default="", help="OpenAI-compatible model name (optional)")
    p.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"))
    p.add_argument("--max-steps", type=int, default=15)
    p.add_argument("--timeout-s", type=float, default=60.0)
    p.add_argument("--out", default="")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("serve", help="Start live observatory web server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("bench", help="Run benchmark suites")
    p.add_argument("--suite", choices=["a", "d", "bc", "e", "all"], default="d")
    p.add_argument("--smoke", action="store_true")
    p.set_defaults(fn=cmd_bench)

    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
