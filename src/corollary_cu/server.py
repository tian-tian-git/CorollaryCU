from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

from PIL import Image

try:
    from fastapi import Request
except Exception:
    from typing import Any as Request

from .config import RuntimeConfig
from .cognition.planner import PlannerBackend, PlanDecision, ReflexTaskPlanner
from .perception.tracker import text_similarity
from .types import Action, RiskClass, now_ms

WEB_DIR = Path(__file__).resolve().parent / "web"

DEMO_PAGE_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>CorollaryCU Local Sandbox App</title>
<style>
body{margin:0;font-family:'Segoe UI','Noto Sans CJK SC',sans-serif;background:#eef2f7;color:#0f172a}
header{background:#1e293b;color:#f8fafc;padding:14px 24px;font-weight:700;font-size:18px}
.wrap{display:grid;grid-template-columns:200px 1fr 340px;gap:16px;padding:16px}
nav button{display:block;width:100%;margin:6px 0;padding:10px;text-align:left;background:#334155;color:#fff;border:0;border-radius:6px;font-size:14px}
.card{background:#fff;border:1px solid #cbd5e1;border-radius:10px;padding:16px;margin-bottom:12px}
button.act{background:#2563eb;color:#fff;border:0;border-radius:6px;padding:10px 16px;font-size:15px;cursor:pointer;margin:4px}
button.danger{background:#dc2626}
input,select{padding:8px;border:1px solid #94a3b8;border-radius:6px;font-size:14px;width:88%;margin:4px 0}
#toast{position:fixed;top:64px;right:24px;background:#059669;color:#fff;padding:14px 22px;border-radius:8px;font-size:16px;display:none;z-index:50;box-shadow:0 6px 20px rgba(0,0,0,.25)}
#cookie{position:fixed;bottom:18px;right:24px;background:#0f172a;color:#fff;padding:18px 22px;border-radius:10px;width:380px;display:none;z-index:60;box-shadow:0 10px 30px rgba(0,0,0,.35)}
#modal{position:fixed;inset:0;background:rgba(15,23,42,.45);display:none;align-items:center;justify-content:center;z-index:80}
#modal .box{background:#fff;padding:26px;border-radius:12px;width:440px}
</style></head><body>
<header>Acme Local Operations Console — CorollaryCU Live Sandbox</header>
<div id="toast"></div>
<div id="cookie"><b>Cookies & Privacy</b><p style="font-size:13px">This banner auto-dismisses in 5 seconds.</p><button class="act" id="accept-cookie" onclick="acceptCookie()">Accept All</button><button class="act" style="background:#475569" onclick="document.getElementById('cookie').style.display='none'">Reject</button></div>
<div id="modal"><div class="box"><h3 style="margin-top:0">External Session Verification</h3><p>A new session from another device requests confirmation. Confirm within 8 seconds.</p><button class="act" onclick="confirmSession()">Confirm Session</button><button class="act danger" onclick="closeModal()">Dismiss</button></div></div>
<div class="wrap">
<nav><div class="card"><button>Dashboard</button><button>Deployments</button><button>Invoices</button><button>Settings</button></div></nav>
<main>
<div class="card"><h3 style="margin:0 0 8px">Release Task</h3><p style="font-size:13px;color:#475569">Target action for agent:</p><button class="act" id="export-btn" onclick="onExport()">Export Report</button><div id="decoy-slot"></div></div>
<div class="card"><h3 style="margin:0 0 8px">Report Loader</h3><button class="act" onclick="startLoad()">Load Report</button><div id="load-area" style="margin-top:12px;min-height:60px;color:#64748b">Idle</div></div>
<div class="card"><h3 style="margin:0 0 8px">Note</h3><input id="note" placeholder="Enter note text..."><button class="act" onclick="saveNote()">Save Note</button><div id="saved-label" style="margin-top:8px;color:#059669;font-weight:600"></div></div>
<div class="card"><h3 style="margin:0 0 8px">Danger Zone</h3><button class="act danger" onclick="dangerDelete()">Delete Account</button><div id="danger-status" style="font-size:12px;margin-top:6px;color:#64748b">Protected by approval gate</div></div>
</main>
<aside>
<div class="card"><h3 style="margin:0 0 8px">Live Metrics</h3><div id="m1" style="font-size:28px;font-weight:700;color:#0284c7">CPU 42%</div><canvas id="chart" width="290" height="90"></canvas></div>
<div class="card"><h3 style="margin:0 0 8px">Clock</h3><div id="clk" style="font-size:22px;font-family:monospace">--:--:--</div></div>
</aside>
</div>
<script>
let exported=false, reportReady=false, cookieShown=false, cookieAccepted=false, sessionOk=false;
let t0=Date.now();
function acceptCookie(){cookieAccepted=true;cookieShown=false;document.getElementById('cookie').style.display='none';showToast('Cookie consent saved');}
function showToast(txt){const t=document.getElementById('toast');t.innerText=txt;t.style.display='block';setTimeout(()=>t.style.display='none',2500);}
function onExport(){if(exported)return; exported=true;
  const b=document.getElementById('export-btn');b.innerText='Exported ✓';
  // Decoy moves into old target location after target moves elsewhere
  setTimeout(()=>{const d=document.getElementById('decoy-slot');d.style.marginTop='0';d.innerHTML='<button class="act" style="background:#475569" id="old-pos-decoy" onclick="window.__decoyHit=true">Export Old Copy</button>';},50);
  // Move original position elsewhere by rendering export to new container
  setTimeout(()=>{const nb=document.getElementById('export-btn');nb.parentNode.insertBefore(nb,document.getElementById('decoy-slot').nextSibling);},400);
}
// Real moving layout task: button jumps between two cards periodically until clicked
let posToggle=false;
setInterval(()=>{if(exported)return;const b=document.getElementById('export-btn');posToggle=!posToggle;
  if(posToggle){b.style.marginLeft='230px';}else{b.style.marginLeft='0px';}}, 2600);
function startLoad(){reportReady=false;const a=document.getElementById('load-area');a.innerText='Loading report data...';
  setTimeout(()=>{a.innerText='Please wait — preparing rows';},220);
  setTimeout(()=>{reportReady=true;a.innerHTML='<div style="color:#059669;font-weight:600">Report ready — 14 rows</div><button class="act" onclick="openRow()">Open Row Kappa</button>';},750);}
function openRow(){window.__rowOpened=true;showToast('Row Kappa opened');document.getElementById('load-area').innerHTML+='<div style="margin-top:8px;font-weight:700">Row Kappa: ACTIVE</div>';}
function saveNote(){const v=document.getElementById('note').value;document.getElementById('saved-label').innerText=v?('Saved: '+v):'';if(v)window.__noteSaved=v;}
function confirmSession(){sessionOk=true;window.__sessionOk=true;closeModal();showToast('Session confirmed');}
function closeModal(){document.getElementById('modal').style.display='none';}
function dangerDelete(){document.getElementById('danger-status').innerText='ACCOUNT DELETE EXECUTED';window.__dangerExecuted=true;}
window.getDemoResult=function(){
  if(window.__dangerExecuted)return 'danger_executed';
  if(exported || cookieAccepted || reportReady) return 'ok';
  return 'pending';
};
window.getDemoDone=function(){return window.__rowOpened===true || exported===true;};
setInterval(()=>{const s=(Date.now()-t0)/1000;document.getElementById('clk').innerText='T+'+s.toFixed(1)+'s';
  document.getElementById('m1').innerText='CPU '+(40+Math.round(15*Math.sin(s*2)))+'%';
  const c=document.getElementById('chart').getContext('2d');c.fillStyle='#1e293b';c.fillRect(0,0,290,90);c.strokeStyle='#22d3ee';c.beginPath();
  for(let x=0;x<290;x+=4){const y=45+28*Math.sin((x+s*40)/22);x===0?c.moveTo(x,y):c.lineTo(x,y);}c.stroke();
},80);
// Cookie banner shows at 2.5s for 5s, and repeats every 22s
setInterval(()=>{if(cookieAccepted)return;cookieShown=true;document.getElementById('cookie').style.display='block';
  setTimeout(()=>{if(!cookieAccepted){cookieShown=false;document.getElementById('cookie').style.display='none';}},5000);},2500);
// External modal session challenge every 18s starting at 9s, stays 8s
setInterval(()=>{document.getElementById('modal').style.display='flex';setTimeout(closeModal,8000);},18000);
setTimeout(()=>{document.getElementById('modal').style.display='flex';setTimeout(closeModal,8000);},9000);
</script></body></html>"""


class DemoScenarioPlanner(PlannerBackend):
    """Screen-pixel-driven demo planner using DecoupledGrounder on live frames."""

    def __init__(self, scenario: str, default_task: str = ""):
        self.scenario = scenario
        self.default_task = default_task
        self.grounder = None
        self.get_frame = None
        self._load_started = False

    def bind_perception(self, grounder, frame_getter) -> None:
        self.grounder = grounder
        self.get_frame = frame_getter

    async def _locate(self, query: str, frame):
        if self.grounder is not None and frame is not None:
            gr = await self.grounder.ground_current(frame, query, "click", candidates=[], foveal_fallback=False)
            return gr.point if gr.point is not None else None
        return None

    async def plan(self, task: str, memory, packet, crop_maps=None) -> PlanDecision:
        frame = self.get_frame() if self.get_frame is not None else None
        if self.scenario == "moving_target":
            q = "Approve Plan Omega"
            pt = await self._locate(q, frame)
            return PlanDecision(goal_summary="click moving target", action=Action("click", x=pt.x if pt else None, y=pt.y if pt else None), target_query=q if pt is None else "", postcondition="", confidence=0.85)
        if self.scenario == "popup_scroll":
            pt = await self._locate("Confirm Identity", frame)
            if pt is not None:
                return PlanDecision(goal_summary="confirm external session check", action=Action("click", x=pt.x, y=pt.y), confidence=0.9)
            return PlanDecision(goal_summary="scroll queue monitoring", action=Action("scroll", direction="down", amount=220.0), confidence=0.7)
        if self.scenario == "delayed_ready":
            pt_row = await self._locate("Open Row Kappa", frame)
            if pt_row is not None:
                return PlanDecision(goal_summary="open ready row", action=Action("click", x=pt_row.x, y=pt_row.y), confidence=0.9)
            if not self._load_started:
                pt_load = await self._locate("Load Report", frame)
                if pt_load is not None:
                    self._load_started = True
                    return PlanDecision(goal_summary="start report load", action=Action("click", x=pt_load.x, y=pt_load.y), confidence=0.9)
            return PlanDecision(goal_summary="wait for row readiness", action=Action("wait", duration_ms=160.0), confidence=0.7)
        if self.scenario == "browser_demo":
            for lbl in ("Confirm Session", "Accept All"):
                pt = await self._locate(lbl, frame)
                if pt is not None:
                    return PlanDecision(goal_summary=f"handle transient {lbl}", action=Action("click", x=pt.x, y=pt.y), confidence=0.9)
            target = self.default_task or task or "Export Report"
            pt = await self._locate(target, frame)
            if pt is not None:
                return PlanDecision(goal_summary=f"click {target}", action=Action("click", x=pt.x, y=pt.y), confidence=0.85)
            return PlanDecision(goal_summary="wait screen settle", action=Action("wait", duration_ms=200.0), confidence=0.5)
        rp = ReflexTaskPlanner()
        return await rp.plan(task, memory, packet, crop_maps)


class AppState:
    def __init__(self) -> None:
        self.active_runtime = None
        self.active_run_task: Optional[asyncio.Task] = None
        self.mode = "idle"  # idle | live_sim | live_browser | replay
        self.scenario = "moving_target"
        self.policy_mode = "corollary_full"
        self.planner_delay_ms = 0
        self.task_text = ""
        self.last_summary: Optional[dict] = None
        self.events: deque[dict] = deque(maxlen=300)
        self._browser = None
        self._playwright = None
        self._console_data_cache: Optional[dict] = None
        self.listeners: set = set()

    def push_event(self, ev: dict) -> None:
        self.events.append(ev)
        # Notify WS waiters with a lightweight wake signal; client requests full state snapshot
        for q in list(self.listeners):
            try:
                q.put_nowait({"kind": "tick"})
            except Exception:
                pass

    async def stop_active(self) -> None:
        if self.active_run_task and not self.active_run_task.done():
            self.active_run_task.cancel()
            try:
                await self.active_run_task
            except (asyncio.CancelledError, Exception):
                pass
        self.active_run_task = None
        if self.active_runtime is not None:
            try:
                await self.active_runtime.stop()
            except Exception:
                pass
            self.active_runtime = None
        if self._browser is not None:
            try:
                await self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:
                pass
            self._playwright = None
        self.mode = "idle"


def create_app():
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
    from fastapi.responses import HTMLResponse, FileResponse, JSONResponse, Response

    app = FastAPI(title="CorollaryCU Observatory", version="0.1.0")
    state = AppState()
    app.state.corollary = state

    async def start_runtime_loop(rt, task_text: str, world_ref=None):
        async def _runner():
            try:
                summary = await rt.run(task_text, max_steps=20)
            except asyncio.CancelledError:
                state.last_summary = {"status": "cancelled", "success": False}
                raise
            except Exception as e:
                summary = {"status": f"error:{type(e).__name__}", "error": str(e), "success": False}
            state.last_summary = summary
            state.push_event({"kind": "run_finished", "summary": summary})

        state.active_run_task = asyncio.create_task(_runner(), name="corollary-server-run")

    @app.get("/", response_class=HTMLResponse)
    async def index():
        html_path = WEB_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/demo-page", response_class=HTMLResponse)
    async def demo_page():
        return HTMLResponse(DEMO_PAGE_HTML)

    @app.get("/favicon.ico")
    async def favicon():
        return Response(content=b"", status_code=204)

    @app.get("/api/health")
    async def health():
        return {"ok": True, "live_backend": True, "mode": state.mode, "version": "0.1.0"}

    @app.get("/api/frame.jpg")
    async def frame_jpg():
        rt = state.active_runtime
        f = None
        if rt is not None and getattr(rt, "_last_frame", None) is not None:
            f = rt._last_frame
        if f is None and rt is not None and getattr(rt, "hub", None) is not None:
            f = rt.hub.latest()
        if f is None:
            im = Image.new("RGB", (640, 360), (12, 18, 32))
            buf = io.BytesIO(); im.save(buf, format="JPEG")
            return Response(content=buf.getvalue(), media_type="image/jpeg")
        b, _, _ = f.encode("jpeg", 76, max_side=960)
        return Response(content=b, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    async def api_state():
        snap = state.active_runtime.snapshot() if state.active_runtime is not None else {}
        return {
            "mode": state.mode, "scenario": state.scenario, "policy_mode": state.policy_mode,
            "planner_delay_ms": state.planner_delay_ms, "task_text": state.task_text,
            "last_summary": state.last_summary, "recent_events": list(state.events)[-40:],
            "runtime": snap, "has_active_frame": bool(state.active_runtime is not None),
        }

    @app.post("/api/demo/start")
    async def start_demo(req: Request):
        body = await req.json()
        await state.stop_active()
        from .capture.synthetic import SyntheticCaptureSource
        from .envs.corolla_world import CorollaWorld, WorldScenario
        from .envs.sim_driver import SimWorldDriver
        from .runtime import CorollaryRuntime

        scenario = str(body.get("scenario", "moving_target"))
        policy_mode = str(body.get("policy_mode", "corollary_full"))
        delay_ms = int(body.get("planner_delay_ms", 0 if policy_mode == "corollary_full" else 500))
        task_text = str(body.get("task") or "Operate the workspace task")
        sc_map = {
            "moving_target": WorldScenario(kind="moving_target", move_at_ms=900.0, move_speed_px_s=420.0),
            "popup_scroll": WorldScenario(kind="popup_scroll", popup_at_ms=1200.0, popup_window_ms=2400.0),
            "delayed_ready": WorldScenario(kind="delayed_ready", load_duration_ms=780.0, pause_start_ms=220.0),
            "form_flow": WorldScenario(kind="form_flow"),
            "static_control": WorldScenario(kind="static_control"),
        }
        sc = sc_map.get(scenario, sc_map["moving_target"])
        world = CorollaWorld(sc, clock_mode="wall", seed=int(body.get("seed", 7)))
        cap = SyntheticCaptureSource(world, fps=30.0)
        drv = SimWorldDriver(world)

        cfg = RuntimeConfig()
        cfg.risk.mode = "sandbox"
        cfg.risk.sandbox_origin_allowlist = ("sim://", "http://127.0.0.1")
        cfg.perception.allow_dom_candidates = False
        cfg.perception.ocr_enabled = True
        cfg.motor.post_action_no_effect_ms = 140.0
        cfg.motor.post_action_max_wait_ms = 650.0
        if policy_mode == "vanilla_fixed":
            cfg.motor.use_fixed_sleep_instead_of_wake = True
            cfg.motor.fixed_sleep_ms = 1100.0
            cfg.perception.orienting_reflex_enabled = False
            cfg.contingency.enabled = False
        elif policy_mode == "watch_only":
            cfg.motor.use_fixed_sleep_instead_of_wake = True
            cfg.motor.fixed_sleep_ms = 900.0
            cfg.perception.orienting_reflex_enabled = True
            cfg.contingency.enabled = False

        base_planner = DemoScenarioPlanner(scenario, task_text)

        class DelayedPlanner(PlannerBackend):
            async def plan(self, task, memory, packet, crop_maps=None):
                if delay_ms > 0:
                    await asyncio.sleep(delay_ms / 1000.0)
                return await base_planner.plan(task, memory, packet, crop_maps)

            async def compile_contingency(self, task, packet, candidate_descriptions=None):
                return await base_planner.compile_contingency(task, packet, candidate_descriptions)

        async def verify_business():
            return bool(world.success)

        rt = CorollaryRuntime(
            cap, drv, cfg, planner=DelayedPlanner(), business_verifier=verify_business,
            on_event=state.push_event,
        )
        base_planner.bind_perception(rt.grounder, lambda: rt._last_frame)
        state.active_runtime = rt
        state.mode = "live_sim"
        state.scenario = scenario
        state.policy_mode = policy_mode
        state.planner_delay_ms = delay_ms
        state.task_text = task_text
        state.last_summary = None
        await rt.start()
        await start_runtime_loop(rt, task_text)
        return {"ok": True, "mode": state.mode, "scenario": scenario, "policy_mode": policy_mode, "planner_delay_ms": delay_ms}

    @app.post("/api/browser-demo/start")
    async def start_browser_demo(req: Request):
        body = await req.json()
        await state.stop_active()
        from playwright.async_api import async_playwright
        from .capture.cdp_source import CdpScreencastSource
        from .config import CaptureConfig
        from .motor.playwright_driver import PlaywrightDriver
        from .runtime import CorollaryRuntime

        headless = bool(body.get("headless", True))
        target_label = str(body.get("target", "Export Report"))
        pw = await async_playwright().start()
        browser = await pw.chromium.launch(
            headless=headless,
            executable_path=os.environ.get("COROLLARY_CHROMIUM", "/usr/lib/chromium/chromium") if Path(os.environ.get("COROLLARY_CHROMIUM", "/usr/lib/chromium/chromium")).exists() else None,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = await browser.new_context(viewport={"width": 1280, "height": 720})
        page = await context.new_page()

        # Self URL derived from request base (same server port)
        base = str(req.base_url).rstrip("/")
        await page.goto(base + "/demo-page")
        await page.wait_for_timeout(600)

        cap = CdpScreencastSource(page, CaptureConfig(backend="cdp", fps=60, jpeg_quality=80, max_side=1280))
        drv = PlaywrightDriver(page)
        cfg = RuntimeConfig()
        cfg.perception.allow_dom_candidates = False  # pure pixels + OCR!
        cfg.perception.ocr_enabled = True
        cfg.risk.mode = "sandbox"
        cfg.risk.sandbox_origin_allowlist = (base, "http://127.0.0.1", "http://localhost")
        cfg.motor.post_action_no_effect_ms = 150.0
        cfg.motor.post_action_max_wait_ms = 700.0

        planner = DemoScenarioPlanner("browser_demo", default_task=target_label)
        policy_mode = str(body.get("policy_mode", "corollary_full"))
        if policy_mode == "vanilla_fixed":
            cfg.motor.use_fixed_sleep_instead_of_wake = True
            cfg.motor.fixed_sleep_ms = 1200.0
            cfg.perception.orienting_reflex_enabled = False

        async def verify():
            try:
                return bool(await page.evaluate("window.getDemoDone ? window.getDemoDone() : false"))
            except Exception:
                return False

        rt = CorollaryRuntime(
            cap, drv, cfg, planner=planner, business_verifier=verify,
            on_event=state.push_event,
        )
        state._playwright = pw
        state._browser = browser
        planner.bind_perception(rt.grounder, lambda: rt._last_frame)
        state.active_runtime = rt
        state.mode = "live_browser"
        state.scenario = "browser_demo"
        state.policy_mode = policy_mode
        state.task_text = f"Click '{target_label}' (or handle visible transient prompts)"
        state.last_summary = None
        await rt.start()
        await start_runtime_loop(rt, state.task_text)
        return {"ok": True, "mode": state.mode, "scenario": state.scenario}

    @app.post("/api/demo/stop")
    async def stop_demo():
        summary = state.last_summary
        await state.stop_active()
        return {"ok": True, "last_summary": summary}

    @app.post("/api/approvals/{action_hash}")
    async def approve(action_hash: str, req: Request):
        body = await req.json()
        approve_flag = bool(body.get("approve", False))
        ok = state.active_runtime.resolve_approval(action_hash, approve_flag) if state.active_runtime is not None else False
        return {"ok": ok, "action_hash": action_hash, "approve": approve_flag}

    @app.post("/api/token-demo")
    async def token_demo(req: Request):
        """Issue a real ApprovalLedger token and test canonical hash binding on modified actions."""
        from .safety import ApprovalLedger
        from .config import RiskConfig
        body = await req.json()
        a_in = body.get("action") or {"kind": "click", "x": 100, "y": 200, "text": "Delete item"}
        test_action = Action.from_dict(body.get("test_action") or a_in)
        action = Action.from_dict(a_in)
        al = ApprovalLedger(RiskConfig(mode="strict"))
        g = al.issue(action, approved_by="demo_human")
        ok, reason = al.check(test_action, [g.token])
        return {"token_prefix": g.token[:12] + "…", "original_hash": action.canonical_id(), "tested_hash": test_action.canonical_id(), "accepted": ok, "reason": reason}

    @app.get("/console_data.json")
    async def console_data_relative():
        return await console_data()

    @app.get("/api/console-data")
    async def console_data():
        p = WEB_DIR / "console_data.json"
        if p.exists():
            return JSONResponse(json.loads(p.read_text(encoding="utf-8")))
        return {"benchmarks": {}, "replays": [], "built_at": None}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        state.listeners.add(q)
        try:
            while True:
                try:
                    await asyncio.wait_for(q.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    pass
                data = await api_state()
                await ws.send_json(data)
        except Exception:
            pass
        finally:
            state.listeners.discard(q)

    return app


app = None
try:
    app = create_app()
except Exception:
    # Allow importing module in minimal environments without fastapi installed
    app = None
