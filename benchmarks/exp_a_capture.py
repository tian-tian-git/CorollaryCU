#!/usr/bin/env python3
"""EXP-A: real Chromium CDP screencast vs screenshot polling and real X11 desktop capture/input."""
from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corollary_cu.capture.cdp_source import CdpPollingSource, CdpScreencastSource
from corollary_cu.capture.mss_source import MssCaptureSource
from corollary_cu.config import CaptureConfig


async def main():
    out_dir = ROOT / "benchmarks" / "results"
    art_dir = Path("/mnt/agents/output/corollary_artifacts/evidence")
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)
    results = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    async with async_playwright() as p:
        import shutil
        chrome_exe = os.environ.get("COROLLARY_CHROMIUM") or shutil.which("chromium") or ("/usr/lib/chromium/chromium" if Path("/usr/lib/chromium/chromium").exists() else None)
        browser = await p.chromium.launch(executable_path=chrome_exe, headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
        page = await browser.new_page(viewport={"width": 1280, "height": 720})

        # 1. Static page: polling vs CDP push
        await page.set_content("<html><body style='margin:0;background:#f8fafc;font-family:sans-serif'><h1 style='padding:40px'>Static Settings</h1><button id='b' style='margin:40px;padding:16px;font-size:20px'>Save</button></body></html>")
        for fmt in ("png", "jpeg"):
            cfg = CaptureConfig(backend="cdp", fps=20.0)
            src = CdpPollingSource(page, cfg, fmt=fmt)
            await src.start()
            await page.wait_for_timeout(3000)
            await src.stop()
            st = src.stats()
            results[f"static_polling_{fmt}_20hz"] = {**st, "bytes_per_s": st["bytes_encoded"] / 3.0, "screenshots_per_s": st["screenshots_taken"] / 3.0}

        cfg = CaptureConfig(backend="cdp", fps=60, jpeg_quality=80)
        cdp = CdpScreencastSource(page, cfg)
        await cdp.start()
        await page.wait_for_timeout(1500)
        mid_stats = dict(cdp.stats())
        await page.evaluate("document.getElementById('b').innerText='Saved OK'")
        await page.wait_for_timeout(800)
        end_stats = dict(cdp.stats())
        await cdp.stop()
        results["static_cdp_screencast"] = {
            "frames_during_initial_1.5s_idle": mid_stats["decoded_published"],
            "extra_frames_after_one_DOM_edit_0.8s": end_stats["decoded_published"] - mid_stats["decoded_published"],
            "total_bytes_kB_approx": round(end_stats["bytes_received"] / 1024.0, 1),
        }

        # 2. Repainting dashboard page: raw stream vs pixel keyframes vs corollary gating
        from corollary_cu.cognition.baselines import KeyframeCollector
        from corollary_cu.perception.corollary import CorollaryEngine, MotorEvent
        from corollary_cu.types import Frame

        await page.set_content("""<html><body style='margin:0;background:#0f172a;color:#e2e8f0;font-family:sans-serif'>
        <div style='padding:16px'><h2>Live Telemetry Console</h2><div id='metric' style='font-size:32px'>CPU 40%</div>
        <canvas id='c' width='600' height='180' style='background:#1e293b;margin-top:12px'></canvas>
        <button id='ok' style='position:absolute;left:800px;top:120px;padding:14px 26px;font-size:20px;background:#2563eb;color:white;border:0'>Inspect</button>
        </div><script>
        const ctx=document.getElementById('c').getContext('2d'); let x=0, phase=0;
        setInterval(()=>{ctx.fillStyle='#1e293b';ctx.fillRect(0,0,600,180);ctx.strokeStyle='#22d3ee';ctx.beginPath();
        for(let i=0;i<600;i+=6){let y=90+50*Math.sin((i+x)/35);i==0?ctx.moveTo(i,y):ctx.lineTo(i,y);}ctx.stroke();x+=8;
        document.getElementById('metric').innerText='CPU '+(38+Math.round(12*Math.sin(x/60)))+'%';}, 25);
        setTimeout(()=>{document.getElementById('ok').innerText='URGENT MODAL';document.getElementById('ok').style.background='#dc2626';
          const m=document.createElement('div');m.id='modal';m.style.cssText='position:fixed;left:360px;top:230px;width:560px;height:240px;background:white;color:#111;border:4px solid #dc2626;border-radius:14px;padding:28px;font-size:28px;z-index:99';
          m.innerHTML='External Alert: Verify Session<br><button style="margin-top:30px;font-size:22px;padding:10px 24px">Confirm Now</button>';
          document.body.appendChild(m);}, 2200);
        </script></body>""")
        await page.wait_for_timeout(200)

        cdp2 = CdpScreencastSource(page, CaptureConfig(backend="cdp", fps=60, jpeg_quality=80, max_side=1280))
        await cdp2.start()
        kf = KeyframeCollector(mode="pixel")
        cor = CorollaryEngine()
        last_seq = 0
        cor_orient = 0
        cor_ext_frames = 0
        frames_cor_processed = 0
        cor_important_bytes = 0
        kf_bytes = 0
        t0 = time.perf_counter()
        last_kf_sample = 0.0
        while time.perf_counter() - t0 < 4.0:
            u = await cdp2.next_frame(last_seq, timeout_ms=80)
            if u.frame is not None and u.frame.seq > last_seq:
                last_seq = u.frame.seq
                f = u.frame
                # 3Hz keyframe sampling like AOI
                if f.timestamp_ms - last_kf_sample >= 333.0:
                    last_kf_sample = f.timestamp_ms
                    await kf.sample(f)
                sig = cor.process(f)
                frames_cor_processed += 1
                if sig.orienting_reflex:
                    cor_orient += 1
                if sig.exafference_frac >= 0.004:
                    cor_ext_frames += 1
            await asyncio.sleep(0.002)
        raw_stats = cdp2.stats()
        keyframes = kf.get_and_reset()
        # Encode emitted keyframes and corollary event keyframe estimate
        # Reconstruct emitted frames bytes via JPEG encode at 85 quality:
        for _ in range(len(keyframes)):
            b, _, _ = f.encode("jpeg", 85)
            kf_bytes += len(b)
        # Measure corollary event-selected frames (orienting + first frames of new modal): count orienting frames * full frame JPEG size
        cor_ev_bytes = cor_orient * len(f.encode("jpeg", 85)[0])
        await cdp2.stop()
        results["repainting_dashboard_4s"] = {
            "cdp_raw_stream": {**raw_stats, "approx_fps": raw_stats["decoded_published"] / 4.0, "mb_per_s": round(raw_stats["bytes_received"] / 4.0 / 1e6, 3)},
            "pixel_keyframes_3hz_stage1": {**kf.stats, "keyframes_returned_last_step": len(keyframes), "estimated_bytes_if_all_emitted_mb": round(kf.stats["emitted"] * len(f.encode("jpeg", 85)[0]) / 1e6, 2)},
            "corollary_filter": {
                "frames_processed": frames_cor_processed, "orienting_reflexes": cor_orient,
                "frames_above_exafference_threshold": cor_ext_frames,
                "orienting_only_full_frame_bytes_estimate": cor_ev_bytes,
                "mean_corollary_cpu_ms_per_frame": round(cor.stats["processing_ms_sum"] / max(1, frames_cor_processed), 3),
            },
        }
        await browser.close()

    # 3. Real X11 desktop via self-managed Xvfb (mss capture + pyautogui OS-level mouse click + CDP DOM business verify)
    xres = {}
    xvfb_proc = None
    try:
        import tempfile, shutil
        html_path = art_dir / "x11_desktop_task.html"
        html_path.write_text("""<html><body style="margin:0;background:#eef2f7;font-family:sans-serif">
        <div style="margin:120px 220px;background:white;padding:40px;border-radius:12px">
        <h2>X11 Desktop Verification</h2><p>Click the blue button with the OS mouse.</p>
        <button id="btn" onclick="window.__bizDone=true;this.innerText='DESKTOP OK';this.style.background='#059669'" style="font-size:28px;padding:22px 40px;background:#1d4ed8;color:white;border:0;border-radius:8px">Desktop Action</button>
        </div></body></html>""", encoding="utf-8")

        with tempfile.NamedTemporaryFile(mode="w+", suffix=".fd") as fd_file:
            fd_file.flush()
            disp_fd = int(fd_file.fileno())
            xvfb_cmd = [shutil.which("Xvfb") or "Xvfb", "-displayfd", str(disp_fd), "-screen", "0", "1280x800x24", "-ac", "-nolisten", "tcp"]
            os.set_inheritable(disp_fd, True)
            xvfb_proc = subprocess.Popen(xvfb_cmd, pass_fds=(disp_fd,), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            disp_num = None
            for _ in range(50):
                time.sleep(0.1)
                fd_file.seek(0)
                txt_fd = fd_file.read().strip()
                if txt_fd:
                    disp_num = txt_fd
                    break
                if xvfb_proc.poll() is not None:
                    break
        if disp_num is None:
            raise RuntimeError("Xvfb -displayfd did not report a display number")
        disp_str = f":{disp_num}"
        with open("/tmp/empty_xauth", "a", encoding="utf-8"):
            pass
        cdp_port = 19300 + (int(disp_num) % 500)
        prof_dir = f"/tmp/x11_desktop_profile_{os.getpid()}"
        shutil.rmtree(prof_dir, ignore_errors=True)
        env = dict(os.environ, DISPLAY=disp_str, HOME="/tmp", XAUTHORITY="/tmp/empty_xauth")
        proc = subprocess.Popen([
            shutil.which("chromium") or "/usr/lib/chromium/chromium", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
            "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding",
            f"--remote-debugging-port={cdp_port}", f"--user-data-dir={prof_dir}",
            "--window-position=0,0", "--window-size=1280,800", "--kiosk",
            f"file://{html_path}",
        ], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            pw = await async_playwright().start()
            browser_cdp = None
            for _ in range(50):
                try:
                    browser_cdp = await pw.chromium.connect_over_cdp(f"http://127.0.0.1:{cdp_port}")
                    break
                except Exception:
                    await asyncio.sleep(0.2)
            old_env = {k: os.environ.get(k) for k in ("DISPLAY", "HOME", "XAUTHORITY")}
            os.environ.update(DISPLAY=disp_str, HOME="/tmp", XAUTHORITY="/tmp/empty_xauth")
            try:
                from corollary_cu.motor.desktop_driver import DesktopDriver
                from corollary_cu.perception.ocr import OcrEngine
                from corollary_cu.types import Action, BBox

                cap = MssCaptureSource(CaptureConfig(backend="mss", fps=60, monitor=1))
                await cap.start()
                await asyncio.sleep(2.5)
                # Focus window first by clicking neutral page body area via OS mouse, then OCR-locate button
                latest = cap.latest()
                mss_stats = {
                    "published_frames_in_3s": cap.mailbox.stats()["published"],
                    "mean_grab_ms": round(sum(cap.capture_times_ms[-120:]) / max(1, len(cap.capture_times_ms[-120:])), 3),
                    "size": [latest.width, latest.height] if latest else None,
                    "display": disp_str,
                }
                from corollary_cu.perception.candidates import cv_button_candidates
                eng = OcrEngine(tessdata_dir="/tmp/tessdata") if Path("/tmp/tessdata/eng.traineddata").exists() else OcrEngine()

                def find_btn(frame_obj, text_key: str):
                    # Pure-pixel colored button ROI single-line OCR (handles white-on-blue / white-on-green)
                    for cb in cv_button_candidates(frame_obj):
                        rlines = eng.read_sync(frame_obj, cb.bbox, single_line=True, lang="eng")
                        for rl in rlines:
                            if text_key.lower() in rl.text.lower():
                                return cb.bbox, rl.text
                    # Fallback: full-frame sparse OCR lines
                    flines = eng.read_sync(frame_obj, lang="eng")
                    for fl in flines:
                        if text_key.lower() in fl.text.lower():
                            return fl.bbox, fl.text
                    return None, None

                btn_box, btn_text = find_btn(latest, "Desktop Action")
                drv = DesktopDriver(wheel_notch_px=120)
                rec = None
                click_xy = None
                desktop_ok_ocr = False
                if btn_box is not None:
                    click_xy = (btn_box.center.x, btn_box.center.y)
                    rec = await drv.execute(Action("click", x=click_xy[0], y=click_xy[1]), latest)
                    await asyncio.sleep(0.8)
                after = cap.latest()
                after_btn_box, after_btn_text = find_btn(after, "DESKTOP OK")
                desktop_ok_ocr = after_btn_box is not None
                # Authoritative business verification via CDP DOM state (never used by policy to find click point!)
                biz_ok = False
                biz_text = None
                if browser_cdp is not None:
                    for ctx in browser_cdp.contexts:
                        for pg in ctx.pages:
                            try:
                                biz_text = await pg.evaluate("() => document.getElementById('btn') ? document.getElementById('btn').innerText : null")
                                if biz_text is not None:
                                    biz_ok = (biz_text.strip() == "DESKTOP OK")
                                    break
                            except Exception:
                                pass
                        if biz_ok:
                            break
                ref_pt = click_xy if click_xy is not None else (btn_box.center.x if btn_box else (380.0, 300.0))
                crop_box = BBox(max(0, ref_pt[0] - 140), max(0, ref_pt[1] - 70), min(latest.width, ref_pt[0] + 180), min(latest.height, ref_pt[1] + 90))
                latest.crop(crop_box)[0].to_pil().save(art_dir / "x11_before_click.png")
                after.crop(crop_box)[0].to_pil().save(art_dir / "x11_after_click.png")
                await cap.stop()
                await drv.close()
                if biz_ok and desktop_ok_ocr:
                    achieved = "L5_BUSINESS"
                elif desktop_ok_ocr:
                    achieved = "L4_TARGET_SCREEN_OCR_ONLY"
                elif rec is not None and rec.dispatched:
                    achieved = "L2_DISPATCHED_ONLY_NOT_VERIFIED"
                else:
                    achieved = "NONE"
                xres = {
                    "mss_60hz_capture": mss_stats, "ocr_found_button": btn_text,
                    "action_skipped_no_visual_button": btn_box is None,
                    "os_mouse_click_point": list(click_xy) if click_xy is not None else None,
                    "driver_dispatch_ok": (rec.dispatched if rec is not None else False),
                    "after_ocr_button_text": after_btn_text,
                    "post_click_ocr_verified_DESKTOP_OK": desktop_ok_ocr,
                    "cdp_dom_business_verified": biz_ok, "cdp_button_innerText": biz_text,
                    "evidence_achieved": achieved,
                    "note": "OS mouse click via pyautogui ONLY for action; CDP read DOM exclusively after click as L5 verifier, never used to locate button.",
                }
                try:
                    if browser_cdp is not None:
                        await browser_cdp.close()
                except Exception:
                    pass
                await pw.stop()
            finally:
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
            shutil.rmtree(prof_dir, ignore_errors=True)
    except Exception as e:
        xres = {"error": f"{type(e).__name__}: {e}", "evidence_achieved": "NONE"}
    finally:
        if xvfb_proc is not None and xvfb_proc.poll() is None:
            xvfb_proc.terminate()
            try:
                xvfb_proc.wait(timeout=5)
            except Exception:
                xvfb_proc.kill()
    xres.pop("_unused", None)
    results["x11_real_desktop"] = xres

    (out_dir / "exp_a_capture.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
