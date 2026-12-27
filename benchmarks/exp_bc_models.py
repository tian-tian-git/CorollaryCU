#!/usr/bin/env python3
"""EXP-B and EXP-C on real Qwen3-VL-2B (Q4_K_M GGUF, llama.cpp CPU).

Incremental JSONL persistence + resume (completed keys never re-run).
All raw model texts stored for independent audit.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from corollary_cu.capture.file_source import encode_h264_mp4
from corollary_cu.coords import AffineMap
from corollary_cu.models.local_llama import LlamaCppServer
from corollary_cu.models.openai_compat import OpenAICompatModel, b64_data_uri, build_native_video_messages, parse_json_loose
from corollary_cu.perception.corollary import CorollaryEngine
from corollary_cu.config import PerceptionConfig
from corollary_cu.stats import mcnemar_exact, wilson_ci
from corollary_cu.types import BBox, Frame

LLAMA_BIN = os.environ.get("COROLLARY_LLAMA_BIN", "/tmp/llama_bin_build/llama-server")
MODEL_PATH = os.environ.get("COROLLARY_QWEN_GGUF", "/tmp/models/Qwen3VL-2B-Instruct-Q4_K_M.gguf")
MMPROJ_PATH = os.environ.get("COROLLARY_QWEN_MMPROJ", "/tmp/models/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf")
PREREG_ORIG = "3d8015be5bfb4e6ab807d9e76a882b247dc299d440d4a253f5f749821f08e84a"

F_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
F_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


LOCAL_CKPT = Path('/tmp/corollary_results')


def _local_ckpt_path(path: Path) -> Path:
    LOCAL_CKPT.mkdir(parents=True, exist_ok=True)
    return LOCAL_CKPT / Path(path).name


def load_jsonl_keys(path: Path) -> dict[str, dict]:
    """Merge persistent /mnt mirror with local /tmp checkpoint (local wins per key)."""
    done: dict[str, dict] = {}
    for src in (Path(path), _local_ckpt_path(path)):
        try:
            if not src.exists():
                continue
            txt = src.read_text(encoding='utf-8')
        except Exception:
            continue
        for line in txt.splitlines():
            try:
                d = json.loads(line)
                if isinstance(d, dict) and 'key' in d:
                    done[d['key']] = d
            except Exception:
                continue
    return done


def append_jsonl(path: Path, rec: dict) -> None:
    """Write locally on ext4 first; mirror via write_text; NEVER raise into caller."""
    try:
        lp = _local_ckpt_path(path)
        with open(lp, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            f.flush()
    except Exception as e:
        print(f"[WARN] local checkpoint write failed: {type(e).__name__}: {e}", flush=True)
        try:
            Path(path).write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding='utf-8')
        except Exception:
            pass
        return
    try:
        Path(path).write_text(lp.read_text(encoding='utf-8'), encoding='utf-8')
    except Exception:
        pass


def summarize_binary(vals: list[bool]) -> dict[str, Any]:
    k = sum(1 for v in vals if v)
    n = len(vals)
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": k / n if n else 0.0, "wilson95": [lo, hi]}









# ==================================================================== EXP B scenes
CODES = ["K7M2", "P4X8", "R9V3", "T6N5", "B3H9", "Q8Z2"]


def generate_b_scene(seed: int, kind_idx: int) -> tuple[list[np.ndarray], dict]:
    """2.0s @12fps (24 frames) 640x360 realistic dynamic UI clip with temporal ground truth."""
    rng = random.Random(seed)
    kinds = ["transient_code", "sequence_order", "count_events", "motion_reversal"]
    kind = kinds[kind_idx % 4]
    f_title = ImageFont.truetype(F_BOLD, 24)
    f_body = ImageFont.truetype(F_BOLD, 22)
    f_small = ImageFont.truetype(F_REG, 14)
    frames: list[np.ndarray] = []

    if kind == "transient_code":
        code = CODES[seed % len(CODES)]
        # Toast visible frames 3..9 (t=0.25s..0.75s) -> gone well before final frame 23 (t=1.92s)
        show_start, show_end = 3, 10
        for i in range(24):
            im = Image.new("RGB", (640, 360), (243, 246, 251))
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, 640, 42), fill=(23, 33, 48))
            d.text((16, 11), "Operations Notification Center", fill=(235, 240, 250), font=f_small)
            d.text((540, 12), f"{i*0.083:04.1f}s", fill=(251, 191, 36), font=f_small)
            d.rounded_rectangle((24, 64, 616, 336), radius=10, fill=(255, 255, 255), outline=(215, 222, 234), width=2)
            d.text((44, 84), "Deployment queue is stable. No active alerts.", fill=(71, 85, 105), font=f_body)
            # Animated progress bar distractor
            prog = int(80 + i * 8)
            d.rounded_rectangle((44, 140, 560, 156), radius=5, fill=(226, 232, 240))
            d.rectangle((44, 140, 44 + prog, 156), fill=(59, 130, 246))
            if show_start <= i < show_end:
                d.rounded_rectangle((130, 185, 530, 275), radius=12, fill=(25, 105, 225))
                d.text((162, 204), f"AUTH CODE: {code}", fill=(255, 255, 255), font=f_title)
                d.text((166, 242), "Auto-dismisses shortly", fill=(210, 230, 255), font=f_small)
            frames.append(np.asarray(im).copy())
        meta = {"kind": kind, "gt": code, "question": "What authorization code was briefly shown in the blue toast banner during the recording? Answer with ONLY the code itself (4 characters), not the word AUTH."}

    elif kind == "sequence_order":
        pool = ["ALPHA", "BETA", "GAMMA", "DELTA"]
        order = list(pool)
        rng.shuffle(order)
        # Cards change every 6 frames (0.5s): indices 0,6,12,18; 4th card stays until end
        for i in range(24):
            idx = min(3, i // 6)
            cur = order[idx]
            im = Image.new("RGB", (640, 360), (15, 23, 42))
            d = ImageDraw.Draw(im)
            d.text((24, 18), "Sequential Item Presentation", fill=(148, 163, 184), font=f_small)
            palette = [(37, 99, 235), (5, 150, 105), (180, 83, 9), (109, 40, 217)]
            col = palette[idx]
            d.rounded_rectangle((120, 80, 520, 270), radius=16, fill=col)
            d.text((205, 142), f"ITEM {cur}", fill=(255, 255, 255), font=ImageFont.truetype(F_BOLD, 34))
            d.text((24, 326), f"Elapsed {i/12.0:.2f}s", fill=(148, 163, 184), font=f_small)
            frames.append(np.asarray(im).copy())
        meta = {"kind": kind, "gt": order[1], "options": order, "question": "Four items (ALPHA, BETA, GAMMA, DELTA) appeared one after another in chronological order. Which item appeared SECOND? Return ONLY JSON {\"answer\": \"<item>\"} using one of the four words, do not list other options."}

    elif kind == "count_events":
        cnt = [3, 4, 5][seed % 3]
        # Choose cnt non-overlapping 4-frame windows (0.33s) in frames 1..18, well separated
        slots = [1, 5, 9, 13, 17]
        rng.shuffle(slots)
        chosen = sorted(slots[:cnt])
        active_frames = set()
        for st in chosen:
            for k in range(st, st + 3):
                if k < 21:
                    active_frames.add(k)
        for i in range(24):
            im = Image.new("RGB", (640, 360), (248, 250, 252))
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, 640, 44), fill=(30, 41, 59))
            d.text((18, 13), "Quality Control Pulse Sensor", fill=(226, 232, 240), font=f_small)
            d.rounded_rectangle((60, 80, 580, 300), radius=12, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
            d.text((90, 102), "Sensor monitoring area (green pulse indicates one pass)", fill=(71, 85, 105), font=f_small)
            # Moving faint scan line (noise)
            lx = 90 + (i * 19) % 450
            d.line((lx, 135, lx, 285), fill=(230, 240, 250), width=3)
            if i in active_frames:
                d.ellipse((270, 155, 370, 255), fill=(16, 185, 129))
            frames.append(np.asarray(im).copy())
        meta = {"kind": kind, "gt": cnt, "active_windows": chosen, "question": f"How many separate pulse EVENTS occurred inside the white panel (each continuous appearance of a green circle counts once, regardless of duration)? Do NOT count how many images contain a circle. Return ONLY JSON {{\"answer\": <integer>}}."}

    else:  # motion_reversal
        first_dir = "right" if seed % 2 == 0 else "left"
        last_dir = "left" if first_dir == "right" else "right"
        for i in range(24):
            u = i / 23.0
            # Move in first_dir for first half (u<=0.5), reverse direction in second half
            if u <= 0.5:
                frac = u / 0.5
                pos = (0.5 - 0.32 * frac) if first_dir == "left" else (0.18 + 0.32 * frac)
            else:
                frac = (u - 0.5) / 0.5
                start_pos = 0.18 if first_dir == "left" else 0.50
                end_pos = 0.50 if last_dir == "right" else 0.18
                pos = start_pos + (end_pos - start_pos) * frac
            im = Image.new("RGB", (248, 250, 252)) if False else Image.new("RGB", (640, 360), (248, 250, 252))
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, 640, 42), fill=(30, 41, 59))
            d.text((18, 13), "Kinematics Track Monitor", fill=(226, 232, 240), font=f_small)
            d.rounded_rectangle((50, 100, 590, 280), radius=10, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
            # Track markings
            for x in range(70, 580, 30):
                d.line((x, 265, x, 276), fill=(148, 163, 184), width=2)
            bx = int(pos * 560)
            d.rectangle((bx, 165, bx + 52, 217), fill=(234, 88, 12))
            d.text((50, 300), f"t = {i/12.0:.2f} s", fill=(71, 85, 105), font=f_small)
            frames.append(np.asarray(im).copy())
        meta = {"kind": kind, "gt": last_dir, "question": "In which horizontal direction (left or right) was the orange square moving during the LAST half second of the recording? Return ONLY JSON {\"answer\": \"left\"} or {\"answer\": \"right\"}."}
    return frames, meta


def score_b_output(raw_text: str, meta: dict) -> bool:
    kind = meta["kind"]
    gt = meta["gt"]
    d = parse_json_loose(raw_text) or {}
    ans = d.get("answer", d.get("code"))
    if ans is None:
        # Try to extract from list format if model returned [{"answer":...}]
        items = d.get("items") if isinstance(d.get("items"), list) else []
        for it in items:
            if isinstance(it, dict) and "answer" in it:
                ans = it["answer"]
                break
    ans_s = str(ans).strip() if ans is not None else raw_text.strip()
    if kind == "transient_code":
        return re.search(rf"\b{re.escape(str(gt))}\b", raw_text, flags=re.IGNORECASE) is not None and "no code" not in raw_text.lower()[:30]
    if kind == "sequence_order":
        head = ans_s.upper()[:30]
        return str(gt).upper() in head
    if kind == "count_events":
        try:
            return int(float(ans_s.strip())) == int(gt)
        except Exception:
            m = re.search(r"\b(\d+)\b", raw_text)
            return bool(m and int(m.group(1)) == int(gt))
    # motion_reversal
    head = ans_s.lower()[:40]
    if str(gt) == "left":
        return "left" in head and "right" not in head
    return "right" in head and "left" not in head


async def run_exp_b(srv: LlamaCppServer, smoke: bool, out_dir: Path) -> None:
    jsonl_path = out_dir / ("exp_b_raw_smoke.jsonl" if smoke else "exp_b_raw.jsonl")
    done = {k: v for k, v in load_jsonl_keys(jsonl_path).items() if int(v.get("prompt_tokens") or 0) > 0 and not v.get("error")}
    client = srv.client(stream=True, timeout_s=240.0)
    arms = ["single_current", "uniform_8_images", "native_video_input_video", "corollary_event_keyframes"]
    kinds = list(range(4)) if not smoke else list(range(4))
    scenes = []
    for k in kinds:
        seeds = [2000 + k * 3] if smoke else [2000 + k * 3 + j for j in range(3)]
        for sd in seeds:
            scenes.append((sd, k))

    cor_cfg = PerceptionConfig(orienting_change_frac=0.012, min_external_change_frac=0.004)

    for sd, k in scenes:
        frames, meta = generate_b_scene(sd, k)
        mp4_path = f"/tmp/exp_b_scene_{sd}.mp4"
        encode_h264_mp4(frames, fps=12.0, out_path=mp4_path)

        # Precompute corollary event-selected keyframes (deterministic from pixels only)
        cor = CorollaryEngine(cor_cfg)
        scores: list[float] = []
        for i, arr in enumerate(frames):
            fr = Frame(arr, timestamp_ms=float(i * (1000.0 / 12.0)), seq=i + 1, source="exp_b_replay")
            sig = cor.process(fr)
            # Event score = exafference flux + onset novelty; penalize pure periodic habituation handled inside engine
            scores.append(sig.exafference_frac + (0.3 * sig.exafference_frac if i > 0 and sig.exafference_frac > scores[-1] * 1.3 and scores else 0.0) if scores else sig.exafference_frac)
        # Select initial + up to 3 event peaks (temporal separation >= 3 frames = 0.25s) + final current frame (<=5 frames total)
        selected_idx = {0, 23}
        order_idx = sorted(range(24), key=lambda i: scores[i], reverse=True)
        for idx in order_idx:
            if len(selected_idx) >= 5:
                break
            if idx in selected_idx:
                continue
            if all(abs(idx - j) >= 3 for j in selected_idx):
                selected_idx.add(idx)
        key_indices = sorted(selected_idx)
        jpeg_imgs = []
        kf_jpeg_bytes = 0
        for idx in key_indices:
            pil = Image.fromarray(frames[idx])
            import io
            buf = io.BytesIO(); pil.save(buf, format="JPEG", quality=88)
            b = buf.getvalue()
            kf_jpeg_bytes += len(b)
            jpeg_imgs.append((idx, b))

        for arm in arms:
            key = f"{sd}::{arm}"
            if key in done:
                continue
            t0 = time.perf_counter()
            if arm == "single_current":
                b, _, _ = Frame(frames[-1], float(23 * 83.33), 24).encode("jpeg", 90)
                q = meta["question"] + " (Only the final frame at t=1.92s is shown.)"
                msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64_data_uri(b)}}, {"type": "text", "text": q}]}]
                resp = await client.complete_messages(msgs, max_tokens=64, temperature=0.0)
                extra = {}
            elif arm == "uniform_8_images":
                idxs = [int(round(x)) for x in np.linspace(0, 23, 8)]
                content: list[dict[str, Any]] = [{"type": "text", "text": f"These {len(idxs)} frames are sampled uniformly in chronological order from a 2.0-second clip (t from 0.00s to 1.92s)."}]
                for j, idx in enumerate(idxs):
                    b, _, _ = Frame(frames[idx], float(idx * 83.33), idx + 1).encode("jpeg", 88)
                    content.append({"type": "text", "text": f"Frame {j+1} (t≈{idx/12.0:.2f}s):"})
                    content.append({"type": "image_url", "image_url": {"url": b64_data_uri(b)}})
                content.append({"type": "text", "text": meta["question"]})
                msgs = [{"role": "user", "content": content}]
                resp = await client.complete_messages(msgs, max_tokens=64, temperature=0.0)
                extra = {"n_images": len(idxs), "indices": idxs}
            elif arm == "native_video_input_video":
                vb = Path(mp4_path).read_bytes()
                prompt = f"This is a 2.0-second screen recording of a GUI. {meta['question']}"
                msgs = build_native_video_messages(vb, prompt)
                resp = await client.complete_messages(msgs, max_tokens=64, temperature=0.0)
                extra = {"video_mp4_bytes": len(vb)}
            else:
                content = [{"type": "text", "text": "Event-selected keyframes from a 2.0-second screen recording in chronological order, with capture timestamps:"}]
                for idx, jb in jpeg_imgs:
                    content.append({"type": "text", "text": f"t={idx/12.0:.2f}s:"})
                    content.append({"type": "image_url", "image_url": {"url": b64_data_uri(jb)}})
                content.append({"type": "text", "text": meta["question"]})
                msgs = [{"role": "user", "content": content}]
                resp = await client.complete_messages(msgs, max_tokens=64, temperature=0.0)
                extra = {"selected_indices": key_indices, "n_images": len(key_indices), "keyframe_jpeg_bytes": kf_jpeg_bytes, "mean_event_score_selected": float(np.mean([scores[i] for i in key_indices]))}

            rec = {
                "key": key, "seed": sd, "kind": meta["kind"], "arm": arm, "gt": meta["gt"],
                "success": score_b_output(resp.text, meta),
                "raw_text": resp.text, "error": resp.error, "cancelled": resp.cancelled,
                "prompt_tokens": resp.usage.prompt_tokens, "completion_tokens": resp.usage.completion_tokens,
                "cached_tokens": resp.usage.cached_tokens, "prompt_ms": round(resp.usage.prompt_ms, 1),
                "ttft_ms": round(resp.ttft_ms or 0.0, 1), "total_ms": round(resp.total_ms, 1),
                "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
                "transport_bytes_est": sum(len(x) for x in [b]) if False else None,
                "extra": extra,
            }
            append_jsonl(jsonl_path, rec)
            print(f"EXP_B {sd} {meta['kind']:17s} {arm:26s} succ={int(rec['success'])} ptok={rec['prompt_tokens']} pms={rec['prompt_ms']:.0f} tot={rec['total_ms']:.0f}ms raw={rec['raw_text'][:60]!r}", flush=True)

    await client.close()
    all_recs = list(load_jsonl_keys(jsonl_path).values())
    summarize_b(all_recs, smoke, out_dir)


def summarize_b(recs: list[dict], smoke: bool, out_dir: Path) -> None:
    arms = ["single_current", "uniform_8_images", "native_video_input_video", "corollary_event_keyframes"]
    summary: dict[str, Any] = {"smoke": smoke, "original_prereg_sha256": PREREG_ORIG, "arms": {}}
    for a in arms:
        rows = [r for r in recs if r["arm"] == a]
        if not rows:
            continue
        summary["arms"][a] = {
            "success_all": summarize_binary([r["success"] for r in rows]),
            "by_kind": {k: summarize_binary([r["success"] for r in rows if r["kind"] == k]) for k in sorted({r["kind"] for r in rows})},
            "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in rows])),
            "mean_completion_tokens": float(np.mean([r["completion_tokens"] for r in rows])),
            "mean_prompt_ms": float(np.mean([r["prompt_ms"] for r in rows])),
            "mean_total_ms": float(np.mean([r["total_ms"] for r in rows])),
            "p50_total_ms": float(np.percentile([r["total_ms"] for r in rows], 50)),
            "p95_total_ms": float(np.percentile([r["total_ms"] for r in rows], 95)),
        }
    suffix = "_smoke" if smoke else ""
    (out_dir / f"exp_b_video_vs_frames{suffix}.json").write_text(json.dumps({"summary": summary}, indent=2, ensure_ascii=False), encoding="utf-8")


# ==================================================================== EXP C Clicking the Past
C_POOL = ["Export CSV", "Save Draft", "Sync Files", "Apply Filter", "Open Report", "Import List", "Share Link", "Run Check"]
SLOTS = [(55, 105), (245, 105), (435, 105), (55, 235), (245, 235), (435, 235)]
BTN_W, BTN_H = 155, 46


def render_c_screen(slot_map: dict[str, int]) -> np.ndarray:
    """Render 640x360 realistic settings UI. All buttons SAME blue color (label-grounding test)."""
    im = Image.new("RGB", (640, 360), (238, 242, 248))
    d = ImageDraw.Draw(im)
    fb = ImageFont.truetype(F_BOLD, 15)
    fr = ImageFont.truetype(F_REG, 12)
    d.rectangle((0, 0, 640, 42), fill=(20, 30, 46))
    d.text((16, 13), "Workspace Settings  /  Data Actions", fill=(235, 240, 250), font=fb)
    d.rounded_rectangle((22, 62, 618, 322), radius=10, fill=(255, 255, 255), outline=(210, 218, 230), width=2)
    d.text((38, 74), "Choose an action from the current layout", fill=(100, 116, 139), font=fr)
    for label, sidx in slot_map.items():
        sx, sy = SLOTS[sidx]
        # subtle shadow + crisp blue button
        d.rounded_rectangle((sx + 2, sy + 3, sx + BTN_W + 2, sy + BTN_H + 3), radius=7, fill=(210, 220, 235))
        d.rounded_rectangle((sx, sy, sx + BTN_W, sy + BTN_H), radius=7, fill=(32, 98, 214))
        # Center label approx
        tw = len(label) * 8
        d.text((sx + max(8, (BTN_W - tw) // 2), sy + 15), label, fill=(255, 255, 255), font=fb)
    return np.asarray(im).copy()


def generate_c_scene(seed: int) -> dict:
    rng = random.Random(seed)
    # Pick slot A and B with center distance >= 200px
    pairs = [(i, j) for i in range(6) for j in range(6) if i != j and math.hypot(SLOTS[i][0] - SLOTS[j][0], SLOTS[i][1] - SLOTS[j][1]) >= 200.0]
    a_idx, b_idx = pairs[seed % len(pairs)]
    target_label, decoy_label, l1, l2, l3 = rng.sample(C_POOL, 5)
    # Historical screen h1: target at A; decoy at some other slot C (not A/B)
    other_for_decoy = [x for x in range(6) if x not in (a_idx, b_idx)][seed % 4]
    rem_hist = [x for x in range(6) if x not in (a_idx, other_for_decoy)][:3]
    hist_map = {target_label: a_idx, decoy_label: other_for_decoy, l1: rem_hist[0], l2: rem_hist[1], l3: rem_hist[2]}
    # Current screen h3: target moved to B; decoy moved into slot A; fillers fill remaining distinct slots
    used = {a_idx, b_idx}
    avail = [x for x in range(6) if x not in used]
    cur_map = {target_label: b_idx, decoy_label: a_idx, l1: avail[0], l2: avail[1], l3: avail[2]}
    h1 = render_c_screen(hist_map)
    h3 = render_c_screen(cur_map)
    ax, ay = SLOTS[a_idx]
    bx, by = SLOTS[b_idx]
    box_A = BBox(ax, ay, ax + BTN_W, ay + BTN_H)
    box_B = BBox(bx, by, bx + BTN_W, by + BTN_H)
    return {"h1": h1, "h3": h3, "target": target_label, "decoy": decoy_label, "box_A": box_A, "box_B": box_B, "slot_A": a_idx, "slot_B": b_idx}


async def run_exp_c(srv: LlamaCppServer, smoke: bool, out_dir: Path) -> None:
    from corollary_cu.models.openai_compat import build_grounding_prompt, parse_point_from_text
    jsonl_path = out_dir / ("exp_c_raw_smoke.jsonl" if smoke else "exp_c_raw.jsonl")
    done = {k: v for k, v in load_jsonl_keys(jsonl_path).items() if int(v.get("prompt_tokens") or 0) > 0 and not v.get("error")}
    # 640x360 sent at native pixels (zero downscale). No min_pixels/max_pixels hints needed.
    client = srv.client(stream=True, timeout_s=240.0)
    seeds = [3000, 3001, 3002] if smoke else list(range(3000, 3024))
    arms = ["prev_and_current_images", "current_only", "decoupled_two_stage"]

    for sd in seeds:
        sc = generate_c_scene(sd)
        ib1, w1, h1 = Frame(sc["h1"], 0.0, 1).encode("jpeg", 92)
        ib3, w3, h3 = Frame(sc["h3"], 1000.0, 2).encode("jpeg", 92)
        amap_cur = AffineMap(0.0, 0.0, 640, 360, w3, h3)
        T = sc["target"]

        for arm in arms:
            key = f"{sd}::{arm}"
            if key in done:
                continue
            t0 = time.perf_counter()
            prompt_toks = comp_toks = cached_toks = 0
            stage_latencies: list[float] = []
            fallback_used = False
            planner_raw = ""
            errors_seen: list[str] = []

            if arm == "prev_and_current_images":
                txt = (
                    f"The FIRST image is an earlier screenshot; the LAST image is the CURRENT screen. "
                    f"Task: click the '{T}' button on the CURRENT screen. "
                    f"point to the {T} button on the last image, output its coordinates in XML format <points x y>object</points>"
                )
                msgs = [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": b64_data_uri(ib1)}},
                    {"type": "image_url", "image_url": {"url": b64_data_uri(ib3)}},
                    {"type": "text", "text": txt},
                ]}]
                r = await client.complete_messages(msgs, max_tokens=48, temperature=0.0)
                if r.error: errors_seen.append(str(r.error)[:200])
                raw_final = r.text
                prompt_toks += r.usage.prompt_tokens; comp_toks += r.usage.completion_tokens; cached_toks += r.usage.cached_tokens
                stage_latencies.append(r.total_ms)
                pt, src = parse_point_from_text(r.text, w3, h3, "norm1000")

            elif arm == "current_only":
                msgs = build_grounding_prompt(f"{T} button", ib3, w3, h3, "norm1000", "point", "qwen3-vl")
                r = await client.complete_messages(msgs, max_tokens=48, temperature=0.0)
                if r.error: errors_seen.append(str(r.error)[:200])
                raw_final = r.text
                prompt_toks += r.usage.prompt_tokens; comp_toks += r.usage.completion_tokens; cached_toks += r.usage.cached_tokens
                stage_latencies.append(r.total_ms)
                pt, src = parse_point_from_text(r.text, w3, h3, "norm1000")

            else:
                # Stage A: planner uses history + current to choose semantic target label (NO coordinates allowed)
                msgs_a = [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": b64_data_uri(ib1)}},
                    {"type": "image_url", "image_url": {"url": b64_data_uri(ib3)}},
                    {"type": "text", "text": f"First image is an earlier screenshot, second image is CURRENT screen. User task: click '{T}'. Decide ONLY the exact button text label to click on the CURRENT screen. Return ONLY JSON {{\"target\": \"<exact label>\"}} with NO coordinates."},
                ]}]
                ra = await client.complete_messages(msgs_a, max_tokens=48, temperature=0.0)
                if ra.error: errors_seen.append(str(ra.error)[:200])
                stage_latencies.append(ra.total_ms)
                prompt_toks += ra.usage.prompt_tokens; comp_toks += ra.usage.completion_tokens; cached_toks += ra.usage.cached_tokens
                planner_raw = ra.text
                da = parse_json_loose(ra.text) or {}
                if isinstance(da.get("items"), list) and da["items"] and isinstance(da["items"][0], dict):
                    da = da["items"][0]
                ptarget = str(da.get("target") or "").strip().strip('"')
                if not ptarget or len(ptarget) > 40:
                    ptarget = T
                    fallback_used = True

                # Stage B: spatial localizer receives ONLY current screenshot h3 + semantic target text
                msgs_b = build_grounding_prompt(f"{ptarget} button", ib3, w3, h3, "norm1000", "point", "qwen3-vl")
                rb = await client.complete_messages(msgs_b, max_tokens=48, temperature=0.0)
                if rb.error: errors_seen.append(str(rb.error)[:200])
                stage_latencies.append(rb.total_ms)
                prompt_toks += rb.usage.prompt_tokens; comp_toks += rb.usage.completion_tokens; cached_toks += rb.usage.cached_tokens
                raw_final = rb.text
                pt, src = parse_point_from_text(rb.text, w3, h3, "norm1000")

            screen_pt = amap_cur.model_to_screen(pt[0], pt[1], "pixels") if pt is not None else None
            hit_b = bool(screen_pt is not None and sc["box_B"].contains((screen_pt.x, screen_pt.y)))
            clicked_a = bool(screen_pt is not None and sc["box_A"].contains((screen_pt.x, screen_pt.y)))
            total_ms = (time.perf_counter() - t0) * 1000.0

            rec = {
                "key": key, "seed": sd, "arm": arm,
                "hit_B": hit_b, "clicked_A_past": clicked_a,
                "parse_ok": pt is not None, "coord_src": src if 'src' in locals() else "",
                "point_model_px": list(pt) if pt else None,
                "point_screen_px": [round(screen_pt.x, 1), round(screen_pt.y, 1)] if screen_pt else None,
                "target_label": T, "decoy_label": sc["decoy"],
                "box_A": sc["box_A"].to_list(), "box_B": sc["box_B"].to_list(),
                "slot_A": sc["slot_A"], "slot_B": sc["slot_B"],
                "raw_final": raw_final, "planner_raw": planner_raw, "planner_fallback_used": fallback_used,
                "error": ("; ".join(errors_seen) if errors_seen else None),
                "prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "cached_tokens": cached_toks,
                "call_latencies_ms": [round(x, 1) for x in stage_latencies],
                "total_wall_ms": round(total_ms, 1),
            }
            append_jsonl(jsonl_path, rec)
            print(f"EXP_C {sd} {arm:26s} hitB={int(hit_b)} pastA={int(clicked_a)} parse={int(pt is not None)} wall={total_ms:.0f}ms raw={raw_final[:55]!r}", flush=True)

    await client.close()
    all_recs = [r for r in load_jsonl_keys(jsonl_path).values() if int(r.get("prompt_tokens") or 0) > 0 and not r.get("error")]
    summarize_c(all_recs, smoke, out_dir)


def summarize_c(recs: list[dict], smoke: bool, out_dir: Path) -> None:
    arms = ["prev_and_current_images", "current_only", "decoupled_two_stage"]
    summary: dict[str, Any] = {"smoke": smoke, "original_prereg_sha256": PREREG_ORIG, "n_unique_seeds": len({r["seed"] for r in recs}), "arms": {}}
    for a in arms:
        rows = [r for r in recs if r["arm"] == a]
        if not rows:
            continue
        summary["arms"][a] = {
            "hit_B": summarize_binary([r["hit_B"] for r in rows]),
            "clicked_A_past": summarize_binary([r["clicked_A_past"] for r in rows]),
            "parse_ok": summarize_binary([r["parse_ok"] for r in rows]),
            "planner_fallback_count": sum(1 for r in rows if r.get("planner_fallback_used")),
            "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in rows])),
            "mean_completion_tokens": float(np.mean([r["completion_tokens"] for r in rows])),
            "mean_wall_ms": float(np.mean([r["total_wall_ms"] for r in rows])),
            "p50_wall_ms": float(np.percentile([r["total_wall_ms"] for r in rows], 50)),
            "p95_wall_ms": float(np.percentile([r["total_wall_ms"] for r in rows], 95)),
        }
    # Paired McNemar by seed intersection across all 3 arms
    common = sorted(set(r["seed"] for r in recs if r["arm"] == "prev_and_current_images") & set(r["seed"] for r in recs if r["arm"] == "current_only") & set(r["seed"] for r in recs if r["arm"] == "decoupled_two_stage"))
    by_key = {(r["seed"], r["arm"]): r for r in recs}
    summary["paired_n"] = len(common)
    summary["mcnemar_hit_B"] = {}
    summary["mcnemar_clicked_A_past"] = {}
    for a in arms:
        for b in arms:
            if a >= b:
                continue
            ha = [by_key[(s, a)]["hit_B"] for s in common]
            hb = [by_key[(s, b)]["hit_B"] for s in common]
            summary["mcnemar_hit_B"][f"{a} vs {b}"] = mcnemar_exact(ha, hb)
            pa = [by_key[(s, a)]["clicked_A_past"] for s in common]
            pb = [by_key[(s, b)]["clicked_A_past"] for s in common]
            summary["mcnemar_clicked_A_past"][f"{a} vs {b}"] = mcnemar_exact(pa, pb)
    suffix = "_smoke" if smoke else ""
    (out_dir / f"exp_c_clicking_the_past{suffix}.json").write_text(json.dumps({"summary": summary}, indent=2, ensure_ascii=False), encoding="utf-8")


async def main_async():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="bc", choices=["b", "c", "bc"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out_dir = ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    srv = LlamaCppServer(
        LLAMA_BIN, MODEL_PATH, MMPROJ_PATH, ctx_size=4096, threads=2,
        extra_args=["-b", "2048", "-ub", "2048", "--reasoning-budget", "0", "--video-fps", "4", "-np", "1", "--cache-ram", "0", "--ctx-checkpoints", "0"],
        log_path="/tmp/exp_bc_llama.log",
    )
    async with srv:
        print("llama-server healthy at", srv.base_url, flush=True)
        if args.only in ("b", "bc"):
            await run_exp_b(srv, args.smoke, out_dir)
        if args.only in ("c", "bc"):
            await run_exp_c(srv, args.smoke, out_dir)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main_async())
