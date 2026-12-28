#!/usr/bin/env python3
"""Inject latest benchmark summaries + deduplicated raw audits into console_data.json and static app."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONSOLE_JSON = ROOT / "src" / "corollary_cu" / "web" / "console_data.json"
import os
STATIC_APP = Path(os.environ["COROLLARY_STATIC_APP_OUT"]) if os.environ.get("COROLLARY_STATIC_APP_OUT") else None


def load_jsonl_dedup(path: Path) -> list[dict]:
    if not path.exists():
        return []
    by_key: dict[str, dict] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(ln)
            k = str(r.get("key") or (str(r.get("seed")) + str(r.get("arm"))))
            by_key[k] = r
        except Exception:
            continue
    return list(by_key.values())


def collect() -> dict:
    res = ROOT / "benchmarks" / "results"
    out = {}
    for p in sorted(res.glob("*.json")):
        if "smoke" in p.name or not p.is_file() or p.stem not in ('exp_a_capture', 'exp_b_video_vs_frames', 'exp_c_clicking_the_past', 'exp_d1_fast_vlm', 'exp_d1_local_instant', 'exp_d2_settle_clean', 'exp_d2_settle_ambient', 'exp_d3_firetime_constant', 'exp_d3_firetime_sinusoidal', 'exp_e_dynacu_bounded'):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        s = dict(d.get("summary") or d)
        raw = d.get("raw")
        if isinstance(raw, dict):
            # flatten arm->list
            flat = []
            for arr in raw.values():
                if isinstance(arr, list):
                    flat.extend(arr)
            s["_raw"] = flat[:400]
        elif isinstance(raw, list):
            s["_raw"] = raw[:400]
        out[p.stem] = s

    # Attach B/C JSONL raw audits
    b_raw = load_jsonl_dedup(res / "exp_b_raw.jsonl")
    if b_raw and "exp_b_video_vs_frames" in out:
        out["exp_b_video_vs_frames"]["_raw"] = [
            {k: r.get(k) for k in ("seed", "kind", "arm", "gt", "success", "raw_text", "prompt_tokens", "total_ms")} for r in b_raw
        ]
    c_raw = load_jsonl_dedup(res / "exp_c_raw.jsonl")
    if c_raw and "exp_c_clicking_the_past" in out:
        out["exp_c_clicking_the_past"]["_raw"] = [
            {k: r.get(k) for k in ("seed", "arm", "hit_B", "clicked_A_past", "point_screen_px", "box_B", "raw_final")} for r in c_raw
        ]
    e_rows = load_jsonl_dedup(res / "exp_e_dynacu_raw.jsonl")
    if e_rows:
        out["exp_e_tasks_compact"] = [
            {k: r.get(k) for k in ("task_id", "subset", "arm", "success", "end_reason", "executed_steps", "vlm_calls_started", "interrupted_calls", "voided_actions", "wall_time_s", "non_reasoning_s")}
            for r in e_rows
        ]
    return out


def write_static_bundle():
    data = json.loads(CONSOLE_JSON.read_text(encoding="utf-8"))
    data["benchmarks"] = collect()
    tc_file = ROOT / "benchmarks" / "test_count.txt"
    if tc_file.exists():
        try: data["test_count"] = int(tc_file.read_text().strip())
        except Exception: pass
    if (ROOT / "benchmarks" / "prereg_sha256.txt").exists():
        data["prereg_sha256"] = (ROOT / "benchmarks" / "prereg_sha256.txt").read_text(encoding="utf-8").strip().splitlines()[-1].split("=")[1]
    CONSOLE_JSON.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    html = (ROOT / "src" / "corollary_cu" / "web" / "index.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</script>", "<\\/script>")
    target_tag = '<script id="embedded-data" type="application/json"></script>'
    assert target_tag in html
    html_static = html.replace(target_tag, f'<script id="embedded-data" type="application/json">{payload}</script>')
    written = []
    if STATIC_APP is not None:
        STATIC_APP.parent.mkdir(parents=True, exist_ok=True)
        STATIC_APP.write_text(html_static, encoding="utf-8")
        written.append(str(STATIC_APP))
    offline_out = os.environ.get("COROLLARY_OFFLINE_HTML_OUT")
    if offline_out:
        offline = Path(offline_out)
        offline.parent.mkdir(parents=True, exist_ok=True)
        offline.write_text(html_static, encoding="utf-8")
        written.append(str(offline))
    print(f"Updated console_data.json ({CONSOLE_JSON.stat().st_size/1e6:.2f} MB), extra outputs={written}, benchmarks: {len(data['benchmarks'])}")


if __name__ == "__main__":
    write_static_bundle()
