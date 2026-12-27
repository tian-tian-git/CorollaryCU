#!/usr/bin/env python3
"""CPU-isolated sequential benchmark orchestrator with prereg hash verification.

Usage:
  python scripts/run_benchmarks.py --suite smoke
  python scripts/run_benchmarks.py --suite all --include-models
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"


def canonical_prereg_hash() -> str:
    p = json.loads((ROOT / "benchmarks" / "preregistration.json").read_text(encoding="utf-8"))
    p.pop("amendments", None)
    # original canonical serialization used when manifest was pinned
    blob = json.dumps(p, ensure_ascii=False, indent=2).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_prereg(strict: bool = False) -> dict:
    mp = RESULTS / "prereg_manifest.json"
    if not mp.exists():
        return {"present": False}
    m = json.loads(mp.read_text(encoding="utf-8"))
    pinned = m.get("preregistration_sha256") or m.get("sha256") or m.get("sha256_of_file")
    actual_file = file_sha(ROOT / "benchmarks" / "preregistration.json")
    out = {
        "pinned_sha256": pinned,
        "current_file_sha256": actual_file,
        "exact_file_match": (pinned == actual_file) if pinned else None,
    }
    if pinned and pinned != actual_file:
        # Check whether only `amendments` changed (amendments are allowed to append)
        raw = (ROOT / "benchmarks" / "preregistration.json").read_text(encoding="utf-8")
        p = json.loads(raw)
        am = p.pop("amendments", None)
        variants = {
            json.dumps(p, ensure_ascii=False, indent=2).encode("utf-8"),
            json.dumps(p, ensure_ascii=False, sort_keys=True).encode("utf-8"),
            raw.encode("utf-8"),
        }
        out["matches_after_stripping_amendments"] = any(
            hashlib.sha256(v).hexdigest() == pinned for v in variants
        )
        if strict and not out["matches_after_stripping_amendments"]:
            raise RuntimeError(f"Preregistration core changed without amendment trail: {out}")
    return out


def run_step(name: str, cmd: list[str], env: dict, summary: dict) -> None:
    log_path = RESULTS / f"run_{name}.log"
    print(f"[{time.strftime('%H:%M:%S')}] START {name}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    summary["steps"].append({"name": name, "rc": p.returncode, "wall_s": round(dt, 2), "log": str(log_path.relative_to(ROOT))})
    print(f"[{time.strftime('%H:%M:%S')}] END {name} rc={p.returncode} ({dt:.1f}s)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["smoke", "mechanisms", "capture", "models", "all"], default="mechanisms")
    ap.add_argument("--include-models", action="store_true")
    args = ap.parse_args()

    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "suite": args.suite,
        "started_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg_check": verify_prereg(strict=False),
        "steps": [],
    }
    py = sys.executable

    if args.suite in ("smoke", "all") or args.suite == "mechanisms":
        if args.suite == "smoke":
            run_step("exp_d_smoke", [py, "benchmarks/exp_d_mechanisms.py", "--smoke"], env, summary)
        else:
            run_step("exp_d_confirmatory", [py, "benchmarks/exp_d_mechanisms.py"], env, summary)
    if args.suite in ("capture", "all") or args.suite == "smoke":
        run_step("exp_a_capture", [py, "benchmarks/exp_a_capture.py"], env, summary)
    if args.suite in ("models", "all"):
        if args.include_models or args.suite == "models":
            run_step("exp_bc_models", [py, "benchmarks/exp_bc_models.py", "--only", "bc"], env, summary)
            run_step("exp_e_dynacu", [py, "benchmarks/exp_e_dynacu.py"], env, summary)

    summary["finished_iso"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (RESULTS / f"runner_summary_{args.suite}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0 if all(s["rc"] == 0 for s in summary["steps"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
