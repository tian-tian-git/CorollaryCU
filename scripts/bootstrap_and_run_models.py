#!/usr/bin/env python3
"""One-command safe bootstrap + model benchmark runner for a clean Linux machine or fresh sandbox container.

Design hard-won invariants (built in so you never hit them):
  1. llama.cpp b13732 prebuilt ubuntu-x64 archive is streamed to local ext4 disk and extracted WITH all shared
     libraries (*.so*) and executable bits set — never loaded whole into RAM, never missing libggml*.so.
  2. Models & tesseract data are SHA256-verified (Qwen3-VL-2B-Instruct Q4_K_M + Q8_0 mmproj) and live on local disk.
  3. AOI and NightWatch pinned zipballs are extracted to LOCAL ext4 (/tmp/corollary_external), never into FUSE mounts.
  4. Benchmark JSONL checkpoints use local /tmp primary + best-effort /mnt write_text mirror (built into exp scripts).
  5. Never runs two llama-server processes at once. Refuses to start if stray llama-server exists (or kills own leftovers
     only with --clean-strays), preventing 4GB RAM OOM page-cache thrashing.
  6. Runs the offline pytest suite before spending CPU on model inference.

Usage:
  python scripts/bootstrap_and_run_models.py --suite smoke
  python scripts/bootstrap_and_run_models.py --suite bc          # EXP C full (24 seeds x 3 arms) -> EXP B full (12 scenes x 4 arms)
  python scripts/bootstrap_and_run_models.py --suite e --max-dynamic 3 --max-static 2
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
LLAMA_COMMIT = "c75707e2f5537d21e36b3df529b5b2e6f4d42a90"
LLAMA_TAG = "b13732"
PINS = {
    "aoi": ("19PINE-AI/aoi", "5ee56ceee768fe6a3f3cfa9aaab6c81dfa31407d"),
    "nightwatch": ("SuJQ0722/NightWatch", "60e47da9f00d6e4186fd9d6fb8348cd449d3c2dc"),
}


def pip_install_missing() -> None:
    import importlib.util
    pkgs = []
    for mod, dist in (("mss", "mss"), ("tesserocr", "tesserocr"), ("pytest", "pytest"), ("pytest_asyncio", "pytest-asyncio")):
        if importlib.util.find_spec(mod) is None:
            pkgs.append(dist)
    if pkgs:
        print("[setup] pip installing:", pkgs, flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=False)


def ensure_llama_bin() -> Path:
    out_dir = Path("/tmp/llama_bin_build")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "llama-server"
    if target.exists() and os.access(target, os.X_OK):
        # Verify shared libs present next to binary (prebuilt release layout)
        if list(out_dir.glob("libllama*.so*")) or list(out_dir.glob("libggml*.so*")):
            return target
    cache_tar = Path("/mnt/agents/output/corollary_artifacts/cache/llama-bin-b13732.tar.gz")
    tar_path = Path("/tmp/llama-bin-b13732.tar.gz")
    if cache_tar.exists() and cache_tar.stat().st_size > 1_000_000 and not tar_path.exists():
        shutil.copyfile(cache_tar, tar_path)
    if not tar_path.exists() or tar_path.stat().st_size < 1_000_000:
        print(f"[setup] streaming {LLAMA_TAG} prebuilt ubuntu-x64 archive...", flush=True)
        with httpx.Client(follow_redirects=True, timeout=120.0) as c:
            rel = c.get(f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{LLAMA_TAG}", timeout=25.0).json()
            url = next(a["url"] for a in rel.get("assets", []) if a["name"] == f"llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz")
            with c.stream("GET", url, headers={"Accept": "application/octet-stream"}) as r:
                r.raise_for_status()
                with open(tar_path, "wb") as f:
                    for chunk in r.iter_bytes(1024 * 1024):
                        f.write(chunk)
    ex = Path("/tmp/llama_prebuilt_boot")
    if ex.exists():
        shutil.rmtree(ex, ignore_errors=True)
    ex.mkdir(parents=True)
    with tarfile.open(tar_path) as tf:
        tf.extractall(ex)
    bf = list(ex.rglob("llama-server"))[0]
    for f in bf.parent.iterdir():
        if f.is_file():
            shutil.copy2(f, out_dir / f.name)
            (out_dir / f.name).chmod(0o755)
    v = subprocess.run([str(target), "--version"], capture_output=True, text=True, timeout=15)
    if v.returncode != 0:
        raise RuntimeError(f"llama-server --version failed: {v.stderr[:300]}")
    print("[setup] llama-server OK:", (v.stdout + v.stderr).strip().splitlines()[0], flush=True)
    return target


def ensure_models_and_tessdata() -> tuple[Path, Path, Path]:
    sys.path.insert(0, str(ROOT / "scripts"))
    import setup_local_models as slm

    # Prefer fast local /tmp ext4 model cache, else persistent /mnt cache, else ModelScope verified download
    candidates_root = [Path("/tmp/corollary_cache"), Path("/mnt/agents/output/corollary_artifacts/cache")]
    mdir = Path("/tmp/models")
    mdir.mkdir(parents=True, exist_ok=True)
    for fn, _ in [(f[1], f[3]) for f in slm.FILES]:
        dst = mdir / fn
        if not dst.exists():
            found = None
            for cr in candidates_root:
                for cand in (cr / fn, cr / "models" / fn):
                    if cand.exists() and cand.stat().st_size > 100_000_000:
                        found = cand
                        break
                if found:
                    break
            if found:
                # Copy via /tmp staging then rename (never mmap directly from FUSE)
                tmp = dst.with_suffix(".copying")
                shutil.copyfile(found, tmp)
                os.replace(tmp, dst)
            else:
                break
    # Run canonical script to finish any missing GGUF (it SHA256-verifies downloads) & tessdata
    need_dl = any(not (mdir / f[1]).exists() for f in slm.FILES)
    cache_root = Path("/tmp/corollary_cache")
    if need_dl:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "setup_local_models.py"), "--root", str(cache_root), "--models-only"], check=True)
        for f in slm.FILES:
            src = cache_root / "models" / f[1]
            dst = mdir / f[1]
            if not dst.exists() and src.exists():
                os.symlink(src, dst)
    tess_dst = Path("/tmp/tessdata")
    tess_dst.mkdir(parents=True, exist_ok=True)
    for cr in (cache_root / "tessdata", Path("/mnt/agents/output/corollary_artifacts/cache/tessdata")):
        if (cr / "chi_sim.traineddata").exists():
            shutil.copytree(cr, tess_dst, dirs_exist_ok=True)
            break
    if not (tess_dst / "chi_sim.traineddata").exists():
        tdir = slm.setup_tessdata(cache_root)
        shutil.copytree(tdir, tess_dst, dirs_exist_ok=True)
    print("[setup] models at /tmp/models, tessdata at", tess_dst, flush=True)
    return mdir / "Qwen3VL-2B-Instruct-Q4_K_M.gguf", mdir / "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf", tess_dst


def ensure_external() -> tuple[Path, Path]:
    ext_root = Path("/tmp/corollary_external")
    ext_root.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, (repo, sha) in PINS.items():
        target = ext_root / repo.split("/")[1]
        marker = target / ".pinned_commit"
        ok = marker.exists() and marker.read_text().strip() == sha and target.exists()
        if not ok:
            # Reuse persistent zip checkout if present to avoid network; copy to local /tmp ext4
            persist_dir = Path("/mnt/agents/output/corollary_artifacts/external") / target.name
            if persist_dir.exists() and (persist_dir / ".pinned_commit").exists():
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                shutil.copytree(persist_dir, target)
            else:
                print(f"[setup] fetching zipball {repo}@{sha[:8]}...", flush=True)
                with httpx.Client(follow_redirects=True, timeout=180.0) as c:
                    r = c.get(f"https://api.github.com/repos/{repo}/zipball/{sha}")
                    r.raise_for_status()
                tmp = ext_root / f"_tmp_{key}"
                if tmp.exists():
                    shutil.rmtree(tmp, ignore_errors=True)
                tmp.mkdir()
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    zf.extractall(tmp)
                inner = next(tmp.iterdir())
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                shutil.move(str(inner), str(target))
                shutil.rmtree(tmp, ignore_errors=True)
            marker.write_text(sha + "\n", encoding="utf-8")
        out[key] = target
    return out["aoi"], out["nightwatch"]


def stray_llama_pids() -> list[int]:
    pids = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            argv = [a.decode(errors="ignore") for a in (d / "cmdline").read_bytes().split(b"\0") if a]
            if argv and os.path.basename(argv[0]).startswith("llama-server"):
                pids.append(int(d.name))
        except Exception:
            continue
    return pids


def run_step(name: str, cmd: list[str], env: dict) -> dict:
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] START {name}: {' '.join(cmd)}", flush=True)
    log = Path("/tmp") / f"corollary_boot_{name}.log"
    with open(log, "w") as f:
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    print(f"[{time.strftime('%H:%M:%S')}] END {name} rc={p.returncode} ({dt:.1f}s) log={log}", flush=True)
    return {"name": name, "rc": p.returncode, "wall_s": round(dt, 2), "log": str(log)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["smoke", "bc", "b", "c", "e"], default="bc")
    ap.add_argument("--clean-strays", action="store_true", help="Kill stray llama-server processes from previous runs before starting")
    ap.add_argument("--max-dynamic", type=int, default=3)
    ap.add_argument("--max-static", type=int, default=2)
    ap.add_argument("--wall-cap-s", type=float, default=90.0)
    args = ap.parse_args()

    pip_install_missing()
    llama_bin = ensure_llama_bin()
    gguf, mmproj, tess = ensure_models_and_tessdata()
    aoi_dir, nw_dir = ensure_external()

    strays = stray_llama_pids()
    if strays and args.clean_strays:
        import signal
        for p in strays:
            try:
                os.kill(p, signal.SIGKILL)
            except Exception:
                pass
        time.sleep(1.0)
        strays = stray_llama_pids()
    if strays:
        print(f"[ERROR] Stray llama-server processes running: {strays}. Stop them or pass --clean-strays (running two servers causes OOM thrash).", file=sys.stderr)
        return 2

    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        TESSDATA_PREFIX=str(tess),
        COROLLARY_LLAMA_BIN=str(llama_bin),
        COROLLARY_QWEN_GGUF=str(gguf),
        COROLLARY_QWEN_MMPROJ=str(mmproj),
        COROLLARY_AOI_DIR=str(aoi_dir),
        COROLLARY_NW_DIR=str(nw_dir),
    )

    t_suite = run_step("pytest", [sys.executable, "-m", "pytest", "tests", "-q"], env)
    report = {"pytest": t_suite, "steps": []}
    if t_suite["rc"] != 0:
        print("[halt] pytest failed; fix before running model benchmarks.", flush=True)
        Path("/tmp/bootstrap_report.json").write_text(json.dumps(report, indent=2))
        return t_suite["rc"]

    py = sys.executable
    plan = []
    if args.suite == "smoke":
        plan = [
            ("bc_smoke", [py, "benchmarks/exp_bc_models.py", "--only", "bc", "--smoke"]),
            ("e_smoke", [py, "benchmarks/exp_e_dynacu.py", "--smoke", "--wall-cap-s", "60"]),
        ]
    elif args.suite in ("bc", "c"):
        plan.append(("exp_c_full", [py, "benchmarks/exp_bc_models.py", "--only", "c"]))
        if args.suite == "bc":
            plan.append(("exp_b_full", [py, "benchmarks/exp_bc_models.py", "--only", "b"]))
    elif args.suite == "b":
        plan.append(("exp_b_full", [py, "benchmarks/exp_bc_models.py", "--only", "b"]))
    elif args.suite == "e":
        plan.append(("exp_e", [py, "benchmarks/exp_e_dynacu.py", "--wall-cap-s", str(args.wall_cap_s), "--max-dynamic", str(args.max_dynamic), "--max-static", str(args.max_static)]))

    for name, cmd in plan:
        r = run_step(name, cmd, env)
        report["steps"].append(r)
        Path("/tmp/bootstrap_report.json").write_text(json.dumps(report, indent=2))
        if r["rc"] != 0:
            print(f"[halt] step {name} failed rc={r['rc']}; stopping cleanly.", flush=True)
            return r["rc"]
    print("ALL REQUESTED MODEL BENCHMARK STEPS COMPLETED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
