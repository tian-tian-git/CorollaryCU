#!/usr/bin/env python3
"""Reproducible setup for local CPU VLM inference and OCR language data.

Downloads:
  - Qwen3-VL-2B-Instruct Q4_K_M GGUF + Q8_0 mmproj from ModelScope (parallel HTTP Range, SHA256 checked)
  - Tesseract chi_sim.traineddata from official tesseract-ocr/tessdata_fast GitHub blob (exact sha)
Builds (optional --build-llama):
  - llama.cpp at pinned tag b13732 / commit c75707e2f5537d21e36b3df529b5b2e6f4d42a90 via GitHub API tarball
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

LLAMA_COMMIT = "c75707e2f5537d21e36b3df529b5b2e6f4d42a90"
FILES = [
    ("Qwen/Qwen3-VL-2B-Instruct-GGUF", "Qwen3VL-2B-Instruct-Q4_K_M.gguf", 1107409952, "089d75c52f4b7ffc56ba998ffc50aae89fcafc755f9e7208aacca281dca6c2ae"),
    ("Qwen/Qwen3-VL-2B-Instruct-GGUF", "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf", 445053216, "f9a68fabba69c3b81e153367b2c7521030b0fa8bb0de400c9599c8e6725f9c82"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_range(url: str, dest: Path, size: int, sha256: str | None = None, workers: int = 8) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size:
        if not sha256 or sha256_file(dest) == sha256:
            print(f"[skip] already verified: {dest}")
            return
    tmp = dest.with_suffix(dest.suffix + ".part")
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT, 0o644)
    os.ftruncate(fd, size)
    chunk = 16 * 1024 * 1024
    ranges = [(s, min(size - 1, s + chunk - 1)) for s in range(0, size, chunk)]
    t0 = time.perf_counter()

    def fetch(rg):
        s, e = rg
        for attempt in range(8):
            try:
                with httpx.Client(follow_redirects=True, timeout=120.0) as c:
                    r = c.get(url, headers={"Range": f"bytes={s}-{e}"})
                    if r.status_code == 206 and len(r.content) == e - s + 1:
                        os.pwrite(fd, r.content, s)
                        return len(r.content)
            except Exception:
                pass
            time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Range download failed {s}-{e}")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fetch, rg) for rg in ranges]
        done = 0
        for fut in as_completed(futs):
            done += fut.result()
            print(f"  {dest.name}: {done/1e6:.0f}/{size/1e6:.0f} MB ({done/max(0.1, time.perf_counter()-t0):.1f} MB/s)", flush=True)
    os.close(fd)
    os.replace(tmp, dest)
    if sha256 and sha256_file(dest) != sha256:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch for {dest}")
    print(f"[done] {dest} verified", flush=True)


def setup_tessdata(cache_root: Path) -> Path:
    tess = cache_root / "tessdata"
    tess.mkdir(parents=True, exist_ok=True)
    # Copy eng.traineddata from system if present
    for cand in Path("/usr/share").glob("tesseract-ocr/*/tessdata/eng.traineddata"):
        if not (tess / "eng.traineddata").exists():
            shutil.copy2(cand, tess / "eng.traineddata")
        break
    chi = tess / "chi_sim.traineddata"
    if not chi.exists():
        # Use git trees API to find blob sha, then git blobs API (works for >1MB files)
        t = httpx.get("https://api.github.com/repos/tesseract-ocr/tessdata_fast/git/trees/main", params={"recursive": "1"}, timeout=30.0).json()
        blob_sha = next(x["sha"] for x in t["tree"] if x["path"] == "chi_sim.traineddata")
        b = httpx.get(f"https://api.github.com/repos/tesseract-ocr/tessdata_fast/git/blobs/{blob_sha}", timeout=60.0).json()
        chi.write_bytes(base64.b64decode(b["content"]))
    print(f"[done] tessdata at {tess} (set TESSDATA_PREFIX={tess} if non-standard)")
    return tess


def fetch_prebuilt_linux_x64(out_bin_dir: Path) -> Path | None:
    """Stream official llama.cpp b13732 prebuilt ubuntu-x64 tarball (no cmake needed)."""
    tar_dst = Path("/tmp/llama-b13732-bin-ubuntu-x64.tar.gz")
    try:
        rel = httpx.get(f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b13732", timeout=25.0).json()
        url = next(a["url"] for a in rel.get("assets", []) if a["name"] == "llama-b13732-bin-ubuntu-x64.tar.gz")
        if not tar_dst.exists() or tar_dst.stat().st_size < 1_000_000:
            with httpx.stream("GET", url, headers={"Accept": "application/octet-stream"}, follow_redirects=True, timeout=120.0) as r:
                r.raise_for_status()
                with open(tar_dst, "wb") as f:
                    for chunk in r.iter_bytes(1024 * 1024):
                        f.write(chunk)
        import tarfile
        ex = Path("/tmp/llama_prebuilt_extract")
        if ex.exists():
            shutil.rmtree(ex)
        ex.mkdir(parents=True)
        with tarfile.open(tar_dst) as tf:
            tf.extractall(ex)
        bf = list(ex.rglob("llama-server"))[0]
        for f in bf.parent.iterdir():
            if f.is_file():
                shutil.copy2(f, out_bin_dir / f.name)
                (out_bin_dir / f.name).chmod(0o755)
        print(f"[done] prebuilt llama-server installed to {out_bin_dir / 'llama-server'}")
        return out_bin_dir / "llama-server"
    except Exception as e:
        print(f"[warn] prebuilt download failed ({type(e).__name__}: {e}); trying source build", flush=True)
        return None


def build_llama(build_dir: Path, out_bin_dir: Path) -> Path:
    out_bin_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_bin_dir / "llama-server"
    if bin_path.exists():
        print(f"[skip] llama-server exists: {bin_path}")
        return bin_path
    if shutil.which("cmake") is None:
        pre = fetch_prebuilt_linux_x64(out_bin_dir)
        if pre is not None and pre.exists():
            return pre
        raise RuntimeError("cmake is not installed and prebuilt download failed. Install cmake or download llama.cpp prebuilt binary.")
    build_dir.mkdir(parents=True, exist_ok=True)
    tar_path = build_dir / "llama-src.tar.gz"
    url = f"https://api.github.com/repos/ggml-org/llama.cpp/tarball/{LLAMA_COMMIT}"
    if not tar_path.exists():
        with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as r:
            r.raise_for_status()
            with open(tar_path, "wb") as f:
                for ch in r.iter_bytes():
                    f.write(ch)
    import tarfile
    src_root = build_dir / "src"
    if not src_root.exists():
        src_root.mkdir()
        with tarfile.open(tar_path) as tf:
            tf.extractall(src_root)
    src_sub = next(src_root.glob("ggml-org-llama.cpp-*"))
    subprocess.run(["cmake", "-S", str(src_sub), "-B", str(src_sub / "build"), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DLLAMA_CURL=OFF", "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TESTS=OFF"], check=True)
    subprocess.run(["cmake", "--build", str(src_sub / "build"), "--target", "llama-server", "-j", str(max(1, min(8, os.cpu_count() or 2)))], check=True)
    shutil.copy2(src_sub / "build" / "bin" / "llama-server", bin_path)
    print(f"[done] built {bin_path}")
    return bin_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / ".cache" / "corollary_cu"))
    ap.add_argument("--build-llama", action="store_true")
    ap.add_argument("--models-only", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    models = root / "models"
    for repo, fname, size, sha in FILES:
        url = f"https://modelscope.cn/models/{repo}/resolve/master/{fname}"
        download_range(url, models / fname, size, sha)
    if not args.models_only:
        setup_tessdata(root)
    if args.build_llama:
        build_llama(root / "llama_build", root / "bin")
    print("All local assets ready.")


if __name__ == "__main__":
    main()
