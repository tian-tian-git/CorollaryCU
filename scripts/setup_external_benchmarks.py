#!/usr/bin/env python3
"""Fetch exact pinned AOI and NightWatch commits via GitHub zipball (reproducible, no moving main)."""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import httpx

PINS = {
    "aoi": ("19PINE-AI/aoi", "5ee56ceee768fe6a3f3cfa9aaab6c81dfa31407d"),
    "nightwatch": ("SuJQ0722/NightWatch", "60e47da9f00d6e4186fd9d6fb8348cd449d3c2dc"),
}


def fetch_zipball(repo: str, sha: str, dest_root: Path) -> Path:
    target = dest_root / repo.split("/")[1]
    marker = target / ".pinned_commit"
    if marker.exists() and marker.read_text().strip() == sha:
        print(f"[skip] {target} already at {sha}")
        return target
    url = f"https://api.github.com/repos/{repo}/zipball/{sha}"
    with httpx.Client(follow_redirects=True, timeout=180.0) as c:
        r = c.get(url)
        r.raise_for_status()
    dest_root.mkdir(parents=True, exist_ok=True)
    tmp = dest_root / f"{target.name}_tmp"
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp)
    tmp.mkdir()
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        zf.extractall(tmp)
    inner = next(tmp.iterdir())
    import shutil
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(inner), str(target))
    shutil.rmtree(tmp, ignore_errors=True)
    (target / ".pinned_commit").write_text(sha + "\n")
    print(f"[done] {repo}@{sha} -> {target}")
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="external")
    args = ap.parse_args()
    dest = Path(args.dest)
    paths = {}
    for k, (repo, sha) in PINS.items():
        paths[k] = str(fetch_zipball(repo, sha, dest).resolve())
    (dest / "external_pins.json").write_text(json.dumps(paths, indent=2), encoding="utf-8")
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
