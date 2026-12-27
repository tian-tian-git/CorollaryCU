#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "[1/5] Python syntax compilation..."
python3 -m py_compile $(find src benchmarks scripts -name "*.py" | tr '\n' ' ')

echo "[2/5] Unit + browser integration tests..."
python3 -m pytest tests -q

echo "[3/5] CLI doctor & package build metadata..."
python3 -m pip wheel --no-deps --no-build-isolation -w /tmp/corollarycu_wheel_check . >/tmp/wheel_build.log 2>&1 || {
  cat /tmp/wheel_build.log
  exit 1
}
echo "Wheel build OK"

echo "[4/5] JSON validity & preregistration amendments audit..."
python3 - <<'PY'
import json
from pathlib import Path
for p in Path("benchmarks").rglob("*.json"):
    json.loads(p.read_text(encoding="utf-8"))
prereg = json.loads(Path("benchmarks/preregistration.json").read_text(encoding="utf-8"))
print("Prereg amendments recorded:", len(prereg.get("amendments", [])))
PY

echo "[5/5] Frontend single-file integrity check..."
python3 - <<'PY'
from pathlib import Path
import re, subprocess, tempfile
html = Path("src/corollary_cu/web/index.html").read_text(encoding="utf-8")
scripts = re.findall(r"<script>(.*?)</script>", html, re.S)
assert scripts, "No inline script found"
with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
    f.write("\n".join(scripts))
    name = f.name
r = subprocess.run(["node", "--check", name], capture_output=True, text=True)
assert r.returncode == 0, r.stderr
print("Inline JS syntax OK; HTML bytes =", len(html.encode("utf-8")))
PY

echo "ALL VERIFICATION CHECKS PASSED."
