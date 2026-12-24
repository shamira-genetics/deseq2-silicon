#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Gate 1: Zero .github/workflows, git author & path-leak hygiene ==="
if [[ -d ".github/workflows" ]]; then
  echo "FAIL: .github/workflows directory must not exist" >&2
  exit 1
fi

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  AUTHOR_NAME="$(git config --get user.name || true)"
  AUTHOR_EMAIL="$(git config --get user.email || true)"
  if [[ "$AUTHOR_NAME" != "Mst Shamira Sultana" ]]; then
    echo "FAIL: unexpected git user.name: $AUTHOR_NAME" >&2
    exit 1
  fi
fi

LEAK_RE='/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+'
if grep -rnEI \
  --exclude-dir=.git \
  --exclude-dir=.venv \
  --exclude-dir=build \
  --exclude-dir=data \
  --exclude-dir=__pycache__ \
  --exclude-dir=.pytest_cache \
  --exclude-dir=.ruff_cache \
  --exclude=verify.sh \
  "$LEAK_RE" . ; then
  echo "FAIL: private or local path leak detected above" >&2
  exit 1
fi

echo "=== Gate 2: Emit build/silicon_deseq2 ==="
mkdir -p build
PYTHONPATH=. python3 silicon/kernel_deseq2.py

echo "=== Gate 3: Compile build/c_deseq2 ==="
clang -O3 -mcpu=native -lm baselines/c/deseq2.c -o build/c_deseq2

echo "=== Gate 4: Ruff lint ==="
uvx ruff check silicon/ baselines/python/ benchmarks/ tests/

echo "=== Gate 5: Pytest suite ==="
PYTHONPATH=. uv run --with numpy,pytest pytest -q

echo "=== Gate 6: Verify data/manifest.json SHA-256 receipts ==="
python3 - <<'PY'
import hashlib
import json
import pathlib
import sys

manifest = json.loads(pathlib.Path("data/manifest.json").read_text(encoding="utf-8"))
for entry in manifest["files"]:
    p = pathlib.Path(entry["file"])
    if not p.is_file():
        print(f"FAIL: missing {p}", file=sys.stderr)
        sys.exit(1)
    raw = p.read_bytes()
    if len(raw) != entry["size_bytes"]:
        print(f"FAIL: size mismatch {p}: {len(raw)} != {entry['size_bytes']}", file=sys.stderr)
        sys.exit(1)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != entry["sha256"]:
        print(f"FAIL: sha256 mismatch {p}: {digest} != {entry['sha256']}", file=sys.stderr)
        sys.exit(1)
    print(f"OK: {p} ({len(raw)} bytes, sha256 verified)")
PY

echo "=== ALL GATES PASSED ==="
