#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Gate 1: Zero .github/workflows & path-leak hygiene ==="
if [[ -d ".github/workflows" ]]; then
  echo "FAIL: .github/workflows directory must not exist" >&2
  exit 1
fi

LEAK_RE='/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|[A-Za-z]:\\Users\\[A-Za-z0-9_.-]+|[A-Za-z]:/Users/[A-Za-z0-9_.-]+'
if grep -rnEI \
  --exclude-dir=.git \
  --exclude=.git \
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
else
  scan_status=$?
  if [[ $scan_status -ne 1 ]]; then
    echo "FAIL: path scan failed with status $scan_status" >&2
    exit "$scan_status"
  fi
fi

echo "=== Gate 2: Verify data/manifest.json SHA-256 receipts ==="
check_env=(uv run --no-project --python '>=3.11' --with 'numpy>=2.0' --with 'pytest>=8.3')
PYTHONPATH=benchmarks "${check_env[@]}" python -c 'from run_benchmarks import verify_inputs; verify_inputs()'

echo "=== Gate 3: Emit build/silicon_deseq2 ==="
mkdir -p build
PYTHONPATH=. python3 silicon/kernel_deseq2.py

echo "=== Gate 4: Compile build/c_deseq2 ==="
if [[ "$(uname -s)" == "Darwin" ]]; then
  clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/deseq2.c -lm -o build/c_deseq2
elif command -v clang >/dev/null 2>&1; then
  clang -O3 -march=native -Wall -Wextra -Werror baselines/c/deseq2.c -lm -o build/c_deseq2
else
  gcc -O3 -march=native -Wall -Wextra -Werror baselines/c/deseq2.c -lm -o build/c_deseq2
fi

echo "=== Gate 5: Ruff lint ==="
uvx ruff check silicon/ baselines/python/ benchmarks/ scripts/ tests/

echo "=== Gate 6: Pytest suite ==="
PYTHONPATH=. "${check_env[@]}" python -m pytest -q

echo "=== ALL GATES PASSED ==="
