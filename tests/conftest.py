"""Emit the binary under test when a fresh clone has none (build/ is gitignored)."""

from __future__ import annotations

import pathlib

from silicon.kernel_deseq2 import build_deseq2_binary

BINARY = pathlib.Path(__file__).resolve().parent.parent / "build" / "silicon_deseq2"


def pytest_sessionstart() -> None:
    if not BINARY.is_file():
        build_deseq2_binary(BINARY)
