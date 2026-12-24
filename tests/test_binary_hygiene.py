"""Binary size, signature, linking, opcode, workflow, manifest, and path-hygiene checks."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "silicon_deseq2"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
MAX_BINARY_BYTES = 32768  # 32 KiB
EXPECTED_INSTRUCTION_COUNT = 1328
MIN_SVC_SYSCALL_SITES = 20
ALLOWED_DYLIBS = {"/usr/lib/libSystem.B.dylib"}

LOCAL_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+")
SCAN_SUFFIXES = {".py", ".c", ".sh", ".md", ".toml"}
EXCLUDED_DIRS = {".git", ".venv", "build", "data", "__pycache__", ".pytest_cache", ".ruff_cache"}


def test_binary_size_codesign_and_no_third_party_libs() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"

    size = BINARY.stat().st_size
    assert size <= MAX_BINARY_BYTES, f"{BINARY.name} is {size} bytes (> {MAX_BINARY_BYTES})"

    cs = subprocess.run(["codesign", "-v", str(BINARY)], capture_output=True, text=True)
    assert cs.returncode == 0, f"codesign -v failed: {cs.stderr}"

    otool = subprocess.run(["otool", "-L", str(BINARY)], capture_output=True, text=True, check=True)
    dylib_lines = [line.strip() for line in otool.stdout.splitlines()[1:] if line.strip()]
    linked = {line.split(" (compatibility version", 1)[0].strip() for line in dylib_lines}
    unexpected = linked - ALLOWED_DYLIBS
    assert not unexpected, f"Unexpected linked libraries: {sorted(unexpected)}"


def test_binary_zero_undefined_symbols_and_arm64_opcodes() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"

    nm = subprocess.run(["nm", "-u", str(BINARY)], capture_output=True, text=True, check=True)
    undef = [line.strip() for line in nm.stdout.splitlines() if line.strip()]
    assert not undef, f"Expected zero undefined symbols from nm -u, got: {undef}"

    dis = subprocess.run(["otool", "-tvj", str(BINARY)], capture_output=True, text=True, check=True)
    insn_lines = [
        line for line in dis.stdout.splitlines() if re.match(r"^[0-9a-f]{16}\s+[0-9a-f]{8}\s+", line)
    ]
    assert len(insn_lines) == EXPECTED_INSTRUCTION_COUNT, (
        f"Expected {EXPECTED_INSTRUCTION_COUNT} ARM64 instructions, got {len(insn_lines)}"
    )

    svc_lines = [line for line in insn_lines if "svc\t#0x80" in line or "svc #0x80" in line]
    assert len(svc_lines) >= MIN_SVC_SYSCALL_SITES, (
        f"Expected at least {MIN_SVC_SYSCALL_SITES} svc #0x80 syscall sites, got {len(svc_lines)}"
    )


def test_no_github_workflows_directory() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    assert not workflows_dir.exists(), f"Forbidden workflows directory present: {workflows_dir}"


def test_manifest_sha256_receipts() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    assert len(files) >= 2, "Expected at least 2 datasets in data/manifest.json"

    for entry in files:
        bin_path = REPO_ROOT / entry["file"]
        assert bin_path.is_file(), f"Missing dataset binary: {bin_path}"
        raw = bin_path.read_bytes()
        assert len(raw) == entry["size_bytes"], (
            f"Size mismatch for {entry['file']}: got {len(raw)}, expected {entry['size_bytes']}"
        )
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == entry["sha256"], (
            f"SHA-256 mismatch for {entry['file']}: got {digest}, expected {entry['sha256']}"
        )
        for key in ("genes_file", "ref_npz"):
            if key in entry:
                assert (REPO_ROOT / entry[key]).is_file(), f"Missing {key}: {entry[key]}"


def test_no_private_or_local_path_leaks() -> None:
    targets: list[pathlib.Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in SCAN_SUFFIXES:
            continue
        rel_parts = set(path.relative_to(REPO_ROOT).parts[:-1])
        if rel_parts & EXCLUDED_DIRS:
            continue
        targets.append(path)

    assert targets, "No files found to scan for path leaks"

    leaks: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT)
        for lineno, line in enumerate(text.splitlines(), start=1):
            if LOCAL_PATH_RE.search(line):
                leaks.append(f"{rel}:{lineno}: local filesystem path match")
    assert not leaks, "Private/local path leaks detected:\n" + "\n".join(leaks)
