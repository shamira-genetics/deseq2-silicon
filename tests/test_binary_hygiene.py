"""Binary size, signature, linking, workflow, manifest, and path-hygiene checks."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "silicon_deseq2"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
MAX_BINARY_BYTES = 32768  # 32 KiB
ALLOWED_DYLIBS = {"/usr/lib/libSystem.B.dylib"}

# Constructed dynamically so this test file itself never contains literal private path tokens.
FORBIDDEN_TOKENS = (
    "/Users/" + "ratna",
    "/Volumes/" + "T7",
    "ms5." + "local",
    "agent" + "box",
    "delu" + "air",
)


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
    targets: list[pathlib.Path] = sorted((REPO_ROOT / "silicon").rglob("*.py"))
    readme = REPO_ROOT / "README.md"
    if readme.is_file():
        targets.append(readme)
    assert targets, "No files found to scan for path leaks"

    leaks: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT)
        for tok in FORBIDDEN_TOKENS:
            if tok.lower() in text.lower():
                leaks.append(f"{rel}: contains forbidden token")
    assert not leaks, "Private/local path leaks detected:\n" + "\n".join(leaks)
