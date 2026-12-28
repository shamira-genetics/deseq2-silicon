"""Binary size, signature, linking, opcode, workflow, manifest, and path-hygiene checks."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import struct
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "silicon_deseq2"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
MAX_BINARY_BYTES = 32768  # 32 KiB
EXPECTED_INSTRUCTION_COUNT = 1344
MIN_SVC_SYSCALL_SITES = 20
SVC_80_WORD = 0xD4001001
ALLOWED_DYLIBS = {"/usr/lib/libSystem.B.dylib"}

LOCAL_PATH_RE = re.compile(
    r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+"
    r"|[A-Za-z]:\\Users\\[A-Za-z0-9_.-]+|[A-Za-z]:/Users/[A-Za-z0-9_.-]+"
)
SCAN_SUFFIXES = {".py", ".c", ".sh", ".md", ".toml", ".json", ".cff"}
EXCLUDED_DIRS = {".git", ".venv", "build", "data", "__pycache__", ".pytest_cache", ".ruff_cache"}
GSM_RE = re.compile(r"^GSM\d+$")


def _parse_macho_and_verify_codesig(raw: bytes) -> dict:
    """Independently parse a 64-bit ARM64 Mach-O binary and verify its embedded CodeDirectory."""
    magic, cputype, _cpusubtype, filetype, ncmds, sizeofcmds, flags, _reserved = struct.unpack_from(
        "<IIIIIIII", raw, 0
    )
    assert magic == 0xFEEDFACF, f"Expected MH_MAGIC_64, got {magic:#x}"
    assert cputype == 0x0100000C, f"Expected CPU_TYPE_ARM64, got {cputype:#x}"
    assert filetype == 2, f"Expected MH_EXECUTE, got {filetype}"
    assert flags == 0x00200085

    off = 32
    dylibs: set[str] = set()
    text_section: tuple[int, int] | None = None
    symtab_nsyms: int | None = None
    codesig_range: tuple[int, int] | None = None

    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", raw, off)
        if cmd == 0x19:  # LC_SEGMENT_64
            segname = raw[off + 8 : off + 24].split(b"\x00", 1)[0].decode("ascii")
            nsects = struct.unpack_from("<I", raw, off + 64)[0]
            sect_off = off + 72
            for _s in range(nsects):
                sectname = raw[sect_off : sect_off + 16].split(b"\x00", 1)[0].decode("ascii")
                _addr, size, fileoff = struct.unpack_from("<QQI", raw, sect_off + 32)
                if segname == "__TEXT" and sectname == "__text":
                    text_section = (fileoff, size)
                sect_off += 80
        elif cmd == 0xC:  # LC_LOAD_DYLIB
            name_off = struct.unpack_from("<I", raw, off + 8)[0]
            dylib_str = raw[off + name_off : off + cmdsize].split(b"\x00", 1)[0].decode("ascii")
            dylibs.add(dylib_str)
        elif cmd == 0x2:  # LC_SYMTAB
            _symoff, nsyms, _stroff, _strsize = struct.unpack_from("<IIII", raw, off + 8)
            symtab_nsyms = nsyms
        elif cmd == 0x1D:  # LC_CODE_SIGNATURE
            dataoff, datasize = struct.unpack_from("<II", raw, off + 8)
            codesig_range = (dataoff, datasize)
        off += cmdsize

    assert off == 32 + sizeofcmds
    assert text_section is not None, "Missing __TEXT,__text section"
    assert symtab_nsyms == 0, f"Expected zero LC_SYMTAB symbols, got {symtab_nsyms}"
    assert codesig_range is not None, "Missing LC_CODE_SIGNATURE"

    sig_off, sig_size = codesig_range
    sig = raw[sig_off : sig_off + sig_size]
    assert len(sig) == sig_size
    sb_magic, sb_len, sb_count, _blob_type, cd_off = struct.unpack_from(">IIIII", sig, 0)
    assert sb_magic == 0xFADE0CC0, f"Bad CS_SuperBlob magic: {sb_magic:#x}"
    assert sb_len == sig_size and sb_count == 1

    (
        cd_magic,
        _cd_len,
        _cd_ver,
        cd_flags,
        hash_off,
        _ident_off,
        n_special,
        n_code_slots,
        code_limit,
        hash_size,
        hash_type,
        _plat,
        page_shift,
    ) = struct.unpack_from(">IIIIIIIIIBBBB", sig, cd_off)
    assert cd_magic == 0xFADE0C02, f"Bad CS_CodeDirectory magic: {cd_magic:#x}"
    assert cd_flags == 0x00020002  # CS_ADHOC | CS_LINKER_SIGNED
    assert n_special == 0 and hash_size == 32 and hash_type == 2
    assert code_limit == sig_off

    page_size = 1 << page_shift
    expected_slots = (code_limit + page_size - 1) // page_size
    assert n_code_slots == expected_slots
    for i in range(n_code_slots):
        expected_hash = hashlib.sha256(raw[i * page_size : min((i + 1) * page_size, code_limit)]).digest()
        stored_hash = sig[cd_off + hash_off + i * 32 : cd_off + hash_off + (i + 1) * 32]
        assert stored_hash == expected_hash, f"CodeDirectory SHA-256 mismatch on page {i}"

    text_off, text_size = text_section
    assert text_size % 4 == 0
    words = struct.unpack_from(f"<{text_size // 4}I", raw, text_off)
    return {"dylibs": dylibs, "words": words}


def test_macho_structure_opcodes_and_codesig_portable() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    raw = BINARY.read_bytes()
    assert len(raw) <= MAX_BINARY_BYTES, f"{BINARY.name} is {len(raw)} bytes (> {MAX_BINARY_BYTES})"

    info = _parse_macho_and_verify_codesig(raw)
    unexpected = info["dylibs"] - ALLOWED_DYLIBS
    assert not unexpected, f"Unexpected linked libraries: {sorted(unexpected)}"
    assert len(info["words"]) == EXPECTED_INSTRUCTION_COUNT, (
        f"Expected {EXPECTED_INSTRUCTION_COUNT} ARM64 instructions, got {len(info['words'])}"
    )
    svc_count = sum(1 for w in info["words"] if w == SVC_80_WORD)
    assert svc_count >= MIN_SVC_SYSCALL_SITES, (
        f"Expected at least {MIN_SVC_SYSCALL_SITES} svc #0x80 sites, got {svc_count}"
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires macOS Apple Silicon (codesign/otool)")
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


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires macOS Apple Silicon (nm/otool)")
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
            assert key in entry, f"Missing {key} field in manifest entry {entry['name']}"
            sha_key = f"{key}_sha256"
            assert sha_key in entry, f"Missing {sha_key} field in manifest entry {entry['name']}"
            asset_path = REPO_ROOT / entry[key]
            assert asset_path.is_file(), f"Missing {key}: {entry[key]}"
            asset_digest = hashlib.sha256(asset_path.read_bytes()).hexdigest()
            assert asset_digest == entry[sha_key], (
                f"SHA-256 mismatch for {entry[key]}: got {asset_digest}, expected {entry[sha_key]}"
            )

        samples = entry.get("samples", [])
        assert len(samples) == entry["M"], (
            f"Expected {entry['M']} sample provenance rows for {entry['name']}, got {len(samples)}"
        )
        assert [s["column_idx"] for s in samples] == list(range(entry["M"]))
        assert all(GSM_RE.match(s["gsm_id"]) for s in samples)
        assert len({s["gsm_id"] for s in samples}) == entry["M"]
        conds = [s["condition"] for s in samples]
        assert set(conds) == {0, 1}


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
