"""Portable bit-level and macOS hardware disassembly verification for the ARM64 encoder."""

from __future__ import annotations

import hashlib
import pathlib
import re
import struct
import subprocess
import sys

import pytest

from silicon.arm64 import FP, LR, SP, XZR, Arm64Asm
from silicon.macho import emit_macho_arm64


def _build_coverage_binary(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()
    asm.add_f64_const("c_one", 1.0)
    asm.add_f64x2_const("c_pair", 2.0, 3.0)
    asm.add_rodata("c_msg", b"ok\n", align=4)

    asm.label("entry")
    asm.stp_pre(FP, LR, SP, -16)
    asm.mov(FP, SP)

    # Core integer ALU, moves, shifts, and memory
    asm.movz(0, 0x1234, 0)
    asm.movk(0, 0x5678, 16)
    asm.movn(1, 0x00FF, 0)
    asm.mov_imm64(2, 0x0102030405060708)
    asm.mov(3, 2)
    asm.add_imm(4, 3, 16)
    asm.sub_imm(5, 4, 8)
    asm.subs_imm(6, 5, 1)
    asm.cmp_imm(6, 0)
    asm.add(7, 4, 5)
    asm.sub(8, 7, 6)
    asm.subs(9, 8, 7)
    asm.cmp(9, 8)
    asm.mul(10, 4, 5)
    asm.madd(11, 4, 5, 6)
    asm.msub(12, 4, 5, 6)
    asm.udiv(13, 11, 4)
    asm.sdiv(14, 12, 4)
    asm.and_reg(15, 0, 1)
    asm.orr_reg(15, 15, 2)
    asm.eor_reg(15, 15, 3)
    asm.lsl_imm(15, 15, 4)
    asm.lsr_imm(15, 15, 2)
    asm.ror_imm(15, 15, 1)
    asm.neg(15, 15)

    # Stack scratch for 64-bit, 32-bit, byte, FP64, and 128-bit NEON load/store
    asm.sub_imm(SP, SP, 64)
    asm.str(0, SP, 0)
    asm.ldr(1, SP, 0)
    asm.strb(1, SP, 8)
    asm.ldrb(2, SP, 8)
    asm.str_w(0, SP, 16)
    asm.ldr_w(3, SP, 16)
    asm.movz(4, 1)
    asm.str_w_reg_lsl2(3, SP, 4)
    asm.ldr_w_reg_lsl2(5, SP, 4)

    # Scalar FP64 (including fmax_d, fmin_d, stp_d_pre, ldp_d_post)
    asm.ldr_d_lit(0, "c_one")
    asm.scvtf_d_x(1, 3)
    asm.ucvtf_d_x(2, 5)
    asm.fadd_d(3, 0, 1)
    asm.fsub_d(4, 3, 2)
    asm.fmul_d(5, 3, 1)
    asm.fdiv_d(6, 5, 0)
    asm.fmadd_d(7, 1, 2, 0)
    asm.fmsub_d(8, 1, 2, 7)
    asm.fsqrt_d(9, 7)
    asm.fabs_d(10, 8)
    asm.fneg_d(11, 10)
    asm.fmax_d(12, 9, 10)
    asm.fmin_d(13, 9, 10)
    asm.stp_d_pre(12, 13, SP, -16)
    asm.ldp_d_post(12, 13, SP, 16)
    asm.fcmp_d(9, 10)
    asm.fcmp_d_zero(11)
    asm.fcvtns_x_d(6, 9)
    asm.fcvtzs_x_d(7, 9)
    asm.fmov_x_d(8, 9)
    asm.fmov_d_x(12, 8)
    asm.str_d(12, SP, 24)
    asm.ldr_d(13, SP, 24)

    # NEON 128-bit FP64 SIMD
    asm.ldr_q_lit(16, "c_pair")
    asm.str_q(16, SP, 32)
    asm.ldr_q(17, SP, 32)
    asm.eor_v16b(18, 18, 18)
    asm.dup_2d_elem0(19, 0)
    asm.fadd_2d(20, 16, 17)
    asm.fsub_2d(21, 20, 19)
    asm.fmul_2d(22, 16, 19)
    asm.fdiv_2d(23, 22, 17)
    asm.fmla_2d(18, 16, 19)
    asm.fsqrt_2d(24, 16)
    asm.faddp_d(14, 18)
    asm.ins_d_from_d0(25, 1, 14)
    asm.umov_x_d1(9, 25)

    # PC-relative addressing and control flow
    asm.adr(1, "c_msg")
    asm.cbz(XZR, "after_cbz")
    asm.nop()
    asm.label("after_cbz")
    asm.cbnz(4, "after_cbnz")
    asm.nop()
    asm.label("after_cbnz")
    asm.b_cond("eq", "after_bcond")
    asm.nop()
    asm.label("after_bcond")
    asm.bl("helper")
    asm.b("exit_block")

    asm.label("helper")
    asm.add_imm(0, 0, 1)
    asm.ret()

    asm.label("exit_block")
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.movz(0, 0)
    asm.movz(16, 1)
    asm.svc(0x80)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="test_arm64_coverage")


def test_arm64_encoder_bit_patterns_portable() -> None:
    """Verify exact 32-bit AArch64 instruction words and label fixups on any OS."""
    asm = Arm64Asm()
    asm.add_f64_const("c_two", 2.0)

    asm.cmp_imm(0, 2)  # cmp x0, #2 -> 0xF100081F
    asm.b_cond("ge", "ok")  # +16 bytes -> imm19=4 -> 0x5400008A
    asm.movz(0, 1)  # 0xD2800020
    asm.movz(16, 1)  # 0xD2800030
    asm.svc(0x80)  # 0xD4001001
    asm.label("ok")
    asm.fmax_d(0, 1, 2)  # 0x1E624820
    asm.fmin_d(3, 4, 5)  # 0x1E655883
    asm.stp_d_pre(8, 9, SP, -16)  # imm7=-2 (0x7E) -> 0x6DBF27E8
    asm.ldp_d_post(8, 9, SP, 16)  # imm7=+2 (0x02) -> 0x6CC127E8
    asm.fmla_2d(18, 16, 19)  # 0x4E73CE12
    asm.faddp_d(14, 18)  # 0x7E70DA4E
    asm.ldr_d_lit(0, "c_two")  # literal load to rodata at code_len
    asm.ret()  # 0xD65F03C0

    raw, code_len = asm.assemble()
    assert code_len % 16 == 0
    words = struct.unpack_from(f"<{code_len // 4}I", raw, 0)

    assert words[0] == 0xF100081F
    assert words[1] == 0x5400008A
    assert words[2] == 0xD2800020
    assert words[3] == 0xD2800030
    assert words[4] == 0xD4001001
    assert words[5] == 0x1E624820
    assert words[6] == 0x1E655883
    assert words[7] == 0x6DBF27E8
    assert words[8] == 0x6CC127E8
    assert words[9] == 0x4E73CE12
    assert words[10] == 0x7E70DA4E

    # Verify PC-relative LDR Dt literal resolves to c_two (2.0) at code_len
    ldr_word = words[11]
    assert (ldr_word & 0xFF00001F) == 0x5C000000
    imm19 = (ldr_word >> 5) & 0x7FFFF
    target_off = 11 * 4 + (imm19 << 2)
    assert target_off == code_len
    assert struct.unpack_from("<d", raw, target_off)[0] == 2.0
    assert words[12] == 0xD65F03C0

    # Verify defensive validation errors
    with pytest.raises(ValueError, match="Invalid register"):
        Arm64Asm().movz(32, 0)
    dup = Arm64Asm()
    dup.label("x")
    with pytest.raises(ValueError, match="Duplicate label"):
        dup.label("x")
    bad_ref = Arm64Asm()
    bad_ref.b("missing_target")
    with pytest.raises(KeyError, match="Unresolved label"):
        bad_ref.assemble()


def test_macho_container_and_codesig_hashes_portable(tmp_path: pathlib.Path) -> None:
    """Verify Mach-O 64-bit layout, optional __DATA/__bss, and SHA-256 CodeDirectory on any OS."""
    bin_path = tmp_path / "coverage_arm64"
    meta = _build_coverage_binary(bin_path)
    assert meta["instruction_count"] > 70

    raw = bin_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
    magic, cputype, _sub, ftype, ncmds, sizeofcmds, flags, _res = struct.unpack_from("<IIIIIIII", raw, 0)
    assert (magic, cputype, ftype, flags) == (0xFEEDFACF, 0x0100000C, 2, 0x00200085)
    assert 32 + sizeofcmds <= 0x1000

    # Also verify optional __DATA BSS segment path
    asm = Arm64Asm()
    asm.movz(0, 0)
    asm.movz(16, 1)
    asm.svc(0x80)
    mbytes, clen = asm.assemble()
    bss_bin = tmp_path / "with_bss_arm64"
    emit_macho_arm64(mbytes, clen, bss_bin, identifier="test_bss", bss_size=4096)
    bss_raw = bss_bin.read_bytes()
    n_bss_cmds = struct.unpack_from("<I", bss_raw, 16)[0]
    assert n_bss_cmds == ncmds + 1


def _disassemble(binary: pathlib.Path) -> list[str]:
    proc = subprocess.run(
        ["otool", "-tv", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    lines: list[str] = []
    for raw in proc.stdout.splitlines():
        m = re.match(r"^[0-9a-fA-F]+\t(.+)$", raw)
        if m:
            lines.append(m.group(1).strip())
    return lines


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires macOS Apple Silicon (otool)")
def test_arm64_encoder_disassembles_cleanly(tmp_path: pathlib.Path) -> None:
    bin_path = tmp_path / "coverage_arm64"
    meta = _build_coverage_binary(bin_path)
    assert meta["instruction_count"] > 70

    insns = _disassemble(bin_path)
    assert len(insns) == meta["instruction_count"]

    bad = [
        line
        for line in insns
        if any(tok in line.lower() for tok in ("unknown", ".long", "invalid", "udf", "unallocated"))
    ]
    assert not bad, f"Invalid/unknown instructions in otool disassembly: {bad}"

    text = "\n".join(insns)
    expected_patterns = [
        # Core integer
        r"\bmov\s+x0,\s*#0x1234",
        r"\bmovk\s+x0,\s*#0x5678,\s*lsl\s*#16",
        r"\badd\s+x4,\s*x3,\s*#0x10",
        r"\bsub\s+x5,\s*x4,\s*#0x8",
        r"\bmul\s+x10,\s*x4,\s*x5",
        r"\bmadd\s+x11,\s*x4,\s*x5,\s*x6",
        r"\bmsub\s+x12,\s*x4,\s*x5,\s*x6",
        r"\budiv\s+x13,\s*x11,\s*x4",
        r"\bsdiv\s+x14,\s*x12,\s*x4",
        r"\band\s+x15,\s*x0,\s*x1",
        r"\borr\s+x15,\s*x15,\s*x2",
        r"\beor\s+x15,\s*x15,\s*x3",
        # 32-bit ldr_w / str_w
        r"\bstr\s+w0,\s*\[sp,\s*#0x10\]",
        r"\bldr\s+w3,\s*\[sp,\s*#0x10\]",
        # FP64 scalar
        r"\bfmadd\s+d7,\s*d1,\s*d2,\s*d0",
        r"\bfmsub\s+d8,\s*d1,\s*d2,\s*d7",
        r"\bfsqrt\s+d9,\s*d7",
        r"\bfmax\s+d12,\s*d9,\s*d10",
        r"\bfmin\s+d13,\s*d9,\s*d10",
        r"\bstp\s+d12,\s*d13,\s*\[sp,\s*#-0x10\]!",
        r"\bldp\s+d12,\s*d13,\s*\[sp\],\s*#0x10",
        r"\bfcvtns\s+x6,\s*d9",
        r"\bfmov\s+x8,\s*d9",
        r"\bfmov\s+d12,\s*x8",
        # NEON 128-bit FP64
        r"\bldr\s+q17,\s*\[sp,\s*#0x20\]",
        r"\bfmla\.2d\s+v18,\s*v16,\s*v19",
        r"\bfaddp\.2d\s+d14,\s*v18",
        # Syscall
        r"\bsvc\s+#0x80",
    ]
    missing = [pat for pat in expected_patterns if not re.search(pat, text)]
    assert not missing, f"Missing expected mnemonics in otool output: {missing}\n{text}"


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires macOS Apple Silicon (codesign/XNU)")
def test_emitted_macho_executes_and_verifies_codesig(tmp_path: pathlib.Path) -> None:
    asm = Arm64Asm()
    asm.movz(0, 42)
    asm.movz(16, 1)  # SYS_exit
    asm.svc(0x80)
    machine_bytes, code_len = asm.assemble()

    bin_path = tmp_path / "exit42_arm64"
    emit_macho_arm64(machine_bytes, code_len, bin_path, identifier="test_exit42")

    cs = subprocess.run(["codesign", "-v", str(bin_path)], capture_output=True, text=True)
    assert cs.returncode == 0, f"codesign failed: {cs.stderr}"

    run = subprocess.run([str(bin_path)], capture_output=True, text=True)
    assert run.returncode == 42
