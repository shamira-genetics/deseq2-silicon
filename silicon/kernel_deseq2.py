"""Emit a signed macOS ARM64 executable for a two-group DESeq2 approximation.

The emitter uses the Python standard library. The executable uses direct XNU
system calls and fixed iteration budgets. Comparisons cover the two archived
matrices and PyDESeq2 reference arrays described in data/manifest.json.
"""

from __future__ import annotations

import math
import pathlib
import struct

from silicon.arm64 import FP, LR, SP, XZR, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    MAP_PRIVATE,
    PROT_READ,
    SYS_CLOSE,
    SYS_MMAP,
    SYS_OPEN,
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
    emit_print_f64_subroutine,
    emit_print_u64_subroutine,
)

# Extra macOS XNU syscall / open constants
SYS_LSEEK = 199
SEEK_END = 2
O_WRONLY_CREAT_TRUNC = 0x601
MODE_0644 = 0o644

# Input binary magic: b"C2SDEQ01" as little-endian uint64
MAGIC_U64 = struct.unpack("<Q", b"C2SDEQ01")[0]

# State struct byte offsets anchored at x28 (all 8-byte aligned, total 256 bytes)
OFF_ARGC = 0
OFF_ARGV = 8
OFF_IN_PTR = 16
OFF_SF = 24
OFF_LOG_SF = 32
OFF_X1 = 40
OFF_MU_TMP = 48
OFF_LOG_MU_TMP = 56
OFF_GEO_LOG = 64
OFF_SORT_BUF = 72
OFF_IDX_BUF = 80
OFF_M0 = 88
OFF_M1 = 96
OFF_N_POS = 104
OFF_N0_F64 = 112
OFF_N1_F64 = 120
OFF_U_LO = 128
OFF_U_HI = 136
OFF_TREND_A0 = 144
OFF_TREND_A1 = 152
OFF_S_LR = 160
OFF_PRIOR_VAR = 168
OFF_N_SIG = 176
OFF_N_UP = 184
OFF_N_DOWN = 192
OFF_INV_M = 200
OFF_INV_N0 = 208
OFF_INV_N1 = 216
OFF_CUR_K_ROW = 224
OFF_CUR_LOG_TR = 232
OFF_CUR_HAS_PRIOR = 240
OFF_INV_2PRIOR_VAR = 248
STATE_HEADER_BYTES = 256


# ---------------- Local ARM64 Opcode Helpers ----------------


def _fmax_d(asm: Arm64Asm, dd: int, dn: int, dm: int) -> None:
    """FMAX Dd, Dn, Dm (IEEE-754 FP64 scalar maximum)."""
    asm.emit(0x1E604800 | ((dm & 0x1F) << 16) | ((dn & 0x1F) << 5) | (dd & 0x1F))


def _fmin_d(asm: Arm64Asm, dd: int, dn: int, dm: int) -> None:
    """FMIN Dd, Dn, Dm (IEEE-754 FP64 scalar minimum)."""
    asm.emit(0x1E605800 | ((dm & 0x1F) << 16) | ((dn & 0x1F) << 5) | (dd & 0x1F))


def _stp_d_pre(asm: Arm64Asm, dt1: int, dt2: int, rn: int, simm_bytes: int) -> None:
    """STP Dt1, Dt2, [Xn, #simm]! (push pair of FP64 registers)."""
    assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
    imm7 = (simm_bytes // 8) & 0x7F
    w = 0x6D800000 | (imm7 << 15) | ((dt2 & 0x1F) << 10) | ((rn & 0x1F) << 5) | (dt1 & 0x1F)
    asm.emit(w)


def _ldp_d_post(asm: Arm64Asm, dt1: int, dt2: int, rn: int, simm_bytes: int) -> None:
    """LDP Dt1, Dt2, [Xn], #simm (pop pair of FP64 registers)."""
    assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
    imm7 = (simm_bytes // 8) & 0x7F
    w = 0x6CC00000 | (imm7 << 15) | ((dt2 & 0x1F) << 10) | ((rn & 0x1F) << 5) | (dt1 & 0x1F)
    asm.emit(w)


def _emit_res_addr(asm: Arm64Asm, rd: int, g_reg: int) -> None:
    """Compute rd = results_ptr (x24) + g_reg * 48 (without clobbering g_reg)."""
    asm.add(rd, g_reg, g_reg, shift_lsl=1)  # 3 * g
    asm.lsl_imm(rd, rd, 4)  # 48 * g
    asm.add(rd, 24, rd)


# ---------------- Rodata Constants ----------------


def _add_math_constants(asm: Arm64Asm) -> None:
    ln2 = math.log(2.0)
    # Exact Cody-Waite split for exp range reduction (upper 27 bits + residual)
    ln2_bits = struct.unpack("<Q", struct.pack("<d", ln2))[0]
    ln2_hi = struct.unpack("<d", struct.pack("<Q", ln2_bits & 0xFFFFFFFFF8000000))[0]
    ln2_lo = ln2 - ln2_hi

    consts = {
        "c_zero": 0.0,
        "c_one": 1.0,
        "c_two": 2.0,
        "c_half": 0.5,
        "c_neg_half": -0.5,
        "c_eight": 8.0,
        "c_ten": 10.0,
        "c_fifteen": 15.0,
        "c_twenty": 20.0,
        "c_neg_twenty": -20.0,
        "c_27": 27.0,
        "c_5p5": 5.5,
        "c_700": 700.0,
        "c_neg700": -700.0,
        "c_0p05": 0.05,
        "c_0p1": 0.1,
        "c_0p25": 0.25,
        "c_neg1": -1.0,
        "c_1e_4": 1e-4,
        "c_1e_6": 1e-6,
        "c_1e_8": 1e-8,
        "c_1e_30": 1e-30,
        "c_tiny": 1e-300,
        "c_ln2": ln2,
        "c_inv_ln2": 1.0 / ln2,
        "c_ln2_hi": ln2_hi,
        "c_ln2_lo": ln2_lo,
        "c_ln_half": math.log(0.5),
        "c_ln_1e8": math.log(1e-8),
        "c_sqrt2": math.sqrt(2.0),
        "c_inv_sqrt2": 1.0 / math.sqrt(2.0),
        "c_inv_sqrt_pi": 1.0 / math.sqrt(math.pi),
        "c_half_ln_2pi": 0.5 * math.log(2.0 * math.pi),
        "c_gr": (math.sqrt(5.0) - 1.0) / 2.0,
        "c_mad_scale": 1.4826,
        # ln odd polynomial coefficients (1/3..1/13)
        "c_inv3": 1.0 / 3.0,
        "c_inv5": 1.0 / 5.0,
        "c_inv7": 1.0 / 7.0,
        "c_inv9": 1.0 / 9.0,
        "c_inv11": 1.0 / 11.0,
        "c_inv13": 1.0 / 13.0,
        # exp Horner coefficients (1/3!..1/8!)
        "c_inv6": 1.0 / 6.0,
        "c_inv24": 1.0 / 24.0,
        "c_inv120": 1.0 / 120.0,
        "c_inv720": 1.0 / 720.0,
        "c_inv5040": 1.0 / 5040.0,
        "c_inv40320": 1.0 / 40320.0,
        # lgamma Stirling series coefficients
        "c_stirling1": 1.0 / 12.0,
        "c_stirling3": -1.0 / 360.0,
        "c_stirling5": 1.0 / 1260.0,
        "c_stirling7": -1.0 / 1680.0,
        # trigamma asymptotic coefficients
        "c_inv30": 1.0 / 30.0,
        # erfc Abramowitz-Stegun 7.1.26
        "c_as_p": 0.3275911,
        "c_as_a1": 0.254829592,
        "c_as_a2": -0.284496736,
        "c_as_a3": 1.421413741,
        "c_as_a4": -1.453152027,
        "c_as_a5": 1.061405429,
        # erfc asymptotic tail (x > 5.5)
        "c_erfc_a2": 3.0 / 4.0,
        "c_erfc_a3": -15.0 / 8.0,
        "c_erfc_a4": 105.0 / 16.0,
    }
    for name, val in consts.items():
        asm.add_f64_const(name, val)


# ---------------- Pure ARM64 FP64 Math Subroutines ----------------
# Register invariant: all 4 math routines ONLY clobber x0-x2 and d0-d4.
# Registers x3-x28 and d5-d31 are strictly preserved across every math call!


def _emit_ln_f64(asm: Arm64Asm) -> None:
    """_ln_f64(d0) -> d0. Leaf function; clobbers x0-x2, d0-d4 only."""
    asm.label("_ln_f64")
    asm.fmov_x_d(0, 0)
    asm.lsr_imm(1, 0, 52)
    asm.sub_imm(1, 1, 1023)  # x1 = unbiased exponent (signed)
    asm.mov_imm64(2, 0x000FFFFFFFFFFFFF)
    asm.and_reg(0, 0, 2)
    asm.mov_imm64(2, 0x3FF0000000000000)
    asm.orr_reg(0, 0, 2)
    asm.fmov_d_x(0, 0)  # d0 = mantissa m in [1.0, 2.0)

    asm.ldr_d_lit(1, "c_sqrt2")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_ln_no_fold")
    asm.ldr_d_lit(2, "c_half")
    asm.fmul_d(0, 0, 2)
    asm.add_imm(1, 1, 1)
    asm.label("_ln_no_fold")

    asm.scvtf_d_x(4, 1)  # d4 = float(exp)
    asm.ldr_d_lit(1, "c_one")
    asm.fsub_d(2, 0, 1)  # m - 1
    asm.fadd_d(3, 0, 1)  # m + 1
    asm.fdiv_d(0, 2, 3)  # t = (m - 1) / (m + 1)
    asm.fmul_d(1, 0, 0)  # t^2

    asm.ldr_d_lit(2, "c_inv13")
    asm.ldr_d_lit(3, "c_inv11")
    asm.fmadd_d(2, 2, 1, 3)
    asm.ldr_d_lit(3, "c_inv9")
    asm.fmadd_d(2, 2, 1, 3)
    asm.ldr_d_lit(3, "c_inv7")
    asm.fmadd_d(2, 2, 1, 3)
    asm.ldr_d_lit(3, "c_inv5")
    asm.fmadd_d(2, 2, 1, 3)
    asm.ldr_d_lit(3, "c_inv3")
    asm.fmadd_d(2, 2, 1, 3)
    asm.ldr_d_lit(3, "c_one")
    asm.fmadd_d(2, 2, 1, 3)

    asm.fadd_d(0, 0, 0)  # 2*t
    asm.fmul_d(0, 0, 2)  # 2*t*poly
    asm.ldr_d_lit(3, "c_ln2")
    asm.fmadd_d(0, 4, 3, 0)  # + exp * ln(2)
    asm.ret()


def _emit_exp_f64(asm: Arm64Asm) -> None:
    """_exp_f64(d0) -> d0. Leaf function; clobbers x0, d0-d3 only."""
    asm.label("_exp_f64")
    asm.ldr_d_lit(1, "c_700")
    _fmin_d(asm, 0, 0, 1)
    asm.ldr_d_lit(1, "c_neg700")
    _fmax_d(asm, 0, 0, 1)

    asm.ldr_d_lit(1, "c_inv_ln2")
    asm.fmul_d(2, 0, 1)
    asm.fcvtns_x_d(0, 2)  # x0 = k = round(x / ln2)
    asm.scvtf_d_x(1, 0)  # d1 = float(k)

    # Cody-Waite split: r = (x - k*ln2_hi) - k*ln2_lo
    asm.ldr_d_lit(2, "c_ln2_hi")
    asm.fmsub_d(0, 1, 2, 0)
    asm.ldr_d_lit(2, "c_ln2_lo")
    asm.fmsub_d(0, 1, 2, 0)

    # Degree-8 Horner polynomial
    asm.ldr_d_lit(2, "c_inv40320")
    asm.ldr_d_lit(3, "c_inv5040")
    asm.fmadd_d(2, 2, 0, 3)
    asm.ldr_d_lit(3, "c_inv720")
    asm.fmadd_d(2, 2, 0, 3)
    asm.ldr_d_lit(3, "c_inv120")
    asm.fmadd_d(2, 2, 0, 3)
    asm.ldr_d_lit(3, "c_inv24")
    asm.fmadd_d(2, 2, 0, 3)
    asm.ldr_d_lit(3, "c_inv6")
    asm.fmadd_d(2, 2, 0, 3)
    asm.ldr_d_lit(3, "c_half")
    asm.fmadd_d(2, 2, 0, 3)
    asm.ldr_d_lit(3, "c_one")
    asm.fmadd_d(2, 2, 0, 3)
    asm.fmadd_d(2, 2, 0, 3)

    # Scale by 2^k via IEEE-754 exponent bits
    asm.add_imm(0, 0, 1023)
    asm.lsl_imm(0, 0, 52)
    asm.fmov_d_x(1, 0)
    asm.fmul_d(0, 2, 1)
    asm.ret()


def _emit_lgamma_f64(asm: Arm64Asm) -> None:
    """_lgamma_f64(d0) -> d0 for z > 0. Clobbers x0-x2, d0-d4 only."""
    asm.label("_lgamma_f64")
    asm.stp_pre(FP, LR, SP, -16)
    _stp_d_pre(asm, 8, 9, SP, -16)

    asm.fmov_d(8, 0)  # d8 = z
    asm.ldr_d_lit(9, "c_one")  # d9 = prod = 1.0
    asm.ldr_d_lit(1, "c_eight")
    asm.ldr_d_lit(2, "c_one")

    asm.label("_lg_shift_loop")
    asm.fcmp_d(8, 1)
    asm.b_cond("ge", "_lg_stirling")
    asm.fmul_d(9, 9, 8)
    asm.fadd_d(8, 8, 2)
    asm.b("_lg_shift_loop")

    asm.label("_lg_stirling")
    asm.fmov_d(0, 8)
    asm.bl("_ln_f64")  # d0 = ln(z)
    asm.ldr_d_lit(1, "c_half")
    asm.fsub_d(2, 8, 1)  # z - 0.5
    asm.fmul_d(0, 2, 0)  # (z - 0.5)*ln(z)
    asm.fsub_d(0, 0, 8)  # - z
    asm.ldr_d_lit(1, "c_half_ln_2pi")
    asm.fadd_d(0, 0, 1)  # + 0.5*ln(2*pi)

    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(1, 1, 8)  # 1/z
    asm.fmul_d(2, 1, 1)  # 1/z^2
    asm.ldr_d_lit(3, "c_stirling7")
    asm.ldr_d_lit(4, "c_stirling5")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "c_stirling3")
    asm.fmadd_d(3, 3, 2, 4)
    asm.ldr_d_lit(4, "c_stirling1")
    asm.fmadd_d(3, 3, 2, 4)
    asm.fmadd_d(8, 3, 1, 0)  # d8 = stirling result

    asm.ldr_d_lit(1, "c_one")
    asm.fcmp_d(9, 1)
    asm.b_cond("eq", "_lg_done")
    asm.fmov_d(0, 9)
    asm.bl("_ln_f64")
    asm.fsub_d(8, 8, 0)

    asm.label("_lg_done")
    asm.fmov_d(0, 8)
    _ldp_d_post(asm, 8, 9, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_erfc_f64(asm: Arm64Asm) -> None:
    """_erfc_f64(d0) -> d0 for x >= 0 (takes |d0|). Clobbers x0-x2, d0-d3 only."""
    asm.label("_erfc_f64")
    asm.fabs_d(0, 0)
    asm.ldr_d_lit(1, "c_27")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_erfc_in_range")
    asm.fmov_d_x(0, XZR)
    asm.ret()

    asm.label("_erfc_in_range")
    asm.stp_pre(FP, LR, SP, -16)
    _stp_d_pre(asm, 8, 9, SP, -16)
    asm.fmov_d(8, 0)  # d8 = x

    asm.fmul_d(0, 8, 8)
    asm.fneg_d(0, 0)
    asm.bl("_exp_f64")
    asm.fmov_d(9, 0)  # d9 = exp(-x^2)

    asm.ldr_d_lit(1, "c_5p5")
    asm.fcmp_d(8, 1)
    asm.b_cond("gt", "_erfc_asymp")

    # Abramowitz-Stegun 7.1.26 for 0 <= x <= 5.5
    asm.ldr_d_lit(1, "c_as_p")
    asm.ldr_d_lit(2, "c_one")
    asm.fmadd_d(1, 8, 1, 2)  # 1 + p*x
    asm.fdiv_d(1, 2, 1)  # t
    asm.ldr_d_lit(2, "c_as_a5")
    asm.ldr_d_lit(3, "c_as_a4")
    asm.fmadd_d(2, 2, 1, 3)
    asm.ldr_d_lit(3, "c_as_a3")
    asm.fmadd_d(2, 2, 1, 3)
    asm.ldr_d_lit(3, "c_as_a2")
    asm.fmadd_d(2, 2, 1, 3)
    asm.ldr_d_lit(3, "c_as_a1")
    asm.fmadd_d(2, 2, 1, 3)
    asm.fmul_d(0, 2, 1)
    asm.fmul_d(0, 0, 9)
    asm.b("_erfc_done")

    # Asymptotic expansion for 5.5 < x <= 27.0 (accurate to ~1e-13 down to 1e-315)
    asm.label("_erfc_asymp")
    asm.fmul_d(1, 8, 8)  # x^2
    asm.ldr_d_lit(2, "c_one")
    asm.fdiv_d(1, 2, 1)  # u = 1 / x^2
    asm.ldr_d_lit(2, "c_erfc_a4")
    asm.ldr_d_lit(3, "c_erfc_a3")
    asm.fmadd_d(2, 2, 1, 3)
    asm.ldr_d_lit(3, "c_erfc_a2")
    asm.fmadd_d(2, 2, 1, 3)
    asm.ldr_d_lit(3, "c_neg_half")
    asm.fmadd_d(2, 2, 1, 3)
    asm.ldr_d_lit(3, "c_one")
    asm.fmadd_d(2, 2, 1, 3)
    asm.ldr_d_lit(3, "c_inv_sqrt_pi")
    asm.fmul_d(0, 9, 3)
    asm.fdiv_d(0, 0, 8)
    asm.fmul_d(0, 0, 2)

    asm.label("_erfc_done")
    _ldp_d_post(asm, 8, 9, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ---------------- In-Place O(N log N) Heapsorts ----------------


def _emit_heapsort_f64(asm: Arm64Asm) -> None:
    """_heapsort_f64(x0 = float64* arr, x1 = uint64 n). Clobbers x2-x9, d0-d3."""
    asm.label("_heapsort_f64")
    asm.cmp_imm(1, 1)
    asm.b_cond("le", "_hsf_ret")
    asm.stp_pre(FP, LR, SP, -16)

    # Phase 1: build max-heap, start = n/2 - 1 down to 0
    asm.lsr_imm(8, 1, 1)  # x8 = n / 2
    asm.label("_hsf_build_loop")
    asm.cbz(8, "_hsf_extract_init")
    asm.sub_imm(8, 8, 1)
    asm.mov(2, 8)  # root = x8
    asm.mov(3, 1)  # end_excl = n
    asm.bl("_hsf_sift")
    asm.b("_hsf_build_loop")

    # Phase 2: extract max, end = n - 1 down to 1
    asm.label("_hsf_extract_init")
    asm.sub_imm(8, 1, 1)
    asm.label("_hsf_extract_loop")
    asm.cbz(8, "_hsf_done")
    # Swap arr[0] and arr[x8]
    asm.ldr_d(0, 0, 0)
    asm.ldr_d_reg_lsl3(1, 0, 8)
    asm.str_d(1, 0, 0)
    asm.str_d_reg_lsl3(0, 0, 8)
    asm.movz(2, 0)  # root = 0
    asm.mov(3, 8)  # end_excl = x8
    asm.bl("_hsf_sift")
    asm.sub_imm(8, 8, 1)
    asm.b("_hsf_extract_loop")

    asm.label("_hsf_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.label("_hsf_ret")
    asm.ret()

    # Sift-down helper: x0=arr, x2=root, x3=end_excl; clobbers x2, x4-x7, d0-d3
    asm.label("_hsf_sift")
    asm.ldr_d_reg_lsl3(0, 0, 2)  # d0 = val = arr[root]
    asm.label("_hsf_sift_loop")
    asm.lsl_imm(4, 2, 1)
    asm.add_imm(4, 4, 1)  # child = 2*root + 1
    asm.cmp(4, 3)
    asm.b_cond("hs", "_hsf_sift_end")
    asm.ldr_d_reg_lsl3(1, 0, 4)  # d1 = arr[child]
    asm.add_imm(5, 4, 1)  # right = child + 1
    asm.cmp(5, 3)
    asm.b_cond("hs", "_hsf_no_right")
    asm.ldr_d_reg_lsl3(2, 0, 5)  # d2 = arr[right]
    asm.fcmp_d(2, 1)
    asm.b_cond("le", "_hsf_no_right")
    asm.mov(4, 5)
    asm.fmov_d(1, 2)
    asm.label("_hsf_no_right")
    asm.fcmp_d(1, 0)
    asm.b_cond("le", "_hsf_sift_end")
    asm.str_d_reg_lsl3(1, 0, 2)
    asm.mov(2, 4)
    asm.b("_hsf_sift_loop")
    asm.label("_hsf_sift_end")
    asm.str_d_reg_lsl3(0, 0, 2)
    asm.ret()


def _emit_heapsort_idx_by_f64(asm: Arm64Asm) -> None:
    """_heapsort_idx_by_f64(x0 = uint64* idx, x1 = float64* vals, x2 = uint64 n).

    Sorts idx[0..n-1] ascending by vals[idx[k]] (tie-broken by smaller idx).
    Clobbers x3-x10, d0-d3.
    """
    asm.label("_heapsort_idx_by_f64")
    asm.cmp_imm(2, 1)
    asm.b_cond("le", "_hsi_ret")
    asm.stp_pre(FP, LR, SP, -16)

    # Phase 1: build max-heap
    asm.lsr_imm(9, 2, 1)
    asm.label("_hsi_build_loop")
    asm.cbz(9, "_hsi_extract_init")
    asm.sub_imm(9, 9, 1)
    asm.mov(3, 9)  # root
    asm.mov(4, 2)  # end_excl = n
    asm.bl("_hsi_sift")
    asm.b("_hsi_build_loop")

    # Phase 2: extract max
    asm.label("_hsi_extract_init")
    asm.sub_imm(9, 2, 1)
    asm.label("_hsi_extract_loop")
    asm.cbz(9, "_hsi_done")
    asm.ldr(5, 0, 0)
    asm.ldr_reg_lsl3(6, 0, 9)
    asm.str(6, 0, 0)
    asm.str_reg_lsl3(5, 0, 9)
    asm.movz(3, 0)
    asm.mov(4, 9)
    asm.bl("_hsi_sift")
    asm.sub_imm(9, 9, 1)
    asm.b("_hsi_extract_loop")

    asm.label("_hsi_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.label("_hsi_ret")
    asm.ret()

    # Sift-down helper: x0=idx, x1=vals, x3=root, x4=end_excl
    # Uses x5=root_idx, x6=child, x7=child_idx, x8=right, x10=right_idx, d0-d2
    asm.label("_hsi_sift")
    asm.ldr_reg_lsl3(5, 0, 3)  # root_idx = idx[root]
    asm.ldr_d_reg_lsl3(0, 1, 5)  # d0 = vals[root_idx]
    asm.label("_hsi_sift_loop")
    asm.lsl_imm(6, 3, 1)
    asm.add_imm(6, 6, 1)  # child = 2*root + 1
    asm.cmp(6, 4)
    asm.b_cond("hs", "_hsi_sift_end")
    asm.ldr_reg_lsl3(7, 0, 6)  # child_idx = idx[child]
    asm.ldr_d_reg_lsl3(1, 1, 7)  # d1 = vals[child_idx]
    asm.add_imm(8, 6, 1)  # right = child + 1
    asm.cmp(8, 4)
    asm.b_cond("hs", "_hsi_no_right")
    asm.ldr_reg_lsl3(10, 0, 8)  # right_idx = idx[right]
    asm.ldr_d_reg_lsl3(2, 1, 10)  # d2 = vals[right_idx]
    asm.fcmp_d(2, 1)
    asm.b_cond("lt", "_hsi_no_right")
    asm.b_cond("gt", "_hsi_take_right")
    # Tie-break: larger index goes higher in max-heap so smaller index ends up earlier
    asm.cmp(10, 7)
    asm.b_cond("ls", "_hsi_no_right")
    asm.label("_hsi_take_right")
    asm.mov(6, 8)
    asm.mov(7, 10)
    asm.fmov_d(1, 2)
    asm.label("_hsi_no_right")
    asm.fcmp_d(1, 0)
    asm.b_cond("lt", "_hsi_sift_end")
    asm.b_cond("gt", "_hsi_do_swap")
    asm.cmp(7, 5)
    asm.b_cond("ls", "_hsi_sift_end")
    asm.label("_hsi_do_swap")
    asm.str_reg_lsl3(7, 0, 3)
    asm.mov(3, 6)
    asm.b("_hsi_sift_loop")
    asm.label("_hsi_sift_end")
    asm.str_reg_lsl3(5, 0, 3)
    asm.ret()


# ---------------- Cox-Reid APL & Golden-Section Subroutines ----------------


def _emit_eval_cr_apl(asm: Arm64Asm) -> None:
    """_eval_cr_apl(d0 = u) -> d0 = Cox-Reid APL(exp(u)) [minus MAP prior if enabled].

    Uses x0-x8, d0-d7, d16-d23. Preserves x10-x28, d8-d15, d24-d31.
    """
    asm.label("_eval_cr_apl")
    asm.stp_pre(FP, LR, SP, -16)

    asm.fmov_d(16, 0)  # d16 = u
    asm.bl("_exp_f64")
    asm.fmov_d(17, 0)  # d17 = alpha = exp(u)
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(18, 1, 17)  # d18 = inv_a = 1 / alpha
    asm.fmov_d(0, 18)
    asm.bl("_lgamma_f64")
    asm.fmov_d(19, 0)  # d19 = lgamma(inv_a)

    # Zero accumulators: d20=ll, d21=w00, d22=w01, d23=w11
    asm.fmov_d_x(20, XZR)
    asm.fmov_d_x(21, XZR)
    asm.fmov_d_x(22, XZR)
    asm.fmov_d_x(23, XZR)

    asm.ldr(3, 28, OFF_CUR_K_ROW)
    asm.ldr(4, 28, OFF_MU_TMP)
    asm.ldr(5, 28, OFF_LOG_MU_TMP)
    asm.ldr(6, 28, OFF_X1)
    asm.movz(7, 0)  # j = 0

    asm.label("_apl_j_loop")
    asm.ldr_d_reg_lsl3(6, 4, 7)  # d6 = mu_j
    asm.ldr_d_lit(1, "c_one")
    asm.fmadd_d(0, 17, 6, 1)  # d0 = 1 + alpha * mu_j
    asm.fdiv_d(7, 6, 0)  # d7 = W_j = mu_j / (1 + alpha * mu_j)

    # Accumulate 2x2 Fisher info X'WX
    asm.fadd_d(21, 21, 7)  # w00 += W_j
    asm.ldr_d_reg_lsl3(1, 6, 7)  # d1 = x1_j
    asm.fmadd_d(22, 7, 1, 22)  # w01 += W_j * x1_j
    asm.fmul_d(2, 7, 1)
    asm.fmadd_d(23, 2, 1, 23)  # w11 += W_j * x1_j^2

    # log1pam = ln(1 + alpha * mu_j)  (d0 still holds 1 + alpha * mu_j)
    asm.bl("_ln_f64")
    asm.fmov_d(5, 0)  # d5 = log1pam (preserved across _lgamma_f64)
    asm.fmsub_d(20, 18, 5, 20)  # ll -= inv_a * log1pam

    # If K_gj > 0: ll += lgamma(K + inv_a) - lgamma(inv_a) + K*(u + log_mu_j - log1pam)
    asm.ldr_w_reg_lsl2(8, 3, 7)
    asm.cbz(8, "_apl_next_j")
    asm.ucvtf_d_x(6, 8)  # d6 = float(K_gj) (preserved across _lgamma_f64)
    asm.fadd_d(0, 6, 18)  # K + inv_a
    asm.bl("_lgamma_f64")
    asm.fsub_d(0, 0, 19)
    asm.fadd_d(20, 20, 0)
    asm.ldr_d_reg_lsl3(1, 5, 7)  # d1 = log_mu_j
    asm.fadd_d(1, 1, 16)  # u + log_mu_j
    asm.fsub_d(1, 1, 5)  # u + log_mu_j - log1pam
    asm.fmadd_d(20, 6, 1, 20)

    asm.label("_apl_next_j")
    asm.add_imm(7, 7, 1)
    asm.cmp(7, 20)
    asm.b_cond("lt", "_apl_j_loop")

    # Cox-Reid adjustment: -0.5 * ln(max(w00*w11 - w01^2, 1e-300))
    asm.fmul_d(0, 21, 23)
    asm.fmsub_d(0, 22, 22, 0)
    asm.ldr_d_lit(1, "c_tiny")
    _fmax_d(asm, 0, 0, 1)
    asm.bl("_ln_f64")
    asm.ldr_d_lit(1, "c_half")
    asm.fmsub_d(20, 1, 0, 20)

    # Optional Empirical Bayes log-normal prior penalty (Stage 4 MAP)
    asm.ldr(8, 28, OFF_CUR_HAS_PRIOR)
    asm.cbz(8, "_apl_ret")
    asm.ldr_d(1, 28, OFF_CUR_LOG_TR)
    asm.fsub_d(1, 16, 1)
    asm.fmul_d(1, 1, 1)
    asm.ldr_d(2, 28, OFF_INV_2PRIOR_VAR)
    asm.fmsub_d(20, 1, 2, 20)

    asm.label("_apl_ret")
    asm.fmov_d(0, 20)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_golden_section(asm: Arm64Asm) -> None:
    """_golden_section() -> d0 = u_best maximizing _eval_cr_apl over [u_lo, u_hi].

    Runs 28 iterations in u = ln(alpha) without a convergence test.
    Uses x0-x10, d0-d7, d16-d30. Preserves x11-x28, d8-d15.
    """
    asm.label("_golden_section")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr_d(24, 28, OFF_U_LO)  # d24 = lo
    asm.ldr_d(25, 28, OFF_U_HI)  # d25 = hi
    asm.ldr_d_lit(30, "c_gr")  # d30 = golden ratio (sqrt(5)-1)/2

    asm.fsub_d(0, 25, 24)
    asm.fmsub_d(26, 30, 0, 25)  # c = hi - gr*(hi - lo)
    asm.fmadd_d(27, 30, 0, 24)  # d = lo + gr*(hi - lo)

    asm.fmov_d(0, 26)
    asm.bl("_eval_cr_apl")
    asm.fmov_d(28, 0)  # fc

    asm.fmov_d(0, 27)
    asm.bl("_eval_cr_apl")
    asm.fmov_d(29, 0)  # fd

    asm.movz(10, 28)
    asm.label("_gs_loop")
    asm.fcmp_d(28, 29)
    asm.b_cond("le", "_gs_right")

    # Left half: hi = d; d = c; fd = fc; c = hi - gr*(hi - lo); fc = eval(c)
    asm.fmov_d(25, 27)
    asm.fmov_d(27, 26)
    asm.fmov_d(29, 28)
    asm.fsub_d(0, 25, 24)
    asm.fmsub_d(26, 30, 0, 25)
    asm.fmov_d(0, 26)
    asm.bl("_eval_cr_apl")
    asm.fmov_d(28, 0)
    asm.b("_gs_next")

    # Right half: lo = c; c = d; fc = fd; d = lo + gr*(hi - lo); fd = eval(d)
    asm.label("_gs_right")
    asm.fmov_d(24, 26)
    asm.fmov_d(26, 27)
    asm.fmov_d(28, 29)
    asm.fsub_d(0, 25, 24)
    asm.fmadd_d(27, 30, 0, 24)
    asm.fmov_d(0, 27)
    asm.bl("_eval_cr_apl")
    asm.fmov_d(29, 0)

    asm.label("_gs_next")
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_gs_loop")

    asm.fadd_d(0, 24, 25)
    asm.ldr_d_lit(1, "c_half")
    asm.fmul_d(0, 0, 1)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_fill_mu_subroutine(asm: Arm64Asm) -> None:
    """_fill_mu_tmp(x0 = g): populate mu_tmp[0..M-1] and log_mu_tmp[0..M-1] for gene g.

    Clobbers x0-x8, d0-d6. Preserves x9-x28, d7-d31.
    """
    asm.label("_fill_mu_tmp")
    asm.stp_pre(FP, LR, SP, -16)

    asm.ldr(3, 28, OFF_M0)
    asm.ldr_d_reg_lsl3(5, 3, 0)  # d5 = m0[g]
    asm.ldr(3, 28, OFF_M1)
    asm.ldr_d_reg_lsl3(6, 3, 0)  # d6 = m1[g]

    asm.ldr(3, 28, OFF_SF)
    asm.ldr(4, 28, OFF_X1)
    asm.ldr(5, 28, OFF_MU_TMP)
    asm.ldr(6, 28, OFF_LOG_MU_TMP)
    asm.movz(7, 0)

    asm.label("_fmu_loop")
    asm.ldr_d_reg_lsl3(0, 4, 7)  # x1[j]
    asm.fcmp_d_zero(0)
    asm.b_cond("ne", "_fmu_use_m1")
    asm.fmov_d(0, 5)
    asm.b("_fmu_mul")
    asm.label("_fmu_use_m1")
    asm.fmov_d(0, 6)
    asm.label("_fmu_mul")
    asm.ldr_d_reg_lsl3(1, 3, 7)  # sf[j]
    asm.fmul_d(0, 0, 1)
    asm.ldr_d_lit(1, "c_half")
    _fmax_d(asm, 0, 0, 1)  # DESeq2 min_mu = 0.5
    asm.str_d_reg_lsl3(0, 5, 7)
    asm.bl("_ln_f64")
    asm.str_d_reg_lsl3(0, 6, 7)
    asm.add_imm(7, 7, 1)
    asm.cmp(7, 20)
    asm.b_cond("lt", "_fmu_loop")

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


# ---------------- Compact Output Helpers ----------------


def _emit_write_str_subroutine(asm: Arm64Asm) -> None:
    """_write_str(x1 = ptr, x2 = len): raw SYS_write(1, ptr, len)."""
    asm.label("_write_str")
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.ret()


def _emit_print_sci_f64(asm: Arm64Asm) -> None:
    """_print_sci_f64(d0): print non-negative padj; scientific notation if 0 < d0 < 1e-4."""
    asm.add_rodata("str_eminus", b"e-", align=4)
    asm.label("_print_sci_f64")
    asm.stp_pre(FP, LR, SP, -16)
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_psci_fixed")
    asm.ldr_d_lit(1, "c_1e_4")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_psci_fixed")

    # Scale up by 10 until >= 1.0, counting negative exponent in x25-safe? Save x19!
    asm.stp_pre(19, 20, SP, -16)
    asm.movz(19, 0)  # exponent magnitude
    asm.ldr_d_lit(1, "c_one")
    asm.ldr_d_lit(2, "c_ten")
    asm.label("_psci_loop")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_psci_emit")
    asm.fmul_d(0, 0, 2)
    asm.add_imm(19, 19, 1)
    asm.cmp_imm(19, 320)
    asm.b_cond("lt", "_psci_loop")

    asm.label("_psci_emit")
    asm.bl("_print_f64")
    asm.adr(1, "str_eminus")
    asm.movz(2, 2)
    asm.bl("_write_str")
    asm.mov(0, 19)
    asm.bl("_print_u64")
    asm.ldp_post(19, 20, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_psci_fixed")
    asm.bl("_print_f64")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def _emit_print_str(asm: Arm64Asm, lbl: str, text: bytes) -> None:
    asm.add_rodata(lbl, text, align=4)
    asm.adr(1, lbl)
    asm.mov_imm64(2, len(text))
    asm.bl("_write_str")


def _emit_median_from_sorted(asm: Arm64Asm, buf_reg: int, n_reg: int, dst_d: int, tag: str) -> None:
    """Compute median of sorted float64 buf_reg[0..n_reg-1] into dst_d (clobbers x0, x1, d0)."""
    asm.lsr_imm(0, n_reg, 1)  # mid = n >> 1
    asm.ldr_d_reg_lsl3(dst_d, buf_reg, 0)
    asm.movz(1, 1)
    asm.and_reg(1, n_reg, 1)
    asm.cbnz(1, f"_med_odd_{tag}")
    asm.sub_imm(0, 0, 1)
    asm.ldr_d_reg_lsl3(0, buf_reg, 0)
    asm.fadd_d(dst_d, dst_d, 0)
    asm.ldr_d_lit(0, "c_half")
    asm.fmul_d(dst_d, dst_d, 0)
    asm.label(f"_med_odd_{tag}")


# ---------------- Full 6-Stage DESeq2 Pipeline Assembly ----------------


def build_deseq2_asm() -> Arm64Asm:
    asm = Arm64Asm()
    _add_math_constants(asm)
    asm.add_rodata("str_nl", b"\n", align=4)

    # ================================================================
    # STAGE 0: Entry, CLI Parsing, Dynamic Input mmap, Workspace mmap
    # ================================================================
    asm.label("_start")
    # Save argc (x0 -> x19) and argv (x1 -> x20) before syscalls
    asm.cmp_imm(0, 2)
    asm.b_cond("ge", "_argc_ok")
    emit_exit(asm, 1)
    asm.label("_argc_ok")
    asm.mov(19, 0)  # temp argc
    asm.mov(20, 1)  # temp argv

    # Open argv[1] O_RDONLY
    asm.ldr(0, 20, 8)  # argv[1]
    asm.movz(1, 0)
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "_open_in_ok")
    emit_exit(asm, 2)
    asm.label("_open_in_ok")
    asm.mov(21, 0)  # fd

    # File size via lseek(fd, 0, SEEK_END)
    asm.mov(0, 21)
    asm.movz(1, 0)
    asm.movz(2, SEEK_END)
    asm.movz(16, SYS_LSEEK)
    asm.svc(0x80)
    asm.b_cond("cc", "_lseek_ok")
    emit_exit(asm, 2)
    asm.label("_lseek_ok")
    asm.cmp_imm(0, 32)  # Require the entire header before mapping and loading it.
    asm.b_cond("lt", "_bad_hdr")
    asm.mov(22, 0)  # file_size

    # mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0)
    asm.movz(0, 0)
    asm.mov(1, 22)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 21)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_mmap_in_ok")
    emit_exit(asm, 3)
    asm.label("_mmap_in_ok")
    asm.mov(23, 0)  # in_ptr

    # close(fd)
    asm.mov(0, 21)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    # Validate magic b"C2SDEQ01"
    asm.ldr(0, 23, 0)
    asm.mov_imm64(1, MAGIC_U64)
    asm.cmp(0, 1)
    asm.b_cond("eq", "_magic_ok")
    emit_exit(asm, 4)
    asm.label("_magic_ok")

    # Save argc/argv temporarily in x26/x27 while setting permanent x19..x23
    asm.mov(26, 19)  # argc
    asm.mov(27, 20)  # argv
    asm.mov(24, 23)  # in_ptr

    asm.ldr(19, 24, 8)  # x19 = G
    asm.ldr(20, 24, 16)  # x20 = M
    asm.ldr(23, 24, 24)  # x23 = P
    asm.cbz(19, "_bad_hdr")
    asm.cmp_imm(20, 3)  # Positive residual degrees of freedom for P = 2.
    asm.b_cond("lo", "_bad_hdr")
    asm.cmp_imm(23, 2)
    asm.b_cond("ne", "_bad_hdr")

    # With G and M below 2^55, 96*G + 40*M + padding fits a signed 64-bit size.
    asm.orr_reg(0, 19, 20)
    asm.lsr_imm(0, 0, 55)
    asm.cbnz(0, "_bad_hdr")
    # Require payload = M * (16 + 4*G) without multiplying unverified dimensions.
    asm.sub_imm(0, 22, 32)
    asm.movz(1, 16)
    asm.add(1, 1, 19, shift_lsl=2)
    asm.udiv(2, 0, 1)
    asm.cmp(2, 20)
    asm.b_cond("ne", "_bad_hdr")
    asm.msub(2, 2, 1, 0)  # remainder
    asm.cbz(2, "_hdr_ok")
    asm.label("_bad_hdr")
    emit_exit(asm, 5)
    asm.label("_hdr_ok")

    # Compute X_ptr (x21) and K_ptr (x22)
    asm.add_imm(21, 24, 32)  # X_ptr = in_ptr + 32
    asm.add(22, 21, 20, shift_lsl=4)  # K_ptr = X_ptr + 16*M

    # Allocate single anonymous workspace via SYS_mmap:
    # size = 256 + 5 * m_pad + G * 96, where m_pad = ((M*8 + 15) & ~15)
    asm.lsl_imm(6, 20, 3)
    asm.add_imm(6, 6, 15)
    asm.mov_imm64(7, ~15)
    asm.and_reg(6, 6, 7)  # x6 = m_pad (preserved across? save in x25!)
    asm.mov(25, 6)  # temp m_pad

    asm.movz(0, 5)
    asm.mul(1, 25, 0)  # 5 * m_pad
    asm.add_imm(1, 1, STATE_HEADER_BYTES)
    asm.movz(0, 96)
    asm.madd(1, 19, 0, 1)  # total_ws = 256 + 5*m_pad + G*96
    emit_mmap_anon(asm, 1, 28)  # x28 = STATE_BASE
    asm.b_cond("cc", "_ws_ok")
    emit_exit(asm, 6)
    asm.label("_ws_ok")

    # Populate state header pointers at [x28]
    asm.str(26, 28, OFF_ARGC)
    asm.str(27, 28, OFF_ARGV)
    asm.str(24, 28, OFF_IN_PTR)

    asm.add_imm(8, 28, STATE_HEADER_BYTES)  # cursor
    for off in (OFF_SF, OFF_LOG_SF, OFF_X1, OFF_MU_TMP, OFF_LOG_MU_TMP):
        asm.str(8, 28, off)
        asm.add(8, 8, 25)  # + m_pad

    # x24 = results_ptr (G * 48 bytes)
    asm.mov(24, 8)
    asm.movz(9, 48)
    asm.madd(8, 19, 9, 8)

    # x25 = alpha_ptr (G * 8 bytes)
    asm.mov(25, 8)
    asm.lsl_imm(9, 19, 3)  # G * 8
    asm.add(8, 8, 9)

    for off in (OFF_GEO_LOG, OFF_SORT_BUF, OFF_IDX_BUF, OFF_M0, OFF_M1):
        asm.str(8, 28, off)
        asm.add(8, 8, 9)

    # Validate each design row [1, 0] or [1, 1] while counting group sizes.
    asm.ldr_d_lit(1, "c_one")
    asm.ldr(6, 28, OFF_X1)
    asm.movz(7, 0)  # j
    asm.movz(8, 0)  # n0
    asm.movz(9, 0)  # n1
    asm.label("_x1_loop")
    asm.mul(10, 7, 23)  # j * P
    asm.ldr_d_reg_lsl3(0, 21, 10)
    asm.fcmp_d(0, 1)
    asm.b_cond("ne", "_bad_hdr")
    asm.add_imm(10, 10, 1)  # j * P + 1
    asm.ldr_d_reg_lsl3(0, 21, 10)
    asm.str_d_reg_lsl3(0, 6, 7)
    asm.fcmp_d_zero(0)
    asm.b_cond("ne", "_x1_is_1")
    asm.add_imm(8, 8, 1)
    asm.b("_x1_next")
    asm.label("_x1_is_1")
    asm.fcmp_d(0, 1)
    asm.b_cond("ne", "_bad_hdr")
    asm.add_imm(9, 9, 1)
    asm.label("_x1_next")
    asm.add_imm(7, 7, 1)
    asm.cmp(7, 20)
    asm.b_cond("lt", "_x1_loop")

    # Both groups must be represented for a full-rank design.
    asm.cbz(8, "_bad_hdr")
    asm.cbz(9, "_bad_hdr")
    asm.ucvtf_d_x(0, 20)  # float(M)
    asm.fdiv_d(2, 1, 0)
    asm.str_d(2, 28, OFF_INV_M)

    # u_lo = ln(1e-8), u_hi = ln(max(10.0, float(M)))
    asm.ldr_d_lit(2, "c_ln_1e8")
    asm.str_d(2, 28, OFF_U_LO)
    asm.ldr_d_lit(2, "c_ten")
    _fmax_d(asm, 0, 0, 2)
    asm.bl("_ln_f64")
    asm.str_d(0, 28, OFF_U_HI)

    asm.ldr_d_lit(1, "c_one")
    asm.ucvtf_d_x(0, 8)
    asm.str_d(0, 28, OFF_N0_F64)
    asm.fdiv_d(2, 1, 0)
    asm.str_d(2, 28, OFF_INV_N0)

    asm.ucvtf_d_x(0, 9)
    asm.str_d(0, 28, OFF_N1_F64)
    asm.fdiv_d(2, 1, 0)
    asm.str_d(2, 28, OFF_INV_N1)

    # ================================================================
    # STAGE 1: Median-of-Ratios Size Factors (sf[0..M-1], log_sf[0..M-1])
    # ================================================================
    asm.ldr(11, 28, OFF_GEO_LOG)
    asm.ldr(12, 28, OFF_IDX_BUF)
    asm.ldr_d(8, 28, OFF_INV_M)
    asm.movz(13, 0)  # g = 0
    asm.movz(14, 0)  # n_pos = 0

    asm.label("_s1_gene_loop")
    asm.mul(3, 13, 20)
    asm.lsl_imm(3, 3, 2)
    asm.add(3, 22, 3)  # k_row = K_ptr + g*M*4
    asm.fmov_d_x(9, XZR)  # sum_ln = 0.0
    asm.movz(4, 0)  # j = 0

    asm.label("_s1_j_loop")
    asm.ldr_w_reg_lsl2(5, 3, 4)
    asm.cbz(5, "_s1_next_gene")  # zero count -> skip gene
    asm.ucvtf_d_x(0, 5)
    asm.bl("_ln_f64")
    asm.fadd_d(9, 9, 0)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 20)
    asm.b_cond("lt", "_s1_j_loop")

    # All M counts positive
    asm.fmul_d(9, 9, 8)
    asm.str_d_reg_lsl3(9, 11, 14)  # geo_log[n_pos]
    asm.str_reg_lsl3(13, 12, 14)  # idx_buf[n_pos] = g
    asm.add_imm(14, 14, 1)

    asm.label("_s1_next_gene")
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 19)
    asm.b_cond("lt", "_s1_gene_loop")
    asm.str(14, 28, OFF_N_POS)

    # For each sample j: fill sort_buf[0..n_pos-1] = ln(K[g,j]) - geo_log[i], sort, median, exp
    asm.movz(13, 0)  # j = 0
    asm.label("_s1_sf_loop")
    asm.ldr(14, 28, OFF_N_POS)
    asm.cbnz(14, "_s1_sf_has_pos")
    # Fallback if no all-positive genes: sf = 1.0, log_sf = 0.0
    asm.ldr(3, 28, OFF_SF)
    asm.ldr(4, 28, OFF_LOG_SF)
    asm.ldr_d_lit(0, "c_one")
    asm.str_d_reg_lsl3(0, 3, 13)
    asm.fmov_d_x(0, XZR)
    asm.str_d_reg_lsl3(0, 4, 13)
    asm.b("_s1_sf_next")

    asm.label("_s1_sf_has_pos")
    asm.ldr(11, 28, OFF_GEO_LOG)
    asm.ldr(12, 28, OFF_IDX_BUF)
    asm.ldr(15, 28, OFF_SORT_BUF)
    asm.movz(4, 0)  # i = 0
    asm.label("_s1_fill_ratio")
    asm.ldr_reg_lsl3(5, 12, 4)  # g = idx_buf[i]
    asm.madd(5, 5, 20, 13)  # g * M + j
    asm.ldr_w_reg_lsl2(5, 22, 5)  # K[g, j]
    asm.ucvtf_d_x(0, 5)
    asm.bl("_ln_f64")
    asm.ldr_d_reg_lsl3(1, 11, 4)  # geo_log[i]
    asm.fsub_d(0, 0, 1)
    asm.str_d_reg_lsl3(0, 15, 4)  # sort_buf[i]
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 14)
    asm.b_cond("lt", "_s1_fill_ratio")

    asm.mov(0, 15)
    asm.mov(1, 14)
    asm.bl("_heapsort_f64")

    _emit_median_from_sorted(asm, 15, 14, 8, "sf")  # d8 = median log ratio
    asm.ldr(4, 28, OFF_LOG_SF)
    asm.str_d_reg_lsl3(8, 4, 13)
    asm.fmov_d(0, 8)
    asm.bl("_exp_f64")
    asm.ldr(3, 28, OFF_SF)
    asm.str_d_reg_lsl3(0, 3, 13)

    asm.label("_s1_sf_next")
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 20)
    asm.b_cond("lt", "_s1_sf_loop")

    # ================================================================
    # STAGE 2: BaseMean, Group Means (m0, m1), Initial mu, Cox-Reid MLE
    # ================================================================
    asm.str(XZR, 28, OFF_CUR_HAS_PRIOR)
    asm.movz(13, 0)  # g = 0

    asm.label("_s2_gene_loop")
    asm.mul(3, 13, 20)
    asm.lsl_imm(3, 3, 2)
    asm.add(3, 22, 3)  # k_row = K_ptr + g*M*4
    asm.str(3, 28, OFF_CUR_K_ROW)

    asm.ldr(4, 28, OFF_SF)
    asm.ldr(5, 28, OFF_X1)
    asm.fmov_d_x(8, XZR)  # sum_all
    asm.fmov_d_x(9, XZR)  # sum0
    asm.fmov_d_x(10, XZR)  # sum1
    asm.movz(6, 0)  # j = 0

    asm.label("_s2_mean_loop")
    asm.ldr_w_reg_lsl2(7, 3, 6)
    asm.ucvtf_d_x(0, 7)
    asm.ldr_d_reg_lsl3(1, 4, 6)  # sf[j]
    asm.fdiv_d(0, 0, 1)  # q_j = K[g,j] / sf[j]
    asm.fadd_d(8, 8, 0)
    asm.ldr_d_reg_lsl3(2, 5, 6)  # x1[j]
    asm.fcmp_d_zero(2)
    asm.b_cond("ne", "_s2_grp1")
    asm.fadd_d(9, 9, 0)
    asm.b("_s2_mean_next")
    asm.label("_s2_grp1")
    asm.fadd_d(10, 10, 0)
    asm.label("_s2_mean_next")
    asm.add_imm(6, 6, 1)
    asm.cmp(6, 20)
    asm.b_cond("lt", "_s2_mean_loop")

    # Store baseMean -> results[g*6 + 0], m0 -> m0[g], m1 -> m1[g]
    asm.ldr_d(0, 28, OFF_INV_M)
    asm.fmul_d(8, 8, 0)
    _emit_res_addr(asm, 3, 13)
    asm.str_d(8, 3, 0)  # results[g].baseMean

    asm.ldr_d(0, 28, OFF_INV_N0)
    asm.fmul_d(9, 9, 0)
    asm.ldr(3, 28, OFF_M0)
    asm.str_d_reg_lsl3(9, 3, 13)

    asm.ldr_d(0, 28, OFF_INV_N1)
    asm.fmul_d(10, 10, 0)
    asm.ldr(3, 28, OFF_M1)
    asm.str_d_reg_lsl3(10, 3, 13)

    # Populate mu_tmp & log_mu_tmp, optimize Cox-Reid APL via Golden Section
    asm.mov(0, 13)
    asm.bl("_fill_mu_tmp")
    asm.bl("_golden_section")  # d0 = u_mle

    # Store u_mle in geo_log[g] (reused after Stage 1) and alpha_mle = exp(u_mle) in alpha[g]
    asm.ldr(3, 28, OFF_GEO_LOG)
    asm.str_d_reg_lsl3(0, 3, 13)
    asm.bl("_exp_f64")
    asm.str_d_reg_lsl3(0, 25, 13)

    asm.add_imm(13, 13, 1)
    asm.cmp(13, 19)
    asm.b_cond("lt", "_s2_gene_loop")

    # ================================================================
    # STAGE 3: Parametric Trend Fit (a0, a1) & Prior Variance
    # ================================================================
    asm.ldr_d_lit(14, "c_0p1")  # d14 = a0 = 0.1
    asm.ldr_d_lit(15, "c_one")  # d15 = a1 = 1.0
    asm.movz(12, 10)  # 10 Gamma-IRLS iterations

    asm.label("_s3_irls_loop")
    asm.fmov_d_x(8, XZR)  # s00
    asm.fmov_d_x(9, XZR)  # s01
    asm.fmov_d_x(10, XZR)  # s11
    asm.fmov_d_x(11, XZR)  # r0
    asm.fmov_d_x(12, XZR)  # r1
    asm.movz(13, 0)  # g = 0

    asm.label("_s3_g_loop")
    asm.ldr_d_reg_lsl3(0, 25, 13)  # alpha_mle
    asm.ldr_d_lit(1, "c_1e_6")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_s3_g_next")
    _emit_res_addr(asm, 3, 13)
    asm.ldr_d(1, 3, 0)  # baseMean
    asm.fcmp_d_zero(1)
    asm.b_cond("le", "_s3_g_next")

    asm.ldr_d_lit(2, "c_one")
    asm.fdiv_d(2, 2, 1)  # inv_m = 1 / baseMean
    asm.fmadd_d(3, 15, 2, 14)  # tr = a0 + a1 * inv_m
    asm.fdiv_d(4, 0, 3)  # ratio = alpha / tr
    asm.ldr_d_lit(5, "c_1e_4")
    asm.fcmp_d(4, 5)
    asm.b_cond("le", "_s3_g_next")
    asm.ldr_d_lit(5, "c_fifteen")
    asm.fcmp_d(4, 5)
    asm.b_cond("ge", "_s3_g_next")

    # w = 1 / (tr * tr)
    asm.fmul_d(4, 3, 3)
    asm.ldr_d_lit(5, "c_one")
    asm.fdiv_d(4, 5, 4)  # d4 = w
    asm.fadd_d(8, 8, 4)  # s00 += w
    asm.fmul_d(5, 4, 2)  # w_invm = w * inv_m
    asm.fadd_d(9, 9, 5)  # s01 += w_invm
    asm.fmadd_d(10, 5, 2, 10)  # s11 += w_invm * inv_m
    asm.fmadd_d(11, 4, 0, 11)  # r0 += w * alpha
    asm.fmadd_d(12, 5, 0, 12)  # r1 += w_invm * alpha

    asm.label("_s3_g_next")
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 19)
    asm.b_cond("lt", "_s3_g_loop")

    # Solve 2x2 normal equations
    asm.fmul_d(0, 8, 10)
    asm.fmsub_d(0, 9, 9, 0)  # det = s00*s11 - s01^2
    asm.ldr_d_lit(1, "c_1e_30")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_s3_irls_next")

    asm.fmul_d(2, 10, 11)
    asm.fmsub_d(2, 9, 12, 2)  # s11*r0 - s01*r1
    asm.fdiv_d(14, 2, 0)
    asm.ldr_d_lit(3, "c_1e_4")
    _fmax_d(asm, 14, 14, 3)

    asm.fmul_d(2, 8, 12)
    asm.fmsub_d(2, 9, 11, 2)  # s00*r1 - s01*r0
    asm.fdiv_d(15, 2, 0)
    _fmax_d(asm, 15, 15, 3)

    asm.label("_s3_irls_next")
    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_s3_irls_loop")

    asm.str_d(14, 28, OFF_TREND_A0)
    asm.str_d(15, 28, OFF_TREND_A1)

    # Log-residuals r_g = u_mle[g] - ln(a0 + a1/baseMean) for genes with alpha_mle > 1e-6 & bm > 0
    asm.ldr(11, 28, OFF_GEO_LOG)  # u_mle[]
    asm.ldr(12, 28, OFF_SORT_BUF)
    asm.movz(13, 0)  # g
    asm.movz(14, 0)  # n_valid

    asm.label("_s3_res_loop")
    asm.ldr_d_reg_lsl3(0, 25, 13)  # alpha_mle
    asm.ldr_d_lit(1, "c_1e_6")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_s3_res_next")
    _emit_res_addr(asm, 3, 13)
    asm.ldr_d(1, 3, 0)  # baseMean
    asm.fcmp_d_zero(1)
    asm.b_cond("le", "_s3_res_next")

    asm.fdiv_d(0, 15, 1)  # a1 / bm
    asm.ldr_d(2, 28, OFF_TREND_A0)
    asm.fadd_d(0, 0, 2)  # a0 + a1 / bm
    asm.bl("_ln_f64")  # log_tr
    asm.ldr_d_reg_lsl3(1, 11, 13)  # u_mle
    asm.fsub_d(0, 1, 0)
    asm.str_d_reg_lsl3(0, 12, 14)
    asm.add_imm(14, 14, 1)

    asm.label("_s3_res_next")
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 19)
    asm.b_cond("lt", "_s3_res_loop")

    # Median & MAD of log-residuals
    asm.cbnz(14, "_s3_has_valid")
    asm.ldr_d_lit(8, "c_0p25")
    asm.str_d(8, 28, OFF_S_LR)
    asm.str_d(8, 28, OFF_PRIOR_VAR)
    asm.b("_s3_store_inv2pv")

    asm.label("_s3_has_valid")
    asm.mov(0, 12)
    asm.mov(1, 14)
    asm.bl("_heapsort_f64")
    _emit_median_from_sorted(asm, 12, 14, 8, "medr")  # d8 = med_r

    # Replace sort_buf[i] = |sort_buf[i] - med_r|
    asm.movz(3, 0)
    asm.label("_s3_abs_loop")
    asm.ldr_d_reg_lsl3(0, 12, 3)
    asm.fsub_d(0, 0, 8)
    asm.fabs_d(0, 0)
    asm.str_d_reg_lsl3(0, 12, 3)
    asm.add_imm(3, 3, 1)
    asm.cmp(3, 14)
    asm.b_cond("lt", "_s3_abs_loop")

    asm.mov(0, 12)
    asm.mov(1, 14)
    asm.bl("_heapsort_f64")
    _emit_median_from_sorted(asm, 12, 14, 8, "madr")  # d8 = mad_r
    asm.ldr_d_lit(0, "c_mad_scale")
    asm.fmul_d(8, 8, 0)  # d8 = s_lr = 1.4826 * mad_r
    asm.str_d(8, 28, OFF_S_LR)

    # Approximate trigamma((M - P) / 2)
    asm.sub(3, 20, 23)  # M - P
    asm.cmp_imm(3, 1)
    asm.b_cond("ge", "_s3_df_ok")
    asm.movz(3, 1)
    asm.label("_s3_df_ok")
    asm.ucvtf_d_x(0, 3)
    asm.ldr_d_lit(1, "c_half")
    asm.fmul_d(0, 0, 1)  # d = (M - P) / 2.0
    asm.fmov_d_x(2, XZR)  # acc = 0.0
    asm.ldr_d_lit(3, "c_eight")
    asm.ldr_d_lit(4, "c_one")
    asm.label("_s3_trig_loop")
    asm.fcmp_d(0, 3)
    asm.b_cond("ge", "_s3_trig_asymp")
    asm.fmul_d(5, 0, 0)
    asm.fdiv_d(5, 4, 5)
    asm.fadd_d(2, 2, 5)
    asm.fadd_d(0, 0, 4)
    asm.b("_s3_trig_loop")
    asm.label("_s3_trig_asymp")
    asm.fdiv_d(1, 4, 0)  # inv_d = 1/d
    asm.fmul_d(3, 1, 1)  # inv_d2 = 1/d^2
    asm.fadd_d(2, 2, 1)  # + 1/d
    asm.ldr_d_lit(4, "c_half")
    asm.fmadd_d(2, 4, 3, 2)  # + 1/(2d^2)
    asm.fmul_d(5, 1, 3)  # 1/d^3
    asm.ldr_d_lit(4, "c_inv6")
    asm.fmadd_d(2, 4, 5, 2)  # + 1/(6d^3)
    asm.fmul_d(5, 5, 3)  # 1/d^5
    asm.ldr_d_lit(4, "c_inv30")
    asm.fmsub_d(2, 4, 5, 2)  # - 1/(30d^5)

    # prior_var = max(s_lr^2 - trigamma, 0.25)
    asm.fmul_d(8, 8, 8)
    asm.fsub_d(8, 8, 2)
    asm.ldr_d_lit(0, "c_0p25")
    _fmax_d(asm, 8, 8, 0)
    asm.str_d(8, 28, OFF_PRIOR_VAR)

    asm.label("_s3_store_inv2pv")
    asm.ldr_d(0, 28, OFF_PRIOR_VAR)
    asm.fadd_d(0, 0, 0)  # 2 * prior_var
    asm.ldr_d_lit(1, "c_one")
    asm.fdiv_d(0, 1, 0)
    asm.str_d(0, 28, OFF_INV_2PRIOR_VAR)

    # ================================================================
    # STAGE 4: Empirical Bayes MAP Dispersion Shrinkage
    # ================================================================
    asm.movz(0, 1)
    asm.str(0, 28, OFF_CUR_HAS_PRIOR)
    asm.ldr_d(12, 28, OFF_TREND_A0)
    asm.ldr_d(13, 28, OFF_TREND_A1)
    asm.ldr_d(14, 28, OFF_S_LR)
    asm.fadd_d(14, 14, 14)  # d14 = 2.0 * s_lr
    asm.movz(13, 0)  # g = 0

    asm.label("_s4_gene_loop")
    _emit_res_addr(asm, 3, 13)
    asm.ldr_d(0, 3, 0)  # baseMean
    asm.ldr_d_lit(1, "c_1e_6")
    _fmax_d(asm, 0, 0, 1)
    asm.fdiv_d(0, 13, 0)  # a1 / max(bm, 1e-6)
    asm.fadd_d(0, 0, 12)  # a0 + a1 / max(bm, 1e-6)
    asm.bl("_ln_f64")  # d0 = log_tr
    asm.fmov_d(8, 0)

    # Outlier check: if u_mle > log_tr + 2.0 * s_lr, keep alpha_mle unchanged
    asm.ldr(3, 28, OFF_GEO_LOG)
    asm.ldr_d_reg_lsl3(1, 3, 13)  # u_mle
    asm.fadd_d(2, 8, 14)  # log_tr + 2.0 * s_lr
    asm.fcmp_d(1, 2)
    asm.b_cond("gt", "_s4_next")

    asm.str_d(8, 28, OFF_CUR_LOG_TR)
    asm.mul(3, 13, 20)
    asm.lsl_imm(3, 3, 2)
    asm.add(3, 22, 3)
    asm.str(3, 28, OFF_CUR_K_ROW)
    asm.mov(0, 13)
    asm.bl("_fill_mu_tmp")
    asm.bl("_golden_section")  # d0 = u_map
    asm.bl("_exp_f64")  # d0 = alpha_map
    asm.str_d_reg_lsl3(0, 25, 13)

    asm.label("_s4_next")
    asm.add_imm(13, 13, 1)
    asm.cmp(13, 19)
    asm.b_cond("lt", "_s4_gene_loop")

    # ================================================================
    # STAGE 5: Final NB-GLM IRLS, Wald Test, erfc p-value, BH FDR padj
    # ================================================================
    asm.movz(13, 0)  # g = 0

    asm.label("_s5_gene_loop")
    asm.ldr_d_reg_lsl3(12, 25, 13)  # d12 = alpha_map[g]

    # Init b0 = ln(max(m0[g], 0.1)), b1 = ln(max(m1[g], 0.1)) - b0
    asm.ldr(3, 28, OFF_M0)
    asm.ldr_d_reg_lsl3(0, 3, 13)
    asm.ldr_d_lit(1, "c_0p1")
    _fmax_d(asm, 0, 0, 1)
    asm.bl("_ln_f64")
    asm.fmov_d(8, 0)  # d8 = b0

    asm.ldr(3, 28, OFF_M1)
    asm.ldr_d_reg_lsl3(0, 3, 13)
    asm.ldr_d_lit(1, "c_0p1")
    _fmax_d(asm, 0, 0, 1)
    asm.bl("_ln_f64")
    asm.fsub_d(9, 0, 8)  # d9 = b1

    asm.mul(11, 13, 20)
    asm.lsl_imm(11, 11, 2)
    asm.add(11, 22, 11)  # x11 = k_row
    asm.ldr(14, 28, OFF_SF)
    asm.ldr(15, 28, OFF_LOG_SF)
    asm.ldr(10, 28, OFF_X1)

    # 10 iterations of 2x2 NB-GLM IRLS (DESeq2 min_mu=0.5 + ridge 1e-6)
    asm.movz(12, 10)  # iter counter
    asm.label("_s5_irls_loop")
    asm.fmov_d_x(13, XZR)  # I00
    asm.fmov_d_x(14, XZR)  # I01
    asm.fmov_d_x(15, XZR)  # I11
    asm.fmov_d_x(16, XZR)  # rhs0
    asm.fmov_d_x(17, XZR)  # rhs1
    asm.movz(7, 0)  # j = 0

    asm.label("_s5_j_loop")
    asm.ldr_d_reg_lsl3(5, 10, 7)  # d5 = x1_j
    asm.fmadd_d(6, 9, 5, 8)  # d6 = eta = b0 + b1*x1_j
    asm.ldr_d_lit(0, "c_twenty")
    _fmin_d(asm, 6, 6, 0)
    asm.ldr_d_lit(0, "c_neg_twenty")
    _fmax_d(asm, 6, 6, 0)

    asm.fmov_d(0, 6)
    asm.bl("_exp_f64")  # d0 = exp(eta)
    asm.ldr_d_reg_lsl3(1, 14, 7)  # sf[j]
    asm.fmul_d(0, 0, 1)  # mu = sf[j] * exp(eta)

    # min_mu = 0.5 clamp; if clamped, eta_c = ln(0.5) - log_sf[j], else eta_c = eta
    asm.ldr_d_lit(1, "c_half")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_s5_mu_ok")
    asm.fmov_d(0, 1)
    asm.ldr_d_lit(2, "c_ln_half")
    asm.ldr_d_reg_lsl3(3, 15, 7)  # log_sf[j]
    asm.fsub_d(6, 2, 3)  # eta_c = ln(0.5) - log_sf[j]
    asm.label("_s5_mu_ok")

    # W = mu / (1 + alpha * mu)
    asm.ldr_d_lit(1, "c_one")
    asm.fmadd_d(2, 12, 0, 1)  # 1 + alpha*mu
    asm.fdiv_d(7, 0, 2)  # d7 = W

    # z = eta_c + (K_j - mu) / mu
    asm.ldr_w_reg_lsl2(3, 11, 7)
    asm.ucvtf_d_x(3, 3)
    asm.fsub_d(3, 3, 0)
    asm.fdiv_d(3, 3, 0)
    asm.fadd_d(3, 6, 3)  # z
    asm.fmul_d(3, 7, 3)  # wz = W * z

    asm.fadd_d(13, 13, 7)  # I00 += W
    asm.fmadd_d(14, 7, 5, 14)  # I01 += W * x1
    asm.fmul_d(4, 7, 5)
    asm.fmadd_d(15, 4, 5, 15)  # I11 += W * x1^2
    asm.fadd_d(16, 16, 3)  # rhs0 += wz
    asm.fmadd_d(17, 3, 5, 17)  # rhs1 += wz * x1

    asm.add_imm(7, 7, 1)
    asm.cmp(7, 20)
    asm.b_cond("lt", "_s5_j_loop")

    # Add ridge 1e-6 and solve 2x2 system
    asm.ldr_d_lit(0, "c_1e_6")
    asm.fadd_d(13, 13, 0)
    asm.fadd_d(15, 15, 0)
    asm.fmul_d(0, 13, 15)
    asm.fmsub_d(0, 14, 14, 0)  # det

    asm.fmul_d(1, 15, 16)
    asm.fmsub_d(1, 14, 17, 1)  # I11*rhs0 - I01*rhs1
    asm.fdiv_d(8, 1, 0)  # new b0

    asm.fmul_d(1, 13, 17)
    asm.fmsub_d(1, 14, 16, 1)  # I00*rhs1 - I01*rhs0
    asm.fdiv_d(9, 1, 0)  # new b1

    asm.subs_imm(12, 12, 1)
    asm.b_cond("ne", "_s5_irls_loop")

    # Final Fisher information at converged (b0, b1)
    asm.fmov_d_x(13, XZR)  # I00
    asm.fmov_d_x(14, XZR)  # I01
    asm.fmov_d_x(15, XZR)  # I11
    asm.movz(7, 0)
    asm.label("_s5_fi_loop")
    asm.ldr_d_reg_lsl3(5, 10, 7)  # x1_j
    asm.fmadd_d(0, 9, 5, 8)
    asm.ldr_d_lit(1, "c_twenty")
    _fmin_d(asm, 0, 0, 1)
    asm.ldr_d_lit(1, "c_neg_twenty")
    _fmax_d(asm, 0, 0, 1)
    asm.bl("_exp_f64")
    asm.ldr_d_reg_lsl3(1, 14, 7)  # sf[j]
    asm.fmul_d(0, 0, 1)
    asm.ldr_d_lit(1, "c_half")
    _fmax_d(asm, 0, 0, 1)
    asm.ldr_d_lit(1, "c_one")
    asm.fmadd_d(2, 12, 0, 1)
    asm.fdiv_d(7, 0, 2)  # W
    asm.fadd_d(13, 13, 7)
    asm.fmadd_d(14, 7, 5, 14)
    asm.fmul_d(4, 7, 5)
    asm.fmadd_d(15, 4, 5, 15)
    asm.add_imm(7, 7, 1)
    asm.cmp(7, 20)
    asm.b_cond("lt", "_s5_fi_loop")

    asm.ldr_d_lit(0, "c_1e_6")
    asm.fadd_d(13, 13, 0)
    asm.fadd_d(15, 15, 0)
    asm.fmul_d(0, 13, 15)
    asm.fmsub_d(0, 14, 14, 0)  # det
    asm.fdiv_d(1, 13, 0)  # var_b1 = I00 / det
    asm.fsqrt_d(1, 1)

    asm.ldr_d_lit(2, "c_inv_ln2")
    asm.fmul_d(10, 9, 2)  # d10 = log2FC
    asm.fmul_d(11, 1, 2)  # d11 = lfcSE
    asm.fdiv_d(12, 10, 11)  # d12 = stat

    # Two-sided p-value = erfc(|stat| / sqrt(2)), clamped [0, 1]
    asm.fabs_d(0, 12)
    asm.ldr_d_lit(1, "c_inv_sqrt2")
    asm.fmul_d(0, 0, 1)
    asm.bl("_erfc_f64")
    asm.ldr_d_lit(1, "c_zero")
    _fmax_d(asm, 0, 0, 1)
    asm.ldr_d_lit(1, "c_one")
    _fmin_d(asm, 0, 0, 1)

    # Store [log2FC, lfcSE, stat, pvalue] into results[g], plus pvalue -> sort_buf[g], g -> idx_buf[g]
    _emit_res_addr(asm, 3, 13)
    asm.str_d(10, 3, 8)
    asm.str_d(11, 3, 16)
    asm.str_d(12, 3, 24)
    asm.str_d(0, 3, 32)

    asm.ldr(4, 28, OFF_SORT_BUF)
    asm.str_d_reg_lsl3(0, 4, 13)
    asm.ldr(5, 28, OFF_IDX_BUF)
    asm.str_reg_lsl3(13, 5, 13)

    asm.add_imm(13, 13, 1)
    asm.cmp(13, 19)
    asm.b_cond("lt", "_s5_gene_loop")

    # Benjamini-Hochberg FDR padj
    asm.ldr(0, 28, OFF_IDX_BUF)
    asm.ldr(1, 28, OFF_SORT_BUF)
    asm.mov(2, 19)
    asm.bl("_heapsort_idx_by_f64")

    asm.ldr(11, 28, OFF_IDX_BUF)
    asm.ldr(12, 28, OFF_SORT_BUF)
    asm.ldr_d_lit(8, "c_one")  # min_q = 1.0
    asm.ucvtf_d_x(9, 19)  # float(G)
    asm.ldr_d_lit(10, "c_0p05")
    asm.ldr_d_lit(11, "c_one")
    asm.ldr_d_lit(12, "c_neg1")
    asm.movz(13, 0)  # n_sig
    asm.movz(14, 0)  # n_up
    asm.movz(15, 0)  # n_down

    asm.mov(6, 19)  # r_plus_1 = G down to 1
    asm.label("_s5_bh_loop")
    asm.sub_imm(7, 6, 1)  # r = r_plus_1 - 1
    asm.ldr_reg_lsl3(3, 11, 7)  # g = idx_buf[r]
    asm.ldr_d_reg_lsl3(0, 12, 3)  # pval[g]
    asm.fmul_d(0, 0, 9)  # pval * G
    asm.ucvtf_d_x(1, 6)  # float(r + 1)
    asm.fdiv_d(0, 0, 1)  # q = pval * G / (r + 1)
    _fmin_d(asm, 8, 8, 0)  # min_q = min(min_q, q)

    _emit_res_addr(asm, 4, 3)
    asm.str_d(8, 4, 40)  # results[g].padj

    asm.fcmp_d(8, 10)
    asm.b_cond("ge", "_s5_bh_next")
    asm.add_imm(13, 13, 1)
    asm.ldr_d(0, 4, 8)  # log2FC
    asm.fcmp_d(0, 11)
    asm.b_cond("lt", "_s5_chk_down")
    asm.add_imm(14, 14, 1)
    asm.b("_s5_bh_next")
    asm.label("_s5_chk_down")
    asm.fcmp_d(0, 12)
    asm.b_cond("gt", "_s5_bh_next")
    asm.add_imm(15, 15, 1)

    asm.label("_s5_bh_next")
    asm.subs_imm(6, 6, 1)
    asm.b_cond("ne", "_s5_bh_loop")

    asm.str(13, 28, OFF_N_SIG)
    asm.str(14, 28, OFF_N_UP)
    asm.str(15, 28, OFF_N_DOWN)

    # ================================================================
    # STAGE 6: Optional argv[2] Binary Output & Stdout Summary
    # ================================================================
    asm.ldr(0, 28, OFF_ARGC)
    asm.cmp_imm(0, 3)
    asm.b_cond("lt", "_s6_print")

    # open(argv[2], O_WRONLY|O_CREAT|O_TRUNC, 0644)
    asm.ldr(1, 28, OFF_ARGV)
    asm.ldr(0, 1, 16)  # argv[2]
    asm.mov_imm64(1, O_WRONLY_CREAT_TRUNC)
    asm.mov_imm64(2, MODE_0644)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "_open_out_ok")
    emit_exit(asm, 7)
    asm.label("_open_out_ok")
    asm.mov(26, 0)  # out_fd (callee-saved)

    # Write loop for G * 48 bytes from results_ptr (x24)
    asm.mov(27, 24)  # cur_ptr
    asm.movz(0, 48)
    asm.mul(25, 19, 0)  # rem_bytes (alpha_ptr no longer needed!)
    asm.label("_write_out_loop")
    asm.cbz(25, "_write_out_done")
    asm.mov(0, 26)
    asm.mov(1, 27)
    asm.mov(2, 25)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b_cond("cc", "_write_chunk_ok")
    emit_exit(asm, 8)
    asm.label("_write_chunk_ok")
    asm.cbz(0, "_write_out_done")
    asm.add(27, 27, 0)
    asm.sub(25, 25, 0)
    asm.b("_write_out_loop")

    asm.label("_write_out_done")
    asm.mov(0, 26)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    # Stdout summary (use callee-saved x26/x27 across _print_* calls!)
    asm.label("_s6_print")
    _emit_print_str(asm, "str_ngenes", b"N_GENES=")
    asm.mov(0, 19)
    asm.bl("_print_u64")
    _emit_print_str(asm, "str_nsamples", b"\nN_SAMPLES=")
    asm.mov(0, 20)
    asm.bl("_print_u64")
    asm.adr(1, "str_nl")
    asm.movz(2, 1)
    asm.bl("_write_str")

    # SIZE_FACTOR_0..M-1
    asm.add_rodata("str_sf_pfx", b"SIZE_FACTOR_", align=4)
    asm.add_rodata("str_eq", b"=", align=4)
    asm.movz(26, 0)
    asm.label("_s6_sf_loop")
    asm.adr(1, "str_sf_pfx")
    asm.movz(2, 12)
    asm.bl("_write_str")
    asm.mov(0, 26)
    asm.bl("_print_u64")
    asm.adr(1, "str_eq")
    asm.movz(2, 1)
    asm.bl("_write_str")
    asm.ldr(3, 28, OFF_SF)
    asm.ldr_d_reg_lsl3(0, 3, 26)
    asm.bl("_print_f64")
    asm.adr(1, "str_nl")
    asm.movz(2, 1)
    asm.bl("_write_str")
    asm.add_imm(26, 26, 1)
    asm.cmp(26, 20)
    asm.b_cond("lt", "_s6_sf_loop")

    _emit_print_str(asm, "str_a0", b"TREND_A0=")
    asm.ldr_d(0, 28, OFF_TREND_A0)
    asm.bl("_print_f64")
    _emit_print_str(asm, "str_a1", b"\nTREND_A1=")
    asm.ldr_d(0, 28, OFF_TREND_A1)
    asm.bl("_print_f64")
    _emit_print_str(asm, "str_pv", b"\nPRIOR_VAR=")
    asm.ldr_d(0, 28, OFF_PRIOR_VAR)
    asm.bl("_print_f64")
    _emit_print_str(asm, "str_nsig", b"\nN_SIG_PADJ05=")
    asm.ldr(0, 28, OFF_N_SIG)
    asm.bl("_print_u64")
    _emit_print_str(asm, "str_nup", b"\nN_UP_LFC1=")
    asm.ldr(0, 28, OFF_N_UP)
    asm.bl("_print_u64")
    _emit_print_str(asm, "str_ndn", b"\nN_DOWN_LFC1=")
    asm.ldr(0, 28, OFF_N_DOWN)
    asm.bl("_print_u64")
    asm.adr(1, "str_nl")
    asm.movz(2, 1)
    asm.bl("_write_str")

    # Top 5 genes by smallest padj (idx_buf[0..min(5,G)-1])
    asm.add_rodata("str_top", b"TOP", align=4)
    asm.add_rodata("str_idx", b"_IDX=", align=4)
    asm.add_rodata("str_lfc", b"_LFC=", align=4)
    asm.add_rodata("str_stat", b"_STAT=", align=4)
    asm.add_rodata("str_padj", b"_PADJ=", align=4)

    asm.movz(26, 0)  # r = 0..4
    asm.movz(27, 5)
    asm.cmp(19, 27)
    asm.b_cond("ge", "_s6_top_loop")
    asm.mov(27, 19)

    asm.label("_s6_top_loop")
    asm.cmp(26, 27)
    asm.b_cond("ge", "_s6_exit")

    # Load g = idx_buf[r] into x25
    asm.ldr(3, 28, OFF_IDX_BUF)
    asm.ldr_reg_lsl3(25, 3, 26)

    # TOP{r}_IDX={g}
    asm.adr(1, "str_top")
    asm.movz(2, 3)
    asm.bl("_write_str")
    asm.mov(0, 26)
    asm.bl("_print_u64")
    asm.adr(1, "str_idx")
    asm.movz(2, 5)
    asm.bl("_write_str")
    asm.mov(0, 25)
    asm.bl("_print_u64")
    asm.adr(1, "str_nl")
    asm.movz(2, 1)
    asm.bl("_write_str")

    # TOP{r}_LFC={lfc}
    asm.adr(1, "str_top")
    asm.movz(2, 3)
    asm.bl("_write_str")
    asm.mov(0, 26)
    asm.bl("_print_u64")
    asm.adr(1, "str_lfc")
    asm.movz(2, 5)
    asm.bl("_write_str")
    _emit_res_addr(asm, 3, 25)
    asm.ldr_d(0, 3, 8)
    asm.bl("_print_f64")
    asm.adr(1, "str_nl")
    asm.movz(2, 1)
    asm.bl("_write_str")

    # TOP{r}_STAT={stat}
    asm.adr(1, "str_top")
    asm.movz(2, 3)
    asm.bl("_write_str")
    asm.mov(0, 26)
    asm.bl("_print_u64")
    asm.adr(1, "str_stat")
    asm.movz(2, 6)
    asm.bl("_write_str")
    _emit_res_addr(asm, 3, 25)
    asm.ldr_d(0, 3, 24)
    asm.bl("_print_f64")
    asm.adr(1, "str_nl")
    asm.movz(2, 1)
    asm.bl("_write_str")

    # TOP{r}_PADJ={padj}
    asm.adr(1, "str_top")
    asm.movz(2, 3)
    asm.bl("_write_str")
    asm.mov(0, 26)
    asm.bl("_print_u64")
    asm.adr(1, "str_padj")
    asm.movz(2, 6)
    asm.bl("_write_str")
    _emit_res_addr(asm, 3, 25)
    asm.ldr_d(0, 3, 40)
    asm.bl("_print_sci_f64")
    asm.adr(1, "str_nl")
    asm.movz(2, 1)
    asm.bl("_write_str")

    asm.add_imm(26, 26, 1)
    asm.b("_s6_top_loop")

    asm.label("_s6_exit")
    emit_exit(asm, 0)

    # ---------------- Subroutines ----------------
    _emit_ln_f64(asm)
    _emit_exp_f64(asm)
    _emit_lgamma_f64(asm)
    _emit_erfc_f64(asm)
    _emit_heapsort_f64(asm)
    _emit_heapsort_idx_by_f64(asm)
    _emit_eval_cr_apl(asm)
    _emit_golden_section(asm)
    _emit_fill_mu_subroutine(asm)
    _emit_write_str_subroutine(asm)
    emit_print_f64_subroutine(asm)
    emit_print_u64_subroutine(asm)
    _emit_print_sci_f64(asm)

    return asm


def build_deseq2_binary(out_path: pathlib.Path) -> dict:
    """Assemble and emit the signed standalone ARM64 Mach-O DESeq2 executable."""
    asm = build_deseq2_asm()
    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="silicon_deseq2")


if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parent.parent
    out = root / "build" / "silicon_deseq2"
    meta = build_deseq2_binary(out)
    print(
        f"Built {meta['binary']}: {meta['total_bytes']} bytes "
        f"({meta['instruction_count']} ARM64 instructions, {meta['rodata_bytes']} B rodata)"
    )
