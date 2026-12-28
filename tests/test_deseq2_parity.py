"""End-to-end numerical parity and input-validation tests for ARM64, C, and Python baselines."""

from __future__ import annotations

import json
import pathlib
import re
import struct
import subprocess
import sys

import numpy as np
import pytest

from baselines.python.bench_pydeseq2 import read_c2sdeq01
from benchmarks.run_benchmarks import measure_package_stack_bytes, validate_results

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "silicon_deseq2"
C_BINARY = REPO_ROOT / "build" / "c_deseq2"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"


def _load_manifest_entries() -> list[dict]:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return data["files"]


def _parse_kv(stdout: str) -> dict[str, str]:
    kv: dict[str, str] = {}
    for line in stdout.splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_]+)\s*(?:=|:|\s)\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$", line)
        if m:
            kv[m.group(1)] = m.group(2)
    return kv


def _pearson(a: np.ndarray, b: np.ndarray, expected_g: int) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    n_fin = int(mask.sum())
    assert n_fin == expected_g, f"Expected {expected_g} finite paired entries, got {n_fin}"
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def _write_c2sdeq01(
    path: pathlib.Path,
    x_mat: np.ndarray,
    k_mat: np.ndarray,
    *,
    magic: bytes = b"C2SDEQ01",
    g_override: int | None = None,
    m_override: int | None = None,
    p_override: int | None = None,
    trailing: bytes = b"",
) -> pathlib.Path:
    g_count = k_mat.shape[0] if g_override is None else g_override
    m_count = x_mat.shape[0] if m_override is None else m_override
    p_count = x_mat.shape[1] if p_override is None else p_override
    payload = (
        struct.pack("<8sQQQ", magic, g_count, m_count, p_count)
        + np.asarray(x_mat, dtype="<f8").tobytes()
        + np.asarray(k_mat, dtype="<u4").tobytes()
        + trailing
    )
    path.write_bytes(payload)
    return path


def _assert_binary_parity(
    exe: pathlib.Path,
    tmp_path: pathlib.Path,
    dataset_name: str,
    expected_g: int,
    label: str,
) -> None:
    assert exe.is_file(), f"Missing binary: {exe}"

    entries = {e["name"]: e for e in _load_manifest_entries()}
    entry = entries[dataset_name]
    assert entry["G"] == expected_g
    assert entry["M"] == 12

    in_path = REPO_ROOT / entry["file"]
    ref_path = REPO_ROOT / entry["ref_npz"]
    out_path = tmp_path / f"{dataset_name}_{label}.bin"

    proc = subprocess.run(
        [str(exe), str(in_path), str(out_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"{exe.name} failed ({proc.returncode}): {proc.stderr}"

    kv = _parse_kv(proc.stdout)
    assert int(kv["N_GENES"]) == expected_g
    assert int(kv["N_SAMPLES"]) == 12

    oracle_sf = entry["pydeseq2_oracle"]["size_factors"]
    assert len(oracle_sf) == 12
    for i, expected_sf in enumerate(oracle_sf):
        key = f"SIZE_FACTOR_{i}"
        assert key in kv, f"Missing {key} in stdout:\n{proc.stdout}"
        actual_sf = float(kv[key])
        assert abs(actual_sf - expected_sf) < 1e-7, (
            f"{dataset_name} {key}: got {actual_sf:.12f}, expected {expected_sf:.12f}"
        )

    assert out_path.is_file(), f"Expected Gx6 FP64 output file at {out_path}"
    raw = np.fromfile(out_path, dtype=np.float64)
    assert raw.size == expected_g * 6, f"Expected {expected_g * 6} FP64 values, got {raw.size}"
    mat = raw.reshape(expected_g, 6)
    validate_results(mat, exe)

    # Column order: baseMean, log2FoldChange, lfcSE, stat, pvalue, padj
    base_mean = mat[:, 0]
    lfc = mat[:, 1]
    lfc_se = mat[:, 2]
    stat = mat[:, 3]
    padj = mat[:, 5]

    ref = np.load(ref_path)
    ref_bm = np.asarray(ref["baseMean"], dtype=np.float64)
    ref_lfc_se = np.asarray(ref["lfcSE"], dtype=np.float64)

    bm_mask = np.isfinite(base_mean) & np.isfinite(ref_bm)
    assert int(bm_mask.sum()) == expected_g
    bm_rel_err = float(np.max(np.abs(base_mean - ref_bm) / np.maximum(np.abs(ref_bm), 1.0)))
    assert bm_rel_err < 1e-6, f"{dataset_name} baseMean max rel error {bm_rel_err:.3e} >= 1e-6"

    r_lfc = _pearson(lfc, ref["log2FoldChange"], expected_g)
    r_lfc_se = _pearson(lfc_se, ref_lfc_se, expected_g)
    r_stat = _pearson(stat, ref["stat"], expected_g)
    assert r_lfc > 0.99999, f"{dataset_name} log2FoldChange Pearson r={r_lfc:.8f} <= 0.99999"
    assert r_lfc_se > 0.999, f"{dataset_name} lfcSE Pearson r={r_lfc_se:.6f} <= 0.999"
    assert float(np.median(np.abs(lfc_se - ref_lfc_se))) < 1e-3
    assert r_stat > 0.9999, f"{dataset_name} Wald stat Pearson r={r_stat:.6f} <= 0.9999"

    sig_impl = np.isfinite(padj) & (padj < 0.05)
    sig_ref = np.isfinite(ref["padj"]) & (ref["padj"] < 0.05)
    inter = int(np.sum(sig_impl & sig_ref))
    union = int(np.sum(sig_impl | sig_ref))
    n_ref = int(np.sum(sig_ref))
    jaccard = inter / union if union else 0.0
    recall = inter / n_ref if n_ref else 0.0
    assert jaccard > 0.99 and recall > 0.999, (
        f"{dataset_name} padj<0.05 DEG overlap too low: "
        f"jaccard={jaccard:.5f}, recall={recall:.5f}, "
        f"{label}={int(sig_impl.sum())}, ref={n_ref}, inter={inter}"
    )


def _make_malformed_cases(tmp_path: pathlib.Path) -> list[tuple[str, pathlib.Path, int, int]]:
    """Return (case_name, path, expected_arm64_rc, expected_c_rc) for invalid C2SDEQ01 inputs."""
    x_ok = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    k_ok = np.array([[10, 12, 50, 55], [20, 18, 22, 19]], dtype=np.uint32)

    cases: list[tuple[str, pathlib.Path, int, int]] = []

    p_short_hdr = tmp_path / "short_hdr.bin"
    p_short_hdr.write_bytes(b"C2SDEQ01" + b"\x00" * 16)
    cases.append(("truncated_header", p_short_hdr, 5, 3))

    p_magic = _write_c2sdeq01(tmp_path / "bad_magic.bin", x_ok, k_ok, magic=b"BADMAGIC")
    cases.append(("bad_magic", p_magic, 4, 3))

    p_g0 = _write_c2sdeq01(
        tmp_path / "g_zero.bin", x_ok, np.zeros((0, 4), dtype=np.uint32), g_override=0
    )
    cases.append(("g_zero", p_g0, 5, 4))

    p_m2 = _write_c2sdeq01(
        tmp_path / "m_two.bin",
        np.array([[1.0, 0.0], [1.0, 1.0]]),
        np.array([[10, 20]], dtype=np.uint32),
    )
    cases.append(("m_lt_3", p_m2, 5, 4))

    p_p3 = _write_c2sdeq01(
        tmp_path / "p_three.bin",
        np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]]),
        k_ok,
    )
    cases.append(("p_ne_2", p_p3, 5, 4))

    p_g_ovf = _write_c2sdeq01(tmp_path / "g_overflow.bin", x_ok, k_ok, g_override=(1 << 55))
    cases.append(("g_ge_2_55", p_g_ovf, 5, 4))

    p_m_ovf = _write_c2sdeq01(tmp_path / "m_overflow.bin", x_ok, k_ok, m_override=(1 << 55))
    cases.append(("m_ge_2_55", p_m_ovf, 5, 4))

    p_trunc = tmp_path / "truncated_payload.bin"
    full = _write_c2sdeq01(tmp_path / "valid_tmp.bin", x_ok, k_ok).read_bytes()
    p_trunc.write_bytes(full[:-1])
    cases.append(("truncated_payload", p_trunc, 5, 6))

    p_trail = _write_c2sdeq01(tmp_path / "trailing_byte.bin", x_ok, k_ok, trailing=b"\x00")
    cases.append(("trailing_byte", p_trail, 5, 6))

    x_bad_int = x_ok.copy()
    x_bad_int[0, 0] = 2.0
    cases.append(("bad_intercept", _write_c2sdeq01(tmp_path / "bad_int.bin", x_bad_int, k_ok), 5, 4))

    x_non_bin = x_ok.copy()
    x_non_bin[2, 1] = 0.5
    cases.append(("non_binary_x1", _write_c2sdeq01(tmp_path / "non_bin.bin", x_non_bin, k_ok), 5, 4))

    x_nan = x_ok.copy()
    x_nan[1, 1] = float("nan")
    cases.append(("nan_design", _write_c2sdeq01(tmp_path / "nan_x.bin", x_nan, k_ok), 5, 4))

    x_all0 = np.array([[1.0, 0.0]] * 4)
    cases.append(("single_group_0", _write_c2sdeq01(tmp_path / "all0.bin", x_all0, k_ok), 5, 4))

    x_all1 = np.array([[1.0, 1.0]] * 4)
    cases.append(("single_group_1", _write_c2sdeq01(tmp_path / "all1.bin", x_all1, k_ok), 5, 4))

    return cases


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires macOS Apple Silicon (XNU ARM64 binary)")
@pytest.mark.parametrize(
    "dataset_name,expected_g",
    [
        ("gse233370_soybean_scn", 44414),
        ("gse232828_tomato_rkn", 33890),
    ],
)
def test_deseq2_parity_on_published_transcriptomes(
    tmp_path: pathlib.Path,
    dataset_name: str,
    expected_g: int,
) -> None:
    _assert_binary_parity(BINARY, tmp_path, dataset_name, expected_g, "silicon")


@pytest.mark.parametrize(
    "dataset_name,expected_g",
    [
        ("gse233370_soybean_scn", 44414),
        ("gse232828_tomato_rkn", 33890),
    ],
)
def test_c_baseline_parity_on_published_transcriptomes(
    tmp_path: pathlib.Path,
    dataset_name: str,
    expected_g: int,
) -> None:
    _assert_binary_parity(C_BINARY, tmp_path, dataset_name, expected_g, "c_o3")


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires macOS Apple Silicon (XNU ARM64 binary)")
def test_cli_error_handling(tmp_path: pathlib.Path) -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"

    no_args = subprocess.run([str(BINARY)], capture_output=True, text=True, timeout=10)
    assert no_args.returncode == 1, f"Expected exit 1 with no args, got {no_args.returncode}"

    missing = tmp_path / "does_not_exist.bin"
    bad_file = subprocess.run([str(BINARY), str(missing)], capture_output=True, text=True, timeout=10)
    assert bad_file.returncode == 2, f"Expected exit 2 for missing file, got {bad_file.returncode}"

    for case_name, path, expected_arm64_rc, _expected_c_rc in _make_malformed_cases(tmp_path):
        proc = subprocess.run([str(BINARY), str(path)], capture_output=True, text=True, timeout=10)
        assert proc.returncode == expected_arm64_rc, (
            f"ARM64 {case_name}: expected exit {expected_arm64_rc}, got {proc.returncode}"
        )

    valid_in = _write_c2sdeq01(
        tmp_path / "valid_for_out_err.bin",
        np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]]),
        np.array([[10, 12, 50, 55], [20, 18, 22, 19]], dtype=np.uint32),
    )
    bad_out = tmp_path / "no_such_dir" / "out.bin"
    out_err = subprocess.run([str(BINARY), str(valid_in), str(bad_out)], capture_output=True, text=True)
    assert out_err.returncode == 7, f"Expected exit 7 for unwritable output, got {out_err.returncode}"


def test_c_baseline_input_validation(tmp_path: pathlib.Path) -> None:
    assert C_BINARY.is_file(), f"Missing C binary: {C_BINARY}"

    no_args = subprocess.run([str(C_BINARY)], capture_output=True, text=True, timeout=10)
    assert no_args.returncode == 1

    too_many = subprocess.run([str(C_BINARY), "a", "b", "c"], capture_output=True, text=True, timeout=10)
    assert too_many.returncode == 1

    missing = tmp_path / "does_not_exist.bin"
    bad_file = subprocess.run([str(C_BINARY), str(missing)], capture_output=True, text=True, timeout=10)
    assert bad_file.returncode == 2

    for case_name, path, _expected_arm64_rc, expected_c_rc in _make_malformed_cases(tmp_path):
        proc = subprocess.run([str(C_BINARY), str(path)], capture_output=True, text=True, timeout=10)
        assert proc.returncode == expected_c_rc, (
            f"C {case_name}: expected exit {expected_c_rc}, got {proc.returncode} ({proc.stderr})"
        )

    valid_in = _write_c2sdeq01(
        tmp_path / "valid_c_out_err.bin",
        np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]]),
        np.array([[10, 12, 50, 55], [20, 18, 22, 19]], dtype=np.uint32),
    )
    bad_out = tmp_path / "no_such_dir" / "out.bin"
    out_err = subprocess.run([str(C_BINARY), str(valid_in), str(bad_out)], capture_output=True, text=True)
    assert out_err.returncode == 8


def test_c_baseline_top5_underflow_tiebreak(tmp_path: pathlib.Path) -> None:
    """When multiple genes have |stat| > 38.18 (erfc -> 0.0), TOP0..4 must rank by descending |stat|."""
    assert C_BINARY.is_file(), f"Missing C binary: {C_BINARY}"

    x_mat = np.array([[1.0, 0.0]] * 6 + [[1.0, 1.0]] * 6, dtype=np.float64)
    # Put smaller-|stat| underflow gene at row 0 and larger-|stat| gene at row 1 (both erfc -> 0.0)
    rows = [
        [10, 10, 10, 10, 10, 10, 500000, 500010, 499990, 500005, 499995, 500000],  # row 0: |stat| ~ 83.8
        [100, 102, 98, 101, 99, 100, 8000, 8050, 7950, 8020, 7980, 8000],  # row 1: |stat| ~ 105.8
    ]
    for _ in range(30):
        rows.append([1000, 1010, 990, 1005, 995, 1000, 1002, 998, 1005, 995, 1001, 999])
    k_mat = np.array(rows, dtype=np.uint32)

    in_path = _write_c2sdeq01(tmp_path / "extreme_deg.bin", x_mat, k_mat)
    out_path = tmp_path / "extreme_deg_out.bin"
    proc = subprocess.run([str(C_BINARY), str(in_path), str(out_path)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    mat = np.fromfile(out_path, dtype=np.float64).reshape(len(rows), 6)
    assert mat[0, 4] == 0.0 and mat[1, 4] == 0.0, "Expected erfc underflow to 0.0 on rows 0 and 1"
    assert abs(mat[1, 3]) > abs(mat[0, 3]) > 38.18

    kv = _parse_kv(proc.stdout)
    assert int(kv["TOP0_IDX"]) == 1, f"Expected row 1 as TOP0 by |stat|, got {kv['TOP0_IDX']}"
    assert int(kv["TOP1_IDX"]) == 0, f"Expected row 0 as TOP1 by |stat|, got {kv['TOP1_IDX']}"


def test_python_reader_input_validation(tmp_path: pathlib.Path) -> None:
    x_ok = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    k_ok = np.array([[10, 12, 50, 55], [20, 18, 22, 19]], dtype=np.uint32)
    valid_path = _write_c2sdeq01(tmp_path / "valid.bin", x_ok, k_ok)
    x_out, k_out = read_c2sdeq01(valid_path)
    assert np.array_equal(x_out, x_ok)
    assert np.array_equal(k_out, k_ok)

    for case_name, path, _arm_rc, _c_rc in _make_malformed_cases(tmp_path):
        with pytest.raises(ValueError, match=r".+"):
            read_c2sdeq01(path)
        assert case_name  # keep case_name in traceback on failure


def test_benchmark_package_stack_telemetry() -> None:
    stats = measure_package_stack_bytes(["numpy", "pytest"])
    assert stats["stack_bytes"] > 0
    assert stats["site_packages_bytes"] >= stats["stack_bytes"], (
        f"site_packages_bytes ({stats['site_packages_bytes']}) must cover stack ({stats['stack_bytes']})"
    )
