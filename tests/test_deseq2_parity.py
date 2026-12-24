"""End-to-end numerical parity tests for build/silicon_deseq2 against PyDESeq2 references."""

from __future__ import annotations

import json
import pathlib
import re
import subprocess

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "build" / "silicon_deseq2"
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
    assert BINARY.is_file(), f"Missing binary: {BINARY}"

    entries = {e["name"]: e for e in _load_manifest_entries()}
    entry = entries[dataset_name]
    assert entry["G"] == expected_g
    assert entry["M"] == 12

    in_path = REPO_ROOT / entry["file"]
    ref_path = REPO_ROOT / entry["ref_npz"]
    out_path = tmp_path / f"{dataset_name}_silicon.bin"

    proc = subprocess.run(
        [str(BINARY), str(in_path), str(out_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"silicon_deseq2 failed ({proc.returncode}): {proc.stderr}"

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

    sig_si = np.isfinite(padj) & (padj < 0.05)
    sig_ref = np.isfinite(ref["padj"]) & (ref["padj"] < 0.05)
    inter = int(np.sum(sig_si & sig_ref))
    union = int(np.sum(sig_si | sig_ref))
    n_ref = int(np.sum(sig_ref))
    jaccard = inter / union if union else 0.0
    recall = inter / n_ref if n_ref else 0.0
    assert jaccard > 0.99 and recall > 0.999, (
        f"{dataset_name} padj<0.05 DEG overlap too low: "
        f"jaccard={jaccard:.5f}, recall={recall:.5f}, "
        f"silicon={int(sig_si.sum())}, ref={n_ref}, inter={inter}"
    )


def test_cli_error_handling(tmp_path: pathlib.Path) -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"

    no_args = subprocess.run([str(BINARY)], capture_output=True, text=True, timeout=10)
    assert no_args.returncode == 1, f"Expected exit 1 with no args, got {no_args.returncode}"

    missing = tmp_path / "does_not_exist.bin"
    bad_file = subprocess.run([str(BINARY), str(missing)], capture_output=True, text=True, timeout=10)
    assert bad_file.returncode == 2, f"Expected exit 2 for missing file, got {bad_file.returncode}"
