"""PyDESeq2 baseline runner reading C2SDEQ01 binary format."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = b"C2SDEQ01"
MAX_DIM = 1 << 55


def read_c2sdeq01(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read and validate (X, K) from a C2SDEQ01 binary file."""
    file_size = path.stat().st_size
    if file_size < 32:
        raise ValueError(f"Truncated header in {path} ({file_size} bytes)")
    with path.open("rb") as fh:
        hdr = fh.read(32)
        if len(hdr) != 32:
            raise ValueError(f"Truncated header in {path}")
        magic, g_count, m_count, p_count = struct.unpack("<8sQQQ", hdr)
        if magic != MAGIC:
            raise ValueError(f"Unexpected magic {magic!r} in {path}")
        if g_count < 1 or m_count < 3 or p_count != 2 or g_count >= MAX_DIM or m_count >= MAX_DIM:
            raise ValueError(
                f"Unsupported dimensions G={g_count}, M={m_count}, P={p_count} in {path}"
            )
        expected_size = 32 + 16 * m_count + 4 * g_count * m_count
        if file_size != expected_size:
            raise ValueError(
                f"File size mismatch in {path}: got {file_size} bytes, expected {expected_size}"
            )
        x_mat = np.fromfile(fh, dtype="<f8", count=m_count * p_count).reshape(m_count, p_count)
        k_mat = np.fromfile(fh, dtype="<u4", count=g_count * m_count).reshape(g_count, m_count)

    if not np.all(x_mat[:, 0] == 1.0):
        raise ValueError(f"Design intercept column must be identically 1.0 in {path}")
    x1 = x_mat[:, 1]
    if not np.all((x1 == 0.0) | (x1 == 1.0)):
        raise ValueError(f"Design condition column must contain only 0.0 or 1.0 in {path}")
    n0 = int(np.sum(x1 == 0.0))
    n1 = int(np.sum(x1 == 1.0))
    if n0 == 0 or n1 == 0:
        raise ValueError(f"Both design groups must have at least one sample in {path}")
    return x_mat, k_mat


def main() -> int:
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        print(f"Usage: {sys.argv[0]} <input.bin> [n_cpus]", file=sys.stderr)
        return 1

    import pandas as pd
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    input_path = Path(sys.argv[1])
    n_cpus = int(sys.argv[2]) if len(sys.argv) == 3 else 1

    x_mat, k_mat = read_c2sdeq01(input_path)
    g_count, m_count = k_mat.shape

    sample_ids = [f"S{j}" for j in range(m_count)]
    gene_ids = [f"G{g}" for g in range(g_count)]
    counts_df = pd.DataFrame(k_mat.T.astype(np.int64), index=sample_ids, columns=gene_ids)
    metadata = pd.DataFrame(
        {"condition": [f"c{int(round(v))}" for v in x_mat[:, 1]]},
        index=sample_ids,
    )

    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata,
        design="~condition",
        refit_cooks=False,
        n_cpus=n_cpus,
        quiet=True,
    )
    dds.deseq2()

    ds = DeseqStats(
        dds,
        contrast=["condition", "c1", "c0"],
        cooks_filter=False,
        independent_filter=False,
        n_cpus=n_cpus,
        quiet=True,
    )
    ds.summary()
    res = ds.results_df

    sf = np.asarray(dds.obs["size_factors"], dtype=np.float64)
    trend_raw = dds.uns["trend_coeffs"]
    if isinstance(trend_raw, dict):
        trend = np.array([float(trend_raw["a0"]), float(trend_raw["a1"])], dtype=np.float64)
    else:
        trend = np.asarray(trend_raw, dtype=np.float64).ravel()
    prior_var = float(np.asarray(dds.uns["prior_disp_var"]).ravel()[0])

    lfc = res["log2FoldChange"].to_numpy(dtype=np.float64)
    stat = res["stat"].to_numpy(dtype=np.float64)
    padj = res["padj"].to_numpy(dtype=np.float64)

    sig_mask = np.isfinite(padj) & (padj < 0.05)
    n_sig = int(np.sum(sig_mask))
    n_up = int(np.sum(sig_mask & (lfc >= 1.0)))
    n_down = int(np.sum(sig_mask & (lfc <= -1.0)))

    print(f"N_GENES={g_count}")
    print(f"N_SAMPLES={m_count}")
    for j in range(m_count):
        print(f"SIZE_FACTOR_{j}={sf[j]:.12f}")
    print(f"TREND_A0={trend[0]:.12f}")
    print(f"TREND_A1={trend[1]:.12f}")
    print(f"PRIOR_VAR={prior_var:.12f}")
    print(f"N_SIG_PADJ05={n_sig}")
    print(f"N_UP_LFC1={n_up}")
    print(f"N_DOWN_LFC1={n_down}")

    valid_idx = np.flatnonzero(np.isfinite(stat))
    if valid_idx.size > 0:
        order = valid_idx[np.argsort(-np.abs(stat[valid_idx]))[:5]]
        for rank, idx in enumerate(order):
            print(f"TOP{rank}_IDX={int(idx)}")
            print(f"TOP{rank}_LFC={lfc[idx]:.9f}")
            print(f"TOP{rank}_STAT={stat[idx]:.9f}")
            print(f"TOP{rank}_PADJ={padj[idx]:.6e}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
