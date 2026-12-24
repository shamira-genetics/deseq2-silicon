"""End-to-end benchmark & accuracy harness for deseq2-silicon."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
DATA_DIR = ROOT / "data"
OUT_JSON = ROOT / "benchmarks" / "results_apple_m5.json"

SILICON_BIN = BUILD_DIR / "silicon_deseq2"
C_BIN = BUILD_DIR / "c_deseq2"
PY_SCRIPT = ROOT / "baselines" / "python" / "bench_pydeseq2.py"

PYDESEQ2_STACK_PKGS = [
    "pydeseq2",
    "anndata",
    "scipy",
    "pandas",
    "numpy",
    "h5py",
    "scikit-learn",
    "formulaic",
    "statsmodels",
]

WORKLOADS = [
    {
        "id": "gse233370_soybean_scn",
        "label": "Soybean SCN (GSE233370)",
        "citation": "Sultana et al. 2024, MPMI (PMID 39392447)",
        "bin": DATA_DIR / "gse233370_soybean_scn.bin",
        "genes": DATA_DIR / "gse233370_genes.txt",
        "ref_npz": DATA_DIR / "gse233370_soybean_scn_pydeseq2_ref.npz",
    },
    {
        "id": "gse232828_tomato_rkn",
        "label": "Tomato RKN (GSE232828)",
        "citation": "Ozdemir et al. 2024, Horticulture Research 11:uhae206 (PMC11403207)",
        "bin": DATA_DIR / "gse232828_tomato_rkn.bin",
        "genes": DATA_DIR / "gse232828_genes.txt",
        "ref_npz": DATA_DIR / "gse232828_tomato_rkn_pydeseq2_ref.npz",
    },
]

MAX_RSS_RE = re.compile(r"(\d+)\s+maximum resident set size")


def parse_kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def sysctl_value(key: str) -> str:
    try:
        proc = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True)
        return proc.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def dir_size_bytes(path: Path) -> int:
    total = 0
    seen: set[tuple[int, int]] = set()
    if not path.exists():
        return 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                st = fpath.stat()
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen:
                continue
            seen.add(key)
            total += st.st_size
    return total


def measure_package_stack_bytes(pkg_names: list[str]) -> dict[str, Any]:
    per_pkg_bytes: dict[str, int] = {}
    seen_inodes: set[tuple[int, int]] = set()
    total_bytes = 0
    missing: list[str] = []

    for pkg in pkg_names:
        try:
            dist = importlib.metadata.distribution(pkg)
        except importlib.metadata.PackageNotFoundError:
            missing.append(pkg)
            continue
        pkg_bytes = 0
        files = dist.files or []
        for rel in files:
            try:
                fpath = Path(dist.locate_file(rel))
                if not fpath.is_file():
                    continue
                st = fpath.stat()
            except OSError:
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen_inodes:
                continue
            seen_inodes.add(key)
            pkg_bytes += st.st_size
        per_pkg_bytes[pkg] = pkg_bytes
        total_bytes += pkg_bytes

    site_dir = Path(sysconfig.get_paths()["purelib"])
    site_bytes = dir_size_bytes(site_dir)

    return {
        "packages_bytes": per_pkg_bytes,
        "packages_mib": {k: round(v / (1024 * 1024), 3) for k, v in per_pkg_bytes.items()},
        "missing_packages": missing,
        "stack_bytes": total_bytes,
        "stack_mib": round(total_bytes / (1024 * 1024), 3),
        "site_packages_bytes": site_bytes,
        "site_packages_mib": round(site_bytes / (1024 * 1024), 3),
    }


def run_timed_cmd(cmd: list[str]) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    m = MAX_RSS_RE.search(proc.stderr)
    rss_bytes = int(m.group(1)) if m else 0
    return {
        "wall_ms": elapsed_ms,
        "rss_bytes": rss_bytes,
        "rss_mib": rss_bytes / (1024 * 1024),
        "kv": parse_kv(proc.stdout),
    }


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if np.sum(mask) < 2:
        return float("nan")
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def evaluate_binary_accuracy(
    exe: Path,
    bin_path: Path,
    ref_npz: Path,
    genes_path: Path,
) -> dict[str, Any]:
    ref = np.load(ref_npz)
    ref_sf = np.asarray(ref["size_factors"], dtype=np.float64)
    ref_lfc = np.asarray(ref["log2FoldChange"], dtype=np.float64)
    ref_lfcse = np.asarray(ref["lfcSE"], dtype=np.float64)
    ref_stat = np.asarray(ref["stat"], dtype=np.float64)
    ref_pval = np.asarray(ref["pvalue"], dtype=np.float64)
    ref_padj = np.asarray(ref["padj"], dtype=np.float64)
    ref_trend = np.asarray(ref["trend_coeffs"], dtype=np.float64)
    ref_prior = float(np.asarray(ref["prior_disp_var"]).ravel()[0])
    gene_names = genes_path.read_text(encoding="utf-8").splitlines()

    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".bin", prefix="deseq2_acc_")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        proc = subprocess.run([str(exe), str(bin_path), str(tmp_path)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Accuracy run failed for {exe} on {bin_path} (rc={proc.returncode}):\n{proc.stderr}"
            )
        kv = parse_kv(proc.stdout)
        mat = np.fromfile(tmp_path, dtype=np.float64)
        g_count = ref_lfc.shape[0]
        if mat.size != g_count * 6:
            raise ValueError(f"Expected {g_count * 6} FP64 values from {exe}, got {mat.size}")
        mat = mat.reshape(g_count, 6)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    lfc = mat[:, 1]
    lfc_se = mat[:, 2]
    stat = mat[:, 3]
    pval = mat[:, 4]
    padj = mat[:, 5]

    sf = np.array([float(kv[f"SIZE_FACTOR_{j}"]) for j in range(ref_sf.shape[0])], dtype=np.float64)
    sf_max_abs_diff = float(np.max(np.abs(sf - ref_sf)))

    lfc_mask = np.isfinite(lfc) & np.isfinite(ref_lfc)
    lfcse_mask = np.isfinite(lfc_se) & np.isfinite(ref_lfcse)
    stat_mask = np.isfinite(stat) & np.isfinite(ref_stat)
    pval_mask = np.isfinite(pval) & np.isfinite(ref_pval)
    padj_mask = np.isfinite(padj) & np.isfinite(ref_padj)

    sig_impl = np.isfinite(padj) & (padj < 0.05)
    sig_ref = np.isfinite(ref_padj) & (ref_padj < 0.05)
    inter = int(np.sum(sig_impl & sig_ref))
    union = int(np.sum(sig_impl | sig_ref))
    n_impl = int(np.sum(sig_impl))
    n_ref = int(np.sum(sig_ref))

    top5: list[dict[str, Any]] = []
    valid_idx = np.flatnonzero(np.isfinite(stat))
    if valid_idx.size > 0:
        order = valid_idx[np.argsort(-np.abs(stat[valid_idx]))[:5]]
        for idx in order:
            i = int(idx)
            top5.append(
                {
                    "idx": i,
                    "gene": gene_names[i] if i < len(gene_names) else f"G{i}",
                    "baseMean": float(mat[i, 0]),
                    "log2FC": float(lfc[i]),
                    "lfcSE": float(lfc_se[i]),
                    "stat": float(stat[i]),
                    "padj": float(padj[i]),
                }
            )

    return {
        "n_genes": g_count,
        "n_samples": int(ref_sf.shape[0]),
        "sf_max_abs_diff": sf_max_abs_diff,
        "trend_a0": float(kv.get("TREND_A0", "nan")),
        "trend_a1": float(kv.get("TREND_A1", "nan")),
        "ref_trend_a0": float(ref_trend[0]),
        "ref_trend_a1": float(ref_trend[1]),
        "prior_var": float(kv.get("PRIOR_VAR", "nan")),
        "ref_prior_var": ref_prior,
        "lfc_pearson_r": pearson_r(lfc, ref_lfc),
        "lfc_median_abs_diff": float(np.median(np.abs(lfc[lfc_mask] - ref_lfc[lfc_mask]))),
        "lfc_max_abs_diff": float(np.max(np.abs(lfc[lfc_mask] - ref_lfc[lfc_mask]))),
        "lfcse_max_abs_diff": float(np.max(np.abs(lfc_se[lfcse_mask] - ref_lfcse[lfcse_mask]))),
        "stat_pearson_r": pearson_r(stat, ref_stat),
        "stat_median_abs_diff": float(np.median(np.abs(stat[stat_mask] - ref_stat[stat_mask]))),
        "stat_max_abs_diff": float(np.max(np.abs(stat[stat_mask] - ref_stat[stat_mask]))),
        "pvalue_max_abs_diff": float(np.max(np.abs(pval[pval_mask] - ref_pval[pval_mask]))),
        "padj_max_abs_diff": float(np.max(np.abs(padj[padj_mask] - ref_padj[padj_mask]))),
        "n_sig_padj05": n_impl,
        "ref_n_sig_padj05": n_ref,
        "deg_overlap": inter,
        "deg_union": union,
        "deg_jaccard_padj05": float(inter / union) if union > 0 else float("nan"),
        "deg_f1_padj05": float(2 * inter / (n_impl + n_ref)) if (n_impl + n_ref) > 0 else float("nan"),
        "n_up_lfc1": int(np.sum(sig_impl & (lfc > 1.0))),
        "n_down_lfc1": int(np.sum(sig_impl & (lfc < -1.0))),
        "top5": top5,
    }


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    times = [r["wall_ms"] for r in runs]
    rss_vals = [r["rss_mib"] for r in runs]
    return {
        "n_runs": len(runs),
        "runs_ms": [round(t, 3) for t in times],
        "median_ms": round(float(statistics.median(times)), 3),
        "min_ms": round(float(min(times)), 3),
        "max_ms": round(float(max(times)), 3),
        "peak_rss_mib": round(float(statistics.median(rss_vals)), 3),
        "max_rss_mib": round(float(max(rss_vals)), 3),
    }


def main() -> int:
    for required in (SILICON_BIN, C_BIN, PY_SCRIPT):
        if not required.exists():
            print(f"Missing required artifact: {required}", file=sys.stderr)
            return 1

    pydeseq2_ver = "unknown"
    try:
        pydeseq2_ver = importlib.metadata.version("pydeseq2")
    except importlib.metadata.PackageNotFoundError:
        pass

    clang_ver = "unknown"
    try:
        clang_proc = subprocess.run(["clang", "--version"], capture_output=True, text=True, check=True)
        clang_ver = clang_proc.stdout.splitlines()[0].strip()
    except (OSError, subprocess.CalledProcessError):
        pass

    mem_raw = sysctl_value("hw.memsize")
    mem_gb = round(int(mem_raw) / (1024**3), 1) if mem_raw.isdigit() else None

    silicon_bytes = SILICON_BIN.stat().st_size
    c_bytes = C_BIN.stat().st_size
    py_footprint = measure_package_stack_bytes(PYDESEQ2_STACK_PKGS)

    results: dict[str, Any] = {
        "machine": {
            "cpu": sysctl_value("machdep.cpu.brand_string"),
            "ncpu": int(sysctl_value("hw.ncpu")) if sysctl_value("hw.ncpu").isdigit() else None,
            "memory_gb": mem_gb,
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "pydeseq2_version": pydeseq2_ver,
            "clang_version": clang_ver,
        },
        "footprints": {
            "raw_arm64_bytes": silicon_bytes,
            "raw_arm64_kib": round(silicon_bytes / 1024.0, 3),
            "c_o3_bytes": c_bytes,
            "c_o3_kib": round(c_bytes / 1024.0, 3),
            "pydeseq2_stack": py_footprint,
        },
        "workloads": {},
    }

    impl_specs = [
        ("raw_arm64", lambda b: [str(SILICON_BIN), str(b)], 7),
        ("c_o3", lambda b: [str(C_BIN), str(b)], 7),
        ("pydeseq2_8cpu", lambda b: [sys.executable, str(PY_SCRIPT), str(b), "8"], 2),
        ("pydeseq2_1cpu", lambda b: [sys.executable, str(PY_SCRIPT), str(b), "1"], 1),
    ]

    for wl in WORKLOADS:
        wid = wl["id"]
        bin_path = wl["bin"]
        ref_npz = wl["ref_npz"]
        genes_path = wl["genes"]
        ref = np.load(ref_npz)
        n_genes = int(ref["log2FoldChange"].shape[0])
        n_samples = int(ref["size_factors"].shape[0])

        print(f"\n=== Benchmarking {wl['label']} ({n_genes:,} genes x {n_samples} libraries) ===")
        wl_entry: dict[str, Any] = {
            "label": wl["label"],
            "citation": wl["citation"],
            "n_genes": n_genes,
            "n_samples": n_samples,
            "implementations": {},
            "accuracy": {},
            "speedups": {},
        }

        for impl_name, cmd_fn, n_runs in impl_specs:
            # Warmup run for native binaries to avoid cold page-cache distortion.
            if impl_name in ("raw_arm64", "c_o3"):
                run_timed_cmd(cmd_fn(bin_path))
            runs = [run_timed_cmd(cmd_fn(bin_path)) for _ in range(n_runs)]
            summary = summarize_runs(runs)
            wl_entry["implementations"][impl_name] = summary
            print(
                f"  {impl_name:14s}: median={summary['median_ms']:9.2f} ms  "
                f"rss={summary['peak_rss_mib']:7.2f} MiB  runs={summary['runs_ms']}"
            )

        raw_ms = wl_entry["implementations"]["raw_arm64"]["median_ms"]
        for other in ("c_o3", "pydeseq2_8cpu", "pydeseq2_1cpu"):
            other_ms = wl_entry["implementations"][other]["median_ms"]
            wl_entry["speedups"][f"raw_arm64_vs_{other}"] = round(other_ms / raw_ms, 2)

        print("  Evaluating accuracy vs PyDESeq2 reference...")
        for acc_name, exe in (("raw_arm64", SILICON_BIN), ("c_o3", C_BIN)):
            acc = evaluate_binary_accuracy(exe, bin_path, ref_npz, genes_path)
            wl_entry["accuracy"][acc_name] = acc
            print(
                f"  {acc_name:10s} acc: sf_diff={acc['sf_max_abs_diff']:.2e}  "
                f"lfc_r={acc['lfc_pearson_r']:.6f}  stat_r={acc['stat_pearson_r']:.6f}  "
                f"jaccard={acc['deg_jaccard_padj05']:.5f}  "
                f"sig={acc['n_sig_padj05']}/{acc['ref_n_sig_padj05']}"
            )

        results["workloads"][wid] = wl_entry

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_JSON.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
