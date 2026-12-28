"""End-to-end benchmark & accuracy harness for deseq2-silicon."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import site
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / "build"
DATA_DIR = ROOT / "data"
OUT_JSON = BUILD_DIR / "results_local.json"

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


def verify_inputs() -> dict[str, Any]:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    entries = {entry["name"]: entry for entry in manifest["files"]}
    if len(entries) != len(manifest["files"]) or entries.keys() != {wl["id"] for wl in WORKLOADS}:
        raise ValueError("Expected one manifest entry per benchmark workload")
    for wl in WORKLOADS:
        entry = entries[wl["id"]]
        for key, field in (("bin", "file"), ("genes", "genes_file"), ("ref_npz", "ref_npz")):
            path = wl[key]
            if path != ROOT / entry[field]:
                raise ValueError(f"Manifest path mismatch for {path}")
            expected = entry["sha256" if field == "file" else field + "_sha256"]
            raw = path.read_bytes()
            if field == "file" and len(raw) != entry["size_bytes"]:
                raise ValueError(f"Size mismatch for {path}: {len(raw)} != {entry['size_bytes']}")
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {path}")
            print(f"OK: {entry[field]} ({len(raw)} bytes, SHA-256 verified)")
    return manifest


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


def dirs_size_bytes(paths: Iterable[Path]) -> int:
    total = 0
    seen: set[tuple[int, int]] = set()
    resolved_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    for p in paths:
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp.is_dir() and rp not in seen_dirs:
            seen_dirs.add(rp)
            resolved_dirs.append(rp)

    for path in resolved_dirs:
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


def dir_size_bytes(path: Path) -> int:
    return dirs_size_bytes([path])


def measure_package_stack_bytes(pkg_names: list[str]) -> dict[str, Any]:
    per_pkg_bytes: dict[str, int] = {}
    seen_inodes: set[tuple[int, int]] = set()
    total_bytes = 0
    missing: list[str] = []
    site_candidates: list[Path] = []

    sys_paths = sysconfig.get_paths()
    for key in ("purelib", "platlib"):
        val = sys_paths.get(key)
        if val:
            site_candidates.append(Path(val))
    if hasattr(site, "getsitepackages"):
        for sp in site.getsitepackages():
            site_candidates.append(Path(sp))

    for pkg in pkg_names:
        try:
            dist = importlib.metadata.distribution(pkg)
        except importlib.metadata.PackageNotFoundError:
            missing.append(pkg)
            continue
        try:
            dist_root = Path(dist.locate_file(""))
            if dist_root.is_dir():
                site_candidates.append(dist_root)
        except OSError:
            pass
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

    site_bytes = dirs_size_bytes(site_candidates)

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
    if not m:
        raise RuntimeError("Missing maximum resident set size in /usr/bin/time -l output")
    rss_bytes = int(m.group(1))
    return {
        "wall_ms": elapsed_ms,
        "rss_bytes": rss_bytes,
        "rss_mib": rss_bytes / (1024 * 1024),
        "kv": parse_kv(proc.stdout),
    }


def validate_results(mat: np.ndarray, source: Path) -> None:
    if mat.ndim != 2 or mat.shape[1] != 6:
        raise ValueError(f"{source}: expected six result columns")
    if not np.isfinite(mat).all():
        raise ValueError(f"{source}: expected finite values for every filtered gene")
    if (mat[:, 0] <= 0).any() or (mat[:, 2] <= 0).any():
        raise ValueError(f"{source}: expected positive base means and standard errors")
    if not np.allclose(mat[:, 3], mat[:, 1] / mat[:, 2], rtol=1e-12, atol=1e-14):
        raise ValueError(f"{source}: Wald statistics disagree with fold changes and standard errors")
    if ((mat[:, 4:] < 0) | (mat[:, 4:] > 1)).any():
        raise ValueError(f"{source}: probability outside [0, 1]")
    p = mat[:, 4]
    order = np.argsort(p)
    ranked = p[order] * p.size / np.arange(1, p.size + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    if not np.allclose(mat[order, 5], adjusted, rtol=1e-12, atol=0):
        raise ValueError(f"{source}: adjusted probabilities disagree with Benjamini-Hochberg")


def evaluate_binary_accuracy(
    exe: Path,
    bin_path: Path,
    ref_npz: Path,
    genes_path: Path,
) -> dict[str, Any]:
    columns = ("baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj")
    with np.load(ref_npz) as ref:
        ref_sf = np.asarray(ref["size_factors"], dtype=np.float64)
        oracle = np.column_stack([ref[key] for key in columns])
        ref_trend = np.asarray(ref["trend_coeffs"], dtype=np.float64)
        ref_prior = float(np.asarray(ref["prior_disp_var"]).ravel()[0])
    validate_results(oracle, ref_npz)
    _, ref_lfc, ref_lfcse, ref_stat, ref_pval, ref_padj = oracle.T
    g_count = len(oracle)
    gene_names = genes_path.read_text(encoding="utf-8").splitlines()
    if len(gene_names) != g_count or len(set(gene_names)) != g_count or not all(gene_names):
        raise ValueError(f"{genes_path}: expected {g_count} distinct, nonempty gene identifiers")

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
        if tmp_path.stat().st_size != oracle.nbytes:
            raise ValueError(f"{exe}: expected exactly {oracle.nbytes} result bytes")
        mat = np.fromfile(tmp_path, dtype=np.float64)
        if int(kv["N_GENES"]) != g_count or int(kv["N_SAMPLES"]) != ref_sf.size:
            raise ValueError(f"{exe}: reported dimensions disagree with {ref_npz}")
        mat = mat.reshape(g_count, 6)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    validate_results(mat, exe)
    lfc = mat[:, 1]
    lfc_se = mat[:, 2]
    stat = mat[:, 3]
    pval = mat[:, 4]
    padj = mat[:, 5]

    sf = np.array([float(kv[f"SIZE_FACTOR_{j}"]) for j in range(ref_sf.shape[0])], dtype=np.float64)
    sf_max_abs_diff = float(np.max(np.abs(sf - ref_sf)))

    sig_impl = padj < 0.05
    sig_ref = ref_padj < 0.05
    inter = int(np.sum(sig_impl & sig_ref))
    union = int(np.sum(sig_impl | sig_ref))
    n_impl = int(np.sum(sig_impl))
    n_ref = int(np.sum(sig_ref))
    n_up = int(np.sum(sig_impl & (lfc >= 1.0)))
    n_down = int(np.sum(sig_impl & (lfc <= -1.0)))
    reported = tuple(int(kv[key]) for key in ("N_SIG_PADJ05", "N_UP_LFC1", "N_DOWN_LFC1"))
    if reported != (n_impl, n_up, n_down):
        raise ValueError(f"{exe}: stdout counts disagree with binary results")

    top5: list[dict[str, Any]] = []
    order = np.argsort(-np.abs(stat))[:5]
    for idx in order:
        i = int(idx)
        top5.append(
            {
                "idx": i,
                "gene": gene_names[i],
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
        "trend_a0": float(kv["TREND_A0"]),
        "trend_a1": float(kv["TREND_A1"]),
        "ref_trend_a0": float(ref_trend[0]),
        "ref_trend_a1": float(ref_trend[1]),
        "prior_var": float(kv["PRIOR_VAR"]),
        "ref_prior_var": ref_prior,
        "lfc_pearson_r": float(np.corrcoef(lfc, ref_lfc)[0, 1]),
        "lfc_median_abs_diff": float(np.median(np.abs(lfc - ref_lfc))),
        "lfc_max_abs_diff": float(np.max(np.abs(lfc - ref_lfc))),
        "lfcse_max_abs_diff": float(np.max(np.abs(lfc_se - ref_lfcse))),
        "stat_pearson_r": float(np.corrcoef(stat, ref_stat)[0, 1]),
        "stat_median_abs_diff": float(np.median(np.abs(stat - ref_stat))),
        "stat_max_abs_diff": float(np.max(np.abs(stat - ref_stat))),
        "pvalue_max_abs_diff": float(np.max(np.abs(pval - ref_pval))),
        "padj_max_abs_diff": float(np.max(np.abs(padj - ref_padj))),
        "n_sig_padj05": n_impl,
        "ref_n_sig_padj05": n_ref,
        "deg_overlap": inter,
        "deg_union": union,
        "deg_jaccard_padj05": float(inter / union) if union > 0 else float("nan"),
        "deg_f1_padj05": float(2 * inter / (n_impl + n_ref)) if (n_impl + n_ref) > 0 else float("nan"),
        "n_up_lfc1": n_up,
        "n_down_lfc1": n_down,
        "top5": top5,
    }


def validate_run_summary(kv: dict[str, str], expected: dict[str, int], source: str) -> None:
    for key, value in expected.items():
        if kv.get(key) != str(value):
            raise ValueError(f"{source}: expected {key}={value}, got {kv.get(key)!r}")


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    times = [r["wall_ms"] for r in runs]
    rss_vals = [r["rss_mib"] for r in runs]
    return {
        "n_runs": len(runs),
        "runs_ms": [round(t, 3) for t in times],
        "runs_rss_bytes": [r["rss_bytes"] for r in runs],
        "median_ms": round(float(statistics.median(times)), 3),
        "min_ms": round(float(min(times)), 3),
        "max_ms": round(float(max(times)), 3),
        "peak_rss_mib": round(float(statistics.median(rss_vals)), 3),
        "max_rss_mib": round(float(max(rss_vals)), 3),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native-runs",
        type=int,
        default=7,
        help="Timed runs per native implementation (default: 7)",
    )
    parser.add_argument(
        "--python-runs",
        type=int,
        default=5,
        help="Timed runs per PyDESeq2 configuration (default: 5)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup runs before timing for every implementation (default: 1)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT_JSON,
        help=f"Output JSON path (default: {OUT_JSON.relative_to(ROOT)})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.native_runs < 1 or args.python_runs < 1 or args.warmup < 0:
        print("Run counts must be >= 1 and warmup must be >= 0", file=sys.stderr)
        return 1

    for required in (SILICON_BIN, C_BIN, PY_SCRIPT):
        if not required.exists():
            print(f"Missing required artifact: {required}", file=sys.stderr)
            return 1

    manifest = verify_inputs()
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
        "reference_pydeseq2_version": manifest["pydeseq2_version"],
        "protocol": {
            "native_runs": args.native_runs,
            "python_runs": args.python_runs,
            "warmup_runs": args.warmup,
            "warmup_scope": "all_implementations",
        },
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
        ("raw_arm64", lambda b: [str(SILICON_BIN), str(b)], args.native_runs),
        ("c_o3", lambda b: [str(C_BIN), str(b)], args.native_runs),
        ("pydeseq2_8cpu", lambda b: [sys.executable, str(PY_SCRIPT), str(b), "8"], args.python_runs),
        ("pydeseq2_1cpu", lambda b: [sys.executable, str(PY_SCRIPT), str(b), "1"], args.python_runs),
    ]

    for wl in WORKLOADS:
        wid = wl["id"]
        bin_path = wl["bin"]
        ref_npz = wl["ref_npz"]
        genes_path = wl["genes"]
        with np.load(ref_npz) as ref:
            n_genes = int(ref["log2FoldChange"].shape[0])
            n_samples = int(ref["size_factors"].shape[0])
            sig = ref["padj"] < 0.05
            lfc = ref["log2FoldChange"]
            ref_counts = {
                "N_SIG_PADJ05": int(sig.sum()),
                "N_UP_LFC1": int((sig & (lfc >= 1.0)).sum()),
                "N_DOWN_LFC1": int((sig & (lfc <= -1.0)).sum()),
            }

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

        # Keep accuracy runs after timing so they do not prewarm the binaries.
        timed_runs = {}
        for impl_name, cmd_fn, n_runs in impl_specs:
            timed_runs[impl_name] = [
                run_timed_cmd(cmd_fn(bin_path)) for _ in range(n_runs + args.warmup)
            ]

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

        for impl_name, _, n_runs in impl_specs:
            runs = timed_runs[impl_name]
            acc = wl_entry["accuracy"].get(impl_name)
            counts = ref_counts if acc is None else {key: acc[key.lower()] for key in ref_counts}
            expected = {"N_GENES": n_genes, "N_SAMPLES": n_samples, **counts}
            for i, run in enumerate(runs, 1):
                validate_run_summary(run["kv"], expected, f"{wid} {impl_name} invocation {i}")
            # Validate warmup invocations too, but exclude them from timing/RSS summaries.
            summary = summarize_runs(runs[-n_runs:])
            wl_entry["implementations"][impl_name] = summary
            print(
                f"  {impl_name:14s}: median={summary['median_ms']:9.2f} ms  "
                f"rss={summary['peak_rss_mib']:7.2f} MiB  runs={summary['runs_ms']}"
            )

        raw_ms = wl_entry["implementations"]["raw_arm64"]["median_ms"]
        for other in ("c_o3", "pydeseq2_8cpu", "pydeseq2_1cpu"):
            other_ms = wl_entry["implementations"][other]["median_ms"]
            wl_entry["speedups"][f"raw_arm64_vs_{other}"] = round(other_ms / raw_ms, 2)

        results["workloads"][wid] = wl_entry

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    try:
        rel_out = out_path.relative_to(ROOT)
    except ValueError:
        rel_out = out_path
    print(f"\nWrote {rel_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
