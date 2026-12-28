"""Generate publication-grade benchmark and scientific volcano charts."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .run_benchmarks import validate_results, verify_inputs
else:
    from run_benchmarks import validate_results, verify_inputs

ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "benchmarks" / "results_apple_m5.json"
ASSETS_DIR = ROOT / "assets"
SILICON_BIN = ROOT / "build" / "silicon_deseq2"
SOYBEAN_BIN = ROOT / "data" / "gse233370_soybean_scn.bin"
SOYBEAN_GENES = ROOT / "data" / "gse233370_genes.txt"

# Warm parchment publication palette
BG = "#FAF6EE"
PANEL_BG = "#FDFBF6"
GRID = "#E3DAC8"
INK = "#211F1B"
MUTED = "#5F594F"

TEAL = "#0F6B5E"  # Raw ARM64
SLATE = "#4C6A78"  # C -O3
AMBER = "#C78B2B"  # PyDESeq2 8-CPU
CORAL = "#B84A39"  # PyDESeq2 1-CPU
GRAY_NS = "#C8C0B2"  # Non-significant volcano points

IMPL_ORDER = [
    ("raw_arm64", "Raw ARM64\n(direct syscalls)", TEAL),
    ("c_o3", "C (-O3)\n(matched algo)", SLATE),
    ("pydeseq2_8cpu", "PyDESeq2\n(8 CPUs)", AMBER),
    ("pydeseq2_1cpu", "PyDESeq2\n(1 CPU)", CORAL),
]


def setup_rc() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL_BG,
            "axes.edgecolor": "#CFC5B2",
            "axes.linewidth": 0.9,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "savefig.facecolor": BG,
            "savefig.dpi": 220,
        }
    )


def format_ms(val: float) -> str:
    if val >= 1000.0:
        return f"{val / 1000.0:.2f} s"
    return f"{val:.1f} ms"


def make_speedup_chart(data: dict[str, Any], assets_dir: Path = ASSETS_DIR) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.9), sharey=True)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.73, bottom=0.17, wspace=0.14)

    cpu = data["machine"].get("cpu", "Apple Silicon")
    workloads = [
        ("gse233370_soybean_scn", "Soybean SCN (GSE233370)\n44,414 genes × 12 libraries"),
        ("gse232828_tomato_rkn", "Tomato RKN (GSE232828)\n33,890 genes × 12 libraries"),
    ]

    for ax, (wid, subtitle) in zip(axes, workloads):
        wl = data["workloads"][wid]
        impls = wl["implementations"]
        y_pos = np.arange(len(IMPL_ORDER))
        vals = [impls[k]["median_ms"] for k, _, _ in IMPL_ORDER]
        colors = [c for _, _, c in IMPL_ORDER]
        labels = [lbl for _, lbl, _ in IMPL_ORDER]

        bars = ax.barh(y_pos, vals, height=0.58, color=colors, edgecolor="none", zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(min(vals) * 0.45, max(vals) * 9.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.8)
        ax.grid(axis="x", linestyle="--", alpha=0.85, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel("Latency (ms, log scale) and speedup vs 1-CPU PyDESeq2", fontsize=10, labelpad=8)
        ax.set_title(subtitle, fontsize=11.5, fontweight="bold", pad=12, color=INK)

        base_1cpu = impls["pydeseq2_1cpu"]["median_ms"]
        for bar, (key, _, _), ms in zip(bars, IMPL_ORDER, vals):
            speedup = base_1cpu / ms
            if key == "pydeseq2_1cpu":
                txt = f"{format_ms(ms)}  (1.0×)"
            else:
                txt = f"{format_ms(ms)}  ({speedup:.1f}×)"
            ax.text(
                ms * 1.18,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                va="center",
                ha="left",
                fontsize=9.0,
                fontweight="bold" if key == "raw_arm64" else "normal",
                color=TEAL if key == "raw_arm64" else INK,
            )

        raw_vs_c = wl["speedups"]["raw_arm64_vs_c_o3"]
        raw_vs_8 = wl["speedups"]["raw_arm64_vs_pydeseq2_8cpu"]
        ax.text(
            0.02,
            0.03,
            f"Raw ARM64: {raw_vs_8:.1f}× vs 8-CPU PyDESeq2  |  {raw_vs_c:.2f}× C throughput",
            transform=ax.transAxes,
            fontsize=8.3,
            color=MUTED,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": BG, "edgecolor": GRID, "linewidth": 0.8},
        )

    # Single inverted y-axis across shared subplots with clean margin below bottom bar for callout box
    axes[0].set_ylim(len(IMPL_ORDER) - 0.1, -0.55)

    proto = data.get("protocol")
    if isinstance(proto, dict):
        warmup_runs = proto.get("warmup_runs", 0)
        warmup_txt = f"{warmup_runs} warmup per impl" if warmup_runs else "no warmup"
    else:
        warmup_txt = "native warmup only"
    first_impls = data["workloads"]["gse233370_soybean_scn"]["implementations"]
    n_nat = first_impls["raw_arm64"]["n_runs"]
    n_p8 = first_impls["pydeseq2_8cpu"]["n_runs"]
    n_p1 = first_impls["pydeseq2_1cpu"]["n_runs"]

    fig.suptitle(
        "DESeq2 End-to-End Latency & Speedup on Real Plant Transcriptomes",
        fontsize=14.8,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5,
        0.885,
        f"{cpu}  •  Fresh processes ({warmup_txt}), I/O, Cox-Reid APL, "
        "MAP shrinkage, NB-GLM IRLS, Wald test & BH FDR",
        ha="center",
        fontsize=9.4,
        color=MUTED,
    )
    fig.text(
        0.5,
        0.04,
        "Sources: Sultana et al. (2024, MPMI, PMID 39392447) GSE233370; "
        "Ozdemir et al. (2024, Hort. Res. 11:uhae206) GSE232828. "
        f"Median of {n_nat} runs (native) / {n_p8} (8-CPU) / {n_p1} (1-CPU).",
        ha="center",
        fontsize=8.2,
        color=MUTED,
    )

    out_path = assets_dir / "benchmark_speedup.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def run_silicon_soybean_dump() -> np.ndarray:
    tmp_fd, tmp_name = tempfile.mkstemp(suffix=".bin", prefix="deseq2_volc_")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        subprocess.run(
            [str(SILICON_BIN), str(SOYBEAN_BIN), str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        if tmp_path.stat().st_size % (6 * np.dtype(np.float64).itemsize):
            raise ValueError("Incomplete soybean result row")
        raw = np.fromfile(tmp_path, dtype=np.float64)
        return raw.reshape(-1, 6)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def make_footprint_and_volcano_chart(data: dict[str, Any], assets_dir: Path = ASSETS_DIR) -> Path:
    soy_wl = data["workloads"]["gse233370_soybean_scn"]
    soy_impls = soy_wl["implementations"]
    soy_acc = soy_wl["accuracy"]["raw_arm64"]
    fp = data["footprints"]
    py_fp = fp["pydeseq2_stack"]

    mat = run_silicon_soybean_dump()
    gene_names = SOYBEAN_GENES.read_text(encoding="utf-8").splitlines()
    if mat.shape != (soy_wl["n_genes"], 6):
        raise ValueError("Expected a complete soybean results matrix")
    validate_results(mat, SILICON_BIN)
    if len(gene_names) != len(mat) or len(set(gene_names)) != len(mat) or not all(gene_names):
        raise ValueError("Expected one distinct, nonempty identifier per soybean result")
    lfc = mat[:, 1]
    stat = mat[:, 3]
    padj = mat[:, 5]

    fig = plt.figure(figsize=(14.2, 6.4))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.0, 1.25], wspace=0.22)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.48)
    ax_disk = fig.add_subplot(left_gs[0])
    ax_rss = fig.add_subplot(left_gs[1])
    ax_volc = fig.add_subplot(outer[1])
    fig.subplots_adjust(left=0.11, right=0.96, top=0.81, bottom=0.14)

    # Top-left: Deployable Disk Footprint (log scale in KiB)
    disk_labels = [
        "Raw ARM64\nbinary",
        "C (-O3)\nbinary",
        "PyDESeq2\n(8 packages)",
    ]
    disk_kib = [
        fp["raw_arm64_bytes"] / 1024.0,
        fp["c_o3_bytes"] / 1024.0,
        py_fp["stack_bytes"] / 1024.0,
    ]
    disk_colors = [TEAL, SLATE, AMBER]
    y_d = np.arange(len(disk_labels))
    bars_d = ax_disk.barh(y_d, disk_kib, height=0.54, color=disk_colors, zorder=3)
    ax_disk.set_xscale("log")
    ax_disk.set_xlim(4.0, max(disk_kib) * 45.0)
    ax_disk.set_yticks(y_d)
    ax_disk.set_yticklabels(disk_labels, fontsize=8.8)
    ax_disk.invert_yaxis()
    ax_disk.grid(axis="x", linestyle="--", alpha=0.85, zorder=0)
    ax_disk.spines["top"].set_visible(False)
    ax_disk.spines["right"].set_visible(False)
    ax_disk.set_xlabel("On-disk size (KiB, log scale)", fontsize=9.2)
    ax_disk.set_title("Binary and Selected Package Sizes", fontsize=10.8, pad=8)

    for bar, kib in zip(bars_d, disk_kib):
        label = f"{kib:.2f} KiB" if kib < 1024.0 else f"{kib / 1024.0:.1f} MiB"
        ax_disk.text(
            kib * 1.25,
            bar.get_y() + bar.get_height() / 2.0,
            label,
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if kib == disk_kib[0] else "normal",
            color=TEAL if kib == disk_kib[0] else INK,
        )

    # Bottom-left: Peak RSS RAM on Soybean SCN (44,414 genes)
    rss_labels = ["Raw ARM64", "C (-O3)", "PyDESeq2\n(1 CPU)", "PyDESeq2\n(8 CPUs)"]
    rss_mib = [
        soy_impls["raw_arm64"]["peak_rss_mib"],
        soy_impls["c_o3"]["peak_rss_mib"],
        soy_impls["pydeseq2_1cpu"]["peak_rss_mib"],
        soy_impls["pydeseq2_8cpu"]["peak_rss_mib"],
    ]
    rss_colors = [TEAL, SLATE, CORAL, AMBER]
    y_r = np.arange(len(rss_labels))
    bars_r = ax_rss.barh(y_r, rss_mib, height=0.58, color=rss_colors, zorder=3)
    ax_rss.set_xlim(0.0, max(rss_mib) * 1.33)
    ax_rss.set_yticks(y_r)
    ax_rss.set_yticklabels(rss_labels, fontsize=8.8)
    ax_rss.invert_yaxis()
    ax_rss.grid(axis="x", linestyle="--", alpha=0.85, zorder=0)
    ax_rss.spines["top"].set_visible(False)
    ax_rss.spines["right"].set_visible(False)
    ax_rss.set_xlabel("Peak resident set size (MiB, /usr/bin/time -l)", fontsize=9.2)
    ax_rss.set_title("Median Peak RSS (Soybean SCN)", fontsize=11.0, pad=8)

    for bar, mib in zip(bars_r, rss_mib):
        ax_rss.text(
            mib + max(rss_mib) * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{mib:.1f} MiB",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if mib == rss_mib[0] else "normal",
            color=TEAL if mib == rss_mib[0] else INK,
        )

    # Right: Real Soybean SCN GSE233370 Volcano Plot from build/silicon_deseq2
    neg_log10 = -np.log10(np.maximum(padj, 1e-300))

    # Clip extreme x for clean visual framing while keeping exact annotation text.
    x_clip = 12.5
    lfc_plot = np.clip(lfc, -x_clip, x_clip)

    sig = padj < 0.05
    up = sig & (lfc >= 1.0)
    down = sig & (lfc <= -1.0)
    if (sig.sum(), up.sum(), down.sum()) != (
        soy_acc["n_sig_padj05"], soy_acc["n_up_lfc1"], soy_acc["n_down_lfc1"]
    ):
        raise ValueError("Live soybean counts differ from the archived Apple M5 results")
    mild = sig & ~(up | down)
    ns = ~sig

    ax_volc.scatter(
        lfc_plot[ns],
        neg_log10[ns],
        s=5,
        color=GRAY_NS,
        alpha=0.45,
        rasterized=True,
        label=f"padj ≥ 0.05 ({int(ns.sum()):,})",
    )
    ax_volc.scatter(
        lfc_plot[mild],
        neg_log10[mild],
        s=6,
        color=AMBER,
        alpha=0.40,
        rasterized=True,
        label=f"padj < 0.05, |log₂FC| < 1 ({int(mild.sum()):,})",
    )
    ax_volc.scatter(
        lfc_plot[down],
        neg_log10[down],
        s=9,
        color=TEAL,
        alpha=0.65,
        rasterized=True,
        label=f"Down, log₂FC ≤ −1 ({int(np.sum(down)):,})",
    )
    ax_volc.scatter(
        lfc_plot[up],
        neg_log10[up],
        s=9,
        color=CORAL,
        alpha=0.65,
        rasterized=True,
        label=f"Up, log₂FC ≥ 1 ({int(np.sum(up)):,})",
    )

    ax_volc.axvline(1.0, color=MUTED, linestyle="--", linewidth=0.9, alpha=0.75)
    ax_volc.axvline(-1.0, color=MUTED, linestyle="--", linewidth=0.9, alpha=0.75)
    ax_volc.axhline(-np.log10(0.05), color=MUTED, linestyle="--", linewidth=0.9, alpha=0.75)

    # Annotate top 5 genes by |stat| with generous non-overlapping label placements.
    order = np.argsort(-np.abs(stat))[:5]
    ymax = float(np.max(neg_log10[order]))
    label_slots = [
        (0.0, 0.90),
        (-1.2, 0.78),
        (7.2, 0.68),
        (-1.4, 0.56),
        (9.8, 0.415),
    ]
    for rank, pos in enumerate(order):
        gname = gene_names[pos]
        px = float(lfc_plot[pos])
        py = float(neg_log10[pos])
        tx, ty_frac = label_slots[rank]
        ty = ty_frac * ymax
        if rank == 0:
            tx = px - 4.8
            ty = py - 8.0
        ax_volc.annotate(
            gname,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=8.1,
            fontweight="bold" if rank < 2 else "normal",
            color=INK,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": BG, "edgecolor": "#CFC5B2", "linewidth": 0.7},
            arrowprops={"arrowstyle": "->", "color": MUTED, "linewidth": 0.85, "shrinkA": 2, "shrinkB": 3},
            zorder=5,
        )

    ax_volc.set_xlim(-x_clip - 0.8, x_clip + 0.8)
    ax_volc.set_ylim(-6.0, ymax * 1.12)
    ax_volc.grid(linestyle="--", alpha=0.65, zorder=0)
    ax_volc.spines["top"].set_visible(False)
    ax_volc.spines["right"].set_visible(False)
    ax_volc.set_xlabel("log₂ Fold Change (SCN Race 3 vs Control)", fontsize=10, labelpad=7)
    ax_volc.set_ylabel("−log₁₀(BH-adjusted p-value)", fontsize=10, labelpad=7)
    ax_volc.set_title("Soybean SCN Volcano Plot — Raw ARM64 Output", fontsize=11.5, pad=10)
    ax_volc.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.4)

    stats_txt = (
        f"vs PyDESeq2 {data['machine']['pydeseq2_version']}\n"
        f"LFC Pearson r = {soy_acc['lfc_pearson_r']:.12f}\n"
        f"Stat Pearson r = {soy_acc['stat_pearson_r']:.9f}\n"
        f"DEG Jaccard = {soy_acc['deg_jaccard_padj05']:.4f}\n"
        f"SF max |Δ| = {soy_acc['sf_max_abs_diff']:.1e}"
    )
    ax_volc.text(
        0.025,
        0.60,
        stats_txt,
        transform=ax_volc.transAxes,
        fontsize=8.0,
        va="top",
        ha="left",
        bbox={"boxstyle": "round,pad=0.36", "facecolor": BG, "edgecolor": TEAL, "linewidth": 1.0},
    )

    fig.suptitle(
        "ARM64 Footprint and Agreement with PyDESeq2",
        fontsize=14.6,
        fontweight="bold",
        y=0.94,
    )
    fig.text(
        0.5,
        0.875,
        f"Raw ARM64 Mach-O ({fp['raw_arm64_bytes'] / 1024:.2f} KiB) vs "
        f"Selected Python packages ({py_fp['stack_mib']:.1f} MiB)  •  "
        "Direct output on GSE233370 (44,414 soybean genes × 12 libraries)",
        ha="center",
        fontsize=9.5,
        color=MUTED,
    )
    fig.text(
        0.5,
        0.035,
        "Up and down require BH padj < 0.05. X-axis clipped at ±12.5 for display. "
        "Top genes annotated by |Wald stat|.",
        ha="center",
        fontsize=8.4,
        color=MUTED,
    )

    out_path = assets_dir / "footprint_and_volcano.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=RESULTS_JSON,
        help=f"Benchmark JSON to plot (default: {RESULTS_JSON.relative_to(ROOT)})",
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=ASSETS_DIR,
        help=f"Directory to write generated PNG charts (default: {ASSETS_DIR.relative_to(ROOT)})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results_path = args.results
    assets_dir = args.assets_dir

    if not results_path.exists():
        print(f"Missing benchmark results JSON: {results_path}", file=sys.stderr)
        return 1
    if not SILICON_BIN.exists():
        print(f"Missing {SILICON_BIN}; build raw ARM64 binary first.", file=sys.stderr)
        return 1

    verify_inputs()
    setup_rc()
    assets_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(results_path.read_text(encoding="utf-8"))

    p2 = make_footprint_and_volcano_chart(data, assets_dir=assets_dir)
    p1 = make_speedup_chart(data, assets_dir=assets_dir)
    for out_p in (p1, p2):
        try:
            disp = out_p.relative_to(ROOT)
        except ValueError:
            disp = out_p
        print(f"Wrote {disp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
