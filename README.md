# deseq2-silicon

<p align="center">
  <img src="assets/header.jpg" alt="Illustration of soybean roots connected to a processor and a scatter plot" width="100%">
</p>

**macOS ARM64** · **16.25 KiB executable** · [MIT license](LICENSE) · [Software citation](CITATION.cff)

A Python standard-library assembler emits a signed, **16,635-byte macOS ARM64 executable** for a two-group negative binomial model (`~ condition`). It uses direct XNU system calls. The Mach-O header names `libSystem`, but `nm -u` reports no imported symbols. The executable runs without Python, R or a C compiler. Its ad hoc signature carries no developer identity.

On the [historical Apple M5 runs](benchmarks/results_apple_m5.json), median ARM64 latency was **392.2 ms** for 44,414 soybean genes and **308.9 ms** for 33,890 tomato genes. The matched C implementation was faster on both datasets. The ARM64 executable had lower median peak RSS and recovered every PyDESeq2 call at `padj < 0.05`, with **four additional soybean calls and eleven additional tomato calls**. These results describe the two bundled, filtered datasets only.

---

## Statistical pipeline

The kernel implements a fixed-iteration approximation to the two-group DESeq2 workflow. The comparison below uses archived PyDESeq2 estimates. No direct comparison with R/Bioconductor DESeq2 is available here.

| Stage | Computation |
|---|---|
| 1 | Median-of-ratios size factors |
| 2 | Group means and gene-wise dispersion by Cox–Reid adjusted profile likelihood |
| 3 | Parametric dispersion trend, `a0 + a1 / baseMean`, and prior variance |
| 4 | Empirical Bayes dispersion shrinkage, retaining high dispersion outliers |
| 5 | Two-group negative binomial fit, log2 fold change, standard error and Wald statistic |
| 6 | Two-sided Wald p-values and Benjamini–Hochberg adjustment |

Each row of the optional binary dump contains six float64 values (`baseMean`, `log2FoldChange`, `lfcSE`, `stat`, `pvalue`, `padj`) in input row order. The stdout summary reports rounded statistics and zero-based row indices for the top five. The tables below pair the dump with the ordered gene lists.

---

## Apple M5 benchmarks

The recorded latency and memory measurements predate the ARM64 input checks. The current build reproduced the archived accuracy metrics on both datasets. Its performance has not been remeasured.

Benchmarked on **Apple M5 (10-core CPU, 24 GiB unified memory, macOS arm64)** using the two archived count matrices. Each timing includes process startup, imports, I/O, model fitting and stdout reporting. Native binaries had one warmup and seven timed runs each. PyDESeq2 had no explicit warmup, two timed runs at `n_cpus=8` and one at `n_cpus=1`. The single-worker speedups rely on one observation per dataset. They measure end-to-end latency, including Python startup, and cannot isolate the cost of model fitting.

Times and peak resident memory are medians across the recorded runs. The `/usr/bin/time -l` RSS measurement does not establish aggregate memory use across simultaneous worker processes. Worker counts refer to PyDESeq2’s requested `n_cpus` setting. Each speedup divides the corresponding PyDESeq2 median time by the row’s median time. Neither native program requests a worker pool. Library thread counts were not recorded. The tables use the M5 report’s end-to-end timings. The manifest records separate single-worker timings for the reference arrays.

**Benchmark design.** Each archived matrix has six libraries per condition and a minimum row total of 10 counts across all 12 libraries. The [manifest](data/manifest.json) describes pooling two soybean lines in GSE233370 and tomato time points in GSE232828. It does not specify how many time points were pooled. The files encode only an intercept and condition. Without a sample ID map, the original selection, balance within lines or time points, and independence of biological replicates cannot be verified.

### 1. Soybean cyst nematode (`GSE233370`)

*Glycine max*, 44,414 filtered genes × 12 libraries.
The manifest identifies lines 072 and 137 and labels the contrast as SCN Race 3 versus control.

| Implementation | Median time | Speedup vs 1 worker | Speedup vs 8 workers | Median peak RSS |
|---|---:|---:|---:|---:|
| **ARM64** | **`392.16 ms`** | **`74.91×`** | **`25.50×`** | **`7.47 MiB`** |
| C (`clang -O3`) | `325.52 ms` | `90.24×` | `30.71×` | `8.58 MiB` |
| PyDESeq2 0.7.0 (`n_cpus=8`) | `9,998.48 ms` | `2.94×` | `1.00×` | `385.88 MiB` |
| PyDESeq2 0.7.0 (`n_cpus=1`) | `29,375.50 ms` | `1.00×` | `0.34×` | `309.22 MiB` |

### 2. Tomato root-knot nematode (`GSE232828`)

*Solanum lycopersicum*, 33,890 filtered genes × 12 libraries.
The manifest labels the contrast as gall versus control root, pooling time points.

| Implementation | Median time | Speedup vs 1 worker | Speedup vs 8 workers | Median peak RSS |
|---|---:|---:|---:|---:|
| **ARM64** | **`308.88 ms`** | **`76.81×`** | **`25.73×`** | **`6.02 MiB`** |
| C (`clang -O3`) | `262.40 ms` | `90.42×` | `30.29×` | `6.94 MiB` |
| PyDESeq2 0.7.0 (`n_cpus=8`) | `7,948.45 ms` | `2.99×` | `1.00×` | `346.09 MiB` |
| PyDESeq2 0.7.0 (`n_cpus=1`) | `23,726.16 ms` | `1.00×` | `0.34×` | `287.53 MiB` |

**Size comparison.** The ARM64 and C executables occupy 16.25 KiB and 33.65 KiB, respectively. The Python figure of 171.67 MiB sums eight distributions (`pydeseq2`, `anndata`, `scipy`, `pandas`, `numpy`, `h5py`, `scikit-learn`, `formulaic`). It excludes the interpreter and other dependencies. The archive lists `statsmodels` as missing. Its separate `site_packages_bytes` value of 268 is smaller than the selected packages alone and cannot represent the full installation.

<p align="center">
  <img src="assets/benchmark_speedup.png" alt="Apple M5 median latency on a log scale. C was fastest on both archived matrices." width="100%">
</p>

<p align="center">
  <img src="assets/footprint_and_volcano.png" alt="Executable and selected package sizes, soybean peak RSS and soybean ARM64 volcano plot" width="100%">
</p>

### Comparison with compiled C

The [C baseline](baselines/c/deseq2.c) and [ARM64 emitter](silicon/kernel_deseq2.py) use the same fitting stages and iteration budgets. Both restrict the trend fit to dispersion-to-trend ratios strictly between `1e-4` and `15`. High dispersion outliers bypass the MAP search. The recorded compiler was Apple Clang 21. The [verification script](scripts/verify.sh) uses `clang -O3 -mcpu=native -Wall -Wextra -Werror -lm`.

ARM64 reached 83% of C throughput on soybean and 85% on tomato. Both native implementations selected the same genes on each dataset. This agreement does not isolate the cause of their differences from PyDESeq2.

---

## Numerical agreement with `PyDESeq2 0.7.0`

The comparison uses the same filtered rows for `build/silicon_deseq2` and the archived `PyDESeq2 0.7.0` results (`design="~condition"`, `refit_cooks=False`, `cooks_filter=False`, `independent_filter=False`) in input order. Paired values list ARM64 first and PyDESeq2 second. Size factors, trend coefficients and prior variance use the rounded ARM64 summary. Per-gene comparisons use the binary dump. Recall measures the fraction of reference calls recovered. Agreement between implementations cannot establish biological sensitivity or the realized false discovery rate.

| Metric | Soybean SCN (`GSE233370`, 44,414 genes) | Tomato RKN (`GSE232828`, 33,890 genes) |
|---|---:|---:|
| **Size factor max `\|Δ\|`** | `3.99 × 10⁻¹⁰` | `4.36 × 10⁻¹⁰` |
| **Dispersion trend `(a0, a1)`** | `(0.03099, 15.645)` vs `(0.03097, 15.682)` (`\|Δa1\| = 0.037`) | `(0.08048, 17.776)` vs `(0.08031, 17.904)` (`\|Δa1\| = 0.128`) |
| **Prior log-dispersion variance** | `0.5863` vs `0.5851` | `1.1436` vs `1.1340` |
| **`log2FoldChange` Pearson `r`** | **`0.999999999982`** (`median \|Δ\| = 1.85e-7`) | **`0.999999999688`** (`median \|Δ\| = 7.58e-7`) |
| **Wald `stat` Pearson `r`** | **`0.999999874`** (`median \|Δ\| = 3.81e-4`) | **`0.999999557`** (`median \|Δ\| = 3.86e-4`) |
| **Significant DEGs (`padj < 0.05`)** | `19,536` vs `19,532` (`100.00%` recall) | `4,361` vs `4,350` (`100.00%` recall) |
| **DEG Jaccard / F1 (`padj < 0.05`)** | **`0.99980`** / **`0.99990`** | **`0.99748`** / **`0.99874`** |
| **Top five row IDs by descending `\|stat\|`** | **5 / 5 exact** | **5 / 5 exact** |

### Worst-Case Per-Gene Discrepancies (`build/silicon_deseq2` vs. `PyDESeq2 0.7.0`)

These maxima are calculated separately for each column. They can occur on different rows.

| Maximum Absolute Difference (`max \|Δ\|`) | Soybean SCN (`GSE233370`) | Tomato RKN (`GSE232828`) |
|---|---:|---:|
| **`log2FoldChange`** | `0.001065` | `0.000567` |
| **`lfcSE`** | `0.065902` | `0.101710` |
| **Wald `stat`** | `0.321777` | `0.122091` |
| **Raw `pvalue`** | `0.058365` | `0.059330` |
| **BH-adjusted `padj`** | `0.088048` | `0.061747` |

### Top-5 Soybean SCN DEGs (archived ARM64 results for `GSE233370`)

| Rank | Gene ID | `baseMean` | `log2FoldChange` | `lfcSE` | Wald `stat` | BH `padj` |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **`Glyma.09G040400`** | `4,003.40` | `+10.9681` | `0.3204` | `+34.228` | `4.17 × 10⁻²⁵²` |
| 2 | **`Glyma.07G243600`** | `8,514.35` | `+4.4611` | `0.1734` | `+25.734` | `1.09 × 10⁻¹⁴¹` |
| 3 | **`Glyma.07G243500`** | `37,566.42` | `+5.9655` | `0.2421` | `+24.636` | `7.79 × 10⁻¹³⁰` |
| 4 | **`Glyma.15G062400`** | `9,395.13` | `+5.8737` | `0.2477` | `+23.714` | `2.89 × 10⁻¹²⁰` |
| 5 | **`Glyma.11G062500`** | `5,205.72` | `+5.0035` | `0.2177` | `+22.981` | `6.41 × 10⁻¹¹³` |

### Top-5 Tomato RKN DEGs (archived ARM64 results for `GSE232828`)

| Rank | Gene ID | `baseMean` | `log2FoldChange` | `lfcSE` | Wald `stat` | BH `padj` |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **`gene:Solyc08g013930.4`** | `999.64` | `-2.9739` | `0.1776` | `-16.746` | `2.06 × 10⁻⁵⁸` |
| 2 | **`gene:Solyc01g107710.2`** | `551.28` | `-3.2605` | `0.2277` | `-14.321` | `2.74 × 10⁻⁴²` |
| 3 | **`gene:Solyc05g055320.3`** | `461.61` | `-2.9784` | `0.2160` | `-13.790` | `3.29 × 10⁻³⁹` |
| 4 | **`gene:Solyc01g097680.2`** | `2,478.04` | `-4.5995` | `0.3465` | `-13.273` | `2.82 × 10⁻³⁶` |
| 5 | **`gene:Solyc01g107720.3`** | `353.29` | `-3.0261` | `0.2317` | `-13.063` | `3.63 × 10⁻³⁵` |

---

## Executable inspection

The 16,635-byte Mach-O file contains **1,344 ARM64 instructions** (5,376 bytes) and 666 bytes of read-only data in `__const`. The remaining bytes include Mach-O metadata, padding and the embedded signature. The code includes its own math routines, heapsort and number formatting.

In the local `otool -tvj` disassembly, all 85 direct calls target instructions inside `__text`. There are 21 static `svc #0x80` sites. The number of system calls executed depends on the run.

| Virtual Address | 32-bit Machine Word | Disassembled ARM64 Instruction | Role |
|---|---|---|---|
| `0x100001000` | `f100081f` | `cmp x0, #0x2` | Verify `argc >= 2` (`LC_MAIN` entry) |
| `0x100001004` | `5400008a` | `b.ge 0x100001014` | Proceed to open input count matrix |
| `0x10000100c` | `d2800030` | `mov x16, #0x1` | Load XNU `SYS_exit` (`1`) |
| `0x100001010` | `d4001001` | `svc #0x80` | Direct kernel trap (exit code 1) |
| `0x10000101c` | `f9400680` | `ldr x0, [x20, #0x8]` | Load `argv[1]` (`.bin` path) |
| `0x100001028` | `d28000b0` | `mov x16, #0x5` | Load XNU `SYS_open` (`5`, `O_RDONLY`) |
| `0x10000102c` | `d4001001` | `svc #0x80` | Open `C2SDEQ01` count matrix directly |
| `0x100001050` | `d28018f0` | `mov x16, #0xc7` | Load XNU `SYS_lseek` (`199`, `SEEK_END`) |
| `0x100001054` | `d4001001` | `svc #0x80` | Query exact byte size of count matrix |

```text
$ nm -u build/silicon_deseq2
build/silicon_deseq2: no symbols

$ codesign -dvv build/silicon_deseq2
Format=Mach-O thin (arm64)
CodeDirectory v=20400 size=231 flags=0x20002(adhoc,linker-signed) hashes=4+0 location=embedded
Signature=adhoc

$ codesign -vvv build/silicon_deseq2
build/silicon_deseq2: valid on disk
build/silicon_deseq2: satisfies its Designated Requirement
```

---

## Quick start

Building the executable requires macOS on Apple Silicon and Python 3.11+ with the standard library. Use the bundled inputs only. Direct ARM64 execution validates the matrix layout and design but skips the manifest hashes.

```bash
# 1. Emit the signed 16.25 KiB raw ARM64 executable (pure Python stdlib)
PYTHONPATH=. python3 silicon/kernel_deseq2.py

# 2. Run directly on 44,414 soybean SCN genes (GSE233370)
./build/silicon_deseq2 data/gse233370_soybean_scn.bin

# 3. Run on 33,890 tomato RKN genes (GSE232828) and dump full (G x 6) float64 results table
./build/silicon_deseq2 data/gse232828_tomato_rkn.bin build/tomato_results.bin

# 4. Run all 6 local verification gates (hygiene, SHA-256 receipts, emission, C build, Ruff, pytest)
bash scripts/verify.sh
```

Step 4 also requires `uv` and the Apple command line tools. It resolves NumPy, pytest and Ruff, which must be cached for offline use. It checks hashes of the count matrices, ordered gene identifiers and reference arrays, builds both executables and runs the ARM64 tests. It does not compare the C output. The benchmark harness uses inclusive cutoffs of `log2FoldChange >= 1` and `log2FoldChange <= -1` among genes with `padj < 0.05`.

The benchmark and plotting scripts require additional packages from the `bench` extra and check the same six input hashes. A successful run of `benchmarks/run_benchmarks.py` replaces `build/results_local.json`. It records individual peak RSS readings in bytes alongside the elapsed times in milliseconds. The charts continue to use the archived `benchmarks/results_apple_m5.json` for timings and accuracy summaries. The volcano plot also requires a fresh output from the local ARM64 binary.

### Check the archived reference counts

This example requires NumPy. It counts rows in the saved PyDESeq2 arrays without fitting a model. The [Python baseline](baselines/python/bench_pydeseq2.py) contains the separate model-fitting code.

```python
import json
from pathlib import Path

import numpy as np

manifest = json.loads(Path("data/manifest.json").read_text())
for entry in manifest["files"]:
    with np.load(entry["ref_npz"]) as ref:
        print(entry["name"], np.count_nonzero(ref["padj"] < 0.05))
```

```text
gse233370_soybean_scn 19532
gse232828_tomato_rkn 4350
```

---

## Repository layout

```text
deseq2-silicon/
├── silicon/
│   ├── arm64.py              # Encoder for 32-bit AArch64 instruction words
│   ├── macho.py              # Minimal Apple Silicon Mach-O builder + inline SHA-256 CS_CodeDirectory
│   ├── runtime_helpers.py    # Direct XNU svc #0x80 I/O & IEEE-754 decimal printer helpers
│   └── kernel_deseq2.py      # Two-group model emitter -> build/silicon_deseq2
├── baselines/
│   ├── c/deseq2.c            # Algorithmically matched C baseline (clang -O3 -mcpu=native -lm)
│   └── python/bench_pydeseq2.py  # PyDESeq2 baseline with configurable worker count
├── benchmarks/
│   ├── run_benchmarks.py     # Multi-run wall-clock, peak RSS & numerical accuracy harness
│   ├── plot_results.py       # Benchmark charts and soybean volcano plot
│   └── results_apple_m5.json # Archived Apple M5 timings and accuracy metrics
├── data/
│   ├── gse233370_soybean_scn.bin  # GSE233370 count matrix (44,414 x 12, C2SDEQ01)
│   ├── gse232828_tomato_rkn.bin   # GSE232828 count matrix (33,890 x 12, C2SDEQ01)
│   ├── gse233370_genes.txt        # Glycine max gene identifiers
│   ├── gse232828_genes.txt        # Solanum lycopersicum gene identifiers
│   ├── *_pydeseq2_ref.npz         # Archived PyDESeq2 arrays for each count matrix
│   └── manifest.json              # SHA-256 integrity receipts & dataset metadata
├── tests/
│   ├── test_arm64_encoder.py      # Opcode bit-pattern verification
│   ├── test_deseq2_parity.py      # Numerical tolerances and overlap against archived arrays
│   └── test_binary_hygiene.py     # Zero-import, opcode/syscall, signature, size & path-hygiene tests
├── scripts/verify.sh              # 6-gate local CI verification script
└── assets/
    ├── header.jpg                 # Repository header artwork
    ├── benchmark_speedup.png      # Apple M5 latency & speedup chart
    └── footprint_and_volcano.png  # Footprint, RAM & Soybean SCN volcano plot
```

---

## Scope and limitations

- **Supported design.** Both bundled matrices use an intercept and a binary condition. The kernel omits multifactor designs, interactions, Cook’s distance outlier replacement and independent filtering.
- **Fixed iteration budgets.** The trend and final model fits each run ten iterations without a convergence test. Each golden-section search takes 28 steps after two initial evaluations.
- **All-zero rows.** The Benjamini–Hochberg adjustment includes every row in its denominator. Neither archived matrix contains all-zero rows.
- **ARM64 input checks.** For `G` genes and `M` libraries, the executable requires `G ≥ 1`, `M ≥ 3` and exactly two design columns. Both dimensions must be below 2⁵⁵ to keep workspace arithmetic within range. The file must contain exactly `32 + 16M + 4GM` bytes for the header, float64 design and uint32 counts. Each design row must be `[1, 0]` or `[1, 1]`, with both groups represented. This leaves `M − 2` residual degrees of freedom.
- **Normalization fallback.** The kernel uses unit size factors if no row has positive counts in every library.
- **Reference validation.** The existing tests check numerical tolerances and call overlap against two archived PyDESeq2 results. They do not require identical estimates or identical call sets.
- **Threshold sensitivity.** For the four soybean rows called only by ARM64, adjusted probabilities range from 0.049889 to 0.049997 in ARM64 and 0.050003 to 0.050078 in PyDESeq2. For the eleven tomato rows called only by ARM64, the corresponding ranges are 0.049043 to 0.049998 and 0.050044 to 0.050630. Recomputing two-sided probabilities from the ARM64 Wald statistics with Python’s `math.erfc` and applying Benjamini–Hochberg adjustment changed no calls in either dataset.
- **Platform.** The executable targets macOS on Apple Silicon. It uses the Mach-O format and XNU system calls.

---

## References

The dataset citations and accessions below follow the [manifest](data/manifest.json). The repository does not include the publication records or original sample metadata.

1. **Love, M. I., Huber, W., & Anders, S. (2014).** Moderated estimation of fold change and dispersion for RNA-seq data with DESeq2. *Genome Biology*, 15(12), 550.
2. **Muzellec, B., Teleńczuk, M., Cabeli, V., & Andreux, M. (2023).** PyDESeq2: a python package for bulk RNA-seq differential expression analysis. *Bioinformatics*, 39(9), btad547.
3. **Sultana, M. S., et al. (2024).** *Differential Transcriptome Reprogramming Induced by the Soybean Cyst Nematode Type 0 and Type 1.2.5.7 During Resistant and Susceptible Interactions.* *Molecular Plant-Microbe Interactions (MPMI)*, PMID 39392447 (`GSE233370`).
4. **Ozdemir, S., Piya, S., Lopes-Caitar, V. S., Coffey, N., Rice, J. H., & Hewezi, T. (2024).** *Local and systemic transcriptome and spliceome reprogramming induced by the root-knot nematode Meloidogyne incognita in tomato.* *Horticulture Research*, 11, uhae206, PMC11403207 (`GSE232828`).

---

## License

MIT License. Copyright (c) 2026 Mst Shamira Sultana. See [LICENSE](LICENSE).
