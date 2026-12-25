# deseq2-silicon

<p align="center">
  <img src="assets/header.jpg" alt="deseq2-silicon — Two-Group DESeq2 Differential Expression Pipeline in 16.25 KiB of Raw ARM64 Machine Code" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/binary-16.25_KiB_(1%2C328_ARM64_opcodes)-0F6B5E?style=for-the-badge" alt="16.25 KiB binary">
  <img src="https://img.shields.io/badge/runtime-zero_external_symbols_%C2%B7_direct_XNU_syscalls-211F1B?style=for-the-badge" alt="Zero external symbols · direct XNU syscalls">
  <img src="https://img.shields.io/badge/speedup-74.9x%E2%80%9376.8x_vs_PyDESeq2_(0.83x%E2%80%930.85x_of_matched_C_-O3)-C78B2B?style=for-the-badge" alt="74.9x-76.8x vs PyDESeq2">
  <img src="https://img.shields.io/badge/parity-LFC_r%3D1.000000_%7C_DEG_Jaccard_0.9998-4C6A78?style=for-the-badge" alt="Statistical parity">
  <img src="https://img.shields.io/badge/license-MIT-5F594F?style=for-the-badge" alt="MIT License">
</p>

**Two-Group DESeq2 Differential Expression Pipeline (`~ condition`) — implementing Love, Huber & Anders (2014) directly from raw RNA-seq count matrices to signed 32-bit Apple Silicon ARM64 machine opcodes, with zero C compiler, zero linker, zero external symbol imports (`nm -u` empty), direct XNU `svc #0x80` syscalls, and zero R/Bioconductor or Python at runtime.**

A single **`16,635-byte` (`16.25 KiB`)** standalone macOS ARM64 executable (`build/silicon_deseq2`), emitted byte-for-byte from a pure Python standard-library assembler and code-signed inline with SHA-256 `CS_CodeDirectory`, executes the six-stage two-group Negative Binomial GLM differential expression pipeline on **44,414 expressed soybean cyst nematode genes (`GSE233370`) in `392.2 ms`** using **`7.47 MiB` RAM** — **`74.9×` faster** than single-core `PyDESeq2` (`29.38 s`), **`25.5×` faster** than 8-core parallel `PyDESeq2` (`10.00 s`), **`0.83×` the throughput of an algorithmically matched `clang -O3 -mcpu=native` C baseline (`325.5 ms`)** (`0.85×` on Tomato RKN) at half the binary size (`16.25 KiB` vs `33.65 KiB`) and `13%` lower peak RAM (`7.47 MiB` vs `8.58 MiB`), and **`10,821×` smaller** than the `171.7 MiB` core `PyDESeq2` package stack, while achieving **`LFC Pearson r = 1.000000`**, **`Wald stat Pearson r = 1.000000`**, **`100.00%` DEG recall**, and **`99.98%` DEG Jaccard** (`padj < 0.05`) against `PyDESeq2 0.7.0`.

*(macOS `dyld` on Apple Silicon requires a 56-byte `LC_LOAD_DYLIB` entry for `/usr/lib/libSystem.B.dylib` to launch user-space Mach-O binaries; `build/silicon_deseq2` satisfies this kernel/loader header requirement while importing **zero** symbols and making **zero** calls into `libSystem`, `libc`, or `libm`.)*

---

## Why Command-to-Silicon for RNA-seq?

Modern RNA-seq differential expression typically pulls in hundreds of megabytes of Bioconductor/R or Python (`anndata`, `scipy`, `pandas`, `scikit-learn`, `h5py`, `numpy`) infrastructure just to evaluate deterministic per-gene negative binomial likelihoods and 2×2 Wald tests.

`deseq2-silicon` tests the opposite extreme: **what happens when a two-group DESeq2 differential expression pipeline (`~ condition`) is lowered directly from mathematical specification to hand-encoded 32-bit ARM64 instructions and direct XNU kernel syscalls (`svc #0x80`)?**

```mermaid
flowchart LR
    A["Raw Count Matrix<br/>C2SDEQ01 Binary<br/>(mmap via svc #0x80)"] --> B["Stage 1: Median-of-Ratios<br/>Size Factors<br/>(ln + exp + heapsort)"]
    B --> C["Stage 2: Gene-wise Dispersion<br/>Closed-Form Group Means +<br/>Cox-Reid APL Golden-Section Search"]
    C --> D["Stage 3: Parametric Trend<br/>Fixed 10-Iter Gamma-IRLS<br/>a0 + a1 / baseMean"]
    D --> E["Stage 4: Empirical Bayes<br/>MAP Dispersion Shrinkage<br/>(prior_var + Golden-Section Search)"]
    E --> F["Stage 5: Final NB-GLM<br/>Fixed 10-Iter 2x2 IRLS<br/>Wald LFC, lfcSE & z-stat"]
    F --> G["Stage 6: Two-Sided p-values<br/>& Benjamini-Hochberg FDR<br/>(erfc + heapsort)"]
    G --> H["Exact DEG Table<br/>stdout + Optional<br/>float64 Binary Dump"]
```

Every transcendental math subroutine (`ln`, `exp`, `lgamma`, `erfc` via internal ARM64 polynomial/Stirling routines called with direct internal `bl`), in-place heapsort (for medians and Benjamini–Hochberg step-up), IEEE-754 decimal formatter, memory allocator (`mmap` anonymous arena), and file I/O syscall (`open`, `lseek`, `mmap`, `write`, `close`, `exit`) lives inside those **1,328 raw ARM64 instructions** (`5,312` bytes of machine code + `666` bytes of `.rodata` constants).

---

## Live Apple M5 Benchmarks (Real Plant Transcriptomes)

Benchmarked on **Apple M5 (10-core CPU, 24 GB unified memory, macOS arm64)** across two published plant–nematode RNA-seq datasets from NCBI GEO. All timings measure **fresh process launch (warmed filesystem cache)**, file I/O, all six pipeline stages, and stdout reporting (`median` of 7 runs after 1 warmup for native binaries, 2 runs for 8-CPU `PyDESeq2`, 1 run for 1-CPU `PyDESeq2`; peak memory is median peak RSS via `/usr/bin/time -l`).

**Benchmark dataset preprocessing & design note:** Both GEO count matrices are filtered to genes with `total_count >= 10` across the 12 selected libraries (`44,414` soybean genes; `33,890` tomato genes) and evaluated under a two-group `~ condition` design (pooling two RILs in `GSE233370` and two infection timepoints in `GSE232828`) as controlled computational benchmarks rather than full biological re-analyses of the original multi-factor studies.

### 1. Soybean Cyst Nematode (`GSE233370` — *Glycine max*, 44,414 expressed genes × 12 libraries)
*Source: Sultana, M. S., et al. (2024), Molecular Plant-Microbe Interactions (MPMI), PMID 39392447 — SCN Race 3 vs. uninfected root control (RILs 072 & 137 pooled, `total_count >= 10`).*

| Implementation | Threads | Median Time | Speedup vs 1-CPU | Speedup vs 8-CPU | Peak RAM (RSS) | Deployable Size |
|---|---:|---:|---:|---:|---:|---:|
| **`build/silicon_deseq2` (Raw ARM64)** | **1** | **`392.16 ms`** | **`74.91×`** | **`25.50×`** | **`7.47 MiB`** | **`16.25 KiB`** |
| `build/c_deseq2` (`clang -O3`, matched algo) | 1 | `325.52 ms` | `90.24×` | `30.71×` | `8.58 MiB` | `33.65 KiB` |
| `PyDESeq2 0.7.0` (`n_cpus=8`) | 8 | `9,998.48 ms` | `2.94×` | `1.00×` | `385.88 MiB` | `171.67 MiB`* |
| `PyDESeq2 0.7.0` (`n_cpus=1`) | 1 | `29,375.50 ms` | `1.00×` | `0.34×` | `309.22 MiB` | `171.67 MiB`* |

### 2. Tomato Root-Knot Nematode (`GSE232828` — *Solanum lycopersicum*, 33,890 expressed genes × 12 libraries)
*Source: Ozdemir, S., Piya, S., Lopes-Caitar, V. S., Coffey, N., Rice, J. H., & Hewezi, T. (2024), Horticulture Research 11, uhae206 (PMC11403207) — Meloidogyne incognita gall vs. control root (pooled timepoints, `total_count >= 10`).*

| Implementation | Threads | Median Time | Speedup vs 1-CPU | Speedup vs 8-CPU | Peak RAM (RSS) | Deployable Size |
|---|---:|---:|---:|---:|---:|---:|
| **`build/silicon_deseq2` (Raw ARM64)** | **1** | **`308.88 ms`** | **`76.81×`** | **`25.73×`** | **`6.02 MiB`** | **`16.25 KiB`** |
| `build/c_deseq2` (`clang -O3`, matched algo) | 1 | `262.40 ms` | `90.42×` | `30.29×` | `6.94 MiB` | `33.65 KiB` |
| `PyDESeq2 0.7.0` (`n_cpus=8`) | 8 | `7,948.45 ms` | `2.99×` | `1.00×` | `346.09 MiB` | `171.67 MiB`* |
| `PyDESeq2 0.7.0` (`n_cpus=1`) | 1 | `23,726.16 ms` | `1.00×` | `0.34×` | `287.53 MiB` | `171.67 MiB`* |

*\*`171.67 MiB` is the measured sum of the 8 installed core Python distributions (`pydeseq2`, `anndata`, `scipy`, `pandas`, `numpy`, `h5py`, `scikit-learn`, `formulaic`) excluding the Python interpreter itself and `statsmodels`.*

<p align="center">
  <img src="assets/benchmark_speedup.png" alt="DESeq2 End-to-End Latency and Speedup on Real Plant Transcriptomes" width="100%">
</p>

<p align="center">
  <img src="assets/footprint_and_volcano.png" alt="Minimal-Footprint ARM64 Binary and Live Soybean SCN Volcano Plot" width="100%">
</p>

### Raw ARM64 vs. Algorithmically Matched `clang -O3` C
`baselines/c/deseq2.c` implements the **exact same algorithm** as `silicon/kernel_deseq2.py` (closed-form two-group means, single 30-evaluation Cox-Reid APL golden-section search per MLE and MAP pass with zero-count shortcut and cached `log(mu)`, fixed 10-iteration Gamma-IRLS trend with `ratio < 15.0`, fixed 10-iteration final 2×2 NB-GLM IRLS, and a single p-value sort) compiled with Apple Clang 21 (`clang -O3 -mcpu=native -Wall -Wextra -Werror -lm`).

- **Throughput (`0.83×`–`0.85×` of `clang -O3`):** Matched `C -O3` finishes in `325.5 ms` (Soybean) and `262.4 ms` (Tomato), roughly `18%`–`20%` faster than `build/silicon_deseq2` (`392.2 ms` and `308.9 ms`). Apple Clang's optimizing backend + Apple's hand-tuned `libSystem` `libm` (`lgamma`, `log`, `exp`) outperforms our 1,328-instruction hand-assembled scalar ARM64 routines (which call internal polynomial/Stirling subroutines via `bl` with zero `libm` calls and simple scalar loops).
- **Footprint & RAM:** `build/silicon_deseq2` reaches `83%`–`85%` of Apple Clang 21 `-O3` speed with **zero compiler**, **zero external symbol imports**, **`2.07×` smaller executable** (`16.25 KiB` vs `33.65 KiB`), and **`13%` lower peak RSS** (`7.47` vs `8.58 MiB` on Soybean; `6.02` vs `6.94 MiB` on Tomato).
- **Algorithmic agreement:** Both `build/silicon_deseq2` and matched `build/c_deseq2` produce identical DEG calls (`19,536` Soybean DEGs, Jaccard `0.99980`; `4,361` Tomato DEGs, Jaccard `0.99748`), confirming that the small remaining discrepancy vs `PyDESeq2` comes from the shared fixed-iteration algorithm rather than our internal ARM64 math subroutines.

---

## Statistical Parity vs. `PyDESeq2 0.7.0`

All metrics compare `build/silicon_deseq2` directly against `PyDESeq2 0.7.0` (`design="~condition"`, `refit_cooks=False`, `cooks_filter=False`, `independent_filter=False`) across every expressed gene:

| Metric | Soybean SCN (`GSE233370`, 44,414 genes) | Tomato RKN (`GSE232828`, 33,890 genes) |
|---|---:|---:|
| **Size factor max `\|Δ\|`** | `3.99 × 10⁻¹⁰` | `4.36 × 10⁻¹⁰` |
| **Dispersion trend `(a0, a1)`** | `(0.03099, 15.645)` vs `(0.03097, 15.682)` (`\|Δa1\| = 0.037`) | `(0.08048, 17.776)` vs `(0.08031, 17.904)` (`\|Δa1\| = 0.128`) |
| **Prior log-dispersion variance** | `0.5863` vs `0.5851` | `1.1436` vs `1.1340` |
| **`log2FoldChange` Pearson `r`** | **`1.000000`** (`median \|Δ\| = 1.85e-7`) | **`1.000000`** (`median \|Δ\| = 7.58e-7`) |
| **Wald `stat` Pearson `r`** | **`1.000000`** (`median \|Δ\| = 3.81e-4`) | **`1.000000`** (`median \|Δ\| = 3.86e-4`) |
| **Significant DEGs (`padj < 0.05`)** | `19,536` vs `19,532` (`100.00%` recall) | `4,361` vs `4,350` (`100.00%` recall) |
| **DEG Jaccard / F1 (`padj < 0.05`)** | **`0.99980`** / **`0.99990`** | **`0.99748`** / **`0.99874`** |
| **Top-5 DEG rank order match** | **5 / 5 exact** | **5 / 5 exact** |

### Worst-Case Per-Gene Discrepancies (`build/silicon_deseq2` vs. `PyDESeq2 0.7.0`)

Because global Pearson correlations and medians can mask individual outliers, the maximum absolute per-gene differences across all `44,414` soybean genes and `33,890` tomato genes are reported explicitly below (matched `build/c_deseq2` exhibits virtually identical maxima):

| Maximum Absolute Difference (`max \|Δ\|`) | Soybean SCN (`GSE233370`) | Tomato RKN (`GSE232828`) |
|---|---:|---:|
| **`log2FoldChange`** | `0.001065` | `0.000567` |
| **`lfcSE`** | `0.065902` | `0.101710` |
| **Wald `stat`** | `0.321777` | `0.122091` |
| **Raw `pvalue`** | `0.058365` | `0.059330` |
| **BH-adjusted `padj`** | `0.088048` | `0.061747` |

### Top-5 Soybean SCN DEGs (`build/silicon_deseq2` live output on `GSE233370`)

| Rank | Gene ID | `baseMean` | `log2FoldChange` | `lfcSE` | Wald `stat` | BH `padj` |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **`Glyma.09G040400`** | `4,003.40` | `+10.9681` | `0.3204` | `+34.228` | `4.17 × 10⁻²⁵²` |
| 2 | **`Glyma.07G243600`** | `8,514.35` | `+4.4611` | `0.1734` | `+25.734` | `1.09 × 10⁻¹⁴¹` |
| 3 | **`Glyma.07G243500`** | `37,566.42` | `+5.9655` | `0.2421` | `+24.636` | `7.79 × 10⁻¹³⁰` |
| 4 | **`Glyma.15G062400`** | `9,395.13` | `+5.8737` | `0.2477` | `+23.714` | `2.89 × 10⁻¹²⁰` |
| 5 | **`Glyma.11G062500`** | `5,205.72` | `+5.0035` | `0.2177` | `+22.981` | `6.41 × 10⁻¹¹³` |

### Top-5 Tomato RKN DEGs (`build/silicon_deseq2` live output on `GSE232828`)

| Rank | Gene ID | `baseMean` | `log2FoldChange` | `lfcSE` | Wald `stat` | BH `padj` |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **`gene:Solyc08g013930.4`** | `999.64` | `-2.9739` | `0.1776` | `-16.746` | `2.06 × 10⁻⁵⁸` |
| 2 | **`gene:Solyc01g107710.2`** | `551.28` | `-3.2605` | `0.2277` | `-14.321` | `2.74 × 10⁻⁴²` |
| 3 | **`gene:Solyc05g055320.3`** | `461.61` | `-2.9784` | `0.2160` | `-13.790` | `3.29 × 10⁻³⁹` |
| 4 | **`gene:Solyc01g097680.2`** | `2,478.04` | `-4.5995` | `0.3465` | `-13.273` | `2.82 × 10⁻³⁶` |
| 5 | **`gene:Solyc01g107720.3`** | `353.29` | `-3.0261` | `0.2317` | `-13.063` | `3.63 × 10⁻³⁵` |

---

## Proof of Raw Silicon (Verified via `otool`, `nm`, & `codesign`)

Inspecting `build/silicon_deseq2` with Apple's native tools confirms **1,328 raw ARM64 instructions**, **21 static XNU `svc #0x80` syscall sites**, **zero undefined symbols (`nm -u` is empty)**, **zero external function calls** (every `bl` targets an internal code address inside `__TEXT`), and an inline ad-hoc SHA-256 `CS_CodeDirectory` accepted directly by the macOS kernel loader:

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
(empty — zero undefined symbols)

$ codesign -dvv build/silicon_deseq2
Format=Mach-O thin (arm64)
CodeDirectory v=20400 size=231 flags=0x20002(adhoc,linker-signed) hashes=4+0 location=embedded
Signature=adhoc

$ codesign -vvv build/silicon_deseq2
build/silicon_deseq2: valid on disk
build/silicon_deseq2: satisfies its Designated Requirement
```

---

## Quick Start

Requires macOS on Apple Silicon (`arm64`) and Python 3.11+ (for emitting the binary from pure stdlib; zero third-party packages required to build or run `build/silicon_deseq2`).

```bash
# 1. Emit the signed 16.25 KiB raw ARM64 executable (pure Python stdlib, <50 ms)
PYTHONPATH=. python3 silicon/kernel_deseq2.py

# 2. Run directly on 44,414 soybean SCN genes (GSE233370) — finishes in ~392 ms
./build/silicon_deseq2 data/gse233370_soybean_scn.bin

# 3. Run on 33,890 tomato RKN genes (GSE232828) and dump full (G x 6) float64 results table
./build/silicon_deseq2 data/gse232828_tomato_rkn.bin /tmp/tomato_results.bin

# 4. Run all 6 local verification gates (hygiene, emission, matched C -O3 build, ruff, pytest parity, SHA-256 receipts)
bash scripts/verify.sh
```

### Independent Cross-Check with `PyDESeq2`

```python
import struct, numpy as np, pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

with open("data/gse233370_soybean_scn.bin", "rb") as f:
    magic, G, M, P = struct.unpack("<8sQQQ", f.read(32))
    X = np.fromfile(f, dtype=np.float64, count=M * P).reshape(M, P)
    K = np.fromfile(f, dtype=np.uint32, count=G * M).reshape(G, M)

counts = pd.DataFrame(K.T.astype(int), index=[f"S{i}" for i in range(M)])
meta = pd.DataFrame({"condition": [f"c{int(v)}" for v in X[:, 1]]}, index=counts.index)
dds = DeseqDataSet(counts=counts, metadata=meta, design="~condition", refit_cooks=False, quiet=True)
dds.deseq2()
ds = DeseqStats(dds, contrast=["condition", "c1", "c0"], cooks_filter=False, independent_filter=False, quiet=True)
ds.summary()
print(ds.results_df.loc[ds.results_df["padj"] < 0.05].shape)  # (19532, 6)
```

---

## Repository Architecture

```text
deseq2-silicon/
├── silicon/
│   ├── arm64.py              # Pure-stdlib 32-bit ARM64/NEON instruction encoder
│   ├── macho.py              # Minimal Apple Silicon Mach-O builder + inline SHA-256 CS_CodeDirectory
│   ├── runtime_helpers.py    # Direct XNU svc #0x80 I/O & IEEE-754 decimal printer helpers
│   └── kernel_deseq2.py      # Two-group 6-stage DESeq2 machine-code emitter -> build/silicon_deseq2
├── baselines/
│   ├── c/deseq2.c            # Algorithmically matched C baseline (clang -O3 -mcpu=native -lm)
│   └── python/bench_pydeseq2.py  # PyDESeq2 0.7.0 oracle runner (1-CPU & 8-CPU)
├── benchmarks/
│   ├── run_benchmarks.py     # Multi-run wall-clock, peak RSS & numerical accuracy harness
│   ├── plot_results.py       # Speedup, footprint & volcano plot generator
│   └── results_apple_m5.json # Verified Apple M5 benchmark & accuracy telemetry
├── data/
│   ├── gse233370_soybean_scn.bin  # Real GSE233370 count matrix (44,414 x 12, C2SDEQ01)
│   ├── gse232828_tomato_rkn.bin   # Real GSE232828 count matrix (33,890 x 12, C2SDEQ01)
│   ├── gse233370_genes.txt        # Glycine max gene identifiers
│   ├── gse232828_genes.txt        # Solanum lycopersicum gene identifiers
│   └── manifest.json              # SHA-256 integrity receipts & dataset metadata
├── tests/
│   ├── conftest.py                # Emits build/silicon_deseq2 if missing
│   ├── test_arm64_encoder.py      # Opcode bit-pattern verification
│   ├── test_deseq2_parity.py      # Full statistical parity tests vs PyDESeq2 oracles
│   └── test_binary_hygiene.py     # Zero-import, opcode/syscall, signature, size & path-hygiene tests
├── scripts/verify.sh              # 6-gate local CI verification script
└── assets/
    ├── header.jpg                 # Repository header artwork
    ├── benchmark_speedup.png      # Apple M5 latency & speedup chart
    └── footprint_and_volcano.png  # Footprint, RAM & Soybean SCN volcano plot
```

---

## Scope & Honest Limitations

- **Supported design:** Two-group factorial contrast (`~ condition`, `P = 2` design columns: intercept + binary treatment indicator) with arbitrary gene count `G` and sample count `M` in `C2SDEQ01` binary format. Multi-factor formulas (`~ batch + condition`), interaction terms, Cook's distance outlier replacement (`refit_cooks=True`), and independent filtering are out of scope for this `16.25 KiB` kernel.
- **Kernel numerical & input-validation limitations:**
  - **Fixed iteration budgets:** Stage 3 Gamma-IRLS trend fitting and Stage 5 NB-GLM IRLS run fixed 10-iteration loops without per-gene early-stopping convergence checks; dispersion MLE and MAP each use 28-step golden-section search (30 evaluations per search).
  - **All-zero gene handling:** Stage 6 Benjamini–Hochberg adjustment includes all `G` rows in the BH denominator rather than excluding all-zero genes (the shipped filtered matrices have `total_count >= 10` per gene, so no all-zero genes are present).
  - **Minimal header checks:** `build/silicon_deseq2` checks `P >= 2` rather than rejecting `P > 2` (extra columns are ignored), does not validate `file_size >= 32 + 8*M*P + 4*G*M` against truncated inputs, falls back to unit size factors (`1.0`) if no gene has all-positive counts, and floors empty group counts (`n0 == 0` or `n1 == 0`) to `1`.
  - **Reference validation:** Numerical parity is verified against `PyDESeq2 0.7.0`, not directly against R/Bioconductor `DESeq2`.
- **Boundary DEG count difference (`0.02%`–`0.25%`):** On Soybean SCN (`19,536` vs `19,532` DEGs, `Jaccard = 0.99980`) and Tomato RKN (`4,361` vs `4,350` DEGs, `Jaccard = 0.99748`), **`100.00%` of `PyDESeq2` DEGs are recovered** while `4` soybean and `11` tomato genes cross the `padj < 0.05` boundary (`0.04904–0.049998` in ARM64 vs `0.05004–0.05063` in `PyDESeq2` for the 11 discordant tomato genes). The effect of swapping our internal `erfc` for exact `scipy.special.erfc` on the DEG calls is not measured by any committed script or output in this repository; matched `C -O3` (using Apple `libm`) produces the same `19,536` / `4,361` counts; the small shifts originate upstream in dispersion trend and MAP fitting (e.g., `a1` differs by `0.037` on Soybean and `0.128` on Tomato relative to `PyDESeq2`'s Gamma GLM / L-BFGS-B solvers).
- **Target platform:** Apple Silicon (`arm64`) macOS (XNU syscall ABI via `svc #0x80` + Mach-O 16 KiB VM page alignment). The statistical kernel is self-contained and portable to Linux `aarch64` ELF by swapping the Mach-O header and 6 syscall numbers.

---

## References

1. **Love, M. I., Huber, W., & Anders, S. (2014).** Moderated estimation of fold change and dispersion for RNA-seq data with DESeq2. *Genome Biology*, 15(12), 550.
2. **Muzellec, B., Teleńczuk, M., Cabeli, V., & Andreux, M. (2023).** PyDESeq2: a python package for bulk RNA-seq differential expression analysis. *Bioinformatics*, 39(9), btad547.
3. **Sultana, M. S., et al. (2024).** *Differential Transcriptome Reprogramming Induced by the Soybean Cyst Nematode Type 0 and Type 1.2.5.7 During Resistant and Susceptible Interactions.* *Molecular Plant-Microbe Interactions (MPMI)*, PMID 39392447 (`GSE233370`).
4. **Ozdemir, S., Piya, S., Lopes-Caitar, V. S., Coffey, N., Rice, J. H., & Hewezi, T. (2024).** *Local and systemic transcriptome and spliceome reprogramming induced by the root-knot nematode Meloidogyne incognita in tomato.* *Horticulture Research*, 11, uhae206, PMC11403207 (`GSE232828`).

---

## License

MIT License — Copyright (c) 2026 Mst Shamira Sultana. See [LICENSE](LICENSE).
