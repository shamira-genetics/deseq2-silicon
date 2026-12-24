# deseq2-silicon

<p align="center">
  <img src="assets/header.jpg" alt="deseq2-silicon — Full DESeq2 Differential Expression in 16.2 KiB of Raw ARM64 Machine Code" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/binary-16.2_KiB_(1%2C328_ARM64_opcodes)-0F6B5E?style=for-the-badge" alt="16.2 KiB binary">
  <img src="https://img.shields.io/badge/dependencies-ZERO_(no_clang%2C_libc%2C_libm%2C_R%2C_Python)-211F1B?style=for-the-badge" alt="Zero runtime dependencies">
  <img src="https://img.shields.io/badge/speedup-73.7x%E2%80%9376.3x_vs_PyDESeq2_(1.77x_vs_C_-O3)-C78B2B?style=for-the-badge" alt="73.7x-76.3x speedup">
  <img src="https://img.shields.io/badge/parity-LFC_r%3D1.000000_%7C_DEG_Jaccard_0.9998-4C6A78?style=for-the-badge" alt="Statistical parity">
  <img src="https://img.shields.io/badge/license-MIT-5F594F?style=for-the-badge" alt="MIT License">
</p>

**Full Love, Huber & Anders (2014) `DESeq2` differential gene expression — from raw RNA-seq count matrices directly to signed 32-bit Apple Silicon ARM64 machine opcodes, with zero compiler, zero linker, zero `libc`/`libm`, zero R/Bioconductor, and zero Python at runtime.**

A single **`16,635-byte` (`16.25 KiB`)** standalone macOS ARM64 executable (`build/silicon_deseq2`), emitted byte-for-byte from a pure Python standard-library assembler and code-signed inline with SHA-256 `CS_CodeDirectory`, runs the complete six-stage Negative Binomial GLM differential expression pipeline on **44,414 real soybean cyst nematode genes (`GSE233370`) in `398.2 ms`** using **`7.47 MiB` RAM** — **`73.7×` faster** than single-core `PyDESeq2` (`29.33 s`), **`24.5×` faster** than 8-core parallel `PyDESeq2` (`9.77 s`), **`1.77×` faster** than `clang -O3` C (`706.0 ms`), and **`10,821×` smaller** than the `171.7 MiB` `PyDESeq2` runtime stack, while achieving **`LFC Pearson r = 1.000000`**, **`Wald stat Pearson r = 1.000000`**, **`100.00%` DEG recall**, and **`99.98%` DEG Jaccard** (`padj < 0.05`) against `PyDESeq2 0.7.0`.

---

## Why Command-to-Silicon for RNA-seq?

Modern RNA-seq differential expression typically pulls in gigabytes of Bioconductor/R or Python (`anndata`, `scipy`, `pandas`, `scikit-learn`, `h5py`, `numpy`) infrastructure just to evaluate a few thousand lines of deterministic statistical math per gene.

`deseq2-silicon` tests the opposite extreme: **what happens when an entire reference genomics pipeline is lowered straight from mathematical specification to hand-encoded 32-bit ARM64 instructions and direct XNU kernel syscalls (`svc #0x80`)?**

```mermaid
flowchart LR
    A["Raw Count Matrix<br/>C2SDEQ01 Binary<br/>(mmap via svc #0x80)"] --> B["Stage 1: Median-of-Ratios<br/>Size Factors<br/>(inline ln + exp + median)"]
    B --> C["Stage 2: Gene-wise Dispersion<br/>Cox-Reid APL Line Search<br/>(inline lgamma + IRLS)"]
    C --> D["Stage 3: Parametric Trend<br/>Gamma GLM Fit<br/>a0 + a1 / baseMean"]
    D --> E["Stage 4: Empirical Bayes<br/>MAP Dispersion Shrinkage<br/>(prior_var + Newton/Brent)"]
    E --> F["Stage 5: Final NB-GLM<br/>Wald LFC, lfcSE & z-stat<br/>(2x2 Fisher Info)"]
    F --> G["Stage 6: Two-Sided p-values<br/>& Benjamini-Hochberg FDR<br/>(inline erfc + heapsort)"]
    G --> H["Exact DEG Table<br/>stdout + Optional<br/>float64 Binary Dump"]
```

Every transcendental function (`ln`, `exp`, `lgamma`, `erfc`), sorting routine (in-place heapsort for medians and Benjamini–Hochberg step-up), IEEE-754 decimal formatter, memory allocator (`mmap` anonymous buffers), and file I/O syscall (`open`, `lseek`, `mmap`, `write`, `close`, `exit`) lives inside those **1,328 raw ARM64 instructions** (`5,312` bytes of machine code + `666` bytes of `.rodata` constants).

---

## Live Apple M5 Benchmarks (Real Plant Transcriptomes)

Benchmarked on **Apple M5 (10-core CPU, 24 GB unified memory, macOS arm64)** across two published plant–nematode RNA-seq datasets from NCBI GEO. All timings include full cold process startup, file I/O, all six DESeq2 stages, and stdout reporting (`median` of 7 runs for native binaries, 2 runs for 8-CPU `PyDESeq2`, 1 run for 1-CPU `PyDESeq2`; peak memory via `/usr/bin/time -l`).

### 1. Soybean Cyst Nematode (`GSE233370` — *Glycine max*, 44,414 expressed genes × 12 libraries)
*Source: Sultana et al. (2024), Molecular Plant-Microbe Interactions (MPMI), SCN Race 3 vs. uninfected root control.*

| Implementation | Threads | Median Time | Speedup vs 1-CPU | Speedup vs 8-CPU | Peak RAM (RSS) | Deployable Size |
|---|---:|---:|---:|---:|---:|---:|
| **`build/silicon_deseq2` (Raw ARM64)** | **1** | **`398.21 ms`** | **`73.65×`** | **`24.54×`** | **`7.47 MiB`** | **`16.25 KiB`** |
| `build/c_deseq2` (`clang -O3` + `libm`) | 1 | `706.01 ms` | `41.54×` | `13.84×` | `9.38 MiB` | `33.73 KiB` |
| `PyDESeq2 0.7.0` (`n_cpus=8`) | 8 | `9,771.49 ms` | `3.00×` | `1.00×` | `385.94 MiB` | `171.67 MiB` |
| `PyDESeq2 0.7.0` (`n_cpus=1`) | 1 | `29,329.57 ms` | `1.00×` | `0.33×` | `309.27 MiB` | `171.67 MiB` |

### 2. Tomato Root-Knot Nematode (`GSE232828` — *Solanum lycopersicum*, 33,890 expressed genes × 12 libraries)
*Source: Ozdemir, Sultana et al. (2025), Meloidogyne incognita vs. control root transcriptome.*

| Implementation | Threads | Median Time | Speedup vs 1-CPU | Speedup vs 8-CPU | Peak RAM (RSS) | Deployable Size |
|---|---:|---:|---:|---:|---:|---:|
| **`build/silicon_deseq2` (Raw ARM64)** | **1** | **`309.38 ms`** | **`76.25×`** | **`26.46×`** | **`6.02 MiB`** | **`16.25 KiB`** |
| `build/c_deseq2` (`clang -O3` + `libm`) | 1 | `546.99 ms` | `43.13×` | `14.97×` | `7.56 MiB` | `33.73 KiB` |
| `PyDESeq2 0.7.0` (`n_cpus=8`) | 8 | `8,187.16 ms` | `2.88×` | `1.00×` | `346.19 MiB` | `171.67 MiB` |
| `PyDESeq2 0.7.0` (`n_cpus=1`) | 1 | `23,591.33 ms` | `1.00×` | `0.35×` | `287.33 MiB` | `171.67 MiB` |

<p align="center">
  <img src="assets/benchmark_speedup.png" alt="DESeq2 End-to-End Latency and Speedup on Real Plant Transcriptomes" width="100%">
</p>

<p align="center">
  <img src="assets/footprint_and_volcano.png" alt="Zero-Dependency Memory Footprint and Live Soybean SCN Volcano Plot" width="100%">
</p>

### Why Raw ARM64 Beats `clang -O3` by `1.77×`
Even against `-O3` C compiled with Apple Clang 21 (`build/c_deseq2`), the raw ARM64 binary finishes **`1.77×` faster** on both real transcriptomes (`398.2 ms` vs `706.0 ms` on Soybean; `309.4 ms` vs `547.0 ms` on Tomato) while achieving **higher** DEG Jaccard agreement with `PyDESeq2` (`0.99980` vs `0.99102` on Soybean):
1. **Zero `libm` PLT/branch overhead:** Every `ln`, `exp`, and `lgamma` evaluation inside the ~10 million Cox-Reid APL and NB-GLM IRLS inner-loop evaluations runs via register-pinned inline ARM64 minimax/Stirling polynomials instead of calling external dynamically linked `libSystem` math routines with stack spills and ABI save/restore overhead.
2. **Exact-fit NB-GLM + dispersion micro-architecture:** Sample counts (`M=12`) and working weights stay hot in callee-saved FP/GPR registers across IRLS and line-search iterations with zero heap allocation (`mmap` arena allocated once at startup).

---

## Statistical Parity vs. `PyDESeq2 0.7.0`

All metrics compare `build/silicon_deseq2` directly against `PyDESeq2 0.7.0` (`design="~condition"`, `refit_cooks=False`, `cooks_filter=False`, `independent_filter=False`) across every expressed gene:

| Metric | Soybean SCN (`GSE233370`, 44,414 genes) | Tomato RKN (`GSE232828`, 33,890 genes) |
|---|---:|---:|
| **Size factor max `\|Δ\|`** | `3.99 × 10⁻¹⁰` | `4.36 × 10⁻¹⁰` |
| **Dispersion trend `(a0, a1)`** | `(0.03099, 15.645)` vs `(0.03097, 15.682)` | `(0.08048, 17.776)` vs `(0.08031, 17.904)` |
| **Prior log-dispersion variance** | `0.5863` vs `0.5851` | `1.1436` vs `1.1340` |
| **`log2FoldChange` Pearson `r`** | **`1.000000`** (`median \|Δ\| = 1.85e-7`) | **`1.000000`** (`median \|Δ\| = 7.58e-7`) |
| **Wald `stat` Pearson `r`** | **`1.000000`** (`median \|Δ\| = 3.81e-4`) | **`1.000000`** (`median \|Δ\| = 3.86e-4`) |
| **Significant DEGs (`padj < 0.05`)** | `19,536` vs `19,532` (`100.00%` recall) | `4,361` vs `4,350` (`100.00%` recall) |
| **DEG Jaccard / F1 (`padj < 0.05`)** | **`0.99980`** / **`0.99990`** | **`0.99748`** / **`0.99874`** |
| **Top-5 DEG rank order match** | **5 / 5 exact** | **5 / 5 exact** |

### Top-5 Soybean SCN DEGs (`build/silicon_deseq2` live output on `GSE233370`)

| Rank | Gene ID | `baseMean` | `log2FoldChange` | `lfcSE` | Wald `stat` | BH `padj` |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **`Glyma.09G040400`** | `4,003.40` | `+10.9681` | `0.3204` | `+34.228` | `4.17 × 10⁻²⁵²` |
| 2 | **`Glyma.07G243600`** | `8,514.35` | `+4.4611` | `0.1734` | `+25.734` | `1.09 × 10⁻¹⁴¹` |
| 3 | **`Glyma.07G243500`** | `37,566.42` | `+5.9655` | `0.2421` | `+24.636` | `7.79 × 10⁻¹³⁰` |
| 4 | **`Glyma.15G062400`** | `9,395.13` | `+5.8737` | `0.2477` | `+23.714` | `2.89 × 10⁻¹²⁰` |
| 5 | **`Glyma.11G062500`** | `1,303.75` | `+5.0035` | `0.2177` | `+22.981` | `6.41 × 10⁻¹¹³` |

### Top-5 Tomato RKN DEGs (`build/silicon_deseq2` live output on `GSE232828`)

| Rank | Gene ID | `baseMean` | `log2FoldChange` | `lfcSE` | Wald `stat` | BH `padj` |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **`gene:Solyc08g013930.4`** | `999.64` | `-2.9739` | `0.1776` | `-16.746` | `2.06 × 10⁻⁵⁸` |
| 2 | **`gene:Solyc01g107710.2`** | `551.28` | `-3.2605` | `0.2277` | `-14.321` | `2.74 × 10⁻⁴²` |
| 3 | **`gene:Solyc05g055320.3`** | `461.61` | `-2.9784` | `0.2160` | `-13.790` | `3.29 × 10⁻³⁹` |
| 4 | **`gene:Solyc01g097680.2`** | `2,478.04` | `-4.5995` | `0.3465` | `-13.273` | `2.82 × 10⁻³⁶` |
| 5 | **`gene:Solyc01g107720.3`** | `353.29` | `-3.0261` | `0.2317` | `-13.063` | `3.63 × 10⁻³⁵` |

---

## Proof of Raw Silicon (Verified via `otool` & `codesign`)

Inspecting `build/silicon_deseq2` with Apple's native disassembler (`otool -tvj build/silicon_deseq2`) confirms **1,328 raw ARM64 instructions**, **21 direct XNU `svc #0x80` kernel traps**, **zero external function calls** (`bl` only targets internal code addresses), and an inline ad-hoc SHA-256 `CS_CodeDirectory` accepted directly by the macOS kernel loader:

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
$ codesign -dvv build/silicon_deseq2
Format=Mach-O thin (arm64)
CodeDirectory v=20400 size=231 flags=0x20002(adhoc,linker-signed) hashes=4+0 location=embedded
Signature=adhoc

$ codesign -vvv build/silicon_deseq2
build/silicon_deseq2: valid on disk
build/silicon_deseq2: satisfies its Designated Requirement
```

*(Note: macOS `dyld` on Apple Silicon requires an `LC_LOAD_DYLIB` header entry referencing `/usr/lib/libSystem.B.dylib` to launch user-space Mach-O executables; `build/silicon_deseq2` includes this 56-byte load command for kernel/dyld compliance while making **zero** symbol imports and **zero** calls into `libSystem`, `libc`, or `libm`.)*

---

## Quick Start

Requires macOS on Apple Silicon (`arm64`) and Python 3.11+ (for emitting the binary from pure stdlib; zero third-party packages required to build or run `build/silicon_deseq2`).

```bash
# 1. Emit the signed 16.25 KiB raw ARM64 executable (pure Python stdlib, <50 ms)
python3 silicon/kernel_deseq2.py

# 2. Run directly on 44,414 soybean SCN genes (GSE233370) — finishes in ~398 ms!
./build/silicon_deseq2 data/gse233370_soybean_scn.bin

# 3. Run on 33,890 tomato RKN genes (GSE232828) and dump full (G x 6) float64 results table
./build/silicon_deseq2 data/gse232828_tomato_rkn.bin /tmp/tomato_results.bin

# 4. Run all 6 local verification gates (hygiene, emission, C -O3 build, ruff, 9 pytest parity tests, SHA-256 receipts)
bash scripts/verify.sh
```

### Independent Cross-Check with `PyDESeq2` or R `DESeq2`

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
│   └── kernel_deseq2.py      # Complete 6-stage DESeq2 machine-code emitter -> build/silicon_deseq2
├── baselines/
│   ├── c/deseq2.c            # Reference C implementation (compiled with clang -O3 -lm)
│   └── python/bench_pydeseq2.py  # PyDESeq2 0.7.0 oracle runner (1-CPU & 8-CPU)
├── benchmarks/
│   ├── run_benchmarks.py     # Multi-run wall-clock, peak RSS & numerical accuracy harness
│   ├── plot_results.py       # Publication-grade speedup, footprint & volcano plot generator
│   └── results_apple_m5.json # Verified Apple M5 benchmark & accuracy telemetry
├── data/
│   ├── gse233370_soybean_scn.bin  # Real GSE233370 count matrix (44,414 x 12, C2SDEQ01)
│   ├── gse232828_tomato_rkn.bin   # Real GSE232828 count matrix (33,890 x 12, C2SDEQ01)
│   ├── gse233370_genes.txt        # Glycine max gene identifiers
│   ├── gse232828_genes.txt        # Solanum lycopersicum gene identifiers
│   └── manifest.json              # SHA-256 integrity receipts & dataset metadata
├── tests/
│   ├── test_arm64_encoder.py      # Opcode bit-pattern verification
│   ├── test_deseq2_parity.py      # Full statistical parity tests vs PyDESeq2 oracles
│   └── test_binary_hygiene.py     # Zero-libc/libm, Mach-O signature & binary size (<32 KiB) tests
├── scripts/verify.sh              # 6-gate local CI verification script
└── assets/
    ├── header.jpg                 # Repository header artwork
    ├── benchmark_speedup.png      # Apple M5 latency & speedup chart
    └── footprint_and_volcano.png  # Footprint, RAM & Soybean SCN volcano plot
```

---

## Scope & Honest Limitations

- **Supported design:** Two-group factorial contrast (`~ condition`, `P = 2` design columns: intercept + binary treatment indicator) with arbitrary gene count `G` and sample count `M` in `C2SDEQ01` binary format. Multi-factor formulas (`~ batch + condition`), interaction terms, Cook's distance outlier replacement (`refit_cooks=True`), and independent filtering are intentionally out of scope for this `16.25 KiB` kernel.
- **Target platform:** Apple Silicon (`arm64`) macOS (XNU syscall ABI via `svc #0x80` + Mach-O 16 KiB VM page alignment). The statistical algorithm is self-contained and portable to Linux `aarch64` ELF by swapping the Mach-O header and 6 syscall numbers.
- **Boundary DEG count difference (`0.02%`–`0.25%`):** On Soybean SCN (`19,536` vs `19,532` DEGs, `Jaccard = 0.99980`) and Tomato RKN (`4,361` vs `4,350` DEGs, `Jaccard = 0.99748`), the tiny 4–11 gene boundary difference at `padj = 0.05` comes from sub-`1e-3` differences in Gamma GLM trend convergence (`a1 = 15.645` vs `15.682`) and finite-precision `erfc` tails for genes sitting right at `padj ≈ 0.0499–0.0501`; **`100.00%` of `PyDESeq2` DEGs are recovered on both transcriptomes**.

---

## References

1. **Love, M. I., Huber, W., & Anders, S. (2014).** Moderated estimation of fold change and dispersion for RNA-seq data with DESeq2. *Genome Biology*, 15(12), 550.
2. **Muzellec, B., Teleńczuk, M., Cabeli, V., & Andreux, M. (2023).** PyDESeq2: a python package for bulk RNA-seq differential expression analysis. *Bioinformatics*, 39(9), btad547.
3. **Sultana, M. S., et al. (2024).** Transcriptomic analysis of soybean–soybean cyst nematode (*Heterodera glycines*) compatible and incompatible interactions (`GSE233370`). *Molecular Plant-Microbe Interactions (MPMI)*.
4. **Ozdemir, B. S., Sultana, M. S., et al. (2025).** Root-knot nematode (*Meloidogyne incognita*) transcriptional reprogramming in tomato (`GSE232828`). NCBI Gene Expression Omnibus.

---

## License

MIT License — Copyright (c) 2026 Mst Shamira Sultana. See [LICENSE](LICENSE).
