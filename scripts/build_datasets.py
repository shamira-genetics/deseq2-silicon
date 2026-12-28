#!/usr/bin/env python3
"""Reproducible NCBI GEO-to-C2SDEQ01 dataset builder (Python stdlib only).

Downloads the primary HTSeq count workbooks for GSE233370 (soybean SCN) and
GSE232828 (tomato RKN) from NCBI GEO FTP, verifies their pinned SHA-256
digests, extracts the exact 12 libraries listed in data/manifest.json,
excludes HTSeq meta-rows (prefix '__'), filters rows to total_count >= 10,
emits C2SDEQ01 binary matrices and gene lists, and verifies output SHA-256
receipts against data/manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import struct
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from typing import Iterator

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
MAGIC = b"C2SDEQ01"
MIN_TOTAL_COUNT = 10

_CELL_REF_RE = re.compile(r"^([A-Z]+)")
_XML_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_verified(url: str, dest: pathlib.Path, expected_sha256: str) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        actual = _sha256_file(dest)
        if actual == expected_sha256:
            return dest
        dest.unlink()

    print(f"Downloading {url} -> {dest}")
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, tmp_dest.open("wb") as out:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        actual = _sha256_file(tmp_dest)
        if actual != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {url}: got {actual}, expected {expected_sha256}"
            )
        tmp_dest.replace(dest)
    finally:
        if tmp_dest.exists():
            tmp_dest.unlink()
    return dest


def _iter_xlsx_rows(xlsx_path: pathlib.Path) -> Iterator[list[str | None]]:
    """Stream rows from the first worksheet of an .xlsx file using stdlib only."""
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            with zf.open("xl/sharedStrings.xml") as ss_fh:
                for _ev, elem in ET.iterparse(ss_fh, events=("end",)):
                    if elem.tag == f"{_XML_NS}si":
                        shared_strings.append("".join(elem.itertext()))
                        elem.clear()

        sheet_name = "xl/worksheets/sheet1.xml"
        if sheet_name not in zf.namelist():
            sheets = sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet"))
            if not sheets:
                raise ValueError(f"No worksheet XML found in {xlsx_path}")
            sheet_name = sheets[0]

        with zf.open(sheet_name) as ws_fh:
            for _ev, elem in ET.iterparse(ws_fh, events=("end",)):
                if elem.tag != f"{_XML_NS}row":
                    continue
                row_vals: list[str | None] = []
                for cell in elem:
                    if cell.tag != f"{_XML_NS}c":
                        continue
                    ref = cell.attrib.get("r", "")
                    m = _CELL_REF_RE.match(ref)
                    col_idx = _col_letters_to_index(m.group(1)) if m else len(row_vals)
                    while len(row_vals) <= col_idx:
                        row_vals.append(None)

                    ctype = cell.attrib.get("t", "")
                    if ctype == "s":
                        v_el = cell.find(f"{_XML_NS}v")
                        val = shared_strings[int(v_el.text)] if v_el is not None and v_el.text else None
                    elif ctype == "inlineStr":
                        val = "".join(cell.itertext())
                    else:
                        v_el = cell.find(f"{_XML_NS}v")
                        val = v_el.text if v_el is not None else None
                    row_vals[col_idx] = val
                yield row_vals
                elem.clear()


def _parse_int_count(raw: str | None) -> int:
    if raw is None or raw == "":
        return 0
    val = int(round(float(raw)))
    if val < 0 or val > 0xFFFFFFFF:
        raise ValueError(f"Count out of uint32 range: {val}")
    return val


def _extract_matrix(
    xlsx_path: pathlib.Path,
    samples: list[dict],
) -> tuple[list[str], list[list[int]]]:
    rows_iter = _iter_xlsx_rows(xlsx_path)
    header = [str(v).strip() if v is not None else "" for v in next(rows_iter)]

    # Detect paired (gene_id, count) column layout used by GSE232828_HTSEQ_COUNTS.xlsx
    is_paired = len(header) >= 2 and len(header) % 2 == 0 and header[0] == header[1] and header[0] != ""

    if is_paired:
        sample_to_count_col: dict[str, int] = {}
        gene_cols: list[int] = []
        for idx in range(0, len(header), 2):
            if header[idx] != header[idx + 1]:
                raise ValueError(f"Expected paired header at columns {idx}/{idx + 1} in {xlsx_path}")
            sample_to_count_col[header[idx]] = idx + 1
            gene_cols.append(idx)
        sel_cols = [sample_to_count_col[s["source_column"]] for s in samples]
    else:
        col_map = {name: idx for idx, name in enumerate(header)}
        sel_cols = [col_map[s["source_column"]] for s in samples]
        gene_cols = [0]

    genes: list[str] = []
    counts: list[list[int]] = []
    max_col = max(max(sel_cols), max(gene_cols))

    for row in rows_iter:
        if not row or row[0] is None:
            continue
        gene = str(row[0]).strip()
        if not gene or gene.startswith("__"):
            continue
        if len(row) <= max_col:
            raise ValueError(f"Short row for gene {gene!r} in {xlsx_path}")
        if is_paired:
            for gc in gene_cols[1:]:
                other = str(row[gc]).strip() if row[gc] is not None else ""
                if other != gene:
                    raise ValueError(
                        f"Mismatched paired gene ID at col {gc}: {other!r} != {gene!r}"
                    )
        vals = [_parse_int_count(row[c]) for c in sel_cols]
        if sum(vals) >= MIN_TOTAL_COUNT:
            genes.append(gene)
            counts.append(vals)

    return genes, counts


def _write_c2sdeq01(
    bin_path: pathlib.Path,
    genes_path: pathlib.Path,
    samples: list[dict],
    genes: list[str],
    counts: list[list[int]],
) -> tuple[str, int, str]:
    g_count = len(genes)
    m_count = len(samples)
    p_count = 2

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    genes_path.parent.mkdir(parents=True, exist_ok=True)

    parts = [struct.pack("<8sQQQ", MAGIC, g_count, m_count, p_count)]
    for s in samples:
        parts.append(struct.pack("<dd", 1.0, float(s["condition"])))
    row_fmt = f"<{m_count}I"
    for row in counts:
        parts.append(struct.pack(row_fmt, *row))
    raw_bin = b"".join(parts)
    bin_path.write_bytes(raw_bin)

    raw_genes = ("\n".join(genes) + "\n").encode("utf-8")
    genes_path.write_bytes(raw_genes)

    return (
        hashlib.sha256(raw_bin).hexdigest(),
        len(raw_bin),
        hashlib.sha256(raw_genes).hexdigest(),
    )


def build_all(cache_dir: pathlib.Path, out_dir: pathlib.Path, verify_only: bool) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    target_dir = pathlib.Path(tempfile.mkdtemp(prefix="deseq2_geo_verify_")) if verify_only else out_dir

    try:
        for entry in manifest["files"]:
            name = entry["name"]
            url = entry["source_url"]
            src_sha = entry["source_sha256"]
            samples = sorted(entry["samples"], key=lambda s: s["column_idx"])
            expected_indices = list(range(entry["M"]))
            if [s["column_idx"] for s in samples] != expected_indices:
                raise ValueError(f"{name}: samples column_idx must cover 0..{entry['M'] - 1}")

            src_name = pathlib.Path(url).name
            xlsx_path = _download_verified(url, cache_dir / src_name, src_sha)
            genes, counts = _extract_matrix(xlsx_path, samples)
            if len(genes) != entry["G"]:
                raise ValueError(f"{name}: extracted {len(genes)} genes, expected {entry['G']}")

            bin_out = target_dir / pathlib.Path(entry["file"]).name
            genes_out = target_dir / pathlib.Path(entry["genes_file"]).name
            bin_sha, bin_size, genes_sha = _write_c2sdeq01(bin_out, genes_out, samples, genes, counts)

            if bin_size != entry["size_bytes"]:
                raise ValueError(f"{name}: size mismatch ({bin_size} != {entry['size_bytes']})")
            if bin_sha != entry["sha256"]:
                raise ValueError(f"{name}: binary SHA-256 mismatch ({bin_sha} != {entry['sha256']})")
            if genes_sha != entry["genes_file_sha256"]:
                raise ValueError(
                    f"{name}: genes SHA-256 mismatch ({genes_sha} != {entry['genes_file_sha256']})"
                )
            print(
                f"VERIFIED {name} ({entry['geo_accession']}): "
                f"{len(genes):,} genes x {len(samples)} GSMs -> exact SHA-256 match"
            )
    finally:
        if verify_only:
            for p in target_dir.iterdir():
                p.unlink()
            target_dir.rmdir()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "build" / "geo_cache",
        help="Directory for cached primary NCBI GEO workbooks (default: build/geo_cache)",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=REPO_ROOT / "data",
        help="Output directory for C2SDEQ01 .bin and *_genes.txt files (default: data)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Build into a temporary directory and assert exact SHA-256 match against data/manifest.json",
    )
    args = parser.parse_args()
    build_all(args.cache_dir, args.out_dir, args.verify_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
