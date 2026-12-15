# -*- coding: utf-8 -*-
"""Parquet per-read output for the DMS pipeline (experimental).

Provides a streaming ParquetRecordWriter (same API as CsvgzRecordWriter)
and standalone conversion utilities between csv.gz and Parquet formats.
Parquet offers faster columnar queries, predicate pushdown on status codes,
and multi-threaded read/write.

This module is behind the ``output_db_parquet`` config flag (default False).
It requires ``pyarrow`` (available in the debug setup profile).

Column schema
-------------
Column names are imported from ``pe_aln_allout_csvgz._HEADER_FIELDS``
(single source of truth). Type overrides for integer columns are defined
in ``_TYPE_OVERRIDES_INT32`` and ``_TYPE_OVERRIDES_INT8`` below; all other
columns default to ``pa.string()``. Adding new string columns to
``_HEADER_FIELDS`` requires no change here.

Usage
-----
Convert csv.gz to parquet::

    from pe_aln_allout_parquet import csvgz_to_parquet
    csvgz_to_parquet("results.csv.gz", "results.parquet")

Convert parquet back to csv.gz::

    from pe_aln_allout_parquet import parquet_to_csvgz
    parquet_to_csvgz("results.parquet", "results.csv.gz")

Read parquet for queries::

    from pe_aln_allout_parquet import read_parquet
    table = read_parquet("results.parquet")
    # table is a pyarrow.Table; use table.to_pandas() for DataFrame

Standalone conversion (e.g. from CLI)::

    python pe_aln_allout_parquet.py to-parquet results.csv.gz
    python pe_aln_allout_parquet.py to-csvgz results.parquet
    python pe_aln_allout_parquet.py info results.parquet

Added in v1.0.0 (experimental)
"""

# Version: follows project version (main_workflow.__version__)

import gzip
import csv
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

# Try to import pyarrow; graceful fallback if not installed
try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False
    pa = None
    pq = None

# Import column definitions from the csvgz module (single source of truth)
from pe_aln_allout_csvgz import _HEADER_FIELDS


# ---------------------------------------------------------------------------
#  Schema definition — derived from pe_aln_allout_csvgz._HEADER_FIELDS
# ---------------------------------------------------------------------------

# Type overrides: columns that are NOT pa.string().
# Any column in _HEADER_FIELDS but NOT in this dict defaults to pa.string().
_TYPE_OVERRIDES_INT32 = {
    "overlap_start_r1", "overlap_start_r2", "overlap_length", "overlap_mismatches",
    "batch_num", "read_index_in_batch",
    "ar_alignment_status", "ar_merged_len", "ar_alignment_score",
    "ar_target_start", "ar_target_end", "ar_query_start", "ar_query_end",
    "ar_codon_anl_status",
}
_TYPE_OVERRIDES_INT8 = {
    "direct_read_from_pair", "is_merged", "is_tried_to_merge_but_failed",
    "is_r1_n_trim_attempted", "is_r2_n_trim_attempted", "internal_mis_n_pass",
    "ar_alignment_direction", "ar_is_perfect_match",
}

# Integer columns (union of int8 and int32) — used when parsing CSV strings
_INT_COLUMNS = _TYPE_OVERRIDES_INT32 | _TYPE_OVERRIDES_INT8


def _get_column_type(col_name: str):
    """Return the pyarrow type for a column, defaulting to string."""
    if not HAS_PYARROW:
        return None
    if col_name in _TYPE_OVERRIDES_INT32:
        return pa.int32()
    if col_name in _TYPE_OVERRIDES_INT8:
        return pa.int8()
    return pa.string()


# Build the ordered column type dict from _HEADER_FIELDS
_COLUMN_TYPES = {col: _get_column_type(col) for col in _HEADER_FIELDS}


def _require_pyarrow():
    """Raise ImportError if pyarrow is not available."""
    if not HAS_PYARROW:
        raise ImportError(
            "pyarrow is required for Parquet support. "
            "Install with: pip install pyarrow"
        )


def get_parquet_schema() -> "pa.Schema":
    """Return the pyarrow Schema for the results Parquet file."""
    _require_pyarrow()
    fields = []
    for col_name, col_type in _COLUMN_TYPES.items():
        fields.append(pa.field(col_name, col_type))
    return pa.schema(fields)


# ---------------------------------------------------------------------------
#  CSV.GZ ↔ Parquet conversion
# ---------------------------------------------------------------------------

def csvgz_to_parquet(
    csvgz_path: str,
    parquet_path: str,
    row_group_size: int = 65536,
    compression: str = "zstd",
) -> int:
    """Convert a results.csv.gz file to Parquet format.

    Parameters
    ----------
    csvgz_path : str
        Path to the input results.csv.gz file.
    parquet_path : str
        Path for the output .parquet file.
    row_group_size : int
        Number of rows per Parquet row group (default 65536).
    compression : str
        Parquet compression codec ('zstd', 'snappy', 'gzip', 'none').

    Returns
    -------
    int
        Total number of rows written.
    """
    _require_pyarrow()
    schema = get_parquet_schema()

    total_rows = 0
    writer = None

    try:
        with gzip.open(csvgz_path, "rt", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            batch_rows = {col: [] for col in _COLUMN_TYPES}
            batch_count = 0

            for csv_row in reader:
                for col_name in _COLUMN_TYPES:
                    raw = csv_row.get(col_name, "")
                    if col_name in _INT_COLUMNS:
                        if raw == "" or raw is None:
                            batch_rows[col_name].append(None)
                        else:
                            try:
                                batch_rows[col_name].append(int(raw))
                            except ValueError:
                                batch_rows[col_name].append(None)
                    else:
                        batch_rows[col_name].append(raw if raw != "" else None)

                batch_count += 1

                if batch_count >= row_group_size:
                    arrays = [pa.array(batch_rows[col], type=_COLUMN_TYPES[col]) for col in _COLUMN_TYPES]
                    table = pa.table(arrays, schema=schema)
                    if writer is None:
                        writer = pq.ParquetWriter(parquet_path, schema, compression=compression)
                    writer.write_table(table)
                    total_rows += batch_count
                    batch_rows = {col: [] for col in _COLUMN_TYPES}
                    batch_count = 0

            # Write remaining rows
            if batch_count > 0:
                arrays = [pa.array(batch_rows[col], type=_COLUMN_TYPES[col]) for col in _COLUMN_TYPES]
                table = pa.table(arrays, schema=schema)
                if writer is None:
                    writer = pq.ParquetWriter(parquet_path, schema, compression=compression)
                writer.write_table(table)
                total_rows += batch_count

    finally:
        if writer is not None:
            writer.close()

    logger.info(f"Converted {csvgz_path} → {parquet_path}: {total_rows:,} rows, "
                f"compression={compression}")
    return total_rows


def parquet_to_csvgz(
    parquet_path: str,
    csvgz_path: str,
    compresslevel: int = 5,
) -> int:
    """Convert a results.parquet file back to csv.gz format.

    Parameters
    ----------
    parquet_path : str
        Path to the input .parquet file.
    csvgz_path : str
        Path for the output .csv.gz file.
    compresslevel : int
        Gzip compression level (default 5, matching CsvgzRecordWriter).

    Returns
    -------
    int
        Total number of rows written.
    """
    _require_pyarrow()

    table = pq.read_table(parquet_path)
    col_names = table.column_names

    total_rows = 0
    with gzip.open(csvgz_path, "wt", compresslevel=compresslevel, encoding="utf-8") as f:
        # Write header
        f.write(",".join(col_names) + "\n")

        # Write rows batch by batch
        for batch in table.to_batches():
            df = batch.to_pydict()
            n = len(df[col_names[0]])
            for i in range(n):
                fields = []
                for col in col_names:
                    v = df[col][i]
                    if v is None:
                        fields.append("")
                    else:
                        s = str(v)
                        if "," in s or '"' in s or "\n" in s:
                            s = '"' + s.replace('"', '""') + '"'
                        fields.append(s)
                f.write(",".join(fields) + "\n")
                total_rows += 1

    logger.info(f"Converted {parquet_path} → {csvgz_path}: {total_rows:,} rows")
    return total_rows


# ---------------------------------------------------------------------------
#  Reading helpers
# ---------------------------------------------------------------------------

def read_parquet(parquet_path: str) -> "pa.Table":
    """Read a results.parquet file and return a pyarrow Table.

    Parameters
    ----------
    parquet_path : str
        Path to the .parquet file.

    Returns
    -------
    pa.Table
        The full table. Use ``.to_pandas()`` for a DataFrame,
        or ``.column("pair_id")`` for individual columns.
    """
    _require_pyarrow()
    return pq.read_table(parquet_path)


def read_parquet_summary(parquet_path: str) -> dict:
    """Read a results.parquet and return summary stats (matching _cg_load_file logic).

    Returns
    -------
    dict
        Keys: total, merged, failed_merge, has_alignment, perfect, file_size_mb
    """
    _require_pyarrow()
    table = pq.read_table(parquet_path,
                          columns=["is_merged", "is_tried_to_merge_but_failed",
                                   "ar_alignment_status", "ar_is_perfect_match"])

    total = table.num_rows
    merged = 0
    failed_merge = 0
    has_alignment = 0
    perfect = 0

    is_merged_col = table.column("is_merged").to_pylist()
    failed_col = table.column("is_tried_to_merge_but_failed").to_pylist()
    ar_status_col = table.column("ar_alignment_status").to_pylist()
    ar_perfect_col = table.column("ar_is_perfect_match").to_pylist()

    for i in range(total):
        if is_merged_col[i] == 1:
            merged += 1
        if failed_col[i] == 1:
            failed_merge += 1
        ar_st = ar_status_col[i]
        if ar_st is not None and ar_st > 80:
            has_alignment += 1
        if ar_perfect_col[i] == 1:
            perfect += 1

    return {
        "total": total,
        "merged": merged,
        "failed_merge": failed_merge,
        "has_alignment": has_alignment,
        "perfect": perfect,
        "file_size_mb": os.path.getsize(parquet_path) / 1024 / 1024,
    }


def read_parquet_as_csv_rows(parquet_path: str):
    """Iterate over a parquet file yielding dict rows (same interface as csv.DictReader).

    This generator lets the GUI export logic work identically for both
    csv.gz and parquet inputs.

    Yields
    ------
    dict
        Each row as {column_name: string_value}, matching csv.DictReader output.
    """
    _require_pyarrow()
    table = pq.read_table(parquet_path)

    col_names = table.column_names
    for batch in table.to_batches():
        cols = {name: batch.column(name).to_pylist() for name in col_names}
        n = len(cols[col_names[0]])
        for i in range(n):
            row = {}
            for name in col_names:
                v = cols[name][i]
                row[name] = "" if v is None else str(v)
            yield row


# ---------------------------------------------------------------------------
#  Streaming Parquet writer (independent of csvgz)
# ---------------------------------------------------------------------------

# Column names in order (from _HEADER_FIELDS, the single source of truth)
_COLUMN_NAMES = list(_HEADER_FIELDS)


class ParquetRecordWriter:
    """Streaming Parquet writer for per-read pipeline results.

    Mirrors the CsvgzRecordWriter API: open(), write_batch(), write_lines(), close().
    Accumulates rows in memory and flushes to Parquet row groups periodically.
    """

    def __init__(self, path: str, row_group_size: int = 65536, compression: str = "zstd"):
        self._path = path
        self._row_group_size = row_group_size
        self._compression = compression
        self._writer: Optional["pq.ParquetWriter"] = None
        self._buffer: dict = {}
        self._buffer_count: int = 0
        self._total_rows: int = 0

    def open(self):
        """Open the output file (writer is lazily created on first flush)."""
        _require_pyarrow()
        self._buffer = {col: [] for col in _COLUMN_NAMES}
        self._buffer_count = 0
        self._total_rows = 0
        logger.info(f"ParquetRecordWriter opened: {self._path}")

    def close(self):
        """Flush remaining rows and close."""
        if self._buffer_count > 0:
            self._flush()
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        logger.info(f"ParquetRecordWriter closed: {self._path} ({self._total_rows:,} rows)")

    def _flush(self):
        """Write accumulated buffer as a row group."""
        if self._buffer_count == 0:
            return
        schema = get_parquet_schema()
        arrays = [pa.array(self._buffer[col], type=_COLUMN_TYPES[col]) for col in _COLUMN_NAMES]
        table = pa.table(arrays, schema=schema)
        if self._writer is None:
            self._writer = pq.ParquetWriter(self._path, schema, compression=self._compression)
        self._writer.write_table(table)
        self._total_rows += self._buffer_count
        self._buffer = {col: [] for col in _COLUMN_NAMES}
        self._buffer_count = 0

    # ── write methods ────────────────────────────────────────────────

    def write_batch(self, read_pairs, alignment_results, batch_num: int = 0):
        """Extract fields from ReadPair/AlignmentResult objects and buffer them."""
        ar_map = {ar.read_pair_id: ar for ar in alignment_results}

        for read_idx, rp in enumerate(read_pairs):
            is_direct = object.__getattribute__(rp, 'direct_read_from_pair')

            if is_direct:
                r1_seq = r1_qual = r2_seq = r2_qual = None
                orig_r1 = orig_r2 = None
                ov_start_r1 = ov_start_r2 = ov_mismatches = None
                r1_n_trim = 0
                r2_n_trim = 0
                mis_n_pos = None
            else:
                r1 = object.__getattribute__(rp, 'read1')
                r2 = object.__getattribute__(rp, 'read2')
                r1_seq = r1.sequence if r1 else None
                r1_qual = r1.qualities if r1 else None
                r2_seq = r2.sequence if r2 else None
                r2_qual = r2.qualities if r2 else None
                orig_r1 = object.__getattribute__(rp, 'original_read1_seq')
                orig_r2 = object.__getattribute__(rp, 'original_read2_seq')
                ov_start_r1 = object.__getattribute__(rp, 'overlap_start_r1')
                ov_start_r2 = object.__getattribute__(rp, 'overlap_start_r2')
                ov_mismatches = object.__getattribute__(rp, 'overlap_mismatches')
                r1_n_trim = int(object.__getattribute__(rp, 'is_r1_n_trim_attempted'))
                r2_n_trim = int(object.__getattribute__(rp, 'is_r2_n_trim_attempted'))
                mis_n_raw = object.__getattribute__(rp, 'mismatch_and_n_positions')
                mis_n_pos = ";".join(str(p) for p in mis_n_raw) if mis_n_raw else None

            ov_qual = object.__getattribute__(rp, '_overlap_seq_quality')

            # ReadPair fields
            self._buffer["pair_id"].append(rp.pair_id)
            self._buffer["direct_read_from_pair"].append(int(is_direct))
            self._buffer["is_merged"].append(int(rp.is_merged))
            self._buffer["is_tried_to_merge_but_failed"].append(int(rp.is_tried_to_merge_but_failed))
            self._buffer["merge_method"].append(object.__getattribute__(rp, 'merge_method'))
            self._buffer["overlap_start_r1"].append(ov_start_r1)
            self._buffer["overlap_start_r2"].append(ov_start_r2)
            self._buffer["overlap_length"].append(object.__getattribute__(rp, 'overlap_length'))
            self._buffer["overlap_sequence"].append(object.__getattribute__(rp, 'overlap_sequence'))
            self._buffer["overlap_seq_quality"].append(ov_qual)
            self._buffer["overlap_mismatches"].append(ov_mismatches)
            self._buffer["alignment_status"].append(rp.alignment_status)
            self._buffer["is_r1_n_trim_attempted"].append(r1_n_trim)
            self._buffer["is_r2_n_trim_attempted"].append(r2_n_trim)
            self._buffer["mismatch_and_n_positions"].append(mis_n_pos)
            self._buffer["internal_mis_n_pass"].append(int(rp.internal_mis_n_pass))
            self._buffer["Ns"].append(rp.Ns)
            self._buffer["terminal_trimming_status"].append(rp.terminal_trimming_status)
            self._buffer["original_read1_seq"].append(orig_r1)
            self._buffer["original_read2_seq"].append(orig_r2)
            self._buffer["read1_seq"].append(r1_seq)
            self._buffer["read1_qual"].append(r1_qual)
            self._buffer["read2_seq"].append(r2_seq)
            self._buffer["read2_qual"].append(r2_qual)
            self._buffer["batch_num"].append(batch_num)
            self._buffer["read_index_in_batch"].append(read_idx)

            # AlignmentResult fields
            ar = ar_map.get(rp.pair_id)
            if ar is not None:
                self._buffer["ar_alignment_status"].append(int(ar.alignment_status))
                self._buffer["ar_merged_sequence"].append(ar.merged_sequence)
                self._buffer["ar_merged_len"].append(ar.merged_len)
                self._buffer["ar_alignment_score"].append(ar.alignment_score)
                self._buffer["ar_target_start"].append(ar.target_start)
                self._buffer["ar_target_end"].append(ar.target_end)
                self._buffer["ar_query_start"].append(ar.query_start)
                self._buffer["ar_query_end"].append(ar.query_end)
                self._buffer["ar_alignment_direction"].append(ar.alignment_direction)
                self._buffer["ar_is_perfect_match"].append(int(ar.is_perfect_match))
                self._buffer["ar_aligned_query"].append(ar.aligned_query)
                self._buffer["ar_aligned_target"].append(ar.aligned_target)
                self._buffer["ar_cigar"].append(ar.cigar)
                self._buffer["ar_codon_anl_status"].append(
                    int(ar.codon_anl_status) if ar.codon_anl_status is not None else None)
                self._buffer["ar_codon_anl_incomplete_codons"].append(ar.codon_anl_incomplete_codons)
            else:
                for col in _COLUMN_NAMES[26:]:  # AR fields are indices 26..40
                    self._buffer[col].append(None)

            self._buffer_count += 1

        # Flush if buffer exceeds row_group_size
        if self._buffer_count >= self._row_group_size:
            self._flush()

    def write_lines(self, csv_text: str):
        """Parse pre-formatted CSV lines (from block-mode workers) and buffer them.

        This parses CSV text produced by CsvgzRecordWriter.format_lines().
        """
        if not csv_text:
            return

        import io
        reader = csv.reader(io.StringIO(csv_text))
        for row_fields in reader:
            if len(row_fields) < len(_COLUMN_NAMES):
                # Pad with empty strings if row is short
                row_fields.extend([""] * (len(_COLUMN_NAMES) - len(row_fields)))

            for i, col_name in enumerate(_COLUMN_NAMES):
                raw = row_fields[i] if i < len(row_fields) else ""
                if col_name in _INT_COLUMNS:
                    if raw == "" or raw is None:
                        self._buffer[col_name].append(None)
                    else:
                        try:
                            self._buffer[col_name].append(int(raw))
                        except ValueError:
                            self._buffer[col_name].append(None)
                else:
                    self._buffer[col_name].append(raw if raw != "" else None)

            self._buffer_count += 1

        if self._buffer_count >= self._row_group_size:
            self._flush()


# ---------------------------------------------------------------------------
#  Standalone conversion utility
# ---------------------------------------------------------------------------

def convert_csvgz_to_parquet(csvgz_path: str, parquet_path: Optional[str] = None,
                             compression: str = "zstd") -> str:
    """Convert a results.csv.gz to Parquet format (standalone utility).

    Parameters
    ----------
    csvgz_path : str
        Path to the results.csv.gz file.
    parquet_path : str, optional
        Output path. If None, replaces .csv.gz extension with .parquet.
    compression : str
        Parquet compression codec (default 'zstd').

    Returns
    -------
    str
        Path to the written parquet file.
    """
    if parquet_path is None:
        parquet_path = csvgz_path.replace(".csv.gz", ".parquet")
        if parquet_path == csvgz_path:
            parquet_path = csvgz_path + ".parquet"

    try:
        _require_pyarrow()
        n = csvgz_to_parquet(csvgz_path, parquet_path, compression=compression)
        logger.info(f"Converted csvgz → parquet: {n:,} rows written to {parquet_path}")
    except ImportError:
        logger.warning("pyarrow is not installed. Cannot convert to Parquet.")
        raise
    except Exception as e:
        logger.error(f"Failed to convert csvgz to parquet: {e}")
        raise
    return parquet_path


# ---------------------------------------------------------------------------
#  CLI entry point for standalone conversion
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        description="Convert between results.csv.gz and results.parquet formats."
    )
    sub = parser.add_subparsers(dest="command")

    p_to_pq = sub.add_parser("to-parquet", help="Convert csv.gz → parquet")
    p_to_pq.add_argument("input", help="Path to results.csv.gz")
    p_to_pq.add_argument("-o", "--output", help="Output .parquet path (default: replace extension)")
    p_to_pq.add_argument("--compression", default="zstd", choices=["zstd", "snappy", "gzip", "none"])
    p_to_pq.add_argument("--row-group-size", type=int, default=65536)

    p_to_gz = sub.add_parser("to-csvgz", help="Convert parquet → csv.gz")
    p_to_gz.add_argument("input", help="Path to results.parquet")
    p_to_gz.add_argument("-o", "--output", help="Output .csv.gz path (default: replace extension)")

    p_info = sub.add_parser("info", help="Show summary stats from a parquet file")
    p_info.add_argument("input", help="Path to results.parquet")

    args = parser.parse_args()

    if args.command == "to-parquet":
        out = args.output or args.input.replace(".csv.gz", ".parquet")
        n = csvgz_to_parquet(args.input, out,
                             row_group_size=args.row_group_size,
                             compression=args.compression)
        print(f"Written {n:,} rows to {out}")

    elif args.command == "to-csvgz":
        out = args.output or args.input.replace(".parquet", ".csv.gz")
        n = parquet_to_csvgz(args.input, out)
        print(f"Written {n:,} rows to {out}")

    elif args.command == "info":
        stats = read_parquet_summary(args.input)
        print(f"Total read pairs:        {stats['total']:,}")
        print(f"Merged:                  {stats['merged']:,}")
        print(f"Failed merge:            {stats['failed_merge']:,}")
        print(f"Successful alignments:   {stats['has_alignment']:,}")
        print(f"Perfect matches:         {stats['perfect']:,}")
        print(f"File size:               {stats['file_size_mb']:.1f} MB")

    else:
        parser.print_help()
        sys.exit(1)
