# -*- coding: utf-8 -*-
"""Gzipped-CSV per-read output for the DMS pipeline.

Writes one line per ReadPair (with AlignmentResult fields appended when
available) to a ``results.csv.gz`` file.  Designed for debugging and
cross-mode comparison of individual read processing results.

Usage (serial workflow)::

    from pe_aln_allout_csvgz import CsvgzRecordWriter

    writer = CsvgzRecordWriter(os.path.join(output_dir, "results.csv.gz"))
    writer.open()
    # ... inside batch loop:
    writer.write_batch(batch_read_pairs, batch_alignment_results, batch_num)
    # ... at end:
    writer.close()

Usage (block-parallel workflow)::

    # In worker process (no I/O):
    from pe_aln_allout_csvgz import CsvgzRecordWriter
    lines = CsvgzRecordWriter.format_lines(read_pairs, aln_results, batch_num)
    result["record_lines"] = lines

    # In orchestrator:
    writer.write_lines(lines)

Added in v1.0.0
"""

# Version: follows project version (main_workflow.__version__)

import gzip
import logging
from typing import List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  Column definitions
# ---------------------------------------------------------------------------

# ReadPair fields (26) then AlignmentResult fields (15, read_pair_id omitted)
_HEADER_FIELDS = [
    # ── ReadPair ──
    "pair_id",
    "direct_read_from_pair",
    "is_merged",
    "is_tried_to_merge_but_failed",
    "merge_method",
    "overlap_start_r1",
    "overlap_start_r2",
    "overlap_length",
    "overlap_sequence",
    "overlap_seq_quality",
    "overlap_mismatches",
    "alignment_status",
    "is_r1_n_trim_attempted",
    "is_r2_n_trim_attempted",
    "mismatch_and_n_positions",
    "internal_mis_n_pass",
    "Ns",
    "terminal_trimming_status",
    "original_read1_seq",
    "original_read2_seq",
    "read1_seq",
    "read1_qual",
    "read2_seq",
    "read2_qual",
    "batch_num",
    "read_index_in_batch",
    # ── AlignmentResult ──
    "ar_alignment_status",
    "ar_merged_sequence",
    "ar_merged_len",
    "ar_alignment_score",
    "ar_target_start",
    "ar_target_end",
    "ar_query_start",
    "ar_query_end",
    "ar_alignment_direction",
    "ar_is_perfect_match",
    "ar_aligned_query",
    "ar_aligned_target",
    "ar_cigar",
    "ar_codon_anl_status",
    "ar_codon_anl_incomplete_codons",
]

_HEADER_LINE = ",".join(_HEADER_FIELDS) + "\n"
_AR_EMPTY = "," * 14  # 14 commas for 15 empty AR fields


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def _csv_field(v) -> str:
    """Encode one value as a CSV field (RFC 4180-ish)."""
    if v is None:
        return ""
    s = str(v)
    if "," in s or '"' in s or "\n" in s:
        return '"' + s.replace('"', '""') + '"'
    return s


# ---------------------------------------------------------------------------
#  Writer
# ---------------------------------------------------------------------------

class CsvgzRecordWriter:
    """Streaming gzipped-CSV writer for per-read pipeline results."""

    def __init__(self, path: str):
        self._path = path
        self._f: Optional[gzip.GzipFile] = None

    def open(self):
        """Open the output file and write the header."""
        self._f = gzip.open(self._path, "wt", compresslevel=5, encoding="utf-8")
        self._f.write(_HEADER_LINE)
        logger.info(f"CsvgzRecordWriter opened: {self._path}")

    def close(self):
        """Flush and close."""
        if self._f is not None:
            self._f.close()
            self._f = None
            logger.info(f"CsvgzRecordWriter closed: {self._path}")

    # ── write methods ────────────────────────────────────────────────

    def write_batch(
        self,
        read_pairs: List,
        alignment_results: List,
        batch_num: int = 0,
    ):
        """Extract fields from ReadPair/AlignmentResult objects and write."""
        data = self.format_lines(read_pairs, alignment_results, batch_num)
        self._f.write(data)

    def write_lines(self, data: str):
        """Write pre-formatted CSV lines (from block-mode workers)."""
        self._f.write(data)

    # ── static formatter (usable in worker processes) ────────────────

    @staticmethod
    def format_lines(
        read_pairs: List,
        alignment_results: List,
        batch_num: int = 0,
    ) -> str:
        """Convert ReadPair/AlignmentResult objects to CSV text.

        Pure computation — no file I/O.  Returns a string of CSV lines
        ready for :meth:`write_lines`.
        """
        ar_map = {ar.read_pair_id: ar for ar in alignment_results}

        lines = []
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

            rp_fields = [
                rp.pair_id,
                int(is_direct),
                int(rp.is_merged),
                int(rp.is_tried_to_merge_but_failed),
                object.__getattribute__(rp, 'merge_method'),
                ov_start_r1,
                ov_start_r2,
                object.__getattribute__(rp, 'overlap_length'),
                object.__getattribute__(rp, 'overlap_sequence'),
                ov_qual,
                ov_mismatches,
                rp.alignment_status,
                r1_n_trim,
                r2_n_trim,
                mis_n_pos,
                int(rp.internal_mis_n_pass),
                rp.Ns,
                rp.terminal_trimming_status,
                orig_r1,
                orig_r2,
                r1_seq,
                r1_qual,
                r2_seq,
                r2_qual,
                batch_num,
                read_idx,
            ]

            ar = ar_map.get(rp.pair_id)
            if ar is not None:
                ar_fields = [
                    int(ar.alignment_status),
                    ar.merged_sequence,
                    ar.merged_len,
                    ar.alignment_score,
                    ar.target_start,
                    ar.target_end,
                    ar.query_start,
                    ar.query_end,
                    ar.alignment_direction,
                    int(ar.is_perfect_match),
                    ar.aligned_query,
                    ar.aligned_target,
                    ar.cigar,
                    int(ar.codon_anl_status) if ar.codon_anl_status is not None else None,
                    ar.codon_anl_incomplete_codons,
                ]
                line = ",".join(_csv_field(v) for v in rp_fields + ar_fields)
            else:
                line = ",".join(_csv_field(v) for v in rp_fields) + "," + _AR_EMPTY

            lines.append(line)

        return "\n".join(lines) + "\n" if lines else ""
