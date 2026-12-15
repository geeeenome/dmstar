# -*- coding: utf-8 -*-
"""Block-based FASTQ reader for parallel processing.

Provides utilities to read a specific range of records (a "block") from
paired-end FASTQ files.  This enables the block-parallel orchestrator
(main_workflow_blocks.py) to assemble consecutive blocks in the parent
process before dispatching raw records to workers. Direct callers may
still read individual ranges in their own processes.

Performance optimisation (v0.6.1): each worker process keeps a
**persistent reader cache** so that consecutive blocks from the same file
do not re-open and re-scan from the beginning.  When a cached reader is
available and positioned at or before the requested ``start_record``, the
reader fast-forwards from its current position rather than from record 0.
This turns the per-block skip cost from O(start_record) to
O(gap_between_blocks), which eliminates the progressive slowdown observed
when blocks are processed in ascending order.

Added in v0.6.0 – reader cache added in v0.6.1
"""

# Version: follows project version (main_workflow.__version__)

import logging
from typing import Generator, Tuple, Optional, Dict, Any, Union

import dnaio

from pe_io import ReadPair

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  Per-process reader cache
# ---------------------------------------------------------------------------
# The orchestrator uses this cache in its parent process. Direct range
# callers can reuse it in whichever process reads their consecutive blocks.

_paired_reader_cache: Optional[Dict[str, Any]] = None
_merged_reader_cache: Optional[Dict[str, Any]] = None


def _close_paired_cache() -> None:
    """Close and discard the cached paired-end reader."""
    global _paired_reader_cache
    if _paired_reader_cache is not None:
        try:
            _paired_reader_cache["reader"].__exit__(None, None, None)
        except Exception:
            pass
        _paired_reader_cache = None


def _close_merged_cache() -> None:
    """Close and discard the cached merged/single-end reader."""
    global _merged_reader_cache
    if _merged_reader_cache is not None:
        try:
            _merged_reader_cache["reader"].__exit__(None, None, None)
        except Exception:
            pass
        _merged_reader_cache = None


def read_paired_fastq_block(
    r1_path: str,
    r2_path: str,
    start_record: int,
    end_record: int,
    entry_read_error_allow_n: int = 0,
    raw_records: bool = False,
) -> Generator[Union[ReadPair, Tuple[dnaio.SequenceRecord, dnaio.SequenceRecord]], None, None]:
    """Yield ReadPair objects for records in [start_record, end_record).

    Records are 0-indexed.  If a cached reader for the same file pair is
    available and positioned at or before ``start_record``, the reader
    fast-forwards from its current position instead of re-opening the file.

    Args:
        r1_path:  Path to forward-read FASTQ (.fastq or .fastq.gz).
        r2_path:  Path to reverse-read FASTQ (.fastq or .fastq.gz).
        start_record:  0-based index of the first record to read.
        end_record:    0-based exclusive upper bound (standard Python range).
        entry_read_error_allow_n:  Number of format errors tolerated.
        raw_records: Yield raw record tuples for parent-to-worker transfer.

    Yields:
        ReadPair objects, or raw paired records if ``raw_records`` is True.
    """
    global _paired_reader_cache

    if start_record < 0 or end_record <= start_record:
        logger.warning(
            f"Invalid block range [{start_record}, {end_record}). Yielding nothing."
        )
        return

    block_size = end_record - start_record
    _yielded = 0
    _format_error_count = 0

    # ---- Acquire or reuse a positioned reader ----
    can_reuse = (
        _paired_reader_cache is not None
        and _paired_reader_cache["r1"] == r1_path
        and _paired_reader_cache["r2"] == r2_path
        and _paired_reader_cache["pos"] <= start_record
    )

    if can_reuse:
        skip_count = start_record - _paired_reader_cache["pos"]
        reader_iter = _paired_reader_cache["iter"]
        logger.info(
            f"Reusing cached reader for block [{start_record}, {end_record}): "
            f"fast-forward {skip_count} records (from pos {_paired_reader_cache['pos']})"
        )
    else:
        _close_paired_cache()
        reader_obj = dnaio.open(r1_path, file2=r2_path)
        reader_obj.__enter__()
        reader_iter = iter(reader_obj)
        skip_count = start_record
        _paired_reader_cache = {
            "r1": r1_path, "r2": r2_path,
            "reader": reader_obj, "iter": reader_iter, "pos": 0,
        }
        logger.info(
            f"Opened new reader for block [{start_record}, {end_record}): "
            f"skipping {skip_count} records"
        )

    # ---- Skip phase: advance to start_record ----
    try:
        skipped = 0
        while skipped < skip_count:
            try:
                next(reader_iter)
                skipped += 1
            except StopIteration:
                logger.warning(
                    f"Reached end of file at record "
                    f"{_paired_reader_cache['pos'] + skipped} while "
                    f"skipping to block start {start_record}."
                )
                _paired_reader_cache["pos"] += skipped
                return
            except Exception as e:
                _format_error_count += 1
                skipped += 1
                if (
                    entry_read_error_allow_n > 0
                    and _format_error_count <= entry_read_error_allow_n
                ):
                    continue
                _close_paired_cache()
                raise RuntimeError(
                    f"FASTQ format error while skipping to block start "
                    f"(R1={r1_path}, R2={r2_path}, record={start_record}): {e}"
                ) from e

        _paired_reader_cache["pos"] = start_record

        # ---- Read phase: yield records within the block ----
        while _yielded < block_size:
            try:
                rec1, rec2 = next(reader_iter)
            except StopIteration:
                logger.info(
                    f"Reached end of file within block "
                    f"[{start_record}, {end_record}). "
                    f"Yielded {_yielded}/{block_size} records."
                )
                break
            except Exception as e:
                _format_error_count += 1
                logger.error(
                    f"FASTQ entry read error at record "
                    f"{start_record + _yielded} (R1={r1_path}, R2={r2_path}): {e}"
                )
                if (
                    entry_read_error_allow_n > 0
                    and _format_error_count <= entry_read_error_allow_n
                ):
                    continue
                _close_paired_cache()
                raise RuntimeError(
                    f"FASTQ entry read error limit exceeded "
                    f"(R1={r1_path}, R2={r2_path}, record={start_record + _yielded}): {e}"
                ) from e

            try:
                yield (rec1, rec2) if raw_records else ReadPair(read1=rec1, read2=rec2)
                _yielded += 1
            except ValueError as e:
                logger.error(
                    f"Error creating ReadPair at record "
                    f"{start_record + _yielded}: {e}"
                )
                _yielded += 1  # count as consumed even if creation failed

        # Update cache position after successful read
        _paired_reader_cache["pos"] = start_record + _yielded
        logger.info(
            f"Block [{start_record}, {end_record}): yielded {_yielded} records. "
            f"Reader cached at pos {_paired_reader_cache['pos']}"
        )

    except Exception:
        _close_paired_cache()
        raise


def read_merged_fastq_block(
    merged_path: str,
    start_record: int,
    end_record: int,
    entry_read_error_allow_n: int = 0,
) -> Generator[ReadPair, None, None]:
    """Yield ReadPair objects for a block from a pre-merged FASTQ file.

    Same semantics as ``read_paired_fastq_block`` but for single-file
    (already merged / single-end) input.  Uses a per-process reader cache
    for the same fast-forward optimisation.

    Args:
        merged_path:  Path to the merged FASTQ file.
        start_record: 0-based start index.
        end_record:   0-based exclusive end index.
        entry_read_error_allow_n: Error tolerance.

    Yields:
        ReadPair objects with ``direct_read_from_pair=True``.
    """
    global _merged_reader_cache

    if start_record < 0 or end_record <= start_record:
        return

    block_size = end_record - start_record
    _yielded = 0
    _format_error_count = 0

    # ---- Acquire or reuse a positioned reader ----
    can_reuse = (
        _merged_reader_cache is not None
        and _merged_reader_cache["path"] == merged_path
        and _merged_reader_cache["pos"] <= start_record
    )

    if can_reuse:
        skip_count = start_record - _merged_reader_cache["pos"]
        reader_iter = _merged_reader_cache["iter"]
    else:
        _close_merged_cache()
        reader_obj = dnaio.open(merged_path)
        reader_obj.__enter__()
        reader_iter = iter(reader_obj)
        skip_count = start_record
        _merged_reader_cache = {
            "path": merged_path, "reader": reader_obj,
            "iter": reader_iter, "pos": 0,
        }

    try:
        # Skip phase
        skipped = 0
        while skipped < skip_count:
            try:
                next(reader_iter)
                skipped += 1
            except StopIteration:
                _merged_reader_cache["pos"] += skipped
                return
            except Exception as e:
                _format_error_count += 1
                skipped += 1
                if (
                    entry_read_error_allow_n > 0
                    and _format_error_count <= entry_read_error_allow_n
                ):
                    continue
                _close_merged_cache()
                raise RuntimeError(
                    f"FASTQ format error while skipping to block start "
                    f"(file={merged_path}, record={start_record}): {e}"
                ) from e

        _merged_reader_cache["pos"] = start_record

        # Read phase
        while _yielded < block_size:
            try:
                rec = next(reader_iter)
            except StopIteration:
                break
            except Exception as e:
                _format_error_count += 1
                if (
                    entry_read_error_allow_n > 0
                    and _format_error_count <= entry_read_error_allow_n
                ):
                    continue
                _close_merged_cache()
                raise RuntimeError(
                    f"FASTQ entry read error limit exceeded "
                    f"(file={merged_path}, record={start_record + _yielded}): {e}"
                ) from e

            try:
                rp = ReadPair(direct_read_from_pair=True)
                rp.pair_id = f"{rec.name}:rp"
                rp.overlap_sequence = rec.sequence
                rp.overlap_seq_quality = rec.qualities
                rp.overlap_length = len(rec.sequence)
                yield rp
                _yielded += 1
            except Exception as e:
                logger.error(f"Error creating ReadPair at record {start_record + _yielded}: {e}")
                _yielded += 1

        _merged_reader_cache["pos"] = start_record + _yielded

    except Exception:
        _close_merged_cache()
        raise
