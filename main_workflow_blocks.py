# -*- coding: utf-8 -*-
"""Block-parallel orchestrator for the DMS All-in-One pipeline.

This module mirrors what ``main_workflow.py`` does but splits the input
into independent blocks (record ranges) and processes them in parallel
using ``ProcessPoolExecutor``.  Each block goes through the full
merge → align → codon-analysis (Count stage) pipeline in its own process, returning
a partial mutation-count array.  The orchestrator then sums all partial
arrays into a single cumulative result.

Two new ``input_mode`` values are recognised:

* ``fastq_file_block``  – a single R1/R2 pair is split into blocks of
  ``batch_size`` records and processed in parallel.
* ``fastq_list_block``  – each R1/R2 pair in a file list is itself a
  block (or further split by ``batch_size``), processed in parallel.

Usage::

    python main_workflow_blocks.py --config config.yaml

Or invoke ``main(config)`` programmatically.

Architecture
------------
1. **Planning phase** – count total records, divide into blocks
   of ``batch_size`` records each.
2. **Execution phase** – the parent reads consecutive blocks through one
    reader per file pair, keeping at most ``2 * max_workers`` blocks in flight.
    Workers call ``_process_single_block()`` with preloaded reads to merge,
    align, and analyse codons. Failed blocks reuse their buffered reads.
3. **Aggregation phase** – the main process collects results as futures
   complete, adds each block's mutation array to the cumulative array,
   and updates progress tracking.
4. **Finalisation** – identical to ``main_workflow.py``: write CSVs,
   stats, sentinel file.

Added in v0.6.0
"""

# Version: follows main_workflow.__version__ (project version)
from main_workflow import __version__ as __project_version__

import os
import sys
import time
import yaml
import logging
import logging.handlers
import argparse
import traceback
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional, Any, Union
from dataclasses import fields, asdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, closing
from functools import partial
from enum import IntEnum

from config import Config
from pe_io import (
    ReadPair, create_output_directories, load_template,
    get_fastq_row_count, _load_file_list,
    check_merged_ns_for_direct_load,
)
from codon_analysis_numpy_util import (
    generate_template_codon_array, convert_result_array_to_structured,
)
from codon_analysis_util import summarize_mutation_counts

# ---------------------------------------------------------------------------
#  Block status tracking
# ---------------------------------------------------------------------------

class BlockStatus(IntEnum):
    """Status of a single block in the execution plan."""
    PENDING = 0
    RUNNING = 1
    COMPLETED = 2
    FAILED = 3
    RETRYING = 4


# ---------------------------------------------------------------------------
#  Worker function (runs in a child process)
# ---------------------------------------------------------------------------

def _read_blocks(blocks, entry_read_error_allow_n=0):
    """Read consecutive planned blocks in the parent and close readers on exit."""
    from pe_io_block_reader import (
        read_paired_fastq_block, read_merged_fastq_block,
        _close_paired_cache, _close_merged_cache,
    )

    try:
        for bidx, blk in enumerate(blocks):
            t_read = time.perf_counter()
            if blk["is_merged_input"]:
                block_iter = read_merged_fastq_block(
                    blk["r1_path"], blk["start_record"], blk["end_record"],
                    entry_read_error_allow_n=entry_read_error_allow_n,
                )
            else:
                block_iter = read_paired_fastq_block(
                    blk["r1_path"], blk["r2_path"],
                    blk["start_record"], blk["end_record"],
                    entry_read_error_allow_n=entry_read_error_allow_n,
                    raw_records=True,
                )
            read_pairs = list(block_iter)
            yield bidx, read_pairs, time.perf_counter() - t_read
            del read_pairs
    finally:
        _close_paired_cache()
        _close_merged_cache()


def _process_single_block(
    block_id: int,
    r1_path: str,
    r2_path: str,
    start_record: int,
    end_record: int,
    config_dict: dict,
    template_seq_str: str,
    num_codons: int,
    is_merged_input: bool = False,
    db_path: str = "",
    read_pairs: Optional[List[Union[ReadPair, Tuple[Any, Any]]]] = None,
    read_time: float = 0.0,
) -> Dict[str, Any]:
    """Process a single block of FASTQ records through the full pipeline.

    This function is designed to run in a worker process. It merges preloaded
    reads, aligns, analyses codons, and returns the partial mutation array +
    statistics. Direct callers may omit ``read_pairs`` to read a FASTQ range.

    Args:
        block_id:         Unique integer id for this block.
        r1_path:          Path to R1 FASTQ (or merged FASTQ).
        r2_path:          Path to R2 FASTQ (ignored if ``is_merged_input``).
        start_record:     0-based first record index.
        end_record:       0-based exclusive upper bound.
        config_dict:      Serialised Config dataclass (dict).
        template_seq_str: Template sequence as a plain string.
        num_codons:       Number of codon positions (for array shape).
        is_merged_input:  True if the input is pre-merged single file.
        read_pairs:       Optional raw-record or ReadPair block from the parent.
        read_time:        Parent-side read duration for timing reports.

    Returns:
        Dictionary with keys:
        - ``block_id``: echoed back
        - ``mutation_array``: np.ndarray of shape (num_codons, 68)
        - ``analysis_stats``: dict of codon-analysis counters (Count stage)
        - ``n_records_read``: how many records were actually read
        - ``n_merged``:       how many passed merge
        - ``n_aligned``:      how many passed alignment filter
        - ``error``:          None or error traceback string
        - ``timings``:        dict of step durations
    """
    # Reconstruct config from dict.  
    # The worker will not check for input_mode when input_mode is 'subworker'.
    # [Override input_mode to 'subworker' so]
    # [that __post_init__ validation doesn't fail (the worker doesn't care]
    # [about the orchestrator's input_mode — it just processes a block).]
    _worker_dict = {
        k: v for k, v in config_dict.items()
        if k in {f.name for f in fields(Config)}
    }
    _worker_dict['input_mode'] = 'subworker'  # mode to skip input_mode validation
    config = Config(**_worker_dict)

    result = {
        "block_id": block_id,
        "mutation_array": None,
        "analysis_stats": {},
        "n_records_read": 0,
        "n_merged": 0,
        "n_aligned": 0,
        "error": None,
        "timings": {},
    }

    try:
        t0 = time.perf_counter()

        # ── 1. Read the block ────────────────────────────────────────
        if read_pairs is not None:
            batch_read_pairs = []
            for record in read_pairs:
                try:
                    batch_read_pairs.append(
                        record if isinstance(record, ReadPair)
                        else ReadPair(read1=record[0], read2=record[1])
                    )
                except ValueError as exc:
                    logging.getLogger(__name__).error(
                        f"Error creating ReadPair in block {block_id}: {exc}"
                    )
        else:
            from pe_io_block_reader import read_paired_fastq_block, read_merged_fastq_block

            if is_merged_input:
                block_iter = read_merged_fastq_block(
                    r1_path, start_record, end_record,
                    entry_read_error_allow_n=config.entry_read_error_allow_n,
                )
            else:
                block_iter = read_paired_fastq_block(
                    r1_path, r2_path, start_record, end_record,
                    entry_read_error_allow_n=config.entry_read_error_allow_n,
                )

            batch_read_pairs = list(block_iter)

        result["n_records_read"] = len(batch_read_pairs)
        t_read = time.perf_counter()
        result["timings"]["read"] = read_time + t_read - t0

        if not batch_read_pairs:
            return result

        # ── 1b. Terminal trimming (before merge) ─────────────────────
        if config.ov_r1_5p_trim_length > 0 or config.ov_r2_5p_trim_length > 0:
            for rp in batch_read_pairs:
                rp.apply_terminal_trim(
                    r1_5p=config.ov_r1_5p_trim_length,
                    r2_5p=config.ov_r2_5p_trim_length,
                )

        # ── 2. Merge ─────────────────────────────────────────────────
        from pe_numba_cpu import merge_reads_easy_cpu_batch
        from pe_numba_outerpara import merge_reads_easy_cpu_batch_outerpara
        try:
            from pe_numba_gpu import merge_reads_easy_gpu_batch
        except Exception:
            merge_reads_easy_gpu_batch = None

        if is_merged_input:
            # Already merged — just validate Ns
            batch_merged_pairs = []
            for rp in batch_read_pairs:
                if hasattr(rp, 'overlap_sequence') and rp.overlap_sequence:
                    check_merged_ns_for_direct_load(
                        rp, edge_tolerance_range=config.ov_edge_length_for_mismatches
                    )
                if rp.is_merged and rp.internal_mis_n_pass:
                    batch_merged_pairs.append(rp)
        else:
            merge_func = partial(
                merge_reads_easy_cpu_batch,
                min_overlap=config.ov_min_overlap,
                ov_max_mismatches_allowed=config.ov_max_mismatches_allowed,
                edge_length_for_mismatches=config.ov_edge_length_for_mismatches,
            )
            if config.ov_mode == 'numba_cpu_batch':
                merge_func = partial(
                    merge_reads_easy_cpu_batch_outerpara,
                    min_overlap=config.ov_min_overlap,
                    ov_max_mismatches_allowed=config.ov_max_mismatches_allowed,
                    edge_length_for_mismatches=config.ov_edge_length_for_mismatches,
                )
            elif config.ov_mode == 'numba_gpu' and merge_reads_easy_gpu_batch is not None:
                merge_func = partial(
                    merge_reads_easy_gpu_batch,
                    min_overlap=config.ov_min_overlap,
                    ov_max_mismatches_allowed=config.ov_max_mismatches_allowed,
                    edge_length_for_mismatches=config.ov_edge_length_for_mismatches,
                )

            batch_merged_pairs, _ = merge_func(batch_read_pairs)

        result["n_merged"] = len(batch_merged_pairs)
        t_merge = time.perf_counter()
        result["timings"]["merge"] = t_merge - t_read

        if not batch_merged_pairs:
            return result

        # ── 3. Align ─────────────────────────────────────────────────
        from aln_mappy import align_batch_mappy
        try:
            from aln_minimap2_cli import align_batch_minimap2_cli
        except Exception:
            align_batch_minimap2_cli = None
        try:
            from aln_gpu_minimap import align_batch_gpu_minimap
        except Exception:
            align_batch_gpu_minimap = None

        if config.aln_mode == 'mappy':
            batch_aln_results_unfiltered = align_batch_mappy(
                query_pair_batch=batch_merged_pairs,
                target_file_path=config.template_file_path,
                target_seq=template_seq_str,
                min_alned_length=config.aln_min_aln_length,
                output_cigar=True,
            )
        elif config.aln_mode == 'minimap' and align_batch_minimap2_cli is not None:
            batch_aln_results_unfiltered = align_batch_minimap2_cli(
                query_pair_batch=batch_merged_pairs,
                target_file_path=config.template_file_path,
                target_seq=template_seq_str,
                min_alned_length=config.aln_min_aln_length,
                output_cigar=True,
                use_primary_only=config.aln_minimap_use_primary_only,
                n_threads=config.aln_minimap_cli_n_threads,
            )
        elif config.aln_mode == 'gpu_minimap' and align_batch_gpu_minimap is not None:
            batch_aln_results_unfiltered = align_batch_gpu_minimap(
                query_pair_batch=batch_merged_pairs,
                target_seq=template_seq_str,
                target_file_path=config.template_file_path,
                min_alned_length=config.aln_min_aln_length,
                output_cigar=True,
                min_chain_score=config.aln_gpu_minimap_min_chain_score,
                min_dp_score=config.aln_gpu_minimap_min_dp_score,
                min_chain_count=config.aln_gpu_minimap_min_chain_count,
            )
        else:
            # Fallback to mappy
            batch_aln_results_unfiltered = align_batch_mappy(
                query_pair_batch=batch_merged_pairs,
                target_file_path=config.template_file_path,
                target_seq=template_seq_str,
                min_alned_length=config.aln_min_aln_length,
                output_cigar=True,
            )

        t_align = time.perf_counter()
        result["timings"]["align"] = t_align - t_merge

        # ── 4. Filter & codon analysis (Count stage) ───────────────────────────────
        from aln_class import AlignmentStatus
        from codon_analysis_numpy_util import batch_analyze_alignments_numpy
        from codon_analysis_numpy_para import batch_analyze_alignments_numpy_para
        try:
            from codon_analysis_gpu import batch_analyze_alignments_gpu
        except Exception:
            batch_analyze_alignments_gpu = None

        batch_aln_results = [
            r for r in batch_aln_results_unfiltered
            if r.alignment_status > AlignmentStatus.SUCCESS_CASES_IF_HIGHER
        ]
        result["n_aligned"] = len(batch_aln_results)

        if config.codon_anl_mode == 'numba_cpu_para':
            analysis_func = batch_analyze_alignments_numpy_para
        elif config.codon_anl_mode == 'numba_gpu' and batch_analyze_alignments_gpu is not None:
            analysis_func = batch_analyze_alignments_gpu
        else:
            analysis_func = batch_analyze_alignments_numpy

        block_mutation_array, block_stats = analysis_func(
            batch_aln_results,
            template_seq_str,
            config.cdn_template_cds_start,
            config.cdn_template_cds_end,
        )

        t_analysis = time.perf_counter()
        result["timings"]["analysis"] = t_analysis - t_align
        result["timings"]["total"] = read_time + t_analysis - t0

        result["mutation_array"] = block_mutation_array
        result["analysis_stats"] = block_stats

        # ── 5b. Collect per-block pipeline stats (mirror serial mode) ─

        from stats_utils import PipelineStats as _PS
        _block_ps = _PS()
        _block_ps.process_readpair_batch(batch_read_pairs)
        _block_ps.process_alignment_batch(batch_aln_results_unfiltered)
        result["pipeline_stats"] = _block_ps.get_current_stats()

        # ── 6. Prepare record CSV lines (extraction only, no I/O) ────
        if db_path:
            try:
                from pe_aln_allout_csvgz import CsvgzRecordWriter
                result["record_lines"] = CsvgzRecordWriter.format_lines(
                    batch_read_pairs,
                    batch_aln_results_unfiltered,
                    batch_num=block_id,
                )
            except Exception as _rec_err:
                import traceback as _tb
                result.setdefault("warnings", []).append(
                    f"Record format error: {_rec_err}\n{_tb.format_exc()}"
                )

    except Exception:
        result["error"] = traceback.format_exc()

    return result


# ---------------------------------------------------------------------------
#  Orchestrator
# ---------------------------------------------------------------------------

def main(config: Optional[Config] = None, dry_run: bool = False):
    """Block-parallel entry point.

    Reads configuration, plans blocks, dispatches workers, aggregates
    results, and writes output files identical to ``main_workflow.py``.
    """

    # ── 0. Configuration ─────────────────────────────────────────────
    if config is None:
        from config import prompt_for_test_config
        config = prompt_for_test_config(timeout=60)
        if config is None:
            logger_early = logging.getLogger(__name__)
            logger_early.error(
                "No config supplied and no interactive confirmation. "
                "Pass --config <path> or confirm the test config prompt."
            )
            raise SystemExit(1)
        # Override for block mode
        config.input_mode = "fastq_file_block"

    # Validate input mode
    if config.input_mode in ('fastq_pair_allgpu', 'fastq_pair_list_allgpu'):
        raise ValueError(
            f"main_workflow_blocks.py does not support input_mode '{config.input_mode}'. "
            f"Use main_workflow_allgpu.py for allgpu modes."
        )
    if config.input_mode not in ('fastq_file_block', 'fastq_list_block'):
        raise ValueError(
            f"main_workflow_blocks requires input_mode 'fastq_file_block' "
            f"or 'fastq_list_block', got '{config.input_mode}'."
        )

    # --- Dry-run mode: print parameter summary and exit without creating files ---
    # NOTE: --dry_run is a CLI-only flag, NOT part of the Config dataclass,
    #       and will NOT be written into config YAML files.
    if dry_run:
        config.print_dry_run_summary(load_template_fn=load_template)
        return

    # Number of parallel worker processes.
    # Default: use the config field if it exists, otherwise 3.
    max_workers = getattr(config, 'block_max_workers', 3)
    max_retries = getattr(config, 'block_max_retries', 0)

    # ── 1. Output directory & logging ────────────────────────────────
    output_dir = create_output_directories(
        base_output_dir=config.base_output_dir,
        prefix=config.out_folder_prefix,
        suffix=config.effective_out_folder_suffix,
    )
    print(f"##TASK_OUTPUT_DIR:{output_dir}", flush=True)

    # Comments file
    if config.comments_to_this_run:
        comments_file_path = os.path.join(output_dir, config.comments_to_this_run)
        with open(comments_file_path, 'w') as f:
            f.write(config.comments_to_this_run)

    # Logging — RotatingFileHandler is safe here because only the
    # orchestrator (parent) process writes to this file; child workers
    # get their own address space after fork.
    log_file_path = os.path.join(output_dir, 'diagnosis.log')
    file_handler = logging.handlers.RotatingFileHandler(
        log_file_path, maxBytes=2 * 1024 * 1024, backupCount=1  # 4 MB total max
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    )
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(
        logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    )
    # Clear any inherited root handlers, then set ours
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    logger = logging.getLogger(__name__)
    logger.warning("Block-parallel orchestrator started.")

    # Suppress noisy third-party loggers (numba SSA debug, etc.)
    for _noisy in ('numba', 'numba.core', 'numba.cuda'):
        logging.getLogger(_noisy).setLevel(logging.WARNING)

    config.to_yaml(
        os.path.join(output_dir, f'config_final_{time.strftime("%Y%m%d-%H%M%S")}.yaml')
    )

    # ── 2. Load template ─────────────────────────────────────────────
    if not config.template_file_path:
        _msg = ("template_file_path is not set. This is a required parameter. "
                "Set it in your config YAML or pass via command line.")
        logger.error(_msg)
        raise ValueError(_msg)
    template_seq = load_template(config.template_file_path)
    template_seq_str = str(template_seq.seq)
    if config.cdn_template_cds_end is None:
        config.cdn_template_cds_end = len(template_seq_str)
        logger.warning(
            f"CDS end not provided. Using full template length: "
            f"{config.cdn_template_cds_end}"
        )

    _, num_codons, _, _ = generate_template_codon_array(
        template_seq_str, config.cdn_template_cds_start
    )
    logger.warning(
        f"Template CDS [{config.cdn_template_cds_start}, "
        f"{config.cdn_template_cds_end}), {num_codons} codons."
    )

    # ── 3. Plan blocks ───────────────────────────────────────────────
    blocks: List[Dict[str, Any]] = []  # list of block descriptors
    block_id = 0

    is_merged_input = False  # block mode currently only for paired-end

    if config.input_mode == 'fastq_file_block':
        r1 = config.r1_file_path
        r2 = config.r2_file_path
        logger.warning(f"Checking record counts in {r1} ...")
        total_rows = get_fastq_row_count(r1)
        # Ceiling division: handles files that don't end with a newline
        # (wc -l counts newline chars, so a 16-record file may report 63 rows).
        total_records = (total_rows + 3) // 4
        logger.warning(f"Total records: {total_records:,}  (from {total_rows} rows)")

        batch_size = config.batch_size
        offset = 0
        while offset < total_records:
            end = min(offset + batch_size, total_records)
            blocks.append({
                "block_id": block_id,
                "r1_path": r1,
                "r2_path": r2,
                "start_record": offset,
                "end_record": end,
                "is_merged_input": is_merged_input,
            })
            block_id += 1
            offset = end

    elif config.input_mode == 'fastq_list_block':
        r1_files = _load_file_list(config.r1_list_path)
        r2_files = _load_file_list(config.r2_list_path)
        if len(r1_files) != len(r2_files):
            raise ValueError(
                f"R1 list has {len(r1_files)} entries but R2 list "
                f"has {len(r2_files)} entries."
            )
        batch_size = config.batch_size
        for fidx, (r1, r2) in enumerate(zip(r1_files, r2_files)):
            logger.warning(f"Checking record counts in {r1} ...")
            total_rows = get_fastq_row_count(r1)
            total_records = (total_rows + 3) // 4  # ceiling division
            logger.warning(f"File pair {fidx}: {r1} → {total_records:,} records")
            offset = 0
            while offset < total_records:
                end = min(offset + batch_size, total_records)
                blocks.append({
                    "block_id": block_id,
                    "r1_path": r1,
                    "r2_path": r2,
                    "start_record": offset,
                    "end_record": end,
                    "is_merged_input": False,
                })
                block_id += 1
                offset = end

    total_blocks = len(blocks)

    # Compute full record count BEFORE benchmark truncation (for GUI progress bar)
    total_records_full = sum(b["end_record"] - b["start_record"] for b in blocks)

    # Honour benchmark_try_first_batches: keep only the first N blocks
    if config.benchmark_try_first_batches > 0 and total_blocks > config.benchmark_try_first_batches:
        blocks = blocks[:config.benchmark_try_first_batches]
        total_blocks = len(blocks)
        logger.warning(
            f"Benchmarking mode: limited to first {total_blocks} blocks."
        )

    total_records_all = sum(b["end_record"] - b["start_record"] for b in blocks)
    logger.warning(
        f"Planned {total_blocks} blocks covering {total_records_all:,} records "
        f"(full input: {total_records_full:,}). Workers: {max_workers}"
    )

    # ── 4. Prepare shared data for workers ───────────────────────────
    config_dict = asdict(config)

    # Cumulative array
    cumulative_mutation_array = np.zeros((num_codons, 68), dtype=np.int32)
    cumulative_analysis_stats: Dict[str, Any] = {}

    # Per-block pipeline stats tracker (mirrors serial mode's PipelineStats)
    from stats_utils import PipelineStats
    pipeline_stats = PipelineStats()

    # Per-read output DB writers (csvgz and/or parquet, written to output_dir)
    _csvgz_path = ""
    _csvgz_writer = None
    if config.output_db_csvgz:
        _csvgz_path = os.path.join(output_dir, "results.csv.gz")
        from pe_aln_allout_csvgz import CsvgzRecordWriter
        _csvgz_writer = CsvgzRecordWriter(_csvgz_path)
        _csvgz_writer.open()
        logger.info(f"CSV.GZ writer initialized at {_csvgz_path}")

    _parquet_writer = None
    if config.output_db_parquet:
        try:
            from pe_aln_allout_parquet import ParquetRecordWriter
            _pq_path = os.path.join(output_dir, "results.parquet")
            _parquet_writer = ParquetRecordWriter(_pq_path)
            _parquet_writer.open()
            logger.info(f"Parquet writer initialized at {_pq_path}")
        except ImportError:
            logger.warning("output_db_parquet=True but pyarrow is not installed. Skipping Parquet output.")

    # Block tracking
    block_statuses = [BlockStatus.PENDING] * total_blocks
    block_retry_counts = [0] * total_blocks
    blocks_completed = 0
    records_processed = 0

    # Timing
    t_start = time.perf_counter()

    # ── 5. Execute blocks ────────────────────────────────────────────
    # Helper: format seconds as tqdm-style M:SS or H:MM:SS
    def _fmt_time(secs):
        secs = int(secs)
        h, rem = divmod(secs, 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    print(f"Starting block-parallel processing: {total_blocks} blocks, "
          f"{max_workers} workers, batch_size={config.batch_size:,}", flush=True)

    max_buffered_blocks = 2 * max_workers
    futures_map = {}
    next_block = 0

    # Track which blocks are actively running (for progress display)
    active_blocks: Dict[int, int] = {}  # future_id -> block_id
    # Recent block durations for speed estimation
    recent_block_durations: List[float] = []

    def _submit_block(bidx, read_pairs, read_time):
        nonlocal pool
        blk = blocks[bidx]
        worker_args = dict(
            block_id=blk["block_id"],
            r1_path=blk["r1_path"],
            r2_path=blk["r2_path"],
            start_record=blk["start_record"],
            end_record=blk["end_record"],
            config_dict=config_dict,
            template_seq_str=template_seq_str,
            num_codons=num_codons,
            is_merged_input=blk["is_merged_input"],
            db_path=_csvgz_path,
            read_pairs=read_pairs,
            read_time=read_time,
        )
        try:
            future = pool.submit(_process_single_block, **worker_args)
        except BrokenProcessPool:
            pool.shutdown(wait=True)
            pool = resources.enter_context(ProcessPoolExecutor(max_workers=max_workers))
            future = pool.submit(_process_single_block, **worker_args)
        futures_map[future] = (bidx, read_pairs, read_time, pool)
        block_statuses[bidx] = BlockStatus.RUNNING
        active_blocks[id(future)] = blk["block_id"]

    with ExitStack() as resources:
        pool = resources.enter_context(ProcessPoolExecutor(max_workers=max_workers))
        with closing(_read_blocks(
            blocks, entry_read_error_allow_n=config.entry_read_error_allow_n,
        )) as block_reader:
            while next_block < total_blocks or futures_map:
                while next_block < total_blocks and len(futures_map) < max_buffered_blocks:
                    bidx, read_pairs, read_time = next(block_reader)
                    _submit_block(bidx, read_pairs, read_time)
                    del read_pairs
                    next_block += 1

                future = next(as_completed(futures_map))
                bidx, read_pairs, read_time, submitted_pool = futures_map.pop(future)
                blk = blocks[bidx]
                # Remove from active set
                active_blocks.pop(id(future), None)

                try:
                    res = future.result()
                except Exception as exc:
                    # Process-level crash
                    logger.error(
                        f"Block {blk['block_id']} process crashed: {exc}"
                    )
                    if isinstance(exc, BrokenProcessPool) and submitted_pool is pool:
                        pool.shutdown(wait=True)
                        pool = resources.enter_context(ProcessPoolExecutor(max_workers=max_workers))
                    res = {"error": traceback.format_exc()}

                if res["error"] is not None:
                    logger.error(
                        f"Block {blk['block_id']} returned error:\n"
                        f"{res['error']}"
                    )
                    block_statuses[bidx] = BlockStatus.FAILED
                    block_retry_counts[bidx] += 1
                    if block_retry_counts[bidx] <= max_retries:
                        logger.warning(
                            f"Retrying block {blk['block_id']} "
                            f"({block_retry_counts[bidx]}/{max_retries}) from buffered reads."
                        )
                        _submit_block(bidx, read_pairs, read_time)
                    del read_pairs
                    continue

                del read_pairs
                # ── Success: aggregate ───────────────────────────────
                block_statuses[bidx] = BlockStatus.COMPLETED
                blocks_completed += 1
                records_processed += res["n_records_read"]

                # Add mutation array
                if (
                    res["mutation_array"] is not None
                    and res["mutation_array"].shape == cumulative_mutation_array.shape
                ):
                    cumulative_mutation_array += res["mutation_array"]

                # Merge stats
                for k, v in res["analysis_stats"].items():
                    if isinstance(v, (int, float)):
                        cumulative_analysis_stats[k] = (
                            cumulative_analysis_stats.get(k, 0) + v
                        )

                # Write pre-formatted record lines
                _lines = res.pop("record_lines", None)
                if _lines is not None:
                    if _csvgz_writer is not None:
                        _csvgz_writer.write_lines(_lines)
                    if _parquet_writer is not None:
                        _parquet_writer.write_lines(_lines)

                # ── Per-block pipeline stats (mirrors serial mode) ───
                _ps_data = res.get("pipeline_stats")
                if _ps_data is not None:
                    # Override batch_number with the actual block_id
                    _ps_data["batch_number"] = blk["block_id"]
                    pipeline_stats.ingest_precomputed_stats(_ps_data)

                    # Append per-block row (fast incremental write)
                    pipeline_stats.write_stats_to_csv(
                        os.path.join(output_dir, "pipeline_stats.csv"))

                    # Transposed files rewrite the whole file — throttle to
                    # every 10 blocks or on the final block.
                    if blocks_completed % 10 == 0 or blocks_completed == total_blocks:
                        pipeline_stats.write_stats_to_csv(
                            os.path.join(output_dir,
                                         "pipeline_stats_rolling_transpose.csv"),
                            append=False, transpose=True)

                        pipeline_stats.write_stats_to_csv(
                            os.path.join(output_dir,
                                         "pipeline_stats_cumulative_transposed.csv"),
                            current=False, cumulative=True,
                            append=False, transpose=True)

                # ── Progress report ──────────────────────────────────
                t_now = time.perf_counter()
                elapsed = t_now - t_start
                pct = blocks_completed / total_blocks * 100

                # Track recent block durations for ETA
                block_total_time = res["timings"].get("total", 0)
                recent_block_durations.append(block_total_time)
                # Keep last N durations (N = max_workers * 3) for smoothing
                _keep = max(max_workers * 3, 10)
                if len(recent_block_durations) > _keep:
                    recent_block_durations = recent_block_durations[-_keep:]

                # Speed: records/s based on wall-clock
                speed = records_processed / elapsed if elapsed > 0 else 0

                # ETA: based on average block throughput at wall-clock level
                remaining_blocks = total_blocks - blocks_completed
                if blocks_completed > 0:
                    avg_wall_per_block = elapsed / blocks_completed
                    eta_secs = remaining_blocks * avg_wall_per_block
                else:
                    eta_secs = 0

                # Format elapsed and ETA as H:MM:SS or M:SS (tqdm style)
                elapsed_str = _fmt_time(elapsed)
                eta_str = _fmt_time(eta_secs) if blocks_completed > 0 else "?"

                # Per-block timing breakdown
                t_rd = res["timings"].get("read", 0)
                t_mg = res["timings"].get("merge", 0)
                t_al = res["timings"].get("align", 0)
                t_an = res["timings"].get("analysis", 0)

                # Currently running blocks
                running_ids = sorted(active_blocks.values())
                running_str = ",".join(str(x) for x in running_ids[:6])
                if len(running_ids) > 6:
                    running_str += "..."

                # Detailed log
                logger.info(
                    f"Block {blk['block_id']} done "
                    f"({blocks_completed}/{total_blocks}, {pct:.1f}%). "
                    f"Records={res['n_records_read']}, "
                    f"Merged={res['n_merged']}, "
                    f"Aligned={res['n_aligned']}. "
                    f"read={t_rd:.2f}s merge={t_mg:.2f}s "
                    f"align={t_al:.2f}s analyze={t_an:.2f}s "
                    f"total={block_total_time:.2f}s"
                )

                # Console progress: compact two-line display
                print(
                    f"\r[{blocks_completed}/{total_blocks}] {pct:.1f}%  "
                    f"{records_processed:,}/{total_records_all:,} records  "
                    f"{speed:,.0f} rec/s  "
                    f"{elapsed_str}<{eta_str}  "
                    f"| Blk{blk['block_id']}: "
                    f"rd={t_rd:.2f} mg={t_mg:.2f} al={t_al:.2f} an={t_an:.2f}s  "
                    f"[running: {running_str}]"
                    + " " * 10,
                    end="", flush=True,
                )

                # Write progress file for task manager / GUI
                try:
                    _progress = {
                        "current": records_processed,
                        "total": total_records_full,
                        "batch_num": blocks_completed,
                        "total_blocks": total_blocks,
                        "status": "running",
                    }
                    with open(os.path.join(output_dir, "progress.yaml"), 'w') as pf:
                        yaml.dump(_progress, pf, default_flow_style=True)
                except Exception:
                    pass

                # Periodic CSV snapshot (every 10 blocks)
                if blocks_completed % 10 == 0 or blocks_completed == total_blocks:
                    try:
                        _structured = convert_result_array_to_structured(
                            cumulative_mutation_array,
                            template_seq_str,
                            config.cdn_template_cds_start,
                            True,
                        )
                        pd.DataFrame(_structured).to_csv(
                            os.path.join(output_dir, "result_mutation_summary.csv"),
                            index=False,
                        )
                    except Exception as e:
                        logger.error(f"Snapshot CSV write failed: {e}")

    print()  # newline after progress line

    # ── 6. Report failures ───────────────────────────────────────────
    failed_blocks = [
        i for i, s in enumerate(block_statuses) if s != BlockStatus.COMPLETED
    ]
    if failed_blocks:
        logger.error(
            f"{len(failed_blocks)} blocks failed after retries: "
            f"{[blocks[i]['block_id'] for i in failed_blocks]}"
        )
        print(
            f"WARNING: {len(failed_blocks)}/{total_blocks} blocks failed. "
            f"See log for details.",
            flush=True,
        )

    # ── 7. Finalise output ───────────────────────────────────────────

    # Close output DB writers
    if _csvgz_writer is not None:
        _csvgz_writer.close()
        logger.warning(f"CSV.GZ writer finished at {_csvgz_path}")

    if _parquet_writer is not None:
        _parquet_writer.close()
        logger.warning(f"Parquet writer finished at {_pq_path}")

    t_total = time.perf_counter() - t_start
    logger.warning(f"Total wall-clock time: {t_total:.2f}s")
    logger.warning(
        f"Completed {blocks_completed}/{total_blocks} blocks, "
        f"{records_processed:,} records."
    )

    # Convert cumulative array to structured for final output
    if records_processed == 0 and not failed_blocks:
        logger.warning(
            "WARNING: No reads were processed (0 records). "
            "The input FASTQ may be empty. Exiting gracefully."
        )
        _empty_sentinel = os.path.join(output_dir, "empty_input_warning.txt")
        with open(_empty_sentinel, "w") as _ef:
            _ef.write("Pipeline completed with 0 reads processed.\n")
            _ef.write("The input FASTQ file(s) may be empty.\n")
        # Write sentinel for task manager
        sentinel = os.path.join(output_dir, "program exit normally")
        try:
            with open(sentinel, "w"):
                pass
        except Exception:
            pass
        print(f"Pipeline exited gracefully: 0 reads processed. See {_empty_sentinel}")
        return

    cumulative_mutation_array_to_print = convert_result_array_to_structured(
        cumulative_mutation_array,
        template_seq_str,
        config.cdn_template_cds_start,
        True,
    )

    # Summarise mutations
    mutation_summary_dict = summarize_mutation_counts(
        cumulative_mutation_array_to_print
    )
    codon_freq_list = mutation_summary_dict["codon_freq_list"]
    aa_mutation_data = mutation_summary_dict.get("aa_mutation_data", {})

    logger.warning(
        f"Found {sum(1 for d in codon_freq_list if d['mut_count'] > 0)} "
        f"positions with mutations."
    )

    # Write final CSVs
    pd.DataFrame(cumulative_mutation_array_to_print).to_csv(
        os.path.join(output_dir, "result_mutation_summary.csv"), index=False
    )
    pd.DataFrame(codon_freq_list).to_csv(
        os.path.join(output_dir, "result_mutation_codon_frequencies.csv"),
        index=False,
    )

    # Write stats file
    with open(os.path.join(output_dir, "cumulative_analysis_stats.txt"), 'w') as f:
        for k, v in cumulative_analysis_stats.items():
            f.write(f"{k}: {v}\n")
        f.write("\n--- Block Execution Summary ---\n")
        f.write(f"Total blocks: {total_blocks}\n")
        f.write(f"Completed blocks: {blocks_completed}\n")
        f.write(f"Failed blocks: {len(failed_blocks)}\n")
        f.write(f"Max workers: {max_workers}\n")
        f.write(f"Total records: {total_records_all:,}\n")
        f.write(f"Records processed: {records_processed:,}\n")
        f.write(f"Wall-clock time: {t_total:.2f}s\n")
        if records_processed > 0:
            f.write(
                f"Throughput: {records_processed / t_total:.0f} records/s\n"
            )
        f.write("\n--- Input Files ---\n")
        if config.input_mode == 'fastq_file_block':
            f.write(f"r1_file_path: {config.r1_file_path}\n")
            f.write(f"r2_file_path: {config.r2_file_path}\n")
        elif config.input_mode == 'fastq_list_block':
            f.write(f"r1_list_path: {config.r1_list_path}\n")
            f.write(f"r2_list_path: {config.r2_list_path}\n")
        f.write(f"template: {config.template_file_path}\n")
        f.write(
            f"modes: ov={config.ov_mode}, aln={config.aln_mode}, "
            f"cdn={config.codon_anl_mode}\n"
        )
        f.write(f"batch_size: {config.batch_size}\n")

    # Write block status detail
    with open(os.path.join(output_dir, "block_status.csv"), 'w') as f:
        f.write("block_id,r1_path,start_record,end_record,status,retries\n")
        for i, blk in enumerate(blocks):
            f.write(
                f"{blk['block_id']},"
                f"{blk['r1_path']},"
                f"{blk['start_record']},"
                f"{blk['end_record']},"
                f"{block_statuses[i].name},"
                f"{block_retry_counts[i]}\n"
            )

    # Final pipeline stats transposed files (ensure up-to-date at exit)
    try:
        pipeline_stats.write_stats_to_csv(
            os.path.join(output_dir, "pipeline_stats_rolling_transpose.csv"),
            append=False, transpose=True)
        pipeline_stats.write_stats_to_csv(
            os.path.join(output_dir, "pipeline_stats_cumulative_transposed.csv"),
            current=False, cumulative=True, append=False, transpose=True)
    except Exception as e:
        logger.error(f"Final pipeline stats write failed: {e}")

    # Write final progress
    _final_status = "completed" if not failed_blocks else "failed"
    try:
        _progress = {
            "current": records_processed,
            "total": total_records_full,
            "batch_num": blocks_completed,
            "total_blocks": total_blocks,
            "status": _final_status,
        }
        with open(os.path.join(output_dir, "progress.yaml"), 'w') as pf:
            yaml.dump(_progress, pf, default_flow_style=True)
    except Exception:
        pass

    # Sentinel file — only written when ALL blocks succeeded
    if failed_blocks:
        _fail_msg = (
            f"{len(failed_blocks)}/{total_blocks} blocks failed: "
            f"{[blocks[i]['block_id'] for i in failed_blocks[:20]]}"
        )
        print(f"\nERROR: {_fail_msg}", flush=True, file=sys.stderr)
        sys.exit(1)

    sentinel = os.path.join(output_dir, "program exit normally")
    try:
        with open(sentinel, "w"):
            pass
        print(f"Created exit sentinel: {sentinel}")
    except Exception as e:
        print(f"Could not create sentinel: {e}")

    print(
        f"\nDone. {blocks_completed}/{total_blocks} blocks, "
        f"{records_processed:,} records in {t_total:.1f}s "
        f"→ {output_dir}",
        flush=True,
    )


# ---------------------------------------------------------------------------
#  CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from config import COMMON_CLI_HELP

    parser = argparse.ArgumentParser(
        description="dmstar — Block-Parallel Workflow\n\n"
                    "Splits input into blocks and processes them in parallel using\n"
                    "ProcessPoolExecutor. Supported input modes: fastq_file_block,\n"
                    "fastq_list_block.",
        epilog=COMMON_CLI_HELP.format(script_name="main_workflow_blocks.py")
               + "\nBlock-Parallel Specific:\n"
               "  --max_workers   Number of parallel worker processes (default: 3).\n"
               "  --max_retries   Max retries for failed blocks (default: 2).\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c",
        help="Path to YAML configuration file.",
    )
    parser.add_argument("--base_output_dir", help="Override output dir.")
    parser.add_argument("--r1_file_path", help="R1 FASTQ path.")
    parser.add_argument("--r2_file_path", help="R2 FASTQ path.")
    parser.add_argument("--r1_list_path", help="R1 file list path.")
    parser.add_argument("--r2_list_path", help="R2 file list path.")
    parser.add_argument(
        "--input_mode",
        help="Input mode: fastq_file_block or fastq_list_block.",
    )
    parser.add_argument("--ov_mode", help="Overlap mode override.")
    parser.add_argument("--aln_mode", help="Alignment mode override.")
    parser.add_argument("--codon_anl_mode", help="Codon analysis mode override.")
    parser.add_argument(
        "--max_workers", type=int, default=None,
        help="Number of parallel worker processes (default: 3).",
    )
    parser.add_argument(
        "--max_retries", type=int, default=None,
        help="Max retries for failed blocks (default: 2).",
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Print parameter summary and CDS info, then exit without processing.",
    )

    args = parser.parse_args()

    config = None
    if args.config:
        try:
            config = Config.from_yaml_cmd(args.config, args)
            print(f"Loaded config from {args.config}")
        except Exception as e:
            print(f"Error loading config: {e}")
            sys.exit(1)
    else:
        if any(getattr(args, attr) is not None for attr in ['base_output_dir', 'r1_file_path', 'r2_file_path', 'r1_list_path', 'r2_list_path']):
            config = Config()
            for field_name in [f.name for f in fields(Config)]:
                if hasattr(args, field_name) and getattr(args, field_name) is not None:
                    setattr(config, field_name, getattr(args, field_name))

    # Inject block-specific params that aren't in Config dataclass
    if args.max_workers is not None:
        config.block_max_workers = args.max_workers
    if args.max_retries is not None:
        config.block_max_retries = args.max_retries

    main(config=config, dry_run=args.dry_run)
