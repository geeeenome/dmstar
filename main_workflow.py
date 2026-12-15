# -*- coding: utf-8 -*-
__version__ = "0.8.0"
# In the begining in the venv, pip install bio numba matplotlib

# Import necessary libraries
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import os
import shutil
import time
import argparse
import yaml
from typing import List, Tuple, Dict, Optional, Union
from dataclasses import fields
from functools import partial
import logging
from logging import handlers

# Import custom modules
from config import Config
from pe_io import create_output_directories, load_template, read_paired_fastq, read_paired_fastq_multi, read_merged_fastq, get_fastq_row_count, write_ov_seqs_to_fastq, write_ov_failed_pairs_to_separate_fastq, check_merged_ns_for_direct_load, _load_file_list
from pe_numba_cpu import merge_reads_easy_cpu_batch
from pe_numba_outerpara import merge_reads_easy_cpu_batch_outerpara
from pe_numba_gpu import merge_reads_easy_gpu_batch
from aln_class import AlignmentStatus
from aln_mappy import align_batch_mappy
from codon_analysis_util import summarize_mutation_counts
from codon_analysis_numpy_util import generate_template_codon_array, batch_analyze_alignments_numpy, convert_result_array_to_structured
from codon_analysis_numpy_para import batch_analyze_alignments_numpy_para
from codon_analysis_gpu import batch_analyze_alignments_gpu
from aln_io import write_alns_to_sam, write_alns_to_blast
# from aln_io import safe_parse_alignments_from_sam, convert_biopython_alignment_to_result
from stats_utils import PipelineStats
from pe_aln_allout_csvgz import CsvgzRecordWriter

def load_next_batch(iterator, batch_size, input_mode):
    """
    Loads the next batch of data from the given iterator by pulling
    items one by one until the batch size is reached or the iterator is exhausted.
    """
    if input_mode == 'sam':
        raise ValueError("SAM input is disabled. Use FASTQ input.")
    batch = []
    if input_mode == 'fastq' or input_mode == 'fastq_merged' or input_mode == 'fastq_paired_list':
        for _ in range(batch_size):
            try:
                item = next(iterator)
                batch.append(item)
            except StopIteration:
                # If we reach the end of the iterator, return the partially filled batch.
                return batch
    # elif input_mode == 'sam':
    #     for _ in range(batch_size):
    #         try:
    #             item = next(iterator)
    #             aln_from_sam = convert_biopython_alignment_to_result(item)
    #             if aln_from_sam:
    #                 batch.append(aln_from_sam)
    #         except StopIteration:
    #             return batch
    return batch



def main(config=None, dry_run=False):
    # Use provided config or create a default one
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

    if config.input_mode == 'sam':
        raise ValueError("SAM input is disabled. Use FASTQ input.")

    # Reject allgpu modes — those must go through main_workflow_allgpu.py
    if config.input_mode in ('fastq_pair_allgpu', 'fastq_pair_list_allgpu'):
        raise ValueError(
            f"main_workflow.py does not support input_mode '{config.input_mode}'. "
            f"Use main_workflow_allgpu.py for allgpu modes."
        )

    # --- Dry-run mode: print parameter summary and exit without creating files ---
    # NOTE: --dry_run is a CLI-only flag, NOT part of the Config dataclass,
    #       and will NOT be written into config YAML files.
    if dry_run:
        config.print_dry_run_summary(load_template_fn=load_template)
        return

    output_dir = create_output_directories(base_output_dir=config.base_output_dir,
                                            prefix=config.out_folder_prefix,
                                            suffix=config.effective_out_folder_suffix)
    # Print output directory marker for task manager integration
    print(f"##TASK_OUTPUT_DIR:{output_dir}", flush=True)

    # Define output file paths
    output_ov_fastq_path = os.path.join(output_dir, "ov_success_sequences.fastq")
    output_ov_failed_r1_fastq_path = os.path.join(output_dir, "ov_failed_R1.fastq")
    output_ov_failed_r2_fastq_path = os.path.join(output_dir, "ov_failed_R2.fastq")
    output_sam_path = os.path.join(output_dir, "aln_generated_alignments.sam") # add .gz to save as .gz.
    output_blast_path = os.path.join(output_dir, "aln_generated_alignments_blast.txt")

    # Create a text file named config.comments_to_this_run and write the content inside
    if config.comments_to_this_run:
        comments_file_path = os.path.join(output_dir, config.comments_to_this_run)
        with open(comments_file_path, 'w') as comments_file:
            comments_file.write(config.comments_to_this_run)


    # Set up logging to file (INFO level)
    log_file_path = os.path.join(output_dir, 'diagnosis.log')
    file_handler = logging.handlers.RotatingFileHandler(log_file_path,
                                                        maxBytes=2*1024*1024,  # 2 MB
                                                    backupCount=1)  # Keep 1 backup file (4 MB total max)
    file_handler.setLevel(logging.INFO)  # File logger captures INFO level and above
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

    # Set up logging to console
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)  # Console logger captures INFO level and above
    console_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

    # Configure the root logger
    logging.basicConfig(
        level=logging.INFO,
        handlers=[file_handler, console_handler]  # Add both handlers
    )

    # logger for the main script
    logger = logging.getLogger(__name__)
    logger.warning("Application started.")

    if config.config_loaded_from_file:
        logger.info("Configuration was loaded from file")
    else:
        logger.info("Using default configuration settings.")
    
    # Save the current full configuration to a YAML file in the output directory
    config.to_yaml(os.path.join(output_dir, f'config_final_{time.strftime("%Y%m%d-%H%M%S")}.yaml'))

    #Read the template file
    if not config.template_file_path:
        _msg = ("template_file_path is not set. This is a required parameter. "
                "Set it in your config YAML or pass via command line.")
        logger.error(_msg)
        raise ValueError(_msg)
    template_seq = load_template(config.template_file_path)

    if config.cdn_template_cds_end is None:
        # If cds_end is None, set it to the length of the template sequence
        config.cdn_template_cds_end = len(template_seq.seq)
        logger.warning(f"CDS end not provided. Using full length of template sequence: {config.cdn_template_cds_end} bases.")






    logger.warning(f"The CDS region for codon analysis is set from {config.cdn_template_cds_start} ({template_seq.seq[config.cdn_template_cds_start:config.cdn_template_cds_start+3]}) to {config.cdn_template_cds_end} ({template_seq.seq[config.cdn_template_cds_end-3:config.cdn_template_cds_end]}) in the template sequence.")
    logger.warning(f"To stop, press Ctrl+C in the console of linux.")
    
    logger.warning("Loaded configuration with the following parameters:")
    logger.warning(f"Input mode: {config.input_mode}, overlap mode: {config.ov_mode}, alignment mode: {config.aln_mode}, codon analysis mode: {config.codon_anl_mode}")
    logger.warning(f"batch size: {config.batch_size}")




    if config.input_mode == 'fastq':
        # Get row counts for both R1 and R2 files. Number of records will be ~ rows/4.
        if not config.skip_paired_length_match_check:
            logger.info(f"Checking row count of R1 file (this may take a while if .fqinfo cache is missing)...")
            r1_nrows = get_fastq_row_count(config.r1_file_path)
            logger.info(f"Checking row count of R2 file...")
            r2_nrows = get_fastq_row_count(config.r2_file_path)
            logger.warning(f"R1 has {r1_nrows} rows, R2 has {r2_nrows} rows")
            if r1_nrows != r2_nrows:
                logger.error("R1 and R2 FASTQ files have different number of rows! Please check your input files.")
                raise ValueError("R1 and R2 FASTQ files have different number of rows! Please check your input files.")

    if config.input_mode in ['fastq', 'fastq_merged', 'fastq_paired_list']:
        # the function will check if there is already the .fqinfo file containing row count.
        logger.warning("Checking row count for progress bar setup (cached in .fqinfo files)...")
        if config.input_mode == 'fastq_paired_list':
            _r1_list = _load_file_list(config.r1_list_path)
            r1_nrows = sum(get_fastq_row_count(f) for f in _r1_list)
        else:
            r1_nrows = get_fastq_row_count(config.r1_file_path)
        n_items_for_pb = r1_nrows // 4 + 1 # Each FASTQ record has 4 lines, so divide by 4 to get the number of reads

    # elif config.input_mode == 'sam':
    #     n_items_for_pb = get_fastq_row_count(config.sam_file_path)


    # STEP 1: Read and process FASTQ files
    # ===================================
    logger.info("Step 1: Processing FASTQ files...")

    # Pseudocode:
    # 1. Read FASTQ files for R1 and R2
    # 2. Create ReadPair objects (1 and 2 done in read_paired_fastq())
    # 3. Filter based on quality scores if needed

    # this will create an iterator of ReadPair objects
    if config.input_mode == 'fastq':
        all_read_pairs = read_paired_fastq(
            r1_path=config.r1_file_path,
            r2_path=config.r2_file_path,
            entry_read_error_allow_n=config.entry_read_error_allow_n,
        )
    elif config.input_mode == 'fastq_paired_list':
        all_read_pairs = read_paired_fastq_multi(
            r1_list_path=config.r1_list_path,
            r2_list_path=config.r2_list_path,
            entry_read_error_allow_n=config.entry_read_error_allow_n,
        )
    elif config.input_mode == 'fastq_merged':
        all_read_pairs = read_merged_fastq(
            merged_fastq_path=config.r1_file_path,
            entry_read_error_allow_n=config.entry_read_error_allow_n,
        )
    # elif config.input_mode == 'sam':
    #     all_alignment_from_sam = safe_parse_alignments_from_sam(config.sam_file_path)
        
    logger.info(f"Iterator created.")

    # debug: print the number of read pairs
    # for read_pair in all_read_pairs:
    #     print(f"Read Pair: {read_pair.pair_id}")


    # Process in batches. Debug: default batch size is 1.
    # merged_pairs = []
    # failed_merges = []
    # alignment_results = []
    cumulative_analysis_stats = {} # Initialize cumulative stats dictionary

    # Initialize cumulative_mutation_array as a zero-filled structured array

    cumulative_mutation_array_to_print = None
    if config.codon_anl_mode in ['numba_cpu','numba_cpu_para', 'numba_gpu']:
        _, _num_codons_whole_t, _,_ = generate_template_codon_array(str(template_seq.seq), config.cdn_template_cds_start)
        cumulative_mutation_array = np.zeros((_num_codons_whole_t, 68), dtype=np.int32)
    logger.info(f"Initialized cumulative mutation array with shape: {cumulative_mutation_array.shape} and dtype: {cumulative_mutation_array.dtype}")

    # Initialize the stats tracker
    pipeline_stats = PipelineStats()

    # Per-read output DB writers (csvgz and/or parquet, written to output_dir)
    csvgz_writer = None
    if config.output_db_csvgz:
        _csvgz_path = os.path.join(output_dir, "results.csv.gz")
        csvgz_writer = CsvgzRecordWriter(_csvgz_path)
        csvgz_writer.open()
        logger.info(f"CSV.GZ writer initialized at {_csvgz_path}")

    parquet_writer = None
    if config.output_db_parquet:
        try:
            from pe_aln_allout_parquet import ParquetRecordWriter
            _pq_path = os.path.join(output_dir, "results.parquet")
            parquet_writer = ParquetRecordWriter(_pq_path)
            parquet_writer.open()
            logger.info(f"Parquet writer initialized at {_pq_path}")
        except ImportError:
            logger.warning("output_db_parquet=True but pyarrow is not installed. Skipping Parquet output.")

    batch_read_pairs = []
    batch_alignment_results = []
    batch_num = 0
    reached_end = False

    # --- Timing Initialization ---
    total_batch_fetch_time = 0.0
    total_merge_time = 0.0
    total_align_time = 0.0
    total_analysis_time = 0.0
    total_write_fastq_time = 0.0
    total_write_failed_time = 0.0
    total_write_sam_time = 0.0
    total_write_blast_time = 0.0
    total_write_summary_time = 0.0

    # --- End Timing Initialization ---

    # Initialize progress bar before the loop
    #initialize tqdm progress bar. It will be updated every query manually.
    print("length of the alignment itr: ", n_items_for_pb)
    if 'aln_progress_bar' in locals():
        if aln_progress_bar is not None:
            aln_progress_bar.close()
            aln_progress_bar = None
    aln_progress_bar = None
    aln_progress_bar = tqdm(total=n_items_for_pb,
                            desc="Processing queries",
                            unit="item",
                            mininterval=1,
                            disable=(n_items_for_pb <= 0)
                            )

    from concurrent.futures import ThreadPoolExecutor



    # Loop until we've processed all read pairs

    loop_start_time = time.perf_counter() # Overall loop timer

    batch_fetch_start = time.perf_counter() # Start timing batch fetch/prep

    # Use a background thread to fetch the next batch while the current one is processing
    with ThreadPoolExecutor(max_workers=2) as executor:
        # Determine the correct iterator based on input mode
        data_iterator = None
        if config.input_mode in ['fastq', 'fastq_merged', 'fastq_paired_list']:
            data_iterator = all_read_pairs
        # elif config.input_mode == 'sam':
        #     data_iterator = all_alignment_from_sam

        # Submit the first batch fetch task
        batch_fetch_start = time.perf_counter()
        next_batch_future = executor.submit(load_next_batch, data_iterator, config.batch_size, config.input_mode)

        while not reached_end:
            # Wait for the next batch to be ready
            current_batch_read_pairs = next_batch_future.result()
            batch_fetch_duration = time.perf_counter() - batch_fetch_start
            total_batch_fetch_time += batch_fetch_duration

            # Check if we've reached the end of the data
            if not current_batch_read_pairs:
                reached_end = True
                continue # the loop will exit by while not reached_end.

            # Immediately submit the next batch fetch task to run in the background
            next_batch_future = executor.submit(load_next_batch, data_iterator, config.batch_size, config.input_mode)

            if config.input_mode in ['fastq', 'fastq_merged', 'fastq_paired_list']:
                batch_read_pairs = current_batch_read_pairs
                # Apply terminal trimming if configured (before merging)
                if config.ov_r1_5p_trim_length > 0 or config.ov_r2_5p_trim_length > 0:
                    for rp in batch_read_pairs:
                        rp.apply_terminal_trim(
                            r1_5p=config.ov_r1_5p_trim_length,
                            r2_5p=config.ov_r2_5p_trim_length,
                        )
            # elif config.input_mode == 'sam':
            #     batch_alignment_results = current_batch_read_pairs


            batch_num += 1
            # # DEBUG:
            # if batch_num == 6:
            #     reached_end = True
            #     aln_progress_bar.close()
            # # End DEBUG

            if config.benchmark_try_first_batches > 0:
                if batch_num > config.benchmark_try_first_batches:
                    logger.warning(f"Benchmarking mode: reached {config.benchmark_try_first_batches} batches, stopping early.")
                    reached_end = True # Set flag to ensure loop terminates correctly
                    continue
            
            # Update progress bar with the number of items in the batch
            aln_progress_bar.update(len(current_batch_read_pairs))

            # Write progress file for task manager integration
            try:
                _progress_data = {"current": int(aln_progress_bar.n), "total": int(n_items_for_pb), "batch_num": batch_num, "status": "running"}
                with open(os.path.join(output_dir, "progress.yaml"), 'w') as _pf:
                    yaml.dump(_progress_data, _pf, default_flow_style=True)
            except Exception:
                pass

            logger.info(f"Processing batch {batch_num}...")

            batch_process_start = time.perf_counter() # Start timing the actual batch processing

            # debug: print all the read pairs        
            # print(f"Read Pair: {read_pair.pair_id}")
            # batch_read_pairs = []
            # continue

            # STEP 2: Merge paired-end reads
            # ============================
            merge_start_time = time.perf_counter()
            logger.info("Step 2: Merging paired-end reads...")
            if config.input_mode == 'fastq' or config.input_mode == 'fastq_paired_list':
                # Pseudocode:
                # 1. Select the appropriate merge function based on mode
                # 2. Process each read pair to find overlapping regions (First, trim the terminal N.)
                # 3. Track success/failure statistics
                #
                ov_function_fallback = False  # Flag to indicate if we need to fall back to Numba_cpu function
            

                if config.ov_mode == 'numba_cpu':
                    if 'merge_reads_easy_cpu_batch' in globals():
                        batch_merge_function = partial(merge_reads_easy_cpu_batch,
                            min_overlap=config.ov_min_overlap,
                            ov_max_mismatches_allowed=config.ov_max_mismatches_allowed,
                            edge_length_for_mismatches=config.ov_edge_length_for_mismatches,
                        )
                    else:
                        logger.error("Numba_cpu mode for merging not available.")
                elif config.ov_mode == 'numba_cpu_batch':
                    if 'merge_reads_easy_cpu_batch_outerpara' in globals():
                        batch_merge_function = partial(merge_reads_easy_cpu_batch_outerpara,
                            min_overlap=config.ov_min_overlap,
                            ov_max_mismatches_allowed=config.ov_max_mismatches_allowed,
                            edge_length_for_mismatches=config.ov_edge_length_for_mismatches,
                        )
                    else:
                        logger.warning("Numba mode for merging not available, using Numba_cpu.")
                        ov_function_fallback = True
                elif config.ov_mode == 'numba_gpu':
                    if 'merge_reads_easy_gpu_batch' in globals():
                        batch_merge_function = partial(merge_reads_easy_gpu_batch,
                            min_overlap=config.ov_min_overlap,
                            ov_max_mismatches_allowed=config.ov_max_mismatches_allowed,
                            edge_length_for_mismatches=config.ov_edge_length_for_mismatches,
                        )
                    else:
                        logger.warning("GPU mode for merging not available, using Numba_cpu.")
                        ov_function_fallback = True

                else:
                    raise ValueError(f"Invalid overlap mode selected: {config.ov_mode}")
                
                # Backup assignment for the fall back cases.
                if ov_function_fallback:
                    batch_merge_function = partial(merge_reads_easy_cpu_batch,
                            min_overlap=config.ov_min_overlap,
                            ov_max_mismatches_allowed=config.ov_max_mismatches_allowed,
                            edge_length_for_mismatches=config.ov_edge_length_for_mismatches,
                    )

                # Apply the merge function to the read pairs.
                # Collect the batch_merged_pairs and failed as list of ReadPair objects that contain the merged information.
                batch_merged_pairs = []
                batch_failed_pairs = []

                # # DEBUG for timing: only take the first entry, to test out the best read speed.
                # # 20260109 conclusion: for 60000/batch, the speed is 20000/s, that is 3s for reading.
                # # It will normally take 1.6s for merge, 4s for align, 0.2s for analyze.
                # # If It takes less than 3s for analysis, then the reading is the bottleneck.
                # # For 1 entry, Overhead for Align is 0.0028s, for Analyze is 0.0018s.
                # # And the disk and CPU are not at full occupancy.
                # batch_read_pairs = batch_read_pairs[0:1]

                batch_merged_pairs, batch_failed_pairs = batch_merge_function(batch_read_pairs)

                logger.info(f"Step 2: Batch {batch_num}: {len(batch_merged_pairs)} successfully merged, {len(batch_failed_pairs)} failed")
            elif config.input_mode == 'fastq_merged':
                # iterate through the batch_read_pairs, which are already merged sequences
                # Collect the batch_merged_pairs and failed as list of ReadPair objects that contain the merged information.
                batch_merged_pairs = []
                batch_failed_pairs = []

                for cur_pair in batch_read_pairs:
                    # Check if the pair has a merged sequence
                    if hasattr(cur_pair, 'overlap_sequence') and cur_pair.overlap_sequence:
                        # important: check for Ns in the merged sequence
                        # Using the new ov_edge_length_for_mismatches for this check.
                        check_merged_ns_for_direct_load(cur_pair, edge_tolerance_range=config.ov_edge_length_for_mismatches)
                    # Now use both is_merged and internal_mis_n_pass to determine if the pair is valid
                    if cur_pair.is_merged and cur_pair.internal_mis_n_pass:
                        batch_merged_pairs.append(cur_pair)
                    else:
                        batch_failed_pairs.append(cur_pair)
                logger.info("Input mode is 'fastq_merged'. Skipping merging step and proceeding to STEP 3 Alignment.")
                logger.info(f"Batch {batch_num}: {len(batch_merged_pairs)} successfully merged, {len(batch_failed_pairs)}, from {config.r1_file_path} failed")
            # elif config.input_mode == 'sam':
                # For SAM input, skip the merging step and the STEP 3.
            #     logger.info("Input mode is 'sam'. Skipping merging step and proceeding to STEP 3 -> and then...")
            # TIMING MODULE
            merge_duration = time.perf_counter() - merge_start_time
            total_merge_time += merge_duration
            #logger.debug(f"Batch {batch_num}: Merge time: {merge_duration:.4f}s")
            # --- End Timing Merge ---

            # # DEBUG for timing: only take the first entry, to test out the best read speed.
            # batch_merged_pairs = batch_merged_pairs[0:1]

            # STEP 3: Align sequences to template
            # =================================
            align_start_time = time.perf_counter()
            logger.info("Step 3: Aligning sequences to template...")
            if config.input_mode in ['fastq', 'fastq_merged', 'fastq_paired_list']:

                # Apply alignment function to successfully merged sequences
                # Store AlignmentResult objects for this batch
                batch_alignment_results = [] 

                # --- Batch Alignment ---
                if config.aln_mode == 'mappy':
                    batch_alignment_results_unfiltered = align_batch_mappy(
                        query_pair_batch=batch_merged_pairs,
                        target_file_path=config.template_file_path,  
                        target_seq=str(template_seq.seq),  # Use the template sequence string
                        min_alned_length = config.aln_min_aln_length,
                        output_cigar=True,
                    )
                    logger.info(f"Step 3: Batch {batch_num}: Aligned (mappy) {len(batch_alignment_results_unfiltered)} sequences successfully, out of {len(batch_merged_pairs)} merged pairs.")
                elif config.aln_mode == 'minimap':
                    try:
                        from aln_minimap2_cli import align_batch_minimap2_cli
                    except ImportError as error:
                        raise ValueError("Minimap2 CLI alignment is not available. Use mappy.") from error
                    batch_alignment_results_unfiltered = align_batch_minimap2_cli(
                        query_pair_batch=batch_merged_pairs,
                        target_file_path=config.template_file_path,
                        target_seq=str(template_seq.seq),
                        min_alned_length=config.aln_min_aln_length,
                        output_cigar=True,
                        use_primary_only=config.aln_minimap_use_primary_only,
                        n_threads=config.aln_minimap_cli_n_threads,
                    )
                    logger.info(f"Step 3: Batch {batch_num}: Aligned (minimap -t {config.aln_minimap_cli_n_threads}) {len(batch_alignment_results_unfiltered)} sequences successfully, out of {len(batch_merged_pairs)} merged pairs.")
                elif config.aln_mode == 'gpu_minimap':
                    try:
                        from aln_gpu_minimap import align_batch_gpu_minimap
                    except ImportError as error:
                        raise ValueError("GPU minimap alignment is not available. Use mappy.") from error
                    batch_alignment_results_unfiltered = align_batch_gpu_minimap(
                        query_pair_batch=batch_merged_pairs,
                        target_seq=str(template_seq.seq),
                        target_file_path=config.template_file_path,
                        min_alned_length=config.aln_min_aln_length,
                        output_cigar=True,
                        min_chain_score=config.aln_gpu_minimap_min_chain_score,
                        min_dp_score=config.aln_gpu_minimap_min_dp_score,
                        min_chain_count=config.aln_gpu_minimap_min_chain_count,
                    )
                    logger.info(f"Step 3: Batch {batch_num}: Aligned (GPU minimap) {len(batch_alignment_results_unfiltered)} sequences successfully, out of {len(batch_merged_pairs)} merged pairs.")
            # elif config.input_mode == 'sam':
                # SAM input already contains aligned reads — skip merge and alignment stages.
                # Assign to batch_alignment_results_unfiltered so downstream filtering/stats work correctly.
            #     batch_alignment_results_unfiltered = batch_alignment_results
            #     logger.info(f"Step 3: Batch {batch_num}: This batch contains {len(batch_alignment_results)} alignments from SAM file. Skipping merging step and proceeding to STEP 4. ")

            # TIMING MODULE
            align_duration = time.perf_counter() - align_start_time
            total_align_time += align_duration
            #logger.debug(f"Batch {batch_num}: Align time: {align_duration:.4f}s")
            # --- End Timing Alignment ---

            # STEP 4: Analyze mutations at codon level (Count stage)
            # ======================================
            analysis_start_time = time.perf_counter()
            logger.info("Step 4: Analyzing codon-level mutations...")

            # Pseudocode:
            # 1. Select the appropriate codon analysis function based on mode
            # 2. Process alignment results to identify mutations
            # 3. Count occurrences of each codon variant
            # 4. Calculate mutation frequencies

            # Select codon analysis function based on mode
            if config.codon_anl_mode == 'numba_cpu':
                if 'batch_analyze_alignments_numpy' in globals():
                    codon_analysis_function = batch_analyze_alignments_numpy
                else:
                    logger.error("Something wrong at codon analysis stage function call.")
            elif config.codon_anl_mode == 'numba_cpu_para':
                if 'batch_analyze_alignments_numpy_para' in globals():
                    codon_analysis_function = batch_analyze_alignments_numpy_para
                else:
                    logger.warning("Numba_para mode for codon analysis not available, using CPU.")
                    codon_analysis_function = batch_analyze_alignments_numpy
            elif config.codon_anl_mode == 'numba_gpu':
                if 'batch_analyze_alignments_gpu' in globals():
                    codon_analysis_function = batch_analyze_alignments_gpu
                else:
                    logger.warning("GPU mode for codon analysis not available, using CPU.")
                    codon_analysis_function = batch_analyze_alignments_numpy
            else:
                    raise ValueError(f"Invalid mode selected for codon analysis: {config.codon_anl_mode}")

            # Filter alignment results based on success status
            batch_alignment_results = [
                result for result in batch_alignment_results_unfiltered
                if result.alignment_status > AlignmentStatus.SUCCESS_CASES_IF_HIGHER
            ]

            # Call the selected codon analysis function
            batch_mutation_array, batch_analysis_stats = codon_analysis_function(
                batch_alignment_results,
                str(template_seq.seq), # Pass sequence string
                config.cdn_template_cds_start,
                config.cdn_template_cds_end
            )

            # Accumulate mutation array results from the current batch (Element-wise addition)
            # Accumulate mutation array results from the current batch (all modes use same logic)
            if batch_mutation_array is not None and batch_mutation_array.shape == cumulative_mutation_array.shape:
                cumulative_mutation_array += batch_mutation_array
                cumulative_mutation_array_to_print = convert_result_array_to_structured(cumulative_mutation_array, str(template_seq.seq), config.cdn_template_cds_start, True)
                logger.debug(f"Step 4: Batch {batch_num}: Updated cumulative mutation array ({config.codon_anl_mode}).")
            elif batch_mutation_array is not None:
                logger.error(f"Step 4: Batch {batch_num}: Mismatch in shape between cumulative ({cumulative_mutation_array.shape}) and batch ({batch_mutation_array.shape}) mutation arrays. Skipping update.")
            else:
                logger.warning(f"Step 4: Batch {batch_num}: batch_mutation_array was None. Skipping update.")

            # Log stats from analyze_alignments for the current batch
            logger.info(f"Step 4: Batch {batch_num}: Codon Analysis Stats: {batch_analysis_stats}")

            # Update cumulative analysis stats (This part remains the same)
            if not cumulative_analysis_stats: # Initialize on first batch
                    cumulative_analysis_stats = {k: 0 for k in batch_analysis_stats}
            for key, value in batch_analysis_stats.items():
                if isinstance(value, (int, float)): # Only sum numeric stats
                    cumulative_analysis_stats[key] += value
                # Handle non-numeric stats if needed (e.g., lists could be extended)

            logger.info(f"Step 4: Batch {batch_num}: Cumulative Codon Analysis Stats after Batch {batch_num}: {cumulative_analysis_stats}")
            # TIMING MODULE
            analysis_duration = time.perf_counter() - analysis_start_time
            total_analysis_time += analysis_duration
            #logger.debug(f"Batch {batch_num}: Analysis time: {analysis_duration:.4f}s")
            # --- End Timing Analysis ---
            ## Debug: put it down later.
            # Add batch results (list of AlignmentResult objects) to the main list
            # alignment_results.extend(batch_alignment_results) 
            # logger.info(f"Step 4: Batch {batch_num}: {len(batch_alignment_results)} alignments passed threshold.")
            ## Debug: put it down later.
            # Clear the batch for the next iteration
            # batch_read_pairs = [] 

            # if len(merged_pairs) > 0:
            #     logger.info(f"Step 4: Batch {batch_num}: Successfully aligned {len(alignment_results)} sequences ({len(alignment_results)/len(merged_pairs)*100:.1f}%)")
            # logger.info(f"Step 4: Batch {batch_num}: Perfect matches: {sum(1 for r in alignment_results if r.is_perfect_match)}")
            
            # STEP 4.5.1: Write overlap sequences to FASTQ file
            write_fastq_start_time = time.perf_counter()
            if config.input_mode in ['fastq', 'fastq_merged', 'fastq_paired_list'] and config.output_merged_fastq:
                # Write header if this is the first batch
                write_mode = 'w' if batch_num == 1 else 'a'
                with open(output_ov_fastq_path, write_mode) as f:
                    if batch_num == 1:
                        f.write("# Merged overlap sequences from paired-end reads\n")

                # Write batch merged pairs to FASTQ file
                write_ov_seqs_to_fastq(
                    batch_merged_pairs, 
                    output_ov_fastq_path, 
                    append=(batch_num > 1)
                )
                logger.info(f"Step 4.5.1: Batch {batch_num}: Wrote {len(batch_merged_pairs)} overlap sequences to {output_ov_fastq_path}")
                # TIMING MODULE
                write_fastq_duration = time.perf_counter() - write_fastq_start_time
                total_write_fastq_time += write_fastq_duration
                #logger.debug(f"Batch {batch_num}: Write Success FASTQ time: {write_fastq_duration:.4f}s")
            # --- End Timing Write FASTQ ---
            # STEP 4.5.2: Write failed pairs to separate FASTQ files
            write_failed_start_time = time.perf_counter()
            if config.input_mode in ['fastq', 'fastq_paired_list'] and config.output_failed_fastq:
                # Write headers if this is the first batch
                if batch_num == 1:
                    with open(output_ov_failed_r1_fastq_path, 'w') as f:
                        f.write("# Failed merge R1 reads\n")
                    with open(output_ov_failed_r2_fastq_path, 'w') as f:
                        f.write("# Failed merge R2 reads\n")
                # Write batch failed pairs to 2 FASTQ files only if the list is not empty
                if batch_failed_pairs:
                    write_ov_failed_pairs_to_separate_fastq(
                        batch_failed_pairs,
                        output_ov_failed_r1_fastq_path,
                        output_ov_failed_r2_fastq_path,
                        append=(batch_num > 1)
                    )
                    # Note: Corrected the second path variable in the log message
                    logger.info(f"Step 4.5.2: Batch {batch_num}: Wrote {len(batch_failed_pairs)} failed pairs to {output_ov_failed_r1_fastq_path} and {output_ov_failed_r2_fastq_path}")
                else:
                    # Optional: Log that no failed pairs were written for this batch
                    logger.info(f"Step 4.5.2: Batch {batch_num}: No failed pairs to write.")
            # TIMING MODULE
            write_failed_duration = time.perf_counter() - write_failed_start_time
            total_write_failed_time += write_failed_duration
            #logger.debug(f"Batch {batch_num}: Write Failed FASTQ time: {write_failed_duration:.4f}s")
            # --- End Timing Write Failed FASTQ ---

            # STEP 4.6: Write alignment results to a .sam file
            write_sam_start_time = time.perf_counter()
            # Write SAM records for the current batch. Only if the input mode is 'fastq' or 'fastq_merged'.
            if config.input_mode in ['fastq', 'fastq_merged', 'fastq_paired_list'] and config.output_aln_sam:
                # The write_aln_to_sam function handles the header logic based on append mode
                if batch_alignment_results: # Only write if there are results in the batch
                    write_alns_to_sam(
                        alignment_results=batch_alignment_results,
                        output_sam_path=output_sam_path,
                        template_record=template_seq, # Pass the loaded template SeqRecord
                        append=(batch_num > 1) # Append if not the first batch
                    )
                    logger.info(f"Step 4.6: Batch {batch_num}: Wrote {len(batch_alignment_results)} alignments to {output_sam_path}")
                else:
                    logger.info(f"Step 4.6: Batch {batch_num}: No alignment results to write to SAM.")
            # TIMING MODULE
            write_sam_duration = time.perf_counter() - write_sam_start_time
            total_write_sam_time += write_sam_duration
            #logger.debug(f"Batch {batch_num}: Write SAM time: {write_sam_duration:.4f}s")
            # --- End Timing Write SAM ---

            # STEP 4.7: Write alignments in BLAST format to a text file
            write_blast_start_time = time.perf_counter()
            if config.output_aln_blast:
                if batch_alignment_results:
                    write_alns_to_blast(
                        batch_alignment_results=batch_alignment_results,
                        output_blast_path=output_blast_path,
                        append=(batch_num > 1) # Append if not the first batch
                    )
                    logger.info(f"Step 4.7: Batch {batch_num}: Wrote {len(batch_alignment_results)} alignments in BLAST format to {output_blast_path}")
                else:
                    logger.info(f"Step 4.7: Batch {batch_num}: No alignment results to write to BLAST output.")
            # TIMING MODULE
                write_blast_duration = time.perf_counter() - write_blast_start_time
                total_write_blast_time += write_blast_duration
            #logger.debug(f"Batch {batch_num}: Write BLAST time: {write_blast_duration:.4f}s")
            # --- End Timing Write BLAST ---
            
            # STEP 4.8.1: (Debugging) Print alignments in BLAST format for debugging.
            # # Print alignments in BLAST format for debugging
            # print("\n==== ALIGNMENTS IN BLAST FORMAT ====\n")
            # for result in batch_alignment_results:
            #     print(f"> Read Pair ID: {result.read_pair_id}")
            #     print(f"Score = {result.alignment_score}, {result.alignment_status.name}")
            #     print(f"Codon Analysis Status = {result.codon_anl_status.name}")
            #     print()
                
            #     # Calculate match indicators
            #     match_line = ''
            #     for q_char, t_char in zip(result.aligned_query, result.aligned_target):
            #         if q_char == t_char:
            #             match_line += '|'
            #         elif q_char == '-' or t_char == '-':
            #             match_line += ' '
            #         else:
            #             match_line += '.'
                
            #     # Format query line
            #     query_line = f"Query: {result.query_start:<4} {result.aligned_query} {result.query_end}"
                
            #     # Format match line with proper spacing
            #     match_line = f"      {' ' * 5} {match_line}"
                
            #     # Format subject line
            #     subject_line = f"Sbjct: {result.target_start:<4} {result.aligned_target} {result.target_end}"
                
            #     print(query_line)
            #     print(match_line)
            #     print(subject_line)
            #     print("\n" + "-"*60 + "\n")
            # ## end debug

            # STEP 4.9: write current cumulative mutation array to a CSV file
            write_summary_start_time = time.perf_counter()
            # Use pyarrow for faster CSV writing if available.
            # try:
            #     import pyarrow as pa
            #     import pyarrow.csv as csv
                
            #     # Convert numpy structured array to Arrow table
            #     arrow_table = pa.Table.from_arrays(
            #         [cumulative_mutation_array_to_print[field] for field in cumulative_mutation_array_to_print.dtype.names],
            #         names=cumulative_mutation_array_to_print.dtype.names
            #     )
                
            #     # Write directly to CSV
            #     csv.write_csv(arrow_table, f"{output_dir}/result_mutation_summary.csv")
            # except ImportError:
                # Fall back to pandas if pyarrow not available
            mutation_summary_df = pd.DataFrame(cumulative_mutation_array_to_print)
            mutation_summary_df.to_csv(f"{output_dir}/result_mutation_summary.csv", index=False)


            # After processing each batch
            pipeline_stats.process_readpair_batch(batch_read_pairs)
            pipeline_stats.process_alignment_batch(batch_alignment_results_unfiltered)
            
            # Export statistics to CSV after each batch
            pipeline_stats.write_stats_to_csv(f"{output_dir}/pipeline_stats.csv")

            pipeline_stats.write_stats_to_csv(f"{output_dir}/pipeline_stats_rolling_transpose.csv",
                                            append = False,
                                            transpose = True)

            # # At the end of all processing, you might want to write the final cumulative stats
            pipeline_stats.write_stats_to_csv(
                f"{output_dir}/pipeline_stats_cumulative_transposed.csv",
                current=False,
                cumulative=True,
                append=False,
                transpose=True
            )
            # TIMING MODULE
            write_summary_duration = time.perf_counter() - write_summary_start_time
            total_write_summary_time += write_summary_duration
            #logger.debug(f"Batch {batch_num}: Write Summary CSV time: {write_summary_duration:.4f}s")

            # --- End Timing Write Summary CSV ---

            # --- Batch Timing Summary Log ---
            batch_process_duration = time.perf_counter() - batch_process_start # Total time for processing steps
            timing_parts = [f"TotalProc={batch_process_duration:.4f}s"]
            # Conditionally add timings based on input mode and config
            if config.input_mode in ['fastq', 'fastq_merged', 'fastq_paired_list']:
                timing_parts.append(f"Merge={merge_duration:.4f}s")
                timing_parts.append(f"Align={align_duration:.4f}s")
                if config.output_merged_fastq:
                    timing_parts.append(f"WriteOvFQ={write_fastq_duration:.4f}s")
                if config.output_failed_fastq:
                    timing_parts.append(f"WriteFailFQ={write_failed_duration:.4f}s")
                if config.output_aln_sam:
                    timing_parts.append(f"WriteSAM={write_sam_duration:.4f}s")
            # Analysis happens for all modes if alignment results exist
            timing_parts.append(f"Analyze={analysis_duration:.4f}s")
            if config.output_aln_blast:
                # write_blast_duration might not be defined if config.output_aln_blast is false and the block is skipped
                # Ensure it's defined or handle the potential NameError if necessary, though the outer 'if' should prevent this.
                timing_parts.append(f"WriteBLAST={write_blast_duration:.4f}s")
            timing_parts.append(f"WriteSummCSV={write_summary_duration:.4f}s")
            # Add fetch time (calculated earlier)
            timing_parts.insert(0, f"Fetch={batch_fetch_duration:.4f}s") # Add fetch time at the beginning

            logger.info(f"Batch {batch_num} Timing: " + " | ".join(timing_parts))
            aln_progress_bar.set_postfix_str(f"Merge={merge_duration:.4f}s.Align={align_duration:.4f}s.Analyze={analysis_duration:.4f}s")
            #aln_progress_bar.refresh()
            # --- End Batch Timing Summary Log ---

            # STEP 4.10: Write batch to output DB
            if csvgz_writer is not None:
                try:
                    csvgz_writer.write_batch(
                        batch_read_pairs,
                        batch_alignment_results_unfiltered,
                        batch_num=batch_num,
                    )
                except Exception as _rec_err:
                    logger.error(f"CSV.GZ write error in batch {batch_num}: {_rec_err}")
            if parquet_writer is not None:
                try:
                    parquet_writer.write_batch(
                        batch_read_pairs,
                        batch_alignment_results_unfiltered,
                        batch_num=batch_num,
                    )
                except Exception as _pq_err:
                    logger.error(f"Parquet write error in batch {batch_num}: {_pq_err}")

            # Clear the batch for next iteration
            batch_read_pairs = []
            batch_alignment_results_unfiltered = [] # Also clear unfiltered alignment results for the batch
            batch_alignment_results = [] # Also clear alignment results for the batch
            batch_fetch_start = time.perf_counter() # Start timing batch fetch/prep

    loop_duration = time.perf_counter() - loop_start_time

    aln_progress_bar.close()  # Close the progress bar after processing all batches

    # Close output DB writers
    if csvgz_writer is not None:
        csvgz_writer.close()
        logger.warning(f"CSV.GZ file finalised: {_csvgz_path}")

    # Close parquet writer
    if parquet_writer is not None:
        parquet_writer.close()
        logger.warning(f"Parquet file finalised: {_parquet_path}")


    # After processing all batches, log the cumulative times
    logger.warning("--- Cumulative Timing Summary ---")
    logger.warning(f"batch_size: {config.batch_size}, last batch_num: {batch_num - 1}\n") 
    # because batch_num is incremented at the end of the loop, it will be 1 more than the actual last batch number after the loop ends.
    logger.warning(f"Total time spent fetching/preparing batches: {total_batch_fetch_time:.2f}s")
    if config.input_mode in ['fastq', 'fastq_merged', 'fastq_paired_list']:
        logger.warning(f"Total time spent merging reads:             {total_merge_time:.2f}s")
    if config.input_mode in ['fastq', 'fastq_merged', 'fastq_paired_list']:
        logger.warning(f"Total time spent aligning sequences:        {total_align_time:.2f}s")
    logger.warning(f"Total time spent analyzing mutations:       {total_analysis_time:.2f}s")
    if config.input_mode in ['fastq', 'fastq_merged', 'fastq_paired_list']:
        logger.warning(f"Total time spent writing success FASTQ:     {total_write_fastq_time:.2f}s")
        logger.warning(f"Total time spent writing failed FASTQ:      {total_write_failed_time:.2f}s")
    if config.input_mode in ['fastq', 'fastq_merged', 'fastq_paired_list']:
        logger.warning(f"Total time spent writing SAM:               {total_write_sam_time:.2f}s")
    if config.output_aln_blast:
        logger.warning(f"Total time spent writing BLAST output:      {total_write_blast_time:.2f}s")
    logger.warning(f"Total time spent writing summary CSV (batch): {total_write_summary_time:.2f}s")
    logger.warning(f"Total main loop duration:                   {loop_duration:.2f}s")
    logger.warning("---------------------------------")

    # After processing all batches, perform the final summarization
    logger.warning("All batches processed. Summarizing final mutation counts...")

    # Guard against empty input (no batches processed)
    if cumulative_mutation_array_to_print is None or batch_num == 0:
        logger.warning(
            "WARNING: No reads were processed (0 batches completed). "
            "The input FASTQ may be empty. Exiting gracefully."
        )
        # Write empty sentinel to indicate the pipeline noticed and exited cleanly
        _empty_sentinel = os.path.join(output_dir, "empty_input_warning.txt")
        with open(_empty_sentinel, "w") as _ef:
            _ef.write("Pipeline completed with 0 reads processed.\n")
            _ef.write("The input FASTQ file(s) may be empty.\n")
        # Write sentinel for task manager
        exit_file_path = os.path.join(output_dir, "program exit normally")
        try:
            with open(exit_file_path, "w"):
                pass
        except Exception:
            pass
        print(f"Pipeline exited gracefully: 0 reads processed. See {_empty_sentinel}")
        return

    # summarize_mutation_counts takes the cumulative_mutation_array (now a NumPy array)
    mutation_summary_dict = summarize_mutation_counts(cumulative_mutation_array_to_print) # Pass the cumulative array

    # Log final cumulative stats
    logger.warning(f"Final Cumulative Codon Analysis Stats: {cumulative_analysis_stats}")

    # You can access the summarized data from the dictionary, e.g.:
    codon_freq_list = mutation_summary_dict["codon_freq_list"]
    aa_mutation_data = mutation_summary_dict.get("aa_mutation_data", {}) # Use .get for optional keys
    logger.warning(f"Found {len([d for d in codon_freq_list if d['mut_count'] > 0])} positions with mutations across all batches.")

    # output the cumulative_mutation_array_to_print to csv file
    mutation_summary_df = pd.DataFrame(cumulative_mutation_array_to_print)
    mutation_summary_df.to_csv(f"{output_dir}/result_mutation_summary.csv", index=False)

    #output the cumulative_analysis_stats into txt file
    with open(f"{output_dir}/cumulative_analysis_stats.txt", 'w') as f:
        for key, value in cumulative_analysis_stats.items():
            f.write(f"{key}: {value}\n")

    # Record actual input file paths
    with open(f"{output_dir}/cumulative_analysis_stats.txt", 'a') as f:
        f.write("\n--- Input Files ---\n")
        if config.input_mode == 'fastq':
            f.write(f"r1_file_path: {config.r1_file_path}\n")
            f.write(f"r2_file_path: {config.r2_file_path}\n")
        elif config.input_mode == 'fastq_merged':
            f.write(f"merged_fastq_path: {config.r1_file_path}\n")
        elif config.input_mode == 'fastq_paired_list':
            f.write(f"r1_list_path: {config.r1_list_path}\n")
            f.write(f"r2_list_path: {config.r2_list_path}\n")
            _r1_files = _load_file_list(config.r1_list_path)
            _r2_files = _load_file_list(config.r2_list_path)
            for i, (r1f, r2f) in enumerate(_load_file_list_zip := list(zip(_r1_files, _r2_files))):
                f.write(f"  pair {i+1}: R1={r1f}  R2={r2f}\n")
        # elif config.input_mode == 'sam':
        #     f.write(f"sam_file_path: {config.sam_file_path}\n")
        f.write(f"template_file_path: {config.template_file_path}\n")

    # Append cumulative timing summary to the same file
    with open(f"{output_dir}/cumulative_analysis_stats.txt", 'a') as f:
        f.write(f"overlap_mode: {config.ov_mode}, alignment_mode: {config.aln_mode}, codon_analysis_mode: {config.codon_anl_mode}\n")
        f.write(f"input_mode: {config.input_mode}, template_file_path: {config.template_file_path}\n")
        f.write(f"batch_size: {config.batch_size}, last batch_num: {batch_num}\n")
        f.write("\n--- Cumulative Timing Summary ---\n")
        f.write(f"Total time spent fetching/preparing batches: {total_batch_fetch_time:.2f}s\n")
        if config.input_mode in ['fastq', 'fastq_merged', 'fastq_paired_list']:
            f.write(f"Total time spent merging reads:             {total_merge_time:.2f}s\n")
            f.write(f"Total time spent aligning sequences:        {total_align_time:.2f}s\n")
        f.write(f"Total time spent analyzing mutations:       {total_analysis_time:.2f}s\n")
        if config.input_mode in ['fastq', 'fastq_merged', 'fastq_paired_list']:
            f.write(f"Total time spent writing success FASTQ:     {total_write_fastq_time:.2f}s\n")
            f.write(f"Total time spent writing failed FASTQ:      {total_write_failed_time:.2f}s\n")
            f.write(f"Total time spent writing SAM:               {total_write_sam_time:.2f}s\n")
        if config.output_aln_blast:
            f.write(f"Total time spent writing BLAST output:      {total_write_blast_time:.2f}s\n")
        f.write(f"Total time spent writing summary CSV (batch): {total_write_summary_time:.2f}s\n")
        f.write(f"Total main loop duration:                   {loop_duration:.2f}s\n")
        f.write("---------------------------------\n")

    # output codon_freq_list to csv file
    codon_freq_df = pd.DataFrame(codon_freq_list)
    codon_freq_df.to_csv(f"{output_dir}/result_mutation_codon_frequencies.csv", index=False)

    # Write final progress for task manager
    try:
        _progress_data = {"current": int(aln_progress_bar.n), "total": int(n_items_for_pb), "batch_num": batch_num, "status": "completed"}
        with open(os.path.join(output_dir, "progress.yaml"), 'w') as _pf:
            yaml.dump(_progress_data, _pf, default_flow_style=True)
    except Exception:
        pass

    # create an empty sentinel file to indicate normal program exit
    exit_file_path = os.path.join(output_dir, "program exit normally")
    try:
        with open(exit_file_path, "w"):
            pass
        print(f"Created exit sentinel file: {exit_file_path}")
    except Exception as e:
        print(f"Unable to create exit sentinel file {exit_file_path}: {e}")



if __name__ == "__main__":
    from config import COMMON_CLI_HELP

    parser = argparse.ArgumentParser(
        description='dmstar — single-sample DMS codon-counting pipeline.\n\n'
                    'Merge paired-end reads, align to a reference template, and produce\n'
                    'codon-level mutation frequency tables for downstream fitness scoring.',
        epilog=COMMON_CLI_HELP.format(script_name="main_workflow.py"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('--config', '-c',
                        help='Path to YAML configuration file (required)')
    parser.add_argument('--base_output_dir',
                        help='Base output directory (overrides config)')
    parser.add_argument('--r1_file_path',
                        help='Path to R1 FASTQ file (overrides config)')
    parser.add_argument('--r2_file_path',
                        help='Path to R2 FASTQ file (overrides config)')
    parser.add_argument('--input_mode',
                        help='Input mode: fastq | fastq_merged | fastq_paired_list')
    parser.add_argument('--r1_list_path',
                        help='R1 file list (.txt/.fqlist) for fastq_paired_list mode')
    parser.add_argument('--r2_list_path',
                        help='R2 file list (.txt/.fqlist) for fastq_paired_list mode')
    parser.add_argument('--ov_mode',
                        help='Merge mode: numba_cpu_batch (CPU) | numba_gpu (GPU)')
    parser.add_argument('--aln_mode',
                        help='Alignment mode: mappy (default) | gpu_minimap (experimental)')
    parser.add_argument('--codon_anl_mode',
                        help='Codon analysis mode: numba_cpu_para (CPU) | numba_gpu (GPU)')
    parser.add_argument('--dry_run', action='store_true',
                        help='Print parameter summary and CDS info, then exit without processing')
    parser.add_argument('--benchmark_try_first_batches', type=int, default=0,
                        help='Process only first N batches for benchmarking (0 = all)')

    args = parser.parse_args()

    config = None
    if args.config:
        try:
            config = Config.from_yaml_cmd(args.config, args)
            print(f"Loaded configuration from {args.config} with command line overrides")
        except ValueError as e:
            parser.error(str(e))
        except Exception as e:
            print(f"Error loading configuration: {e}")
            print("Falling back to default configuration.")
            config = Config()
    else:
        if any(getattr(args, attr) is not None for attr in ['base_output_dir', 'r1_file_path', 'r2_file_path', 'r1_list_path', 'r2_list_path']):
            config = Config()
            for field_name in [f.name for f in fields(Config)]:
                if hasattr(args, field_name) and getattr(args, field_name) is not None:
                    setattr(config, field_name, getattr(args, field_name))
                    print(f"Setting {field_name} from command line: {getattr(args, field_name)}")

    main(config=config, dry_run=args.dry_run)