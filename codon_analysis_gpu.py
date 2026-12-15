import numpy as np
import numba
from numba import cuda
from typing import List, Dict, Tuple, Any, Optional
import logging
import time

from aln_class import AlignmentResult
from codon_analysis_enum import CodonAnalysisStatus
from codon_analysis_numpy_util import (
    generate_template_codon_array, 

)

logger = logging.getLogger(__name__)

# Constants for result array columns
# 0-63 (include 63) for 64 codons
WT_TOTAL_COL = 64  # After all 64 codons
MUT_TOTAL_COL = 65
FRONT_INCOMPLETE_COL = 66
END_INCOMPLETE_COL = 67

# --- CUDA device functions ---

@cuda.jit(device=True)
def CUDA_d_decimal_is_pure_atcg(codon_decimal):
    """
    CUDA device function to check if a decimal codon representation contains only A, C, T, G.
    A pure ATCG codon will have values in the range 111 to 444.
    
    Parameters:
    -----------
    codon_decimal : np.int16
        Decimal representation of a codon 
        
    Returns:
    --------
    bool
        True if the codon is pure ATCG, False otherwise
    """
    return 111 <= codon_decimal <= 444

@cuda.jit(device=True)
def CUDA_d_decimal_where_incomplete(codon_decimal):
    """
    CUDA device function to check if a decimal codon representation is incomplete.
    Returns the thousands place value:
    0 for complete, 3 for front incomplete, 4 for end incomplete, 
     5 for containing 'N'...
    
    Parameters:
    -----------
    codon_decimal : np.int16
        Decimal representation of a codon
        
    Returns:
    --------
    int
        0: complete, 3: front incomplete, 4: end incomplete
    """
    if 111 <= codon_decimal <= 444:
        return 0
    elif codon_decimal > 9000 or codon_decimal < 111:
        return -1
    else:
        return codon_decimal // 1000

@cuda.jit(device=True)
def CUDA_d_decimal_to_column_index(codon_decimal):
    """
    CUDA device function to convert a decimal codon representation to a column index (0-63).
    Maps nucleotides (1=A, 2=C, 3=T, 4=G) to column indices.
    Must only contain 1,2,3,4 at 100, 10, 1's place.
    
    Parameters:
    -----------
    codon_decimal : np.int16
        Decimal representation of a codon
        
    Returns:
    --------
    np.int16
        Column index (0-63) for the codon
    """
    # Extract individual nucleotide values
    n1 = codon_decimal // 100
    n2 = (codon_decimal // 10) % 10
    n3 = codon_decimal % 10
    
    if n1 > 4:
        raise ValueError("Invalid codon decimal first nt value: > 4")
    if n1 <= 0 or n2 <= 0 or n3 <= 0:
        raise ValueError("Invalid codon decimal nt value: <= 0")
    if n1 > 4 or n2 > 4 or n3 > 4:
        raise ValueError("Invalid codon decimal nt value: > 4")
    
    # Convert from nucleotide values (1-4) to base-4 indices (0-3)
    n1_base4 = n1 - 1
    n2_base4 = n2 - 1
    n3_base4 = n3 - 1
    
    # Calculate column index
    return n1_base4 * 16 + n2_base4 * 4 + n3_base4

@cuda.jit(device=True)
def CUDA_d_nucleotide_to_int_device(nucleotide):
    """CUDA device function to convert nucleotide character to integer."""
    if nucleotide == 65 or nucleotide == 97:  # A or a
        return 1
    elif nucleotide == 67 or nucleotide == 99:  # C or c
        return 2
    elif nucleotide == 84 or nucleotide == 116:  # T or t
        return 3
    elif nucleotide == 71 or nucleotide == 103:  # G or g
        return 4
    elif nucleotide == 78 or nucleotide == 110:  # N or n
        return 5
    elif nucleotide == 69 or nucleotide == 101:  # E or e (out of bounds)
        return 7
    else:
        return 6  # Other characters

@cuda.jit(device=True)
def CUDA_d_codon_ints_to_decimal_device(n1, n2, n3):
    """
    CUDA device function to convert three nucleotide integers to decimal representation.
    3xxx values indicate incomplete codon at the front. 
    4xxx values indicate incomplete codon at the end. 
    7xxx values indicate complete empty codon.
    8xxx values indicate strange cases like 'EAE': truncation at both side.

    5xxx values indicate this codon contains N. Will be overridden by the above.
    See detailed explanation in the numpy version.
    
    """
    if n1 < 0 or n1 > 7 or n2 < 0 or n2 > 7 or n3 < 0 or n3 > 7:
        raise ValueError("Invalid nucleotide in codon")
    
    _flag_incomplete = 0

    # If contains N,
    if n1 == 5 or n2 == 5 or n3 == 5:
        _flag_incomplete = 5

    if n1 == 7:
        # Front incomplete codon
        _flag_incomplete = 3
        if n2 != 7:
            if n3 == 7:
                # strange cases ExE
                _flag_incomplete = 6
        elif n3 == 7:  # nt1 == 7 is implied.
            # empty codon
            _flag_incomplete = 7
    elif n3 == 7:
        # End incomplete codon
        _flag_incomplete = 4

    return (n1 * 100) + (n2 * 10) + n3 + 1000 * _flag_incomplete


# --- CUDA kernel for generating query codon arrays ---
@cuda.jit
def generate_query_codon_array_kernel(seq_array, seq_lengths, query_starts, query_ends, target_starts, 
                                      contains_n, invalid_chars, len_unmatched, 
                                      start_codon_loc, query_array, status_array):
    """
    CUDA kernel to generate codon arrays from sequences.
    
    Parameters:
    -----------
    seq_array : 2D array of uint8
        Array of sequence characters (ASCII values)
    seq_lengths : 1D array
        Length of each sequence
    query_starts, query_ends : 1D arrays
        Start and end positions for each alignment
    target_starts : 1D array
        Target start positions
    contains_n, invalid_chars, len_unmatched : 1D boolean arrays
        Flags for filtering
    start_codon_loc : int
        Position of the start codon
    query_array : 2D output array
        Output array for codon values
    status_array : 1D output array
        Status codes for each alignment
    """
    # Get thread index (one thread per alignment)
    idx = cuda.grid(1)
    
    # Check bounds
    if idx >= seq_array.shape[0]:
        return
    
    # Skip empty alignments
    if query_starts[idx] < 0 or query_ends[idx] < 0 or target_starts[idx] < 0:
        status_array[idx] = np.int16(CodonAnalysisStatus.SKIPPED_EMPTY_ALIGNMENT.value)
        return
    
    # Skip alignments with N if needed
    if contains_n[idx]:
        status_array[idx] = np.int16(CodonAnalysisStatus.SKIPPED_CONTAINS_N.value)
        return
    
    # Skip alignments with invalid characters
    if invalid_chars[idx]:
        status_array[idx] = np.int16(CodonAnalysisStatus.SKIPPED_INVALID_CHAR.value)
        return
    
    # Skip alignments with unmatched lengths
    if len_unmatched[idx]:
        status_array[idx] = np.int16(CodonAnalysisStatus.SKIPPED_ALN_LEN_UNMATCHED.value)
        return
    
    # Mark as ready for processing
    status_array[idx] = np.int16(CodonAnalysisStatus.ENTERED_CODON_ANALYSIS_CORE_GPU.value)
    
    # Extract alignment parameters
    query_offset = query_starts[idx] - target_starts[idx]
    
    # Calculate frames
    _frame_template = start_codon_loc % 3
    cur_frame_query = (_frame_template + query_offset % 3) % 3
    
    # Process each codon position
    num_codons = query_array.shape[1]
    for cur_codon_idx in range(num_codons):
        cur_codon_start_tmpl_idx = _frame_template + (cur_codon_idx * 3) - (_frame_template + 2) // 3 * 3
        cur_codon_start_query = cur_codon_start_tmpl_idx + query_offset
            # Tried add a fast pass for complete out-of-bounds codon:
            # if False:
            #     # This fast pass works for CPU, but for GPU, the speed is the same
            #     # at least at batch size of 128000.
            #     # Mark as empty codon
            #     query_array[idx, cur_codon_idx] = 7777
            # else:        
        # This code below handles all the situations including the fast pass.
        # Process each nucleotide in the codon
        cur_codon_nt0_idx = cur_codon_start_query
        cur_codon_nt1_idx = cur_codon_start_query + 1
        cur_codon_nt2_idx = cur_codon_start_query + 2
        
        # Get nucleotide values, using 7 for 'E': out-of-bounds
        cur_codon_nt0_nt_int = CUDA_d_nucleotide_to_int_device(seq_array[idx, cur_codon_nt0_idx]) if query_starts[idx] <= cur_codon_nt0_idx < query_ends[idx] else 7
        cur_codon_nt1_nt_int = CUDA_d_nucleotide_to_int_device(seq_array[idx, cur_codon_nt1_idx]) if query_starts[idx] <= cur_codon_nt1_idx < query_ends[idx] else 7
        cur_codon_nt2_nt_int = CUDA_d_nucleotide_to_int_device(seq_array[idx, cur_codon_nt2_idx]) if query_starts[idx] <= cur_codon_nt2_idx < query_ends[idx] else 7
        
        # Convert to decimal representation
        query_array[idx, cur_codon_idx] = CUDA_d_codon_ints_to_decimal_device(cur_codon_nt0_nt_int, cur_codon_nt1_nt_int, cur_codon_nt2_nt_int)
    
    # Mark as processed
    status_array[idx] = np.int16(CodonAnalysisStatus.PROCESSED_GPU_METHOD.value)

# --- CUDA kernel for codon analysis (Count stage in documentation) ---
@cuda.jit
def batch_codon_anl_kernel(query_array,
                            template_array,
                            result_array,
                            status_array,
                            max_n_mut_codon: int = 1  # for usual DMS of single aa substitution, use 1.
                            ):
    """
    CUDA kernel for batch codon analysis (Count stage in documentation).
    The query_array are flagged in the status_array regarding things like containing N, empty alignment, etc.

    Parameters:
    -----------
    query_array : 2D array of shape (num_queries, num_codons)
        Contains codon values for all queries
    template_array : 1D array of length num_codons
        Contains template codon values
    result_array : 2D array of shape (num_codons, 68)
        Output array for results (will be updated)
    status_array : 1D array of length num_queries
        Status codes for each query
    max_n_mut_codon : int, optional
        Maximum number of mutations allowed per codon (default: 1)

    """
    # Get thread index
    idx = cuda.grid(1)
    
    # Check bounds
    num_queries, num_codons = query_array.shape
    if idx >= num_queries:
        return
    
    # Skip if this query was marked to be skipped
    if status_array[idx] < np.int16(CodonAnalysisStatus.ENTERED_CODON_ANALYSIS_CORE_LARGER_THAN.value):
        return
    
    # First pass: check for query codon mutation counts. flag if too many mutations.
    _current_query_mutation_count = 0

    # Process each codon position for this query
    for j in range(num_codons):
        query_codon = query_array[idx, j]
        template_codon = template_array[j]
        
        # Check unexpected un-filled codon
        if query_codon == 0:
            continue  # Skip unfilled codons - changed from raising exception in CPU version
        
        # Skip empty codons (unset positions)
        elif query_codon == 7777:
            continue
            
        # Check for incomplete codons (those with 'E')
        _where_incomplete = CUDA_d_decimal_where_incomplete(query_codon)
        if _where_incomplete == 0:  # is complete codon
            # Skip invalid nucleotides
            if CUDA_d_decimal_is_pure_atcg(query_codon):
                # Process complete codons
                # Convert nucleotide values to column indices
                codon_col = CUDA_d_decimal_to_column_index(query_codon)
                
                # Use atomic operations for thread-safe updates
                # This is important for parallel processing. 
                # result_array must be int32, float32, or float64.
                if query_codon != template_codon and template_codon // 1000 != 5:
                    # Mutation
                    _current_query_mutation_count += 1
    # Judge if the alignment contains only one mutation.
    if _current_query_mutation_count > max_n_mut_codon:
        # Too many mutations, skip this query.
        status_array[idx] = np.int16(CodonAnalysisStatus.SKIPPED_TOO_MANY_MISMATCHES_CODON_GPU.value)
        return
    elif _current_query_mutation_count > 0:
        # Mark this query as processed
        # Perfect match
        status_array[idx] = np.int16(CodonAnalysisStatus.PROCESSED_GPU_METHOD_WITH_MISMATCH_CODON.value)
    elif _current_query_mutation_count == 0:
        # Mark this query as processed
        # One mutation
        status_array[idx] = np.int16(CodonAnalysisStatus.PROCESSED_GPU_METHOD_NO_MISMATCH_CODON.value)


    # Second pass: process the query codon array
    # Process each codon position for this query
    for j in range(num_codons):
        query_codon = query_array[idx, j]
        template_codon = template_array[j]
        
        # Check unexpected un-filled codon
        if query_codon == 0:
            continue  # Skip unfilled codons - changed from raising exception in CPU version
        
        # Skip empty codons (unset positions)
        elif query_codon == 7777:
            continue
            
        # Check for incomplete codons (those with 'E')
        _where_incomplete = CUDA_d_decimal_where_incomplete(query_codon)
        
        if _where_incomplete == 0:  # is complete codon
            # Skip invalid nucleotides
            if CUDA_d_decimal_is_pure_atcg(query_codon):
                # Process complete codons
                # Convert nucleotide values to column indices
                codon_col = CUDA_d_decimal_to_column_index(query_codon)
                
                # Use atomic operations for thread-safe updates
                # This is important for parallel processing. 
                # result_array must be int32, float32, or float64.
                if query_codon == template_codon:
                    # Wild-type match
                    cuda.atomic.add(result_array, (j, WT_TOTAL_COL), 1)
                else:
                    # Mutation
                    cuda.atomic.add(result_array, (j, MUT_TOTAL_COL), 1)
                
                # Update count for the specific codon
                cuda.atomic.add(result_array, (j, codon_col), 1)
                    
        elif _where_incomplete == 3:  # Front incomplete codon
            cuda.atomic.add(result_array, (j, FRONT_INCOMPLETE_COL), 1)
            
        elif _where_incomplete == 4:  # End incomplete codon
            cuda.atomic.add(result_array, (j, END_INCOMPLETE_COL), 1)
    
    


# --- Host-side functions for GPU codon analysis (Count stage in documentation) ---



def batch_analyze_alignments_gpu(
    alignment_results: List[AlignmentResult],
    template_seq: str,
    start_codon_loc: int,
    stop_codon_loc: int,
    omit_query_with_n: bool = True
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Main GPU-accelerated function for analyzing codon mutations in alignments.
    
    Parameters:
    -----------
    alignment_results : List[AlignmentResult]
        List of AlignmentResult objects containing alignment information
    template_seq : str
        The template DNA sequence
    start_codon_loc : int
        The location of the start codon (0-indexed)
    stop_codon_loc : int
        The location of the stop codon (0-indexed)
    omit_query_with_n : bool, optional
        Whether to skip alignments containing 'N' characters (default: True)
        
    Returns:
    --------
    Tuple[np.ndarray, Dict[str, int]]
        - Result array with codon counts and statistics
        - Dictionary with alignment statistics
    """
    # Start timing
    total_start_time = time.perf_counter()

    # Try to get current GPU memory info   
    try:
        free_mem, total_mem = cuda.current_context().get_memory_info()
        logger.info(f"GPU memory before transfer - Free: {free_mem/1024**2:.1f}MB, Total: {total_mem/1024**2:.1f}MB")
    except Exception as e:
        logger.warning(f"Could not get GPU memory info: {str(e)}")

    # Generate template codon array
    template_arr_start_time = time.perf_counter()
    h_template_array, num_codons, is_front_truncated, is_end_truncated = generate_template_codon_array(
        template_seq, 
        start_codon_loc
    )
    template_arr_time = time.perf_counter() - template_arr_start_time
    logger.info(f"Template array generation time: {template_arr_time:.4f}s")
    
    # Get number of alignments
    num_alignments = len(alignment_results)

    if num_alignments == 0:
        logger.warning("No alignments to process in batch_analyze_alignments_gpu. Skipping kernel launch and GPU processing.")
        # Return empty/default results consistent with the function's return type
        # h_template_array and num_codons are already defined from generate_template_codon_array
        h_result_array = np.zeros((num_codons, 68), dtype=np.int32) 
        stats = {
            "total_input_batch_alignments": 0,
            "total_processed": 0,
            "empty_alignments": 0,
            "alignments_with_indels": 0,
            "alignments_with_unmatched_lengths": 0,
            "alignments_with_n": 0,
            "alignments_end_before_cds": 0,
            "alignments_start_after_cds": 0,
            "alignments_with_invalid_char": 0,
            "perfect_matches": 0,
            "matched_length_with_mutations": 0
        }
        return h_result_array, stats

    
    # --- Prepare input arrays for GPU processing ---
    prep_start = time.perf_counter()
    
    # Find max sequence length to allocate arrays
    max_seq_len = 0
    for cur_aln in alignment_results:
        if hasattr(cur_aln, 'merged_sequence') and cur_aln.merged_sequence:
            max_seq_len = max(max_seq_len, len(cur_aln.merged_sequence))
    


    # Prepare empty output arrays
    h_status_array = np.zeros(num_alignments, dtype=np.int16)
    h_result_array = np.zeros((num_codons, 68), dtype=np.int32)
    
    # Start stram transfer to device
    stream = cuda.stream()
    d_template_array = cuda.to_device(h_template_array, stream=stream)
    d_status_array = cuda.to_device(h_status_array, stream=stream)
    d_result_array = cuda.to_device(h_result_array, stream=stream)

    # Initialize empty arrays (to be filled by kernel1)
    h_query_array = np.full((num_alignments, num_codons), 0, dtype=np.int16)

    d_query_array = cuda.to_device(h_query_array, stream=stream)

    # Prepare input arrays
    h_seq_array = np.zeros((num_alignments, max_seq_len), dtype=np.uint8)
    h_seq_lengths = np.zeros(num_alignments, dtype=np.int16)
    h_query_starts = np.full(num_alignments, -1, dtype=np.int16)
    h_query_ends = np.full(num_alignments, -1, dtype=np.int16)
    h_target_starts = np.full(num_alignments, -1, dtype=np.int16)
    h_contains_n = np.zeros(num_alignments, dtype=np.bool_)
    h_invalid_chars = np.zeros(num_alignments, dtype=np.bool_)
    h_len_unmatched = np.zeros(num_alignments, dtype=np.bool_)


    
    # Fill input arrays with alignment data
    for i, cur_aln in enumerate(alignment_results):
        if hasattr(cur_aln, 'merged_sequence') and cur_aln.merged_sequence:
            seq = cur_aln.merged_sequence
            h_seq_lengths[i] = len(seq)
            h_seq_array[i, :len(seq)] = np.array([ord(c) for c in seq], dtype=np.uint8)
            
            if hasattr(cur_aln, 'query_start'):
                h_query_starts[i] = cur_aln.query_start if cur_aln.query_start is not None else -1
            if hasattr(cur_aln, 'query_end'):
                h_query_ends[i] = cur_aln.query_end if cur_aln.query_end is not None else -1
            if hasattr(cur_aln, 'target_start'):
                h_target_starts[i] = cur_aln.target_start if cur_aln.target_start is not None else -1
            
            # Set flags for filtering
            if omit_query_with_n and 'N' in seq:
                h_contains_n[i] = True
            if '\uFFFD' in seq:
                h_invalid_chars[i] = True
            if hasattr(cur_aln, 'query_end') and hasattr(cur_aln, 'query_start') and \
               hasattr(cur_aln, 'target_end') and hasattr(cur_aln, 'target_start') and \
               cur_aln.query_end is not None and cur_aln.query_start is not None and \
               cur_aln.target_end is not None and cur_aln.target_start is not None:
                if cur_aln.query_end - cur_aln.query_start != cur_aln.target_end - cur_aln.target_start:
                    h_len_unmatched[i] = True
    
    prep_time = time.perf_counter() - prep_start
    logger.info(f"Data preparation time: {prep_time:.4f}s for {num_alignments} alignments")
    
    # --- GPU Processing ---
    gpu_start_time = time.perf_counter()
    


    
    # Transfer data to GPU
    d_seq_array = cuda.to_device(h_seq_array, stream=stream)
    d_seq_lengths = cuda.to_device(h_seq_lengths, stream=stream)
    d_query_starts = cuda.to_device(h_query_starts, stream=stream)
    d_query_ends = cuda.to_device(h_query_ends, stream=stream)
    d_target_starts = cuda.to_device(h_target_starts, stream=stream)
    d_contains_n = cuda.to_device(h_contains_n, stream=stream)
    d_invalid_chars = cuda.to_device(h_invalid_chars, stream=stream)
    d_len_unmatched = cuda.to_device(h_len_unmatched, stream=stream)



    stream.synchronize()  # Ensure all data is transferred before proceeding
    # Set up CUDA grid
    threads_per_block = 256
    blocks_per_grid = (num_alignments + threads_per_block - 1) // threads_per_block
    
    # Launch codon generation kernel
    logger.info(f"Launching codon generation kernel with {blocks_per_grid} blocks x {threads_per_block} threads")
    kernel1_start = time.perf_counter()
    
    generate_query_codon_array_kernel[blocks_per_grid, threads_per_block](
        d_seq_array, d_seq_lengths, d_query_starts, d_query_ends, d_target_starts,
        d_contains_n, d_invalid_chars, d_len_unmatched,
        start_codon_loc, d_query_array, d_status_array
    )
    
    # Wait for kernel to complete
    cuda.synchronize()
    kernel1_time = time.perf_counter() - kernel1_start
    logger.info(f"Codon generation kernel time: {kernel1_time:.4f}s")
    
    # Launch analysis kernel
    logger.info(f"Launching codon analysis kernel with {blocks_per_grid} blocks x {threads_per_block} threads")
    kernel2_start = time.perf_counter()
    
    batch_codon_anl_kernel[blocks_per_grid, threads_per_block](
        d_query_array, 
        d_template_array, 
        d_result_array, 
        d_status_array,
        1               # max_n_mut_codon: for usual DMS of single aa substitution, use 1.
    )
    
    # Wait for kernel to complete
    cuda.synchronize()
    kernel2_time = time.perf_counter() - kernel2_start
    logger.info(f"Codon analysis kernel time: {kernel2_time:.4f}s")
    
    # Transfer only the results back to host
    h_result_array = d_result_array.copy_to_host()
    h_status_array = d_status_array.copy_to_host()
        

    gpu_time = time.perf_counter() - gpu_start_time
    logger.info(f"Total GPU processing time: {gpu_time:.4f}s")
    
    # Update AlignmentResult objects with analysis status
    stats = {
        "total_input_batch_alignments": len(alignment_results),
        "total_processed": 0,
        "empty_alignments": 0,
        "alignments_with_indels": 0,
        "alignments_with_unmatched_lengths": 0,
        "alignments_with_n": 0,
        "alignments_end_before_cds": 0,
        "alignments_start_after_cds": 0,
        "alignments_with_invalid_char": 0,
        "perfect_matches": 0,
        "matched_length_with_mutations": 0
    }
    
    # Process statistics and update AlignmentResult objects.
    # The GPU kernels only set these status codes:
    #   Kernel 1: SKIPPED_EMPTY_ALIGNMENT, SKIPPED_CONTAINS_N, SKIPPED_INVALID_CHAR,
    #             SKIPPED_ALN_LEN_UNMATCHED, then PROCESSED_GPU_METHOD (701)
    #   Kernel 2: overwrites 701 → SKIPPED_TOO_MANY_MISMATCHES_CODON_GPU (43),
    #             PROCESSED_GPU_METHOD_WITH_MISMATCH_CODON (702), or
    #             PROCESSED_GPU_METHOD_NO_MISMATCH_CODON (703)
    # Note: SKIPPED_ENDS_BEFORE_CDS, SKIPPED_STARTS_AFTER_CDS, SKIPPED_CONTAINS_INDELS
    # are NOT set by the GPU kernels — CDS boundaries are handled implicitly via
    # out-of-bounds codons (7777), and they will have too many mismatches.
    for i, aln_result in enumerate(alignment_results):
        aln_result.codon_anl_status = CodonAnalysisStatus(h_status_array[i].item())
        
        # Count skip reasons (set by generate_query_codon_array_kernel)
        if aln_result.codon_anl_status == CodonAnalysisStatus.SKIPPED_EMPTY_ALIGNMENT:
            stats["empty_alignments"] += 1
        elif aln_result.codon_anl_status == CodonAnalysisStatus.SKIPPED_CONTAINS_N:
            stats["alignments_with_n"] += 1
        elif aln_result.codon_anl_status == CodonAnalysisStatus.SKIPPED_INVALID_CHAR:
            stats["alignments_with_invalid_char"] += 1
        elif aln_result.codon_anl_status == CodonAnalysisStatus.SKIPPED_ALN_LEN_UNMATCHED:
            stats["alignments_with_unmatched_lengths"] += 1
        # SKIPPED_TOO_MANY_MISMATCHES_CODON_GPU (43) falls through here —
        # it is not counted in any summary bucket (by design, same as numpy_para).
        
        # CDS boundary checks (host-side, independent of kernel status codes).
        # These use alignment coordinates to detect reads that don't overlap the CDS.
        if hasattr(aln_result, 'query_end') and aln_result.query_end is not None and aln_result.query_end < start_codon_loc:
            stats["alignments_end_before_cds"] += 1
        elif hasattr(aln_result, 'query_start') and aln_result.query_start is not None and aln_result.query_start > stop_codon_loc:
            stats["alignments_start_after_cds"] += 1
        
        # Count successfully processed reads (status >= 50 means entered codon core)
        if aln_result.codon_anl_status >= CodonAnalysisStatus.EXCLUDED_BY_CODON_ANALYSIS_CORE_IF_SMALLER_THAN:
            stats["total_processed"] += 1
            if aln_result.codon_anl_status == CodonAnalysisStatus.PROCESSED_GPU_METHOD_NO_MISMATCH_CODON:
                stats["perfect_matches"] += 1
            elif aln_result.codon_anl_status >= CodonAnalysisStatus.PROCESSED_SUCCESSFULLY_CODE_LARGER_THAN:
                stats["matched_length_with_mutations"] += 1
    
    # Calculate total time
    total_time = time.perf_counter() - total_start_time
    logger.info(f"Total batch_analyze_alignments_gpu time: {total_time:.4f}s")
    
    return h_result_array, stats

# --- Additional utility functions for GPU processing ---

def get_gpu_memory_info():
    """Get information about available GPU memory"""
    try:
        free_mem, total_mem = cuda.current_context().get_memory_info()
        return {
            "free": free_mem,
            "total": total_mem,
            "used": total_mem - free_mem,
            "percent_used": (total_mem - free_mem) / total_mem * 100
        }
    except Exception as e:
        logger.error(f"Error getting GPU memory info: {str(e)}")
        return {"error": str(e)}