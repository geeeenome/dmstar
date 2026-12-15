import numpy as np
from numba import njit, prange, int64
import logging
from typing import List, Dict, Any, Tuple
from numba import typed, get_num_threads, get_thread_id

from aln_class import AlignmentResult
from codon_analysis_enum import CodonAnalysisStatus
from codon_analysis_numpy_util import (
    decimal_where_incomplete,
    decimal_is_pure_atcg,
    decimal_to_column_index,
    generate_template_codon_array,
    convert_result_array_to_structured
)

# Constants for result array columns
# 0-63 (include 63) for 64 codons
WT_TOTAL_COL = 64  # After all 64 codons
MUT_TOTAL_COL = 65
FRONT_INCOMPLETE_COL = 66
END_INCOMPLETE_COL = 67

# Set up logging
logger = logging.getLogger(__name__)

@njit
def para_nucleotide_to_int(nucleotide):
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

@njit
def para_codon_ints_to_decimal(n1, n2, n3):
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

@njit(cache=False)
def process_single_alignment_parallel(
    alignment_idx: int,
    query_seq: np.ndarray,
    query_start: int,
    query_end: int,
    target_start: int, 
    target_end: int,
    template_array: np.ndarray,
    start_codon_loc: int,
    max_n_mut_codon: int = 1
) -> Tuple[np.ndarray, np.int16, np.ndarray, np.ndarray, np.int32, np.int32]:
    """
    Process a single alignment in parallel without modifying shared state.
    
    Args:
        alignment_idx: Index of the alignment in the batch
        query_seq: ASCII array of the query sequence
        query_start, query_end: Query sequence coordinates
        target_start, target_end: Target sequence coordinates
        template_array: Array of template codon values
        start_codon_loc: Location of the start codon (0-indexed)
        max_n_mut_codon: Maximum number of mutations allowed per alignment
        
    Returns:
        Tuple of:
        - result_array: Array of codon results for this alignment (backward compatibility)
        - status_code: Processing status code
        - update_indices: Array of indices of codons with mismatches/special cases (-1 for unused)
        - update_values: Array of codon values or update codes (-1 for unused)
        - complete_codon_count: Number of complete codons processed
        - mutant_codon_count: Number of mutated codons found
    """
    # Initialize result array for this alignment
    num_codons = template_array.shape[0]
    result_array = np.full(num_codons, 9999, dtype=np.int16)
    
    # Skip invalid alignments
    if query_end <= query_start or target_end <= target_start:
        return result_array, np.int16(CodonAnalysisStatus.SKIPPED_WRONG_START_END_INDEX.value), \
               np.full(num_codons, -1, dtype=np.int32), np.full(num_codons, -1, dtype=np.int32), \
               np.int32(0), np.int32(0)
    
    # Pre-allocate update arrays with maximum possible size (num_codons)
    # Each entry will be (codon_index, update_value)
    update_indices = np.full(num_codons, -1, dtype=np.int32)  # Store codon indices
    update_values = np.full(num_codons, -1, dtype=np.int32)   # Store codon values or update codes
    
    # Track counts and current update index
    complete_codon_count = np.int32(0)
    mutant_codon_count = np.int32(0)
    update_idx = 0
    
    # Frame calculation
    _frame_template = start_codon_loc % 3
    
    # Query offset relative to target
    query_offset = query_start - target_start
    
    # Process each codon position
    for j in range(num_codons):
        # Calculate codon start positions in template
        codon_start_tmpl_idx = _frame_template + (j * 3) - (_frame_template + 2) // 3 * 3
        
        # Calculate corresponding position in query
        codon_start_query = codon_start_tmpl_idx + query_offset
        
        # Add a fast pass for the empty ones
        # Use - 2 for the right boundary to ensure we included the last codon in the extreme case: 2nt front incomplete+2nt end incomplete.
        if codon_start_query < -3 or codon_start_query - 2 > len(query_seq):
            result_array[j] = 7777  # Empty codon marker
            continue
            
        # Extract the codon nucleotides
        codon_nt0_idx = codon_start_query
        codon_nt1_idx = codon_start_query + 1
        codon_nt2_idx = codon_start_query + 2
        
        # Convert to nucleotide integers
        nt0 = para_nucleotide_to_int(query_seq[codon_nt0_idx]) if query_start <= codon_nt0_idx < query_end else 7
        nt1 = para_nucleotide_to_int(query_seq[codon_nt1_idx]) if query_start <= codon_nt1_idx < query_end else 7
        nt2 = para_nucleotide_to_int(query_seq[codon_nt2_idx]) if query_start <= codon_nt2_idx < query_end else 7
        
        # Calculate codon decimal value
        query_codon = para_codon_ints_to_decimal(nt0, nt1, nt2)
        template_codon = template_array[j]
        
        # Skip unexpected un-filled codon
        if query_codon == 0:
            raise ValueError("Query codon is initial 0. Should be 7777 if it's empty.")
        
        # Store the query codon in result array (for backward compatibility)
        result_array[j] = query_codon
        
        # Check for incomplete codons (those with 'E')
        _where_incomplete = decimal_where_incomplete(query_codon)
        
        # Check if codon is complete and valid
        if _where_incomplete == 0 and decimal_is_pure_atcg(query_codon):
            complete_codon_count += 1
            
            # Compare with template
            if query_codon != template_codon:
                # Record mismatch
                if update_idx < num_codons:
                    update_indices[update_idx] = j
                    update_values[update_idx] = query_codon
                    update_idx += 1
                    # Increment mutant codon count if template doesn't contain N.
                    if decimal_where_incomplete(template_codon) != 5:
                        mutant_codon_count += 1
                    
                    # Check if we exceed mutation limit
                    if mutant_codon_count > max_n_mut_codon:
                        return result_array, np.int16(CodonAnalysisStatus.SKIPPED_TOO_MANY_MISMATCHES_CODON_NUMPY_PARA.value), \
                               update_indices, update_values, complete_codon_count, mutant_codon_count
        elif _where_incomplete == 3:  # Front incomplete
            # Record front incomplete codon
            if update_idx < num_codons:
                update_indices[update_idx] = j
                update_values[update_idx] = -1001  # Special code for front incomplete
                update_idx += 1
        elif _where_incomplete == 4:  # End incomplete
            # Record end incomplete codon
            if update_idx < num_codons:
                update_indices[update_idx] = j
                update_values[update_idx] = -1002  # Special code for end incomplete
                update_idx += 1
    
    # Set appropriate status code based on mutation count
    if mutant_codon_count > 0:
        status_code = np.int16(CodonAnalysisStatus.PROCESSED_NUMPY_PARA_METHOD_WITH_MISMATCH_CODON.value)
    else:
        status_code = np.int16(CodonAnalysisStatus.PROCESSED_NUMPY_PARA_METHOD_NO_MISMATCH_CODON.value)
        
    return result_array, status_code, update_indices, update_values, complete_codon_count, mutant_codon_count

@njit(parallel=True, cache=False)
def batch_process_alignments_parallel(
    query_seqs: List[np.ndarray],
    query_starts: np.ndarray,
    query_ends: np.ndarray,
    target_starts: np.ndarray,
    target_ends: np.ndarray,
    template_array: np.ndarray,
    start_codon_loc: int,
    max_n_mut_codon: int = 1
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Process a batch of alignments in parallel using numba.
    
    Args:
        query_seqs: List of ASCII arrays for query sequences
        query_starts, query_ends: Arrays of query coordinates
        target_starts, target_ends: Arrays of target coordinates
        template_array: Array of template codon values
        start_codon_loc: Location of the start codon (0-indexed)
        max_n_mut_codon: Maximum allowed mutations per alignment
        
    Returns:
        Tuple of:
        - results_array: 2D array with per-alignment codon results
        - status_codes: Array of status codes for each alignment
        - all_update_indices: 2D array of update indices for each alignment
        - all_update_values: 2D array of update values for each alignment
        - complete_codon_counts: Array of complete codon counts per alignment
        - mutant_codon_counts: Array of mutant codon counts per alignment
    """
    num_alignments = len(query_seqs)
    num_codons = template_array.shape[0]
    
    # Pre-allocate arrays for results
    results_array = np.zeros((num_alignments, num_codons), dtype=np.int16)
    status_codes = np.zeros(num_alignments, dtype=np.int16)
    all_update_indices = np.full((num_alignments, num_codons), -1, dtype=np.int32)
    all_update_values = np.full((num_alignments, num_codons), -1, dtype=np.int32)
    complete_codon_counts = np.zeros(num_alignments, dtype=np.int32)
    mutant_codon_counts = np.zeros(num_alignments, dtype=np.int32)
    
    # Process each alignment in parallel
    for i in prange(num_alignments):
        results_array[i], status_codes[i], all_update_indices[i], all_update_values[i], \
        complete_codon_counts[i], mutant_codon_counts[i] = process_single_alignment_parallel(
            int64(i), query_seqs[i], 
            query_starts[i], query_ends[i],
            target_starts[i], target_ends[i],
            template_array, start_codon_loc, max_n_mut_codon
        )
    
    return results_array, status_codes, all_update_indices, all_update_values, complete_codon_counts, mutant_codon_counts

@njit(parallel=True, cache=False)
def aggregate_results_parallel(
    num_codons: int,
    valid_indices_len: int,
    status_codes: np.ndarray,
    all_update_indices: np.ndarray,
    all_update_values: np.ndarray,
    results_array: np.ndarray,
    result_counts_array: np.ndarray
):
    """
    Aggregates results from the parallel processing step into the final counts array.
    This function is designed to be JIT-compiled and run in parallel on the CPU.
    It uses array privatization to avoid race conditions.
    """
    # Create a private array for each thread to write to.
    # This avoids race conditions on the CPU without needing atomic operations.
    n_threads = get_num_threads()
    private_counts = np.zeros((n_threads, num_codons, 68), dtype=result_counts_array.dtype)

    for i in prange(valid_indices_len):
        thread_id = get_thread_id()
        if status_codes[i] >= CodonAnalysisStatus.PROCESSED_SUCCESSFULLY_CODE_LARGER_THAN.value:
            # Apply updates from the update arrays for mismatches and incomplete codons
            for j in range(num_codons):
                update_idx = all_update_indices[i, j]
                update_val = all_update_values[i, j]

                if update_idx == -1:
                    break  # End of updates for this alignment

                if update_val == -1001:  # Front incomplete
                    private_counts[thread_id, update_idx, FRONT_INCOMPLETE_COL] += 1
                elif update_val == -1002:  # End incomplete
                    private_counts[thread_id, update_idx, END_INCOMPLETE_COL] += 1
                else:  # Regular mismatch
                    codon_col = decimal_to_column_index(update_val)
                    private_counts[thread_id, update_idx, MUT_TOTAL_COL] += 1
                    private_counts[thread_id, update_idx, codon_col] += 1

            # Add counts for complete, wild-type (WT) codons
            for j in range(num_codons):
                result_query_code = results_array[i, j]

                if result_query_code == 7777:
                    continue

                _where_incomplete = decimal_where_incomplete(result_query_code)
                if _where_incomplete == 0 and decimal_is_pure_atcg(result_query_code):
                    # Check if this codon was a mismatch
                    is_mismatch = False
                    for k in range(num_codons):
                        if all_update_indices[i, k] == j and all_update_values[i, k] > 0:
                            is_mismatch = True
                            break
                        if all_update_indices[i, k] == -1:
                            break
                    
                    if not is_mismatch:
                        # This was a WT codon, update private counts
                        codon_col = decimal_to_column_index(result_query_code)
                        private_counts[thread_id, j, WT_TOTAL_COL] += 1
                        private_counts[thread_id, j, codon_col] += 1
    
    # After the parallel loop, sum the private arrays into the main result array.
    # This part is single-threaded.
    for i in range(n_threads):
        result_counts_array += private_counts[i]


def batch_analyze_alignments_numpy_para(
    alignment_results: List[AlignmentResult],
    template_seq: str,
    start_codon_loc: int,
    stop_codon_loc: int,
    omit_query_with_n: bool = True,
    max_n_mut_codon: int = 1
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Main function for analyzing codon mutations in alignments with parallel processing.
    
    Args:
        alignment_results: List of AlignmentResult objects
        template_seq: Template DNA sequence
        start_codon_loc: Location of the start codon (0-indexed)
        stop_codon_loc: Location of the stop codon (0-indexed)
        omit_query_with_n: Whether to skip alignments with N characters
        max_n_mut_codon: Maximum mutations allowed per alignment
        
    Returns:
        Tuple containing:
        - Result array with codon counts and statistics
        - Dictionary with alignment statistics
    """
    # Validate and adjust stop_codon_loc if needed
    if (stop_codon_loc - start_codon_loc) % 3 != 0:
        stop_codon_loc = start_codon_loc + (stop_codon_loc - start_codon_loc) // 3 * 3
    
    # Generate template codon array
    template_array, num_codons, is_front_truncated, is_end_truncated = generate_template_codon_array(
        template_seq, start_codon_loc
    )
    
    # Initialize result array (64 codons + 4 stats columns)
    result_counts_array = np.zeros((num_codons, 68), dtype=np.int32)
    
    # Initialize statistics dictionary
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
    
    # Pre-filter alignments and prepare data for parallel processing
    valid_indices = []
    query_seqs = []
    query_starts = []
    query_ends = []
    target_starts = []
    target_ends = []
    
    for i, aln_result in enumerate(alignment_results):
        # Skip empty alignments
        if not hasattr(aln_result, 'aligned_query') or not aln_result.aligned_query or \
           not hasattr(aln_result, 'target_start') or aln_result.target_start is None:
            stats["empty_alignments"] += 1
            aln_result.codon_anl_status = CodonAnalysisStatus.SKIPPED_EMPTY_ALIGNMENT
            continue
        
        # Skip alignments with N
        if omit_query_with_n and ('N' in aln_result.aligned_query):
            stats["alignments_with_n"] += 1
            aln_result.codon_anl_status = CodonAnalysisStatus.SKIPPED_CONTAINS_N
            continue
            
        # Skip alignments with invalid characters
        if '\uFFFD' in aln_result.aligned_query:
            stats["alignments_with_invalid_char"] += 1
            aln_result.codon_anl_status = CodonAnalysisStatus.SKIPPED_INVALID_CHAR
            continue
            
        # Skip alignments with unmatched lengths
        if aln_result.query_end - aln_result.query_start != aln_result.target_end - aln_result.target_start:
            stats["alignments_with_unmatched_lengths"] += 1
            aln_result.codon_anl_status = CodonAnalysisStatus.SKIPPED_ALN_LEN_UNMATCHED
            continue
        
        # Add to valid set
        valid_indices.append(i)
        query_seqs.append(np.array(bytearray(aln_result.merged_sequence.encode('ascii')), dtype=np.uint8))
        query_starts.append(aln_result.query_start)
        query_ends.append(aln_result.query_end)
        target_starts.append(aln_result.target_start)
        target_ends.append(aln_result.target_end)
    
    # Convert to numpy arrays for numba
    query_starts_np = np.array(query_starts, dtype=np.int32)
    query_ends_np = np.array(query_ends, dtype=np.int32)
    target_starts_np = np.array(target_starts, dtype=np.int32)
    target_ends_np = np.array(target_ends, dtype=np.int32)
    
    # Process alignments in parallel
    if valid_indices:
        # Use a Numba typed list for efficient parallel access
        query_seqs_typed = typed.List(query_seqs)

        results_array, status_codes, all_update_indices, all_update_values, \
        complete_codon_counts, mutant_codon_counts = batch_process_alignments_parallel(
            query_seqs_typed, query_starts_np, query_ends_np, 
            target_starts_np, target_ends_np,
            template_array, start_codon_loc, max_n_mut_codon
        )
        
        # --- Aggregate results in parallel ---
        aggregate_results_parallel(
            num_codons,
            len(valid_indices),
            status_codes,
            all_update_indices,
            all_update_values,
            results_array,
            result_counts_array
        )

        # Update alignment statuses and Python-level stats (this part remains single-threaded but is much faster)
        for idx, valid_idx in enumerate(valid_indices):
            alignment_results[valid_idx].codon_anl_status = CodonAnalysisStatus(status_codes[idx].item())
            
            # Update statistics based on status
            if status_codes[idx] >= CodonAnalysisStatus.EXCLUDED_BY_CODON_ANALYSIS_CORE_IF_SMALLER_THAN.value:
                stats["total_processed"] += 1
                if status_codes[idx] >= CodonAnalysisStatus.PROCESSED_SUCCESSFULLY_CODE_LARGER_THAN.value:
                    if status_codes[idx] == CodonAnalysisStatus.PROCESSED_NUMPY_PARA_METHOD_NO_MISMATCH_CODON.value:
                        stats["perfect_matches"] += 1
                    else:
                        stats["matched_length_with_mutations"] += 1
    
    # CDS boundary checks.
    # These use alignment coordinates to detect reads that don't overlap the CDS.
    for aln_result in alignment_results:
        if hasattr(aln_result, 'query_end') and aln_result.query_end is not None and aln_result.query_end < start_codon_loc:
            stats["alignments_end_before_cds"] += 1
        elif hasattr(aln_result, 'query_start') and aln_result.query_start is not None and aln_result.query_start > stop_codon_loc:
            stats["alignments_start_after_cds"] += 1

    return result_counts_array, stats