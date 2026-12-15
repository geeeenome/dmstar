import numpy as np
import numba
from numba import njit, prange, cuda
from typing import Tuple, List, Optional
import time

import logging

from pe_io import ReadPair
from pe_numba_utils import string_to_nparray_upper, nparray_array_to_string, nb_reverse_complement_bytes, merge_reads_easy_logic
from pe_numba_utils import check_merged_mismatches_and_ns
# from pe_io_index_wrapper import IndexedListWrapper # No speeding up with this.
logger = logging.getLogger(__name__)

# --- Numba compatible batch caller of merge_reads_easy_logic

@njit(parallel=True, cache=False)
# @njit
def merge_reads_easy_cpu_batch_numpy(batch_r1_seq_ascii_arr: List[np.ndarray[np.int8]],
                                     batch_r2_rc_seq_ascii_arr: List[np.ndarray[np.int8]],
                                    min_overlap: int,
                                    ov_max_mismatches_allowed: int,
                                    edge_length_for_mismatches: int
) -> Tuple[np.ndarray[bool], np.ndarray[np.int32], np.ndarray[np.int32], np.ndarray[np.int32], np.ndarray[np.int32], np.ndarray[np.int32] ]:

    if len(batch_r1_seq_ascii_arr) != len(batch_r2_rc_seq_ascii_arr):
        raise ValueError("Batch R1 and R2 arrays must have the same length.")
    _batch_size = len(batch_r1_seq_ascii_arr)
    # Initialize output arrays
    _is_merged = np.zeros(_batch_size, dtype=np.bool_)
    _merge_method = np.zeros(_batch_size, dtype=np.int8)
    _start_r1 = np.zeros(_batch_size, dtype=np.int32)
    _start_r2_rc = np.zeros(_batch_size, dtype=np.int32)
    _ovlength = np.zeros(_batch_size, dtype=np.int32)
    _ovmismatches = np.zeros(_batch_size, dtype=np.int32)
    # Loop through each pair and call the Numba function
    for i in prange(_batch_size):
        _is_merged[i], _merge_method[i], _start_r1[i], _start_r2_rc[i], _ovlength[i], _ovmismatches[i] = merge_reads_easy_logic(
            r1_seq_ascii_arr=batch_r1_seq_ascii_arr[i],
            r2_rc_seq_ascii_arr=batch_r2_rc_seq_ascii_arr[i],
            min_overlap=min_overlap,
            ov_max_mismatches_allowed=ov_max_mismatches_allowed,
            edge_length_for_mismatches=edge_length_for_mismatches
        )

    return _is_merged, _merge_method, _start_r1, _start_r2_rc, _ovlength, _ovmismatches


# --- Wrapper for Single Readpair merging. Using numba-compiled easy function ---
def merge_reads_easy_cpu_batch_outerpara(
    batch_read_pairs: List[ReadPair],
    min_overlap: int,
    ov_max_mismatches_allowed: int,
    #aln_max_ov_mismatches: int,   # This should always be 0.
    #                              # This is the check before going to alignment.
                                   # The merging step allowed maybe 0-1-2 mismatches in the middle.
                                   # But this step will filter out the reads with internal mismatches.
                                   # This is for the case that most of the pairs are merged, but
                                   # the data is still unreliable. But allowing some mismatches at the first
                                   # step should make the merging more robust.
                                   # We are filtering them out here.
    edge_length_for_mismatches: int
) -> Tuple[List[ReadPair], List[ReadPair]]:
    """
    Batch process a list of ReadPair objects using Numba-compiled core logic.

    Args:
        pairs: List of ReadPair objects to process.
        min_overlap: Minimum required overlap length.
        max_mismatches_allowed: Maximum allowed mismatches.

        Returns:
        List of updated ReadPair objects.
    """
    # Start timing for data preparation phase
    _data_prep_start = time.perf_counter()
    
    _batch_merged_pairs = []
    _batch_failed_pairs = []
    _batch_rp_r1_seq_ascii_arr = []
    _batch_rp_r2_rc_seq_ascii_arr = []
    for _cur_pair in batch_read_pairs:
        # # DEBUG:
        # if "1111:26539:17753" in _cur_pair.pair_id or "1121:41137:27839" in _cur_pair.pair_id or "1101:11939:1407" in _cur_pair.pair_id:
        #     logger.warning(f"Empty pair_id found in {_cur_pair.pair_id}. ")
        # # End DEBUG

        _batch_rp_r1_seq_ascii_arr.append(string_to_nparray_upper(_cur_pair.read1.sequence))
        _batch_rp_r2_rc_seq_ascii_arr.append(nb_reverse_complement_bytes(string_to_nparray_upper(_cur_pair.read2.sequence)))

    # End timing for data preparation
    _data_prep_time = time.perf_counter() - _data_prep_start
    # logger.info(f"Data preparation time: {_data_prep_time:.4f}s for {len(batch_read_pairs)} read pairs")

    # Start timing for core merge function call
    _merge_call_start = time.perf_counter()

    _batch_merge_results = merge_reads_easy_cpu_batch_numpy(batch_r1_seq_ascii_arr=_batch_rp_r1_seq_ascii_arr,
                                    batch_r2_rc_seq_ascii_arr=_batch_rp_r2_rc_seq_ascii_arr, 
                                    min_overlap=min_overlap,
                                    ov_max_mismatches_allowed=ov_max_mismatches_allowed,
                                    edge_length_for_mismatches=edge_length_for_mismatches
                                    )
    
    # End timing for merge function call
    _merge_call_time = time.perf_counter() - _merge_call_start
    # logger.info(f"Numba merge function call time: {_merge_call_time:.4f}s for {len(batch_read_pairs)} read pairs")

    # Start timing for postprocessing phase
    _postproc_start = time.perf_counter()
    
    for _cur_pair_idx in range(len(batch_read_pairs)):
        # Extract the results from the Numba function
        _cur_pair = batch_read_pairs[_cur_pair_idx]
        _cur_pair.is_merged = bool(_batch_merge_results[0][_cur_pair_idx])
        _cur_pair.merge_method = int(_batch_merge_results[1][_cur_pair_idx])

        # Check if the merge was successful

            # Extract the overlap sequence (can be done from r1 or r2_rc)

            # Check for mismatches and Ns in the merged sequence
        if _cur_pair.is_merged:
            _cur_pair.overlap_start_r1 = int(_batch_merge_results[2][_cur_pair_idx])
            _cur_pair.overlap_start_r2 = int(_batch_merge_results[3][_cur_pair_idx])
            _cur_pair.overlap_length = int(_batch_merge_results[4][_cur_pair_idx])
            _cur_pair.overlap_mismatches = int(_batch_merge_results[5][_cur_pair_idx])
            # Check with specified edge tolerance
            # This has been handeled in the numba function.

            # check_merged_mismatches_and_ns(_cur_pair, edge_tolerance_range=edge_length_for_mismatches)
            # Only need to check the merged sequence for Ns and set the flag.
            # Extract the overlap sequence (can be done from r1 or r2_rc)
            # Decoding back to string for storage in ReadPair
            _cur_pair.overlap_sequence = _cur_pair.read1.sequence[_cur_pair.overlap_start_r1 : _cur_pair.overlap_start_r1 + _cur_pair.overlap_length]

            if 'N' in _cur_pair.overlap_sequence:
                _cur_pair.is_merged = False
                _cur_pair.internal_mis_n_pass = False # The default value is False for the class initiation.
            else:
                _cur_pair.internal_mis_n_pass = True

            # This log has huge overhead.
            # logger.debug(f"Numba merge success for {_cur_pair.pair_id}: method={_cur_pair.merge_method}, len={_cur_pair.overlap_length}, mismatches={_cur_pair.overlap_mismatches}")

        # Now use both is_merged and internal_mis_n_pass to determine if the pair is valid
        if _cur_pair.is_merged and _cur_pair.internal_mis_n_pass:
            _batch_merged_pairs.append(_cur_pair)
        else:
            _batch_failed_pairs.append(_cur_pair)

    # This does not speed it up.
    # # Get indices of successful and failed merges rather than creating new lists
    # merged_indices = [i for i, pair in enumerate(batch_read_pairs) 
    #                 if pair.is_merged and hasattr(pair, 'internal_mis_n_pass') and pair.internal_mis_n_pass]
    # failed_indices = [i for i, pair in enumerate(batch_read_pairs) 
    #                 if not (pair.is_merged and hasattr(pair, 'internal_mis_n_pass') and pair.internal_mis_n_pass)]
    # # Create indexed wrappers that maintain the expected list interface
    # _batch_merged_pairs = IndexedListWrapper(batch_read_pairs, merged_indices)
    # _batch_failed_pairs = IndexedListWrapper(batch_read_pairs, failed_indices)
    
    # End timing for postprocessing
    _postproc_time = time.perf_counter() - _postproc_start
    # logger.info(f"Postprocessing time: {_postproc_time:.4f}s for {len(batch_read_pairs)} read pairs")
    
    # Log combined timing information
    _total_time = _data_prep_time + _merge_call_time + _postproc_time
    logger.info(f"Merge batch timing: Data prep: {_data_prep_time:.4f}s ({_data_prep_time/_total_time*100:.1f}%) | " 
                f"Merge call: {_merge_call_time:.4f}s ({_merge_call_time/_total_time*100:.1f}%) | "
                f"Postproc: {_postproc_time:.4f}s ({_postproc_time/_total_time*100:.1f}%) | "
                f"Total: {_total_time:.4f}s")

    _batch_rp_r1_seq_ascii_arr = []
    _batch_rp_r2_rc_seq_ascii_arr = []
    return _batch_merged_pairs, _batch_failed_pairs