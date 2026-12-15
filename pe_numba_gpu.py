import numpy as np
from numba import cuda
from typing import Tuple, List, Optional
import logging
import time

from pe_io import ReadPair
from pe_numba_utils import string_to_nparray_upper, nb_reverse_complement_bytes
from pe_enum import MergeMethodStatus, MergeBaseCompareLevels

logger = logging.getLogger(__name__)

# For work with Quadro P1000
# numba.cuda.set_ptx_compilation_target('7.7')
# from numba import config. requires CUDA12
# config.CUDA_ENABLE_PYNVJITLINK = 1

# --- CUDA kernel implementations ---

@cuda.jit
def compare_seqs_kernel(r1_seqs, r2_rc_seqs, r1_lengths, r2_lengths, 
                        min_overlap, max_mismatches, edge_length,
                        is_merged, merge_method, start_r1, start_r2_rc, 
                        ovlength, ovmismatches):
    """
    CUDA kernel for merging read pairs.
    
    Algorithm (consistent with CPU version):
    1. Early exit for sequences too short
    2. Check internal mismatches (excluding edges) for all offsets
    3. For candidates with internal_mismatches <= max_allowed:
       - Extend into edges until first mismatch
    4. Select candidate with:
       - Primary: longest extended overlap
       - Tiebreaker 1: fewer internal mismatches
       - Tiebreaker 2: fewer total mismatches (internal + edge)
    5. Report WITH_EDGE_MISMATCHES status if edges were trimmed
    """
    # Get the thread index
    idx = cuda.grid(1)
    if idx >= len(r1_seqs):
        return  # Out of bounds

    if idx >= r1_lengths.shape[0]:
        return
    
    _len_r1 = r1_lengths[idx]
    _len_r2_rc = r2_lengths[idx]
    
    # Early exit: Check if sequences are too short for overlap
    if _len_r1 < min_overlap or _len_r2_rc < min_overlap:
        is_merged[idx] = False
        merge_method[idx] = np.int8(MergeMethodStatus.NUMBA_G_OV_FAILED_OUT_OF_BOUND)
        start_r1[idx] = -1
        start_r2_rc[idx] = -1
        ovlength[idx] = 0
        ovmismatches[idx] = -1
        return

    # Early exit: If shorter read is too short for edge checking
    if min(_len_r1, _len_r2_rc) < 2 * edge_length:
        is_merged[idx] = False
        merge_method[idx] = np.int8(MergeMethodStatus.NUMBA_G_OV_FAILED_EDGE_TOO_LONG)
        start_r1[idx] = -1
        start_r2_rc[idx] = -1
        ovlength[idx] = 0
        ovmismatches[idx] = -1
        return

    # Determine which is shorter/longer
    if _len_r1 >= _len_r2_rc:
        _len_shorter = _len_r2_rc
        _len_longer = _len_r1
        _r1_is_longer = True
    else:
        _len_shorter = _len_r1
        _len_longer = _len_r2_rc
        _r1_is_longer = False
    
    # Calculate offset range
    _min_offset = min_overlap - _len_shorter
    _max_offset = _len_longer - min_overlap
    
    # Best candidate tracking
    _best_extended_length = -1
    _best_internal_mismatches = _len_r1 + _len_r2_rc  # Initialize to max possible
    _best_total_mismatches = _len_r1 + _len_r2_rc     # Initialize to max possible
    _best_start_r1 = 0
    _best_start_r2_rc = 0
    _best_raw_ov_length = 0  # Track raw overlap length to detect edge trimming
    _found_valid = False
    
    # Iterate through all possible offsets
    for _offset in range(_min_offset, _max_offset + 1):
        # Calculate overlap region boundaries
        if _offset < 0:
            _start_shorter = -_offset
            _start_longer = 0
        else:
            _start_shorter = 0
            _start_longer = _offset
        
        # Calculate overlap length
        _ov_on_shorter = _len_shorter - _start_shorter
        _ov_on_longer = _len_longer - _start_longer
        _raw_ov_length = min(_ov_on_shorter, _ov_on_longer)
        
        if _raw_ov_length < min_overlap:
            continue
        
        # Define internal region (excluding edges)
        _effective_edge = edge_length
        if _effective_edge > _raw_ov_length // 2:
            _effective_edge = _raw_ov_length // 2
        
        _internal_start = _effective_edge
        _internal_end = _raw_ov_length - _effective_edge
        
        if _internal_start >= _internal_end:
            _internal_start = 0
            _internal_end = _raw_ov_length
        
        # Count internal mismatches
        # Need to get actual sequence values based on which is longer
        _internal_mismatches = 0
        _exceeded = False
        
        for i in range(_internal_start, _internal_end):
            if _r1_is_longer:
                _pos_longer = _start_longer + i
                _pos_shorter = _start_shorter + i
                _base_longer = r1_seqs[idx, _pos_longer]
                _base_shorter = r2_rc_seqs[idx, _pos_shorter]
            else:
                _pos_longer = _start_longer + i
                _pos_shorter = _start_shorter + i
                _base_longer = r2_rc_seqs[idx, _pos_longer]
                _base_shorter = r1_seqs[idx, _pos_shorter]
            
            if _base_longer != _base_shorter:
                _internal_mismatches += 1
                if _internal_mismatches > max_mismatches:
                    _exceeded = True
                    break
        
        if _exceeded:
            continue
        
        # Valid candidate - extend into edges
        # Extend left edge
        _extended_start = _internal_start
        for i in range(_internal_start - 1, -1, -1):
            if _r1_is_longer:
                _pos_longer = _start_longer + i
                _pos_shorter = _start_shorter + i
                _base_longer = r1_seqs[idx, _pos_longer]
                _base_shorter = r2_rc_seqs[idx, _pos_shorter]
            else:
                _pos_longer = _start_longer + i
                _pos_shorter = _start_shorter + i
                _base_longer = r2_rc_seqs[idx, _pos_longer]
                _base_shorter = r1_seqs[idx, _pos_shorter]
            
            if _base_longer != _base_shorter:
                break
            _extended_start = i
        
        # Extend right edge
        _extended_end = _internal_end
        for i in range(_internal_end, _raw_ov_length):
            if _r1_is_longer:
                _pos_longer = _start_longer + i
                _pos_shorter = _start_shorter + i
                _base_longer = r1_seqs[idx, _pos_longer]
                _base_shorter = r2_rc_seqs[idx, _pos_shorter]
            else:
                _pos_longer = _start_longer + i
                _pos_shorter = _start_shorter + i
                _base_longer = r2_rc_seqs[idx, _pos_longer]
                _base_shorter = r1_seqs[idx, _pos_shorter]
            
            if _base_longer != _base_shorter:
                break
            _extended_end = i + 1
        
        _extended_length = _extended_end - _extended_start
        
        # Count edge mismatches
        _left_edge_mismatches = _extended_start
        _right_edge_mismatches = _raw_ov_length - _extended_end
        _total_mismatches = _internal_mismatches + _left_edge_mismatches + _right_edge_mismatches
        
        # Selection criteria (in order of priority):
        # 1. Longest extended length
        # 2. Fewer internal mismatches
        # 3. Fewer total mismatches
        _is_better = False
        if _extended_length > _best_extended_length:
            _is_better = True
        elif _extended_length == _best_extended_length:
            if _internal_mismatches < _best_internal_mismatches:
                _is_better = True
            elif _internal_mismatches == _best_internal_mismatches:
                if _total_mismatches < _best_total_mismatches:
                    _is_better = True
        
        if _is_better:
            _best_extended_length = _extended_length
            _best_internal_mismatches = _internal_mismatches
            _best_total_mismatches = _total_mismatches
            _best_raw_ov_length = _raw_ov_length
            _found_valid = True
            
            # Store coordinates in r1/r2_rc space
            if _r1_is_longer:
                _best_start_r1 = _start_longer + _extended_start
                _best_start_r2_rc = _start_shorter + _extended_start
            else:
                _best_start_r1 = _start_shorter + _extended_start
                _best_start_r2_rc = _start_longer + _extended_start
    
    # Write results
    if _found_valid:
        is_merged[idx] = True
        
        # Determine if edge trimming occurred
        _has_edge_mismatches = (_best_extended_length < _best_raw_ov_length)
        
        # Set appropriate status based on which is longer and whether edges were trimmed
        if _r1_is_longer:
            if _has_edge_mismatches:
                merge_method[idx] = np.int8(MergeMethodStatus.NUMBA_G_OV_SUCCESS_WITH_EDGE_MISMATCHES_R1_EQ_LONGER)
            else:
                merge_method[idx] = np.int8(MergeMethodStatus.NUMBA_G_OV_SUCCESS_R1_EQ_LONGER)
        else:
            if _has_edge_mismatches:
                merge_method[idx] = np.int8(MergeMethodStatus.NUMBA_G_OV_SUCCESS_WITH_EDGE_MISMATCHES_R2_RC_LONGER)
            else:
                merge_method[idx] = np.int8(MergeMethodStatus.NUMBA_G_OV_SUCCESS_R2_RC_LONGER)
        
        start_r1[idx] = _best_start_r1
        start_r2_rc[idx] = _best_start_r2_rc
        ovlength[idx] = _best_extended_length
        ovmismatches[idx] = _best_total_mismatches
    else:
        is_merged[idx] = False
        merge_method[idx] = np.int8(MergeMethodStatus.NUMBA_G_OV_FAILED_TOO_MANY_MISMATCH)
        start_r1[idx] = 0
        start_r2_rc[idx] = 0
        ovlength[idx] = 0
        ovmismatches[idx] = 0

# --- Batch processing function using GPU ---

def merge_reads_easy_gpu_batch_arr(batch_r1_seq_ascii_arr: List[np.ndarray],
                                     batch_r2_rc_seq_ascii_arr: List[np.ndarray],
                                     min_overlap: int,
                                     ov_max_mismatches_allowed: int,
                                     edge_length_for_mismatches: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    GPU-accelerated batch processing of read pairs for merging.
    
    Args:
        batch_r1_seq_ascii_arr: List of NumPy arrays with R1 sequences (ASCII values)
        batch_r2_rc_seq_ascii_arr: List of NumPy arrays with R2_RC sequences (ASCII values)
        min_overlap: Minimum required overlap length
        ov_max_mismatches_allowed: Maximum allowed mismatches in overlap
        edge_length_for_mismatches: Length of edges to tolerate mismatches
        
    Returns:
        Tuple of NumPy arrays with merge results
    """
    if len(batch_r1_seq_ascii_arr) != len(batch_r2_rc_seq_ascii_arr):
        raise ValueError("Batch R1 and R2 arrays must have the same length.")
    
    _batch_size = len(batch_r1_seq_ascii_arr)
    if _batch_size == 0:
        return (np.array([], dtype=np.bool_), 
                np.array([], dtype=np.int8),
                np.array([], dtype=np.int16), 
                np.array([], dtype=np.int16),
                np.array([], dtype=np.int16), 
                np.array([], dtype=np.int16))
    
    # Initialize output arrays
    _h_is_merged = np.zeros(_batch_size, dtype=np.bool_)
    _h_merge_method = np.zeros(_batch_size, dtype=np.int8)
    _h_start_r1 = np.zeros(_batch_size, dtype=np.int16)
    _h_start_r2_rc = np.zeros(_batch_size, dtype=np.int16)
    _h_ovlength = np.zeros(_batch_size, dtype=np.int16)
    _h_ovmismatches = np.zeros(_batch_size, dtype=np.int16)

    # Copy data to GPU
    # Use streams for asynchronous execution
    _stream = cuda.stream()
    _d_is_merged = cuda.to_device(_h_is_merged, stream=_stream)
    _d_merge_method = cuda.to_device(_h_merge_method, stream=_stream)
    _d_start_r1 = cuda.to_device(_h_start_r1, stream=_stream)
    _d_start_r2_rc = cuda.to_device(_h_start_r2_rc, stream=_stream)
    _d_ovlength = cuda.to_device(_h_ovlength, stream=_stream)
    _d_ovmismatches = cuda.to_device(_h_ovmismatches, stream=_stream)

    # Find maximum sequence length for padding
    _max_r1_len = max(len(seq) for seq in batch_r1_seq_ascii_arr)
    _max_r2_len = max(len(seq) for seq in batch_r2_rc_seq_ascii_arr)
    _max_len = max(_max_r1_len, _max_r2_len)

    # Calculate lengths on CPU (only go in to the GPU, but not out.)
    _r1_lengths = np.array([len(seq) for seq in batch_r1_seq_ascii_arr], dtype=np.int16)
    _r2_lengths = np.array([len(seq) for seq in batch_r2_rc_seq_ascii_arr], dtype=np.int16)
    
    # Transfer to GPU

    _d_r1_lengths = cuda.to_device(_r1_lengths, stream=_stream)
    _d_r2_lengths = cuda.to_device(_r2_lengths, stream=_stream)

    # Create padded arrays for GPU processing
    _padded_r1_seqs = np.zeros((_batch_size, _max_len), dtype=np.uint8)
    _padded_r2_seqs = np.zeros((_batch_size, _max_len), dtype=np.uint8)


    
    # Fill padded arrays with actual sequence data
    for i in range(_batch_size):
        _padded_r1_seqs[i, :len(batch_r1_seq_ascii_arr[i])] = batch_r1_seq_ascii_arr[i]
        _padded_r2_seqs[i, :len(batch_r2_rc_seq_ascii_arr[i])] = batch_r2_rc_seq_ascii_arr[i]


    _d_r1_seqs = cuda.to_device(_padded_r1_seqs, stream=_stream)
    _d_r2_seqs = cuda.to_device(_padded_r2_seqs, stream=_stream)

    
    # Set up CUDA grid
    _threads_per_block = 8
    _blocks_per_grid = (_batch_size + _threads_per_block - 1) // _threads_per_block
    

    _stream.synchronize()
    # Launch kernel
    
    # # Start transfer back process with some garbage data
    # d_gargage = cuda.device_array(batch_size, dtype=np.int16)
    # h_garbage = d_gargage.copy_to_host(stream=stream)

    compare_seqs_kernel[_blocks_per_grid, _threads_per_block](
        _d_r1_seqs, _d_r2_seqs, _d_r1_lengths, _d_r2_lengths,
        min_overlap, ov_max_mismatches_allowed, edge_length_for_mismatches,
        _d_is_merged, _d_merge_method, _d_start_r1, _d_start_r2_rc, _d_ovlength, _d_ovmismatches
    )

    # Copy results back to host
    _h_is_merged = _d_is_merged.copy_to_host()
    _h_merge_method = _d_merge_method.copy_to_host()
    _h_start_r1 = _d_start_r1.copy_to_host()
    _h_start_r2_rc = _d_start_r2_rc.copy_to_host()
    _h_ovlength = _d_ovlength.copy_to_host()
    _h_ovmismatches = _d_ovmismatches.copy_to_host()


    return _h_is_merged, _h_merge_method, _h_start_r1, _h_start_r2_rc, _h_ovlength, _h_ovmismatches

# --- Wrapper function similar to the outer parallel version but using GPU ---

def merge_reads_easy_gpu_batch(
    batch_read_pairs: List[ReadPair],
    min_overlap: int,
    ov_max_mismatches_allowed: int,
    edge_length_for_mismatches: int
) -> Tuple[List[ReadPair], List[ReadPair]]:
    """
    Batch process a list of ReadPair objects using GPU-accelerated merge logic.
    
    Args:
        batch_read_pairs: List of ReadPair objects to process
        min_overlap: Minimum required overlap length
        ov_max_mismatches_allowed: Maximum allowed mismatches
        edge_length_for_mismatches: Length of edges to tolerate mismatches
        
    Returns:
        Tuple containing lists of merged and failed ReadPair objects
    """
    # Start timing for data preparation phase
    _data_prep_start = time.perf_counter()

    _batch_merged_pairs = []
    _batch_failed_pairs = []
    
    # Convert read pair sequences to NumPy arrays
    _batch_rp_r1_seq_ascii_arr = []
    _batch_rp_r2_rc_seq_ascii_arr = []
    
    for cur_pair in batch_read_pairs:
        # # DEBUG:
        # if "1101:5972:1000" in cur_pair.pair_id or "1101:8929:1767" in cur_pair.pair_id or "1101:11939:1407" in cur_pair.pair_id:
        #     logger.warning(f"Empty pair_id found in {cur_pair.pair_id}. ")
        # batch_rp_r1_seq_ascii_arr.append(string_to_nparray_upper(str(cur_pair.read1.seq)))
        # batch_rp_r2_rc_seq_ascii_arr.append(nb_reverse_complement_bytes(string_to_nparray_upper(str(cur_pair.read2.seq))))
        # # End DEBUG

        _batch_rp_r1_seq_ascii_arr.append(string_to_nparray_upper(cur_pair.read1.sequence))
        _batch_rp_r2_rc_seq_ascii_arr.append(nb_reverse_complement_bytes(string_to_nparray_upper(cur_pair.read2.sequence)))    

    # End timing for data preparation
    _data_prep_time = time.perf_counter() - _data_prep_start
    # logger.info(f"Data preparation time: {data_prep_time:.4f}s for {len(batch_read_pairs)} read pairs")

    # Start timing for core merge function call
    _merge_call_start = time.perf_counter()

    # Run GPU batch processing
    try:
        _batch_merge_results = merge_reads_easy_gpu_batch_arr(
            batch_r1_seq_ascii_arr=_batch_rp_r1_seq_ascii_arr,
            batch_r2_rc_seq_ascii_arr=_batch_rp_r2_rc_seq_ascii_arr, 
            min_overlap=min_overlap,
            ov_max_mismatches_allowed=ov_max_mismatches_allowed,
            edge_length_for_mismatches=edge_length_for_mismatches
        )
    except Exception as e:
        logger.error(f"GPU merge processing failed: {str(e)}")
        logger.warning("Falling back to CPU processing")
        # Import the CPU version as fallback
        from pe_numba_outerpara import merge_reads_easy_cpu_batch_outerpara
        return merge_reads_easy_cpu_batch_outerpara(
            batch_read_pairs, min_overlap, ov_max_mismatches_allowed, edge_length_for_mismatches
        )
    
    # End timing for merge function call
    _merge_call_time = time.perf_counter() - _merge_call_start
    # logger.warning(f"Numba merge function call time: {merge_call_time:.4f}s for {len(batch_read_pairs)} read pairs")

    # Start timing for postprocessing phase
    _postproc_start = time.perf_counter()
        
    # Process results and update ReadPair objects
    for cur_pair_idx in range(len(batch_read_pairs)):
        # Extract the results from the GPU function

        # loop_iter_start_time = time.perf_counter()

        cur_pair = batch_read_pairs[cur_pair_idx]

        # time_after_get_pair = time.perf_counter()

        cur_pair.is_merged = bool(_batch_merge_results[0][cur_pair_idx])
        cur_pair.merge_method = int(_batch_merge_results[1][cur_pair_idx])

        # time_after_initial_assign = time.perf_counter()
        # time_before_if_merged = time.perf_counter()
        # Check if the merge was successful
        if cur_pair.is_merged:
            cur_pair.overlap_start_r1 = int(_batch_merge_results[2][cur_pair_idx])
            cur_pair.overlap_start_r2 = int(_batch_merge_results[3][cur_pair_idx])
            cur_pair.overlap_length = int(_batch_merge_results[4][cur_pair_idx])
            cur_pair.overlap_mismatches = int(_batch_merge_results[5][cur_pair_idx])
            
            # time_after_overlap_assign = time.perf_counter()
            # time_after_seq_extract = time.perf_counter()
            # The edge length check is already handled in the GPU kernel.
            # This function will shrink the sequence to the internal region that has no mismatches.
            # check_merged_mismatches_and_ns(cur_pair, edge_tolerance_range=edge_length_for_mismatches)
            
            # Extract the overlap sequence
            cur_pair.overlap_sequence = cur_pair.read1.sequence[cur_pair.overlap_start_r1 : cur_pair.overlap_start_r1 + cur_pair.overlap_length]
            if 'N' in cur_pair.overlap_sequence:
                cur_pair.is_merged = False
                cur_pair.internal_mis_n_pass = False # The default value is False for the class initiation.
            else:
                cur_pair.internal_mis_n_pass = True
            # time_after_n_check = time.perf_counter()
            
            # This log has huge overhead.
            # logger.debug(f"GPU merge success for {cur_pair.pair_id}: method={cur_pair.merge_method}, len={cur_pair.overlap_length}, mismatches={cur_pair.overlap_mismatches}")
        # time_before_append = time.perf_counter()
        #         # DEBUG:
        # if "1111:26539:17753" in cur_pair.pair_id or "1121:41137:27839" in cur_pair.pair_id or "1101:11939:1407" in cur_pair.pair_id:
        #     logger.warning(f"Empty pair_id found in {cur_pair.pair_id}. ")
        # # End DEBUG

        # Add to appropriate result list based on merge success
        if cur_pair.is_merged and cur_pair.internal_mis_n_pass:
            _batch_merged_pairs.append(cur_pair)
        else:
            _batch_failed_pairs.append(cur_pair)
        # time_after_append = time.perf_counter()
    
        # if cur_pair_idx % 10000 == 0: # Log timings for every 1000th pair to reduce log spam
        #     logger.warning(f"Timings for pair {cur_pair_idx}:")
        #     logger.warning(f"  Get pair: {(time_after_get_pair - loop_iter_start_time)*1e6:.2f} us")
        #     logger.warning(f"  Initial assign: {(time_after_initial_assign - time_after_get_pair)*1e6:.2f} us")
        #     if cur_pair.is_merged:
        #         logger.warning(f"  Overlap assign: {(time_after_overlap_assign - time_after_initial_assign)*1e6:.2f} us")
        #         logger.warning(f"  Seq extract: {(time_after_seq_extract - time_after_overlap_assign)*1e6:.2f} us")
        #         logger.warning(f"  N check: {(time_after_n_check - time_after_seq_extract)*1e6:.2f} us")
        #         logger.warning(f"  logger overhead: {(time_before_append - time_after_n_check)*1e6:.2f} us")
        #         logger.warning(f"  Append: {(time_after_append - time_before_append)*1e6:.2f} us")
        #     else: # if not initial_gpu_merge_status
        #         logger.warning(f"  Append (failed initial): {(time_after_append - time_after_initial_assign)*1e6:.2f} us") # time_before_if_merged is same as time_after_initial_assign here
        #     logger.warning(f"  Total iter: {(time_after_append - loop_iter_start_time)*1e6:.2f} us")
    
    # End timing for postprocessing
    _postproc_time = time.perf_counter() - _postproc_start
    # logger.warning(f"Postprocessing time: {postproc_time:.4f}s for {len(batch_read_pairs)} read pairs")
    
    # Log combined timing information
    _total_time = _data_prep_time + _merge_call_time + _postproc_time
    logger.info(f"Merge batch timing: Data prep: {_data_prep_time:.4f}s ({_data_prep_time/_total_time*100:.1f}%) | " 
                f"Merge call: {_merge_call_time:.4f}s ({_merge_call_time/_total_time*100:.1f}%) | "
                f"Postproc: {_postproc_time:.4f}s ({_postproc_time/_total_time*100:.1f}%) | "
                f"Total: {_total_time:.4f}s")

    return _batch_merged_pairs, _batch_failed_pairs

# --- Additional utility functions for GPU processing ---

def get_gpu_memory_info():
    """Get information about available GPU memory"""
    try:
        _free_mem, _total_mem = cuda.current_context().get_memory_info()
        return {
            "free": _free_mem,
            "total": _total_mem,
            "used": _total_mem - _free_mem,
            "percent_used": (_total_mem - _free_mem) / _total_mem * 100
        }
    except Exception as e:
        logger.error(f"Error getting GPU memory info: {str(e)}")
        return {"error": str(e)}