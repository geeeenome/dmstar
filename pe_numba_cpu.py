import numpy as np
import numba
from numba import njit, prange, cuda
from typing import Tuple, List, Optional
# from joblib import Parallel, delayed

import logging

from pe_io import ReadPair
from pe_numba_utils import string_to_nparray_upper, nparray_array_to_string, nb_reverse_complement_bytes, merge_reads_easy_logic
from pe_numba_utils import check_merged_mismatches_and_ns
logger = logging.getLogger(__name__)

# --- Wrapper for Single Readpair merging. Using numba-compiled easy function ---

def merge_reads_easy_cpu_single_rp(
    pair: ReadPair,
    min_overlap: int,
    ov_max_mismatches_allowed: int,
    edge_length_for_mismatches: int = None
    # Add back early_adopt/bailout if you implement them in the core njit version
) -> ReadPair:
    """
    Wrapper function to merge one pair of reads using the Numba-compiled core logic.

    Args:
        pair: The ReadPair object to process.
        min_overlap: Minimum required overlap length.
        max_mismatches_allowed: Maximum allowed mismatches.
    Updates:
        Directly updates the ReadPair object with merge results.
    Returns:
        The updated ReadPair object.
    """
    if pair.is_merged or pair.direct_read_from_pair:
        logger.debug(f"Pair {pair.pair_id} already merged or direct read. Skipping Numba merge.")
        return pair
    if not pair.read1 or not pair.read2:
         logger.error(f"Pair {pair.pair_id} missing R1 or R2. Cannot merge.")
         pair.is_tried_to_merge_but_failed = True
         return pair

    # try:
    # --- Prepare Data for Numba ---
    # Convert sequences to uppercase byte arrays (e.g., ASCII)
    # Using 'ascii' encoding. Change if different characters are expected.
    # Using np.frombuffer is efficient. Ensure strings are uppercase first.

    # DEBUG: catch the read name contains 1101:23448:1084-R1
    # if "1101:23448:1084" in pair.pair_id:
    #     logger.debug(f"Pair {pair.pair_id} has R1: {pair.read1.seq} and R2: {pair.read2.seq}")
    # End DEBUG

    # Get R2 reverse complement bytes using the Numba version

    r1_ascii_arr = string_to_nparray_upper(pair.read1.sequence)
    r2_rc_ascii_arr = nb_reverse_complement_bytes(string_to_nparray_upper(pair.read2.sequence))

    # --- Call Numba Core Logic ---
    _is_merged, _merge_method, _start_r1, _start_r2_rc, _ovlength, _ovmismatches = merge_reads_easy_logic(
        r1_seq_ascii_arr = r1_ascii_arr,
        r2_rc_seq_ascii_arr = r2_rc_ascii_arr,
        min_overlap=min_overlap,
        ov_max_mismatches_allowed=ov_max_mismatches_allowed,
        edge_length_for_mismatches=edge_length_for_mismatches
    )

    # --- Update ReadPair Object ---
    pair.is_merged = _is_merged
    pair.merge_method = _merge_method
    if _is_merged:
        pair.overlap_start_r1 = _start_r1
        # Important: The Numba function returns start index for r2_rc.
        # Keep this convention or convert back to r2 coordinates if needed,
        # but using r2_rc coordinates is often simpler for downstream comparison.
        pair.overlap_start_r2 = _start_r2_rc # Storing R2_RC coordinate here
        pair.overlap_length = _ovlength
        pair.overlap_mismatches = _ovmismatches

        # Extract the overlap sequence (can be done from r1 or r2_rc)
        # Decoding back to string for storage in ReadPair
        overlap_bytes = r1_ascii_arr[_start_r1 : _start_r1 + _ovlength]
        pair.overlap_sequence = overlap_bytes.tobytes().decode('ascii')

        logger.debug(f"Numba merge success for {pair.pair_id}: method={_merge_method}, len={_ovlength}, mismatches={_ovmismatches}")

    else:
        pair.is_tried_to_merge_but_failed = True
        logger.debug(f"Numba merge failed for {pair.pair_id}")

    # except Exception as e:
    #     logger.error(f"Error during Numba merge for {pair.pair_id}: {e}", exc_info=True)
    #     pair.is_merged = False
    #     pair.is_tried_to_merge_but_failed = True # Mark as tried

    return pair

# --- Wrapper for Batch Readpair merging. Using numba-compiled easy function ---
def merge_reads_easy_cpu_batch(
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
    batch_merged_pairs = []
    batch_failed_pairs = []

    for cur_pair in batch_read_pairs:
        merge_reads_easy_cpu_single_rp(pair=cur_pair, 
                                       min_overlap=min_overlap,
                                       ov_max_mismatches_allowed=ov_max_mismatches_allowed,
                                       edge_length_for_mismatches=edge_length_for_mismatches
                                       )

            # Check for mismatches and Ns in the merged sequence
        if cur_pair.is_merged:
            # Check with specified edge tolerance
            check_merged_mismatches_and_ns(cur_pair, edge_tolerance_range=edge_length_for_mismatches)
        
        # Now use both is_merged and internal_mis_n_pass to determine if the pair is valid
        if cur_pair.is_merged and cur_pair.internal_mis_n_pass:
            batch_merged_pairs.append(cur_pair)
        else:
            batch_failed_pairs.append(cur_pair)
            
    return batch_merged_pairs, batch_failed_pairs

