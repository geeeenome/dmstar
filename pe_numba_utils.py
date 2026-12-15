import numpy as np
import numba
from enum import IntEnum

from numba import njit, prange, cuda
from typing import Tuple, List, Optional
import logging
import dnaio
from pe_io import ReadPair
from pe_enum import MergeMethodStatus, MergeBaseCompareLevels

logger = logging.getLogger(__name__)


# --- Pure-Python utility functions (moved from pe_process.py) ---

def reverse_complement(seq: str) -> str:
    """Return the reverse complement of a DNA sequence."""
    _complement = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A','N': 'N',
                   'a': 't', 'c': 'g', 'g': 'c', 't': 'a', 'n': 'n'}
    return ''.join(_complement.get(_base, _base) for _base in reversed(seq))

def trim_n_ends(seq: str, max_head_trim: int, max_tail_trim: int) -> Tuple[int, int]:
    """
    Calculates the start and end indices for trimming N bases from the head and tail.

    If an 'N' is found within the first `max_head_trim` bases, the start index
    is moved past the first 'N'.
    If an 'N' is found within the last `max_tail_trim` bases, the end index
    is moved to the position of the last 'N' found.

    Args:
        seq: The DNA sequence string.
        max_head_trim: The maximum number of bases to check at the head.
        max_tail_trim: The maximum number of bases to check at the tail.

    Returns:
        A tuple (start_index, end_index) for slicing the sequence.
        Returns (0, 0) if trimming results in an empty sequence.
    """
    _seq_len = len(seq)
    _start_index = 0
    _end_index = _seq_len

    # Trim head
    if max_head_trim > 0:
        _head_check_len = min(max_head_trim, _seq_len)
        for i in range(_head_check_len):
            if seq[i].upper() == 'N':
                _start_index = i + 1
                break # Found the first N, stop checking head

    # Trim tail
    if max_tail_trim > 0:
        _tail_check_len = min(max_tail_trim, _seq_len)
        # Iterate from the end backwards
        for i in range(_seq_len - 1, _seq_len - 1 - _tail_check_len, -1):
             # Ensure index is not out of bounds (can happen if _start_index was updated)
            if i < _start_index:
                break
            if seq[i].upper() == 'N':
                _end_index = i # New end is the position of the N
                break # Found the last N within the tail range, stop checking tail

    # Ensure indices are valid
    if _start_index >= _end_index:
        return (0, 0) # Indicate empty sequence result
    else:
        return (_start_index, _end_index)

def trim_read_pair_edge_n(pair: ReadPair, max_head_trim: int, max_tail_trim: int):
    """
    Trims Ns from the ends of read1 and read2 of a ReadPair in place.
    Stores the original sequences before trimming.
    Sets individual flags is_r1_n_trimmed and is_r2_n_trimmed.
    Raises AttributeError if direct_read_from_pair is True.
    """
    if pair.direct_read_from_pair:
         raise AttributeError("Cannot trim reads when 'direct_read_from_pair' is True.")

    if pair.read1 is None or pair.read2 is None:
         raise ValueError("Cannot trim missing reads.")

    # Trim read1 if not already trimmed
    if not pair.is_r1_n_trim_attempted:
        if pair.original_read1_seq is None:
            pair.original_read1_seq = pair.read1.sequence

        _start1, _end1 = trim_n_ends(pair.original_read1_seq, max_head_trim, max_tail_trim)
        if _start1 != 0 or _end1 != len(pair.original_read1_seq):
            if _start1 == 0 and _end1 == 0:
                 logger.debug(f"Read 1 for pair {pair.pair_id} trimmed to empty sequence.")
                 pair.read1 = dnaio.SequenceRecord(pair.read1.name, "", "")
            else:
                 _new_seq = pair.read1.sequence[_start1:_end1]
                 _new_qual = pair.read1.qualities[_start1:_end1] if pair.read1.qualities else ""
                 pair.read1 = dnaio.SequenceRecord(pair.read1.name, _new_seq, _new_qual)
                 logger.debug(f"Trimmed read 1 for pair {pair.pair_id} to indices [{_start1}:{_end1}]")
            pair._overlap_seq_quality = None
        pair.is_r1_n_trim_attempted = True
    else:
        logger.warning(f"Read 1 for pair {pair.pair_id} already N-trimmed. Skipping R1 trim.")

    # Trim read2 if not already trimmed
    if not pair.is_r2_n_trim_attempted:
        if pair.original_read2_seq is None:
            pair.original_read2_seq = pair.read2.sequence

        _start2, _end2 = trim_n_ends(pair.original_read2_seq, max_head_trim, max_tail_trim)
        if _start2 != 0 or _end2 != len(pair.original_read2_seq):
             if _start2 == 0 and _end2 == 0:
                 logger.debug(f"Read 2 for pair {pair.pair_id} trimmed to empty sequence.")
                 pair.read2 = dnaio.SequenceRecord(pair.read2.name, "", "")
             else:
                 _new_seq = pair.read2.sequence[_start2:_end2]
                 _new_qual = pair.read2.qualities[_start2:_end2] if pair.read2.qualities else ""
                 pair.read2 = dnaio.SequenceRecord(pair.read2.name, _new_seq, _new_qual)
                 logger.debug(f"Trimmed read 2 for pair {pair.pair_id} to indices [{_start2}:{_end2}]")
             pair._overlap_seq_quality = None
        pair.is_r2_n_trim_attempted = True
    else:
        logger.warning(f"Read 2 for pair {pair.pair_id} already N-trimmed. Skipping R2 trim.")

def check_merged_mismatches_and_ns(pair: ReadPair, edge_tolerance_range: int = 0):
    """
    Checks for mismatches and Ns in the overlapping region by comparing R1 and R2rc.
    Editing the ReadPair object in place (pair.internal_mis_n_pass, and the start loc, length of ov if trimmed).

    Identifies positions where R1 and R2rc disagree or where either contains an 'N'.
    Those at the edges (within edge_tolerance_range) are tolerated, those in the internal region are not.
    If there are internal mismatches or Ns (outside edge_tolerance_range), 
    sets internal_mis_n_pass to False. 
    Otherwise, *trims* any edge issues and sets internal_mis_n_pass to True.
    
    Args:
        pair: The ReadPair object to check
        edge_tolerance_range: Number of bases at each end considered to be the "edge zone"
                        where mismatches/Ns are tolerated
    """
    # Initial checks for basic validity - fail immediately if these aren't met
    if not pair.is_merged or not pair.overlap_length or pair.overlap_start_r1 is None or pair.overlap_start_r2 is None:
        logger.debug(f"Pair {pair.pair_id}: Cannot check mismatches, merge information incomplete.")
        pair.internal_mis_n_pass = False
        return
        
    _r1_seq = pair.read1.sequence
    _r2_seq = pair.read2.sequence
    
    if (pair.overlap_start_r1 < 0 or pair.overlap_start_r2 < 0 or
        pair.overlap_start_r1 + pair.overlap_length > len(_r1_seq) or 
        pair.overlap_start_r2 + pair.overlap_length > len(_r2_seq)):
        logger.warning(f"Pair {pair.pair_id}: Invalid overlap coordinates - r1_start: {pair.overlap_start_r1}, "
                        f"r2_start: {pair.overlap_start_r2}, length: {pair.overlap_length}, "
                        f"r1_len: {len(_r1_seq)}, r2_len: {len(_r2_seq)}")
        pair.internal_mis_n_pass = False
        return

    # Assume the pair passes unless a failure condition is found below
    pair.internal_mis_n_pass = True 
    
    # Initialize list for tracking problematic positions
    pair.mismatch_and_n_positions = []
    _observed_base_mismatches = 0 # Count only A/T/G/C mismatches

    # Extract the overlapping portions
    _r1_overlap = _r1_seq[pair.overlap_start_r1 : pair.overlap_start_r1 + pair.overlap_length]
    
    # Extract read2 overlap from create reverse complement. (coordinate are in R2rc space)
    _r2_overlap_rc = reverse_complement(_r2_seq)[pair.overlap_start_r2 : pair.overlap_start_r2 + pair.overlap_length] 
    
    # Ensure lengths match after RC (should always unless original overlap length was wrong)
    if len(_r1_overlap) != len(_r2_overlap_rc):
         logger.warning(f"Pair {pair.pair_id}: Unequal lengths in overlap segments after RC. R1: {len(_r1_overlap)}, R2rc: {len(_r2_overlap_rc)}")
         pair.internal_mis_n_pass = False
         return # Fail early

    # Find mismatch and N positions by comparing R1 overlap and R2 overlap RC
    for i in range(pair.overlap_length):
        _base1 = _r1_overlap[i].upper()
        _base2 = _r2_overlap_rc[i].upper()
        
        # A position is problematic if either base is N or if the bases mismatch
        is_problematic = False
        if _base1 == 'N' or _base2 == 'N':
            is_problematic = True
        elif _base1 != _base2:
            is_problematic = True
            _observed_base_mismatches += 1

        if is_problematic:
             pair.mismatch_and_n_positions.append(i)
    
    # Compare observed base mismatches with recorded mismatch count from merge step
    if pair.overlap_mismatches is not None and _observed_base_mismatches != pair.overlap_mismatches:
        logger.warning(f"Pair {pair.pair_id}: Observed base mismatch count ({_observed_base_mismatches}) "
                        f"doesn't match recorded count ({pair.overlap_mismatches}) during check.")

    # Check for internal issues (outside edge tolerance)
    _internal_issues = [pos for pos in pair.mismatch_and_n_positions 
                        if edge_tolerance_range <= pos < pair.overlap_length - edge_tolerance_range]
    
    # If internal issues found, mark as failed and return
    if _internal_issues and len(_internal_issues) > 0:
        pair.internal_mis_n_pass = False # Set to False on failure
        logger.debug(f"Pair {pair.pair_id}: Internal mismatches/Ns at overlap positions {_internal_issues}")
        return
        
    # Check for edge issues that need trimming
    _edge_issues = [pos for pos in pair.mismatch_and_n_positions 
                    if pos < edge_tolerance_range or pos >= pair.overlap_length - edge_tolerance_range]
    
    if _edge_issues:
        # Sort issues by position
        _edge_issues.sort()
        
        # Find trim points
        _left_trim = 0
        _right_trim = pair.overlap_length
        
        # Determine left trim point (first good base after issues)
        _max_left_issue = -1
        for pos in _edge_issues:
            if pos < edge_tolerance_range:
                 _max_left_issue = max(_max_left_issue, pos)
            else:
                 break
        if _max_left_issue != -1:
             _left_trim = _max_left_issue + 1

        # Determine right trim point (last good base before issues)
        _min_right_issue = pair.overlap_length
        for pos in reversed(_edge_issues):
             if pos >= pair.overlap_length - edge_tolerance_range:
                 _min_right_issue = min(_min_right_issue, pos)
             else:
                 break
        if _min_right_issue != pair.overlap_length:
             _right_trim = _min_right_issue
        
        # Check if trimming is necessary and won't leave empty sequence
        if _left_trim < _right_trim:
            _original_len = pair.overlap_length
            
            # Apply trimming to the stored overlap sequence IF it exists
            if pair.overlap_sequence:
                 pair.overlap_sequence = pair.overlap_sequence[_left_trim:_right_trim]
            
            # Update overlap length and start positions
            pair.overlap_length = _right_trim - _left_trim
            if pair.overlap_start_r1 is not None:
                pair.overlap_start_r1 += _left_trim
            if pair.overlap_start_r2 is not None:
                pair.overlap_start_r2 += _left_trim

            # Update positions list to reflect new positions after trimming
            pair.mismatch_and_n_positions = [pos - _left_trim for pos in pair.mismatch_and_n_positions 
                                            if _left_trim <= pos < _right_trim]
            
            # Recalculate N count based on the trimmed sequence if it exists
            if pair.overlap_sequence:
                 pair.Ns = pair.overlap_sequence.upper().count('N')
            else:
                 pair.Ns = None

            logger.debug(f"Pair {pair.pair_id}: Trimmed edge issues based on R1/R2rc comparison [{_left_trim}:{_right_trim}]. "
                        f"Length changed from {_original_len} to {pair.overlap_length}")
        else:
            # Trimming would leave empty sequence - this is a failure
            logger.debug(f"Pair {pair.pair_id}: Edge trimming would leave empty sequence")
            pair.internal_mis_n_pass = False
            pair.overlap_sequence = ""
            pair.overlap_length = 0
            pair.mismatch_and_n_positions = []
            pair.Ns = 0
            return

    # Final actions if the check passed
    if pair.internal_mis_n_pass:
         logger.debug(f"Pair {pair.pair_id}: No problematic internal mismatches or Ns found in overlap (edge issues may have been trimmed).")
         # Ensure N count is calculated if not already done during trimming
         if pair.Ns is None and pair.overlap_sequence:
             pair.Ns = pair.overlap_sequence.upper().count('N')


# --- Utility functions for Numba compatibility ---

# def string_to_char_array(s: str) -> np.ndarray:
#     """Convert a Python string to a NumPy character array for Numba."""
#     return np.array(list(s), dtype=np.dtype('U1'))

# @njit(cache=True)
def string_to_nparray_upper(s: str) -> np.ndarray:
    """
    Convert a Python string to a NumPy byte array for Numba.
    The input string is uppercased before conversion.

    Example: 
    A is converted to b'A' ==  b'\x41'
    C is converted to b'C' ==  b'\x43'
    G is converted to b'G' ==  b'\x47'
    T is converted to b'T' ==  b'\x54'
    """
    return np.array(bytearray(s.upper().encode('ascii')), dtype=np.uint8)


def nparray_array_to_string(arr: np.ndarray) -> str:
    """Convert a NumPy byte array back to a Python string."""
    return bytes(arr).decode('ascii')


# --- Reverse complement function for Numba ---

@njit(cache=True)
def nb_reverse_complement_bytes(input_seq_ascii_arr):
    """Numba-compatible reverse complement for a NumPy array of bytes."""
    _length = len(input_seq_ascii_arr)
    _rev_comp = np.empty(_length, dtype=input_seq_ascii_arr.dtype)
    for i in range(_length):
        _base = input_seq_ascii_arr[_length - 1 - i]
        if _base == ord('A'):
            _rev_comp[i] = ord('T')
        elif _base == ord('T'):
            _rev_comp[i] = ord('A')
        elif _base == ord('C'):
            _rev_comp[i] = ord('G')
        elif _base == ord('G'):
            _rev_comp[i] = ord('C')
        elif _base == ord('N'):
            _rev_comp[i] = ord('N')
        # Add lowercase if necessary
        elif _base == ord('a'):
            _rev_comp[i] = ord('t')
        elif _base == ord('t'):
            _rev_comp[i] = ord('a')
        elif _base == ord('c'):
            _rev_comp[i] = ord('g')
        elif _base == ord('g'):
            _rev_comp[i] = ord('c')
        elif _base == ord('n'):
            _rev_comp[i] = ord('n')
        else:
            _rev_comp[i] = _base # Keep other characters as is
    return _rev_comp

# --- Helper function (like np.equal) Compare 2D array to 1D template array element-wise ---
@njit(cache=True)
def compare_2darr_to_template_arr(query_2d_array, template_array, result_out):
    """
    Compare each row of a 2D array with a 1D template array element-wise.
    
    Args:
        query_2d_array: 2D array where each row is compared to the template
        template_array: 1D template array to compare against
        result_out: Pre-allocated int8 result matrix
        
    Returns and updates:
        result_out: Int8 enum array with True where elements are equal
    """
    rows, cols = query_2d_array.shape
    
    for i in range(rows):
        for j in range(cols):
            if query_2d_array[i, j] == 0:
                # If the query is 0, set the result to OUT_OF_BOUND
                result_out[i, j] = np.int8(MergeBaseCompareLevels.OUT_OF_BOUND)
            else:
                if query_2d_array[i, j] == template_array[j]:
                    result_out[i, j] = np.int8(MergeBaseCompareLevels.MATCH_THIS_BP)
                else:
                    result_out[i, j] = np.int8(MergeBaseCompareLevels.MISMATCH_THIS_BP)
    
    return result_out

# --- Helper function to get the start index for the shorter read and
#     the start index for the longer read, and the length of the entire overlap. ---
@njit(cache=True)
def get_start_end_indices(input_len_shorter: int,
                          input_len_longer: int,                        
                        input_offset: int) -> Tuple[int, int, int]:
    """
    Get the start and end indices for the shorter and longer reads.
    Args:
        input_len_longer: Length of the longer read.
        input_len_shorter: Length of the shorter read.
        input_offset: Offset for the longer read.
    Returns:
        Tuple containing:
        - start_index_shorter (int): Start index of the shorter read.
        - start_index_longer (int): Start index of the longer read.
        - overlap_length (int): Length of the overlap.
    """
    start_index_shorter = 0
    start_index_longer = 0
    overlap_length = 0
    if input_offset < 0:
        # Calculate the start index in the longer read
        # _cur_longer_start_index = 0
        # _cur_longer_end_index = _len_shorter + cur_row_offset

        # Fill the sliding window case
        start_index_shorter =  0 - input_offset
        start_index_longer = 0
        overlap_length = input_len_shorter + input_offset
    # elif input_offset == 0:
    #     # Fill the sliding window case: all the shorter read is being matched.
    #     start_index_shorter = 0
    #     start_index_longer = 0
    #     overlap_length = input_len_shorter
    elif input_offset <= start_index_longer - start_index_shorter: # this > 0
        # The case of _len_longer == _len_shorter will not be duplicated.
        # Fill the sliding window case: all the shorter read is being matched.
        start_index_shorter = 0
        start_index_longer = input_offset
        overlap_length = input_len_shorter
    else:
        # Fill the sliding window case
        start_index_shorter = 0
        start_index_longer = input_offset
        overlap_length = input_len_longer - input_offset


    
    
    
    return start_index_shorter, start_index_longer, overlap_length




# --- Helper function to extend internal matches to edges ---
@njit (cache=False)
def extend_ov_to_edges(
    match_index: np.ndarray[np.int8],
    input_short_start_index: int,
    input_ov_length: int,

    edge_length_for_mismatches: int = 0
) -> Tuple[int, int, int, int]:
    """
    Extend the match to the edges and return the extended match length and indices.
    Args:
        match_index: 1D array of IntEnum values indicating miss, mismatch or matches.
        edge_length_for_mismatches: Length of the edge to tolerate mismatches.
    Returns:
        Tuple containing:
        - best_extended_start_index (int): Start index of the best extended match.
        - best_extended_end_index (int): End index of the best extended match.
        - extended_n_match (int): Number of matches in the extended region.
        - extended_n_mismatch (int): Number of mismatches in the extended region.
    """

    # Bound check for the input indices
    if input_short_start_index < 0 or input_short_start_index >= len(match_index):
        raise ValueError("input_short_start_index is out of bounds.")
    if input_ov_length <= 0 or input_short_start_index + input_ov_length > len(match_index):
        raise ValueError("input_ov_length is out of bounds.")
    if edge_length_for_mismatches < 0 or edge_length_for_mismatches *2 > input_ov_length:
        raise ValueError("edge_length_for_mismatches is out of bounds.")
    # Initialize variables

    best_extended_start_index = input_short_start_index + edge_length_for_mismatches
    best_extended_end_index = input_short_start_index + input_ov_length - edge_length_for_mismatches
    _int_for_match = np.int8(MergeBaseCompareLevels.MATCH_THIS_BP)
    _int_for_mismatch = np.int8(MergeBaseCompareLevels.MISMATCH_THIS_BP)

    # Stop at the fist mismatch for both ends.
    # Extend to the left. Note the reversed() for the range.
    for i in range(edge_length_for_mismatches - 1, -1, -1):
        if match_index[input_short_start_index + i] == _int_for_mismatch:
            break
        best_extended_start_index -= 1


    # Extend to the right
    for i in range(input_short_start_index + input_ov_length - edge_length_for_mismatches, input_short_start_index + input_ov_length):
        if match_index[i] == _int_for_mismatch:
            break
        best_extended_end_index += 1

    # Re-calculate the matches and mismatches.
    extended_n_match = np.sum(match_index[best_extended_start_index:best_extended_end_index] == _int_for_match)

    extended_n_mismatch = np.sum(match_index[best_extended_start_index:best_extended_end_index] == _int_for_mismatch)
    # DEBUG check:
    # if extended_n_match + extended_n_mismatch != best_extended_end_index - best_extended_start_index:
    #     # This should not happen. If the number of matches is greater than the maximum allowed, skip this read pair.
    #     raise ValueError("Match/mismatch count does not add up to length.")
    # end of DEBUG check
    return (best_extended_start_index, best_extended_end_index, extended_n_match, extended_n_mismatch)



# Numba-compiled core merging logic
# Use @njit, @njit(parallel=True), or create a cuda kernel based on this
# Add parallel=True or target='cuda' as needed
# The experiment shows: it is not faster to paralle this function: same speed but much higher CPU usage.
@njit(cache=False)
def merge_reads_easy_logic(
    r1_seq_ascii_arr: np.ndarray[np.int8],
    r2_rc_seq_ascii_arr: np.ndarray[np.int8],
    min_overlap: int,
    ov_max_mismatches_allowed: int,
    edge_length_for_mismatches: int
) -> Tuple[bool, int, int, int, int, int]:
    """
    Numba-compiled core merging logic.
    
    Algorithm:
    1. Early exit for sequences too short
    2. Check internal mismatches (excluding edges) for all offsets
    3. For candidates with internal_mismatches <= max_allowed:
       - Extend into edges until first mismatch
    4. Select candidate with:
       - Primary: longest extended overlap
       - Tiebreaker 1: fewer internal mismatches
       - Tiebreaker 2: fewer total mismatches (internal + edge)
    5. Report WITH_EDGE_MISMATCHES status if edges were trimmed
    
    Returns:
        Tuple of (is_merged, merge_method, start_r1, start_r2_rc, ov_length, ov_mismatches)
    """
    _len_r1 = len(r1_seq_ascii_arr)
    _len_r2_rc = len(r2_rc_seq_ascii_arr)
    
    # Early exit: Check if sequences are too short for overlap
    if _len_r1 < min_overlap or _len_r2_rc < min_overlap:
        return (False, MergeMethodStatus.NUMBA_OV_FAILED_OUT_OF_BOUND, -1, -1, 0, -1)
    
    # Early exit: If shorter read is too short for edge checking
    if min(_len_r1, _len_r2_rc) < 2 * edge_length_for_mismatches:
        return (False, MergeMethodStatus.NUMBA_OV_FAILED_EDGE_TOO_LONG, -1, -1, 0, -1)
    
    # Determine which is shorter/longer
    if _len_r1 >= _len_r2_rc:
        _shorter_seq = r2_rc_seq_ascii_arr
        _longer_seq = r1_seq_ascii_arr
        _len_shorter = _len_r2_rc
        _len_longer = _len_r1
        _r1_is_longer = True
    else:
        _shorter_seq = r1_seq_ascii_arr
        _longer_seq = r2_rc_seq_ascii_arr
        _len_shorter = _len_r1
        _len_longer = _len_r2_rc
        _r1_is_longer = False
    
    # Calculate offset range
    
    # We use the shorter read as the reference for sliding window.
    # Offset # is: move the head of the longer read to the left by #.
    # In other words, the # of the longer read is matched to the head (0) of the shorter read.
    # Given: min_overlap = 5
    # Short read:         DEFGHIJKL      LENGTH = 9
    # Longer read:ABCDEFGHIJKLM            OFFSET = 8     long_row_idx = 12 . So the upper bound of loop range is 12+1 exclusive.
    # Longer read:     ABCDEFGHIJKLM       OFFSET = 3
    # Longer read:        ABCDEFGHIJKLM    OFFSET = 0     long_row_idx = 4
    # Longer read:         ABCDEFGHIJKLM   OFFSET = -1
    # Longer read:            ABCDEFGHIJKLM OFFSET = -4  long_row_idx = 0   smallest offset is - (len(shorter) - min_overlap)
    # Longer read lengtgh = 13


    # offset: how far the shorter sequence's start is from the longer sequence's start
    # Negative offset: shorter starts before longer (overhang on left)
    # Positive offset: shorter starts after longer's start
    _min_offset = min_overlap - _len_shorter  # Minimum to have min_overlap
    _max_offset = _len_longer - min_overlap   # Maximum to have min_overlap
    
    # Best candidate tracking
    _best_extended_length = -1
    _best_internal_mismatches = _len_r1 + _len_r2_rc  # Initialize to max possible
    _best_total_mismatches = _len_r1 + _len_r2_rc     # Initialize to max possible
    # _best_offset = 0
    _best_start_shorter = 0
    _best_start_longer = 0
    _best_raw_ov_length = 0  # Track raw overlap length to detect edge trimming
    _found_valid = False
    
    # Iterate through all possible offsets
    for _offset in range(_min_offset, _max_offset + 1):
        # Calculate overlap region boundaries
        if _offset < 0:
            # Shorter sequence starts before longer
            _start_shorter = -_offset
            _start_longer = 0
        else:
            # Shorter sequence starts at or after longer's start
            _start_shorter = 0
            _start_longer = _offset
        
        # Calculate overlap length
        _ov_on_shorter = _len_shorter - _start_shorter
        _ov_on_longer = _len_longer - _start_longer
        _raw_ov_length = min(_ov_on_shorter, _ov_on_longer)
        
        if _raw_ov_length < min_overlap:
            continue
        
        # Define internal region (excluding edges)
        _effective_edge = edge_length_for_mismatches
        if _effective_edge > _raw_ov_length // 2:
            _effective_edge = _raw_ov_length // 2
        
        _internal_start = _effective_edge
        _internal_end = _raw_ov_length - _effective_edge
        
        if _internal_start >= _internal_end:
            # Overlap too short for meaningful internal region
            # Treat entire overlap as internal
            _internal_start = 0
            _internal_end = _raw_ov_length
        
        # Count internal mismatches
        _internal_mismatches = 0
        _exceeded = False
        for i in range(_internal_start, _internal_end):
            _pos_shorter = _start_shorter + i
            _pos_longer = _start_longer + i
            if _shorter_seq[_pos_shorter] != _longer_seq[_pos_longer]:
                _internal_mismatches += 1
                if _internal_mismatches > ov_max_mismatches_allowed:
                    _exceeded = True
                    break  # Early exit
        
        if _exceeded:
            continue  # Skip this offset
        
        # Valid candidate - now extend into edges
        # Extend left edge (from internal_start toward 0)
        _extended_start = _internal_start
        for i in range(_internal_start - 1, -1, -1):
            _pos_shorter = _start_shorter + i
            _pos_longer = _start_longer + i
            if _shorter_seq[_pos_shorter] != _longer_seq[_pos_longer]:
                break  # Stop at first mismatch
            _extended_start = i
        
        # Extend right edge (from internal_end toward raw_ov_length)
        _extended_end = _internal_end
        for i in range(_internal_end, _raw_ov_length):
            _pos_shorter = _start_shorter + i
            _pos_longer = _start_longer + i
            if _shorter_seq[_pos_shorter] != _longer_seq[_pos_longer]:
                break  # Stop at first mismatch
            _extended_end = i + 1
        
        _extended_length = _extended_end - _extended_start
        
        # Count edge mismatches (bases that were trimmed)
        _left_edge_mismatches = _extended_start  # Bases trimmed from left
        _right_edge_mismatches = _raw_ov_length - _extended_end  # Bases trimmed from right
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
            #_best_offset = _offset
            _best_start_shorter = _start_shorter + _extended_start
            _best_start_longer = _start_longer + _extended_start
            _best_raw_ov_length = _raw_ov_length
            _found_valid = True
    
    # Return results
    if not _found_valid:
        return (False, MergeMethodStatus.NUMBA_OV_FAILED_TOO_MANY_MISMATCH, 0, 0, 0, 0)
    
    # Determine if edge trimming occurred (edge mismatches present)
    _has_edge_mismatches = (_best_extended_length < _best_raw_ov_length)
    
    # Convert back to r1/r2_rc coordinates and determine appropriate status
    if _r1_is_longer:
        _start_r1 = _best_start_longer
        _start_r2_rc = _best_start_shorter
        if _has_edge_mismatches:
            _merge_method = MergeMethodStatus.NUMBA_OV_SUCCESS_WITH_EDGE_MISMATCHES_R1_EQ_LONGER
        else:
            _merge_method = MergeMethodStatus.NUMBA_OV_SUCCESS_R1_EQ_LONGER
    else:
        _start_r1 = _best_start_shorter
        _start_r2_rc = _best_start_longer
        if _has_edge_mismatches:
            _merge_method = MergeMethodStatus.NUMBA_OV_SUCCESS_WITH_EDGE_MISMATCHES_R2_RC_LONGER
        else:
            _merge_method = MergeMethodStatus.NUMBA_OV_SUCCESS_R2_RC_LONGER
    
    return (True, _merge_method, _start_r1, _start_r2_rc, _best_extended_length, _best_total_mismatches)
