import numpy as np
from numba import njit
from typing import List, Dict, Any, Tuple
import logging
from aln_class import AlignmentResult
from codon_analysis_enum import CodonAnalysisStatus

logger = logging.getLogger(__name__)


# Constants for result array columns
# 0-63 (include 63) for 64 codons
WT_TOTAL_COL = 64  # After all 64 codons
MUT_TOTAL_COL = 65
FRONT_INCOMPLETE_COL = 66
END_INCOMPLETE_COL = 67


def nucleotide_to_int(nucleotide):
    """
    Convert a nucleotide to an integer according to the following mapping:
    Empty/None -> 0, A -> 1, C -> 2, T -> 3, G -> 4, N -> 5, X -> 6, E -> 7, invalid -> 8.

    
    Parameters:
    -----------
    nucleotide : str or np.int8
        A single nucleotide as a string or its ASCII value as np.int8
        
    Returns:
    --------
    int
        The integer representation of the nucleotide
    """
    # Handle empty/None inputs
    if nucleotide is None or nucleotide == '':
        return 0
    
    # Handle more than one character
    if isinstance(nucleotide, str) and len(nucleotide) > 1:
        raise ValueError("Input must be a single nucleotide or its ASCII value")
    
    # Handle string inputs directly without dictionary
    if isinstance(nucleotide, str):
        if nucleotide == 'A' or nucleotide == 'a':
            return 1
        elif nucleotide == 'C' or nucleotide == 'c':
            return 2
        elif nucleotide == 'T' or nucleotide == 't':
            return 3
        elif nucleotide == 'G' or nucleotide == 'g':
            return 4
        elif nucleotide == 'N' or nucleotide == 'n':
            return 5
        elif nucleotide == 'X' or nucleotide == 'x':
            return 6
        elif nucleotide == 'E' or nucleotide == 'e':
            return 7
        else:
            return 8
    
    # Handle np.int8 inputs (ASCII values)
    elif isinstance(nucleotide, (np.int8, int)):
        try:
            char = chr(int(nucleotide))
            if char == 'A' or char == 'a':
                return 1
            elif char == 'C' or char == 'c':
                return 2
            elif char == 'T' or char == 't':
                return 3
            elif char == 'G' or char == 'g':
                return 4
            elif char == 'N' or char == 'n':
                return 5
            elif char == 'X' or char == 'x':
                return 6
            elif char == 'E' or char == 'e':
                return 7
            else:
                return 8
        except (ValueError, OverflowError):
            return 8
    
    return 0  # Default for any other input


def int_to_nucleotide(nucleotide_int):
    """
    Convert an integer to its corresponding nucleotide character.
    
    Parameters:
    -----------
    nucleotide_int : int
        An integer representing a nucleotide (1-7)
        
    Returns:
    --------
    str
        The corresponding nucleotide character
    """
    if nucleotide_int == 1:
        return 'A'
    elif nucleotide_int == 2:
        return 'C'
    elif nucleotide_int == 3:
        return 'T'
    elif nucleotide_int == 4:
        return 'G'
    elif nucleotide_int == 5:
        return 'N'
    elif nucleotide_int == 6:
        return 'X'
    elif nucleotide_int == 7:
        return 'E'
    
    return '?'  # Default for any other input


# python function.
def codon_ints_to_decimal(n1, n2, n3) -> np.int16:
    """
    Convert a 3-nucleotide codon (already in decimal number representation).
    Each nucleotide is converted to a digit according to the mapping:
    A -> 1, C -> 2, T -> 3, G -> 4, N -> 5, X -> 6, E -> 7, invalid -> 0.
    3xxx values indicate incomplete codon at the front. 
    4xxx values indicate incomplete codon at the end. 
    7xxx values indicate complete empty codon.
    8xxx values indicate strange cases like 'EAE': truncation at both side.

    5xxx values indicate this codon contains N. This is being overridden by 3,4,7,8xxx values.
        This 5xxx is solely used to flag the Ns in the template (not at the edge (the3,4,7,8 cases)). The query should exclude the Ns.

    The 100, 10, 1's place still hold the codons. (including E=7).

    When using, remember to use error catching.
    
    Parameters:
    -----------
    codon_str : str
        A string containing exactly 3 nucleotides
        
    Returns:
    --------
    np.int16
        Decimal representation of the codon as np.int16
    
    Examples:
    ---------
    >>> codon_to_decimal("ACT")
    123  # A=1, C=2, T=3 -> 123 in base 10
    """

    _flag_incomplete = 0

    
    # Ensure all values are valid (0-6)
    if any(n < 0 or n > 7 for n in [n1, n2, n3]):
        raise ValueError("Invalid nucleotide in codon")
    
    # If contains N,
    if any(n == 5 for n in [n1, n2, n3]):
        _flag_incomplete = 5

    if n1 == 7:
        # Front incomplete codon
        _flag_incomplete = 3
        if n2 != 7:
            if n3 == 7:
                # strange cases ExE
                _flag_incomplete = 6
        elif n2 == 7 and n3 == 7:
            # empty codon
            _flag_incomplete = 7
    elif n3 == 7:
        # End incomplete codon
        _flag_incomplete = 4


    # Calculate decimal value (base 10)
    decimal_value = (n1 * 100) + (n2 * 10) + n3 + 1000 * _flag_incomplete
    
    return np.int16(decimal_value)

def codon_str_to_decimal(codon_str: str) -> np.ndarray:
    """
    Convert a 3-nucleotide codon string to an integer representation.
    Each nucleotide is converted to a digit according to the mapping:
    A -> 1, C -> 2, T -> 3, G -> 4, N -> 5, X -> 6, E -> 7, invalid -> 0.
    
    Parameters:
    -----------
    codon_str : str
        A string containing exactly 3 nucleotides
        
    Returns:
    --------
    np.int16
        Integer representation of the codon as np.int16
    
    Examples:
    ---------
    >>> codon_str_to_int("ACT")
    123
    """

    if not isinstance(codon_str, str) or len(codon_str) != 3:
        raise ValueError("Input must be a string containing exactly 3 nucleotides")
    
    n1 = nucleotide_to_int(codon_str[0])
    n2 = nucleotide_to_int(codon_str[1])
    n3 = nucleotide_to_int(codon_str[2])

    return codon_ints_to_decimal(n1, n2, n3)
    

@njit
def decimal_is_pure_atcg(codon_decimal: np.int16) -> bool:
    """
    Check if a decimal codon representation contains only A, C, T, G.
    A pure ATCG codon will have values in the range 111 to 444.
    
    Parameters:
    -----------
    codon_decimal : np.int16
        Decimal representation of a codon from codon_to_decimal
        
    Returns:
    --------
    bool
        True if the codon is pure ATCG, False otherwise
    """
    return 111 <= codon_decimal <= 444

@njit
def decimal_where_incomplete(codon_decimal: np.int16) -> int:
    """
    Check if a decimal codon representation is incomplete.
    Returns the thousands place value:
    0 for complete, 3 for front incomplete, 4 for end incomplete, 
     5 for containing 'N'...
    Parameters:
    -----------
    codon_decimal : np.int16
        Decimal representation of a codon from codon_to_decimal
        
    Returns:
    --------
    int
        0: complete, 3: front incomplete, 4: end incomplete, 5: contains 'N',
    """
    if 111 <= codon_decimal <= 444:
        return 0
    elif codon_decimal > 9000 or codon_decimal < 111:
        # never generaged this case.
        return -1
    else:
        return codon_decimal // 1000

def decimal_to_3nt_string(codon_decimal: np.int16) -> str:
    """
    Convert a decimal codon representation to a string of nucleotides.
    Maps nucleotides (1=A, 2=C, 3=T, 4=G, 5 .....) to their respective characters.
    
    Parameters:
    -----------
    codon_decimal : np.int16
        Decimal representation of a codon from codon_to_decimal
        
    Returns:
    --------
    str
        String representation of the codon
    """
    # _flag_incomplete = np.int8(0)

    if not isinstance(codon_decimal, np.int16) and not isinstance(codon_decimal, int) and not isinstance(codon_decimal, np.int_):
        raise ValueError("Input must be a np.int16 or int or np.int_ codon decimal value")
    if codon_decimal < 0 or codon_decimal > 999:
        raise ValueError("Codon decimal value must be between 0 and 999")
    # Extract individual nucleotide values
    n1 = codon_decimal // 100
    n2 = (codon_decimal // 10) % 10
    n3 = codon_decimal % 10
    
    # Map to nucleotide characters
    return f"{int_to_nucleotide(n1)}{int_to_nucleotide(n2)}{int_to_nucleotide(n3)}"

def decimal_array_to_string(codon_decimal_array: np.ndarray) -> str:
    """
    Convert an array of decimal codon representations to a list of strings.
    Faithfully convert the decimal values to their respective nucleotide strings.
    Can tolerate A -> 1, C -> 2, T -> 3, G -> 4, N -> 5, X -> 6, E -> 7.

    Parameters:
    -----------
    codon_decimal_array : np.ndarray
        Array of decimal codon representations
                
    Returns:
    --------
    str
        List of string representations of the codons
    """
    if not isinstance(codon_decimal_array, np.ndarray):
        raise ValueError("Input must be a np.ndarray of codon decimal values")
    
    output_string = ""

    # Loop through the array and 
    # first remove the 1xxx the codon flag. Then convert to string.
    for i in range(len(codon_decimal_array)):
        current_codon_decimal = codon_decimal_array[i]
        if current_codon_decimal > 9000 or current_codon_decimal < 111:
            raise ValueError("Invalid codon decimal value: > 9000 or < 111")
        elif current_codon_decimal > 1000:
            # remove the flag.
            current_codon_decimal = codon_decimal_array[i] % 1000
        current_3nt_string = decimal_to_3nt_string(current_codon_decimal)

        output_string += current_3nt_string

    return output_string
    
    


    


@njit
def decimal_to_column_index(codon_decimal: np.int16) -> np.int16:
    """
    Convert a decimal codon representation to a column index (0-63).
    Maps nucleotides (1=A, 2=C, 3=T, 4=G) to column indices.
    Must only contain 1,2,3,4 at 100, 10, 1's place.
    
    Parameters:
    -----------
    codon_decimal : np.int16
        Decimal representation of a codon from codon_to_decimal
        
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
    return np.int16(n1_base4 * 16 + n2_base4 * 4 + n3_base4)



# python function.
def generate_template_codon_array(template_seq: str, 
                                  start_codon_A_loc: int
                                  ) -> Tuple[np.ndarray, int, bool, bool]:
    """
    Generate a 1D array of decimal-encoded codons from the template sequence.
    Will cover the entire sequence.
    The codon frame will be determined by the first nucleotide.

    Parameters:
    -----------
    template_seq : str
        Template DNA sequence
    start_codon_A_loc : int
        Location of the start codon (0-indexed)
    stop_codon_loc : int
        Location of the stop codon (0-indexed)
        
    Returns:
    --------
    Tuple[np.ndarray, int, bool, bool]
        - 1D array of decimal-encoded codons
        - Number of codons (length of the array). including the incomplete codons (set to 0).
        - Boolean indicating if the start codon is truncated
        - Boolean indicating if the end codon is truncated
    """
    # Validate input
    if not isinstance(template_seq, str):
        raise ValueError("Template sequence must be a string")
    if len(template_seq) <= 0:
        raise ValueError("Template sequence must be longer than 0.")
    if start_codon_A_loc < 0 or start_codon_A_loc >= len(template_seq):
        raise ValueError("Frame of first nucleotide must be within the sequence length")
    
    # get the frame: i.e. the start of the first codon nucleotide.
    # if frame is 0, then the first codon is #0.
    # if frame is 1, then the first codon is #1.
    # if frame is 2, then the first codon is #2.
    _frame = start_codon_A_loc % 3

    # + 2 to make sure the last codon is included.
    # if _frame == 0:
    #     _num_codons = len(template_seq  + 2) // 3 
    # elif _frame == 1:  +3-1 is for the first codon.
    #     _num_codons = (len(template_seq) + 3 - 1 + 2) // 3
    # elif _frame == 2:  +3-2 is for the first codon.
    #     _num_codons = (len(template_seq) + 3 - 2 + 2) // 3

    _num_codons = (len(template_seq) + (3 - _frame)  % 3 + 2) // 3
    
    # Initialize result array
    template_codon_array = np.zeros(_num_codons, dtype=np.int16)
    _is_front_truncated = (_frame != 0)
    _is_end_truncated = ((len(template_seq) + (3 - _frame)  % 3) % 3) != 0
    # Fill the array with codon values
    for i in range(_num_codons):
        # (_frame + 2) // 3 part: if there is a front incomplete codon, then the first codon is moved to negative value.
        # if _frame == 0: no shift. if _frame == 1: (1+2)//3=1. if _frame == 2: (2+2)//3=1. the last two cases need to shift left 3nt
        cur_codon_start_nt = _frame + (i * 3) - (_frame + 2) // 3 *3
        
        # Now cur_codon_start_tmpl and cur_codon_start_query are both at the correct frame.
        # Check if cur_codon_start_query is within bounds
        cur_codon_nt0_idx = cur_codon_start_nt
        cur_codon_nt1_idx = cur_codon_start_nt + 1
        cur_codon_nt2_idx = cur_codon_start_nt + 2
        # Empty/None -> 0, A -> 1, C -> 2, T -> 3, G -> 4, N -> 5, X -> 6, E -> 7, invalid -> 8.
        cur_codon_nt0_nt_int = nucleotide_to_int(template_seq[cur_codon_nt0_idx]) if 0 <= cur_codon_nt0_idx < len(template_seq) else 7
        cur_codon_nt1_nt_int = nucleotide_to_int(template_seq[cur_codon_nt1_idx]) if 0 <= cur_codon_nt1_idx < len(template_seq) else 7
        cur_codon_nt2_nt_int = nucleotide_to_int(template_seq[cur_codon_nt2_idx]) if 0 <= cur_codon_nt2_idx < len(template_seq) else 7

        template_codon_array[i] = codon_ints_to_decimal(cur_codon_nt0_nt_int, cur_codon_nt1_nt_int, cur_codon_nt2_nt_int)

        # # If we're within template bounds
        # if codon_start + 2 < len(template_seq) and codon_start >= 0:
        #     codon = template_seq[codon_start:codon_start + 3]
        #     template_codon_array[i] = codon_str_to_decimal(codon)
        # else:
        #     if codon_start < 0:
        #         # If the codon is out of bounds at the start, set to 0
        #         template_codon_array[i] = 0
        #         _is_front_truncated = True
        #     else:
        #         # If the codon is out of bounds at the end, set to 0
        #         template_codon_array[i] = 0
        #         _is_end_truncated = True
    
    return template_codon_array, _num_codons, _is_front_truncated, _is_end_truncated

def generate_query_codon_array(
    alignment_results: List[AlignmentResult], 
    input_query_codon_array: np.ndarray,
    input_status_array: np.ndarray,
    # template_seq: str,
    start_codon_loc: int, 
    # stop_codon_loc: int,
    omit_query_with_n: bool = True
) -> np.ndarray:
    """
    Generate a 2D array from query sequences in the alignment results.
    Covers the entire template sequence.
    Use the AlignmentResult.target_start and query_start to determine the codon frame.
    Use the AlignmentResult.target_start and target_end to determine the alignment region.
    
    Parameters:
    -----------
    alignment_results : List[AlignmentResult]
        List of AlignmentResult objects containing alignment information

    
    Updates:
    --------
    input_query_codon_array : np.ndarray
        2D array of queries (rows = queries, cols = codon positions)
        Now it will be filled with the query codon values.

    input_status_array :
        1D array of status codes for each query

    np.ndarray (np.int16)
        Status array indicating the status of each alignment

    Returns:
    --------
    run status : int. 0 is success.
    """
    # Template frame: #0,1,2
    _frame_template = start_codon_loc % 3
    _num_template_codons = input_query_codon_array.shape[1]



    # Calculate parameters
    # coding_region_length = stop_codon_loc + 3 - start_codon_loc
    # template_array_length = (coding_region_length + 2) // 3
    
    # Initialize arrays
    # input_status_array = np.zeros(len(alignment_results), dtype=np.int16)
    
    # Process each alignment result
    for i, cur_aln in enumerate(alignment_results):
        # Skip empty alignments
        if not hasattr(cur_aln, 'aligned_query') or not cur_aln.aligned_query or \
           not hasattr(cur_aln, 'target_start') or cur_aln.target_start is None:
            input_status_array[i] = np.int16(CodonAnalysisStatus.SKIPPED_EMPTY_ALIGNMENT.value)
            continue
        
        # Skip alignments with N
        if omit_query_with_n and ('N' in cur_aln.aligned_query):
            input_status_array[i] = np.int16(CodonAnalysisStatus.SKIPPED_CONTAINS_N.value)
            continue
        # Skip alignments with invalid characters
        if '\uFFFD' in cur_aln.aligned_query:
            input_status_array[i] = np.int16(CodonAnalysisStatus.SKIPPED_INVALID_CHAR.value)
            continue

        if cur_aln.query_end - cur_aln.query_start != cur_aln.target_end - cur_aln.target_start:
            input_status_array[i] = np.int16(CodonAnalysisStatus.SKIPPED_ALN_LEN_UNMATCHED.value)
            continue
        
        # Mark as processed
        input_status_array[i] = np.int16(CodonAnalysisStatus.ENTERED_CODON_ANALYSIS_CORE_NUMPY.value)
        
        # Extract alignment parameters

        merged_query = cur_aln.merged_sequence
        query_offset = cur_aln.query_start - cur_aln.target_start


        # query frame: still a value of 0,1,2. Still relative to the template.
        cur_frame_query = (_frame_template + query_offset % 3) % 3
        


        # Process each codon position
        for cur_codon_idx in range(_num_template_codons):
            cur_codon_start_tmpl_idx = _frame_template + (cur_codon_idx * 3) - (_frame_template + 2) // 3 * 3
            cur_codon_start_query = cur_codon_start_tmpl_idx + query_offset
            
            # Now cur_codon_start_tmpl and cur_codon_start_query are both at the correct frame.
            # Add a fast pass for the empty ones.
            # Use - 2 for the right boundary to ensure we included the last codon in the extreme case: 2nt front incomplete+2nt end incomplete.
            if cur_codon_start_query < -3 or cur_codon_start_query -2 > len(merged_query):
                input_query_codon_array[i, cur_codon_idx] = 7777
            else:            
                # This code below still handles all the situations including the fast pass.
                # Check if cur_codon_start_query is within bounds
                cur_codon_nt0_idx = cur_codon_start_query
                cur_codon_nt1_idx = cur_codon_start_query + 1
                cur_codon_nt2_idx = cur_codon_start_query + 2
                # Empty/None -> 0, A -> 1, C -> 2, T -> 3, G -> 4, N -> 5, X -> 6, E -> 7, invalid -> 8.
                cur_codon_nt0_nt_int = nucleotide_to_int(merged_query[cur_codon_nt0_idx]) if cur_aln.query_start <= cur_codon_nt0_idx < cur_aln.query_end else 7
                cur_codon_nt1_nt_int = nucleotide_to_int(merged_query[cur_codon_nt1_idx]) if cur_aln.query_start <= cur_codon_nt1_idx < cur_aln.query_end else 7
                cur_codon_nt2_nt_int = nucleotide_to_int(merged_query[cur_codon_nt2_idx]) if cur_aln.query_start <= cur_codon_nt2_idx < cur_aln.query_end else 7
                # DEBUG
                if cur_aln.query_end <= cur_codon_nt2_idx:
                    pass
                # END DEBUG
                # The edge logic are handled in the codon_ints_to_decimal function.
                input_query_codon_array[i, cur_codon_idx] = codon_ints_to_decimal(cur_codon_nt0_nt_int, cur_codon_nt1_nt_int, cur_codon_nt2_nt_int)

    
    return 0 # code for success.


@njit
def batch_codon_anl_logic(
    query_array: np.ndarray,
    template_array: np.ndarray,
    result_array: np.ndarray,
    status_array: np.ndarray,
    max_n_mut_codon: int = 1  # for usual DMS of single aa substitution, use 1.
) -> np.ndarray:
    """
    Core numba-accelerated function for batch codon analysis (Count stage in documentation).
    The query_array are flagged in the status_array regarding things like contain N, empty alignment, etc.
    
    Parameters:
    -----------
    query_array : np.ndarray
        2D array of queries (rows = queries, cols = codon positions)
    template_array : np.ndarray
        1D array of template codon values
    result_array : np.ndarray
        2D array for results (rows = codon positions, cols = codon counts + stats)
    status_array : np.ndarray
        1D array of status codes for each query
    max_n_mut_codon : int, optional
        Maximum number of mutations allowed per codon (default: 1)
        
    Returns:
    --------
    np.ndarray
        Updated result array with counts
    """
    # The 1st demension is the number of queries
    # The 2nd demension is the number of template codons
    num_queries, num_codons = query_array.shape

    # num_codons should be the same as template_array.
    if num_codons != template_array.shape[0]:
        raise IndexError("Number of codons in query array does not match template array")
    
    # 1st go-over: Count mutations and update status array
    for i in range(num_queries):
        _current_query_mutation_count = 0
        # Skip if alignment was marked to be skipped
        if status_array[i] < np.int16(CodonAnalysisStatus.ENTERED_CODON_ANALYSIS_CORE_LARGER_THAN.value):
            continue
        # Process each codon position
        for j in range(num_codons):
            query_codon = query_array[i, j]
            template_codon = template_array[j]
            
            # Check unexpected un-filled codon
            if query_codon == 0:
                raise ValueError("Query codon is initial 0. Should be 7777 if it's empty.")
            
            # Skip empty codons (unset positions)
            elif query_codon == 7777:
                continue
            # Check for incomplete codons (those with 'E')
            _where_incomplete = decimal_where_incomplete(query_codon)

            if _where_incomplete == 0:  # is complete codon.
                # Skip invalid nucleotides.
                if decimal_is_pure_atcg(query_codon):

                    # Process complete codons
                    # Convert nucleotide values to column indices
                    codon_col = decimal_to_column_index(query_codon)
                    
                    # Determine if it's a match or mismatch. Tolerate the 5xxx (containing N) cases for the template.
                    if query_codon != template_codon and template_codon // 1000 != 5:
                        # Wild-type match
                        _current_query_mutation_count += 1

        # Judge if the alignment contains only one mutation.
        if _current_query_mutation_count > max_n_mut_codon:
            # Mark as having multiple mutations
            status_array[i] = np.int16(CodonAnalysisStatus.SKIPPED_TOO_MANY_MISMATCHES_CODON_NUMPY.value)
        elif _current_query_mutation_count > 0:
        # Set as processed.
            # Mark as having one mutation
            status_array[i] = np.int16(CodonAnalysisStatus.PROCESSED_NUMPY_METHOD_WITH_MISMATCH_CODON.value)
        elif _current_query_mutation_count == 0:
            # Mark as having no mutations
            status_array[i] = np.int16(CodonAnalysisStatus.PROCESSED_NUMPY_METHOD_NO_MISMATCH_CODON.value)
            

    # 2nd go-over: Process each query
    for i in range(num_queries):
        # Skip if alignment was marked to be skipped
        # Note the difference in status check here.
        if status_array[i] < np.int16(CodonAnalysisStatus.EXCLUDED_BY_CODON_ANALYSIS_CORE_IF_SMALLER_THAN.value):
            continue
        # Process each codon position
        for j in range(num_codons):
            query_codon = query_array[i, j]
            template_codon = template_array[j]
            
            # Check unexpected un-filled codon
            if query_codon == 0:
                raise ValueError("Query codon is initial 0. Should be 7777 if it's empty.")
            
            # Skip empty codons (unset positions)
            elif query_codon == 7777:
                continue

            # Check for incomplete codons (those with 'E')
            _where_incomplete = decimal_where_incomplete(query_codon)

            if _where_incomplete == 0:  # is complete codon.
                # Skip invalid nucleotides.
                if decimal_is_pure_atcg(query_codon):

                    # Process complete codons
                    # Convert nucleotide values to column indices
                    codon_col = decimal_to_column_index(query_codon)
                    
                    # Determine if it's a match or mismatch
                    if query_codon == template_codon:
                        # Wild-type match
                        result_array[j, WT_TOTAL_COL] += 1
                    else:
                        # Mutation
                        result_array[j, MUT_TOTAL_COL] += 1
                    
                    # Update count for the specific codon
                    result_array[j, codon_col] += 1

            elif _where_incomplete == 3:  # Front incomplete codon
                result_array[j, FRONT_INCOMPLETE_COL] += 1
                
            elif _where_incomplete == 4:  # End incomplete codon
                result_array[j, END_INCOMPLETE_COL] += 1
            
            
            
    return result_array

def batch_analyze_alignments_numpy(
    alignment_results: List[AlignmentResult],
    template_seq: str,
    start_codon_loc: int,
    stop_codon_loc: int,
    omit_query_with_n: bool = True
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Main batch function for analyzing codon mutations in alignments.
    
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
        - Result array with codon counts and statistics. It's a 2D array with shape (num_codons in entire template, 68).
        - Dictionary with alignment statistics
    """
    # Validate and adjust stop_codon_loc if needed
    if (stop_codon_loc - start_codon_loc) % 3 != 0:
        stop_codon_loc = start_codon_loc + (stop_codon_loc - start_codon_loc) // 3 * 3
    
    
    # Generate template codon array. 
    # The length includes the entire template sequence. including the incomplete codons.
    template_array, num_codons, is_front_truncated, is_end_truncated= generate_template_codon_array(template_seq, start_codon_loc)
    
    # Initialize result (counts) array (64 codons + 4 stats columns). 
    # Each item is the count of the mutation from 1st dimension to the 2nd dimension.
    batch_result_counts_array = np.zeros((num_codons, 68), dtype=np.int32)
    
    # Pre-allocate the query array. Each item is a codon. 
    # 1st demension is the number of queries. 2nd demension is the number of template codons.
    # prefill with 0. The generate_query_codon_array() will fill in the E-related values if out of bounds.
    query_array = np.full((len(alignment_results), num_codons), 0, dtype=np.int16)
    # Pre-allocate the status array. Each item is a status code.
    status_array = np.zeros(len(alignment_results), dtype=np.int16)
    # Generate query array and status array
    _function_run_status = generate_query_codon_array(alignment_results, query_array, status_array, start_codon_loc=start_codon_loc, omit_query_with_n=omit_query_with_n)
    
    # Run the core analysis logic
    batch_result_counts_array = batch_codon_anl_logic(query_array, template_array, batch_result_counts_array, status_array)
    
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
    
    # Process statistics and update AlignmentResult objects
    for i, aln_result in enumerate(alignment_results):
        aln_result.codon_anl_status = CodonAnalysisStatus(status_array[i].item())
        if aln_result.codon_anl_status == CodonAnalysisStatus.SKIPPED_EMPTY_ALIGNMENT:
            stats["empty_alignments"] += 1
        elif aln_result.codon_anl_status == CodonAnalysisStatus.SKIPPED_CONTAINS_N:
            stats["alignments_with_n"] += 1
        elif aln_result.codon_anl_status == CodonAnalysisStatus.SKIPPED_INVALID_CHAR:
            stats["alignments_with_invalid_char"] += 1
        elif aln_result.codon_anl_status == CodonAnalysisStatus.SKIPPED_ALN_LEN_UNMATCHED:
            stats["alignments_with_unmatched_lengths"] += 1
        elif aln_result.codon_anl_status == CodonAnalysisStatus.PROCESSED_NUMPY_METHOD:
            stats["total_processed"] += 1

        if aln_result.query_end < start_codon_loc:
            stats["alignments_end_before_cds"] += 1
        elif aln_result.query_start > stop_codon_loc:
            stats["alignments_start_after_cds"] += 1
             
            # # Check if alignment had mutations
            # if hasattr(aln_result, 'is_perfect_match') and aln_result.is_perfect_match:
            #     aln_result.codon_anl_status = CodonAnalysisStatus.PROCESSED_PERFECT_MATCH
            #     stats["perfect_matches"] += 1
            # else:
            #     stats["matched_length_with_mutations"] += 1
    
    # Convert result array to final format matching the original code
    # structured_result_array = convert_result_array_to_structured(
    #     batch_result_counts_array, template_seq, start_codon_loc, stop_codon_loc)
    
    return batch_result_counts_array, stats
###############
# WORK IN PROGRESS
# the conditions of whether provided start_codon_loc and stop_codon_loc 
# are not yet implemented into the function.
def convert_result_array_to_structured(
    result_array: np.ndarray,
    template_seq: str,
    start_codon_loc: int, # This is the primary start_codon_loc for the analysis frame.
    cover_full_template: bool = True,
    stop_codon_loc: int = -1 # If provided, defines the end of the region of interest.
) -> np.ndarray:
    """
    Convert the numerical result array to a structured array matching the format
    used by analyze_alignments_cpu().
    
    The result_array is assumed to be generated based on the full template sequence,
    framed by the provided start_codon_loc. This function then selects and formats
    the data for the specified region (either full template or a sub-region defined
    by start_codon_loc and stop_codon_loc when cover_full_template is False or stop_codon_loc is set).

    Parameters:
    -----------
    result_array : np.ndarray
        2D array with codon counts and statistics, typically from batch_analyze_alignments_numpy.
        Its rows correspond to codons covering the full template, framed by start_codon_loc.
    template_seq : str
        Template DNA sequence.
    start_codon_loc : int
        Location of the start codon (0-indexed) that defines the frame for result_array.
        If cover_full_template is False, this also defines the start of the output region.
    cover_full_template : bool, optional
        If True and stop_codon_loc is -1, the output covers the entire template sequence,
        including incomplete codons at edges, based on the frame of start_codon_loc.
        If False, the output starts at start_codon_loc (or the region defined by
        start_codon_loc and stop_codon_loc if stop_codon_loc is provided).
    stop_codon_loc : int, optional
        Location of the start of the stop codon (0-indexed). If not -1, this defines
        the end of the region for the output structured array. The region includes codons
        up to and including the one starting at stop_codon_loc.
        
    Returns:
    --------
    np.ndarray
        Structured array with the same data format as analyze_alignments_cpu().
    """
    # Generate all possible ATCG codons for dtype and mapping
    nucleotides = ['A', 'T', 'C', 'G']
    # This order must match the column order in result_array (0-63)
    codons = [n1 + n2 + n3 for n1 in nucleotides for n2 in nucleotides for n3 in nucleotides] 
    
    dtype = [
        ("codon_location", int), 
        ("ori_seq", "U3"),
        ("wt_count", int), 
        ("mut_total_count", int)
    ]
    for codon in codons:
        dtype.append((codon, int))
    dtype.extend([("trunc_codon_front", int), ("trunc_codon_end", int)])

    # Determine the nucleotide start positions of codons to be included in the output structured array
    output_codon_nt_starts: List[int] = []

    if stop_codon_loc == -1:
        if cover_full_template:
            # Case 1: Output covers the entire template, framed by start_codon_loc.
            _frame = start_codon_loc % 3
            num_codon_blocks_in_full_template = (len(template_seq) + (3 - _frame) % 3 + 2) // 3
            
            # Determine the number of codon blocks to consider based on result_array or calculation
            num_codon_blocks_to_consider = num_codon_blocks_in_full_template
            if result_array.size > 0 and result_array.shape[0] != num_codon_blocks_in_full_template:
                logger.warning(
                    f"convert_result_array_to_structured: result_array rows ({result_array.shape[0]}) "
                    f"mismatch expected full template codon blocks ({num_codon_blocks_in_full_template}) "
                    f"for start_codon_loc {start_codon_loc} and template length {len(template_seq)}. "
                    f"Using min(result_array.shape[0], calculated_blocks) for iteration if result_array is smaller, "
                    f"or calculated_blocks if result_array is larger (might lead to empty trailing rows in output)."
                )
                # If result_array is smaller, we can only populate up to its length.
                # If result_array is larger (unexpected), we still define output based on template.
                # This logic aims to define output_codon_nt_starts based on the template,
                # and later map data from result_array where available.
                # So, num_codon_blocks_to_consider should be num_codon_blocks_in_full_template.
                # The warning highlights a potential discrepancy.

            for i in range(num_codon_blocks_in_full_template): # Iterate based on template calculation
                nt_start = _frame + (i * 3) - ((_frame + 2) // 3) * 3
                output_codon_nt_starts.append(nt_start)
        else:
            # Case 2: Output starts at start_codon_loc (parameter) and extends to template end.
            current_pos = start_codon_loc
            while current_pos < len(template_seq):
                output_codon_nt_starts.append(current_pos)
                current_pos += 3
    else:
        # Case 3: Output is for a specific region [start_codon_loc, stop_codon_loc]
        # The start_codon_loc parameter is the start of this specific region.
        output_codon_nt_starts = list(range(start_codon_loc, stop_codon_loc + 3, 3))

    num_output_rows = len(output_codon_nt_starts)
    stats_mutation_array = np.zeros(num_output_rows, dtype=dtype)

    if num_output_rows == 0:
        return stats_mutation_array

    stats_mutation_array["codon_location"] = output_codon_nt_starts
    


    ori_seqs_list = []
    for loc in output_codon_nt_starts:
        if 0 <= loc < len(template_seq):
            seq = template_seq[loc : loc+3] # Slicing handles ends correctly (e.g., "AT" from "ATGAT" if loc is 3)
        else:
            # The last codon is incomplete. leave it there.
            # Here we handle the loc < 0 case. 
            #_frame ==1: pad 2 'E's. _frame ==2: pad 1 'E'. to the front
            # _frame == 0: pad 0 'E's.
            if start_codon_loc % 3 == 1:
                seq = "EE" + template_seq[0:loc+3]
            elif start_codon_loc % 3 == 2:
                seq = "E" + template_seq[0:loc+3]



        ori_seqs_list.append(seq)
    stats_mutation_array["ori_seq"] = ori_seqs_list # NumPy handles conversion to U3, padding/truncating

    # Map from result_array to structured array - need to handle potential size mismatch
    result_rows = min(result_array.shape[0], num_output_rows)
    
    # Copy data from result_array to structured array (only for available rows)
    stats_mutation_array["wt_count"][:result_rows] = result_array[:result_rows, WT_TOTAL_COL]
    stats_mutation_array["mut_total_count"][:result_rows] = result_array[:result_rows, MUT_TOTAL_COL]
    stats_mutation_array["trunc_codon_front"][:result_rows] = result_array[:result_rows, FRONT_INCOMPLETE_COL]
    stats_mutation_array["trunc_codon_end"][:result_rows] = result_array[:result_rows, END_INCOMPLETE_COL]
    
    # Copy individual codon counts
    for idx, codon in enumerate(codons):
        stats_mutation_array[codon][:result_rows] = result_array[:result_rows, decimal_to_column_index(codon_str_to_decimal(codon))]
    
    # Log a warning if the arrays have different sizes
    if result_array.shape[0] != num_output_rows:
        logger.warning(
            f"Result array shape ({result_array.shape[0]}) doesn't match expected number of codons ({num_output_rows}). "
            f"This might lead to incomplete results."
        )
    return stats_mutation_array





# if __name__ == "__main__":
#     # Test cases
#     print(nucleotide_to_int('A'))  # Should return 1
#     print(nucleotide_to_int('C'))  # Should return 2
#     print(nucleotide_to_int('T'))  # Should return 3
#     print(nucleotide_to_int('G'))  # Should return 4
#     print(nucleotide_to_int('N'))  # Should return 5
#     print(nucleotide_to_int('X'))  # Should return 6
#     print(nucleotide_to_int('Z'))  # Should return 0 (invalid nucleotide)
    
#     print(codon_str_to_decimal("ACT"))  # Should return 123
#     print(codon_str_to_decimal("GAT"))  # Should return 413
#     print(codon_str_to_decimal("NNN"))  # Should return 55
#     # print(codon_to_decimal("AGCT"))  # Should raise ValueError
#     # print(codon_to_decimal("zxy"))  # Should raise ValueError

#     # Import required modules
#     from aln_class import AlignmentResult
#     from codon_analysis_enum import CodonAnalysisStatus
#     import logging
    
#     # Set up logging
#     logging.basicConfig(level=logging.INFO)
    
#     # Create sample data
#     template_seq = "ATGGCGTACTGATCGTGA"  # Example sequence with ATG start codon
#     start_codon_loc = 0                  # ATG start
#     stop_codon_loc = 15                  # TGA stop
    
#     # Create sample alignment results
#     aln_results = []
    
#     # Perfect match
#     aln1 = AlignmentResult(read_pair_id = "read1")
#     aln1.read_pair_id = "read1"
#     aln1.target_start = 0
#     aln1.target_end = 18
#     aln1.aligned_query = "ATGGCGTACTGATCGTGA"
#     aln1.is_perfect_match = True
#     aln_results.append(aln1)
    
#     # With mutation
#     aln2 = AlignmentResult(read_pair_id = "read2")
#     aln2.read_pair_id = "read2"
#     aln2.target_start = 0
#     aln2.target_end = 18
#     aln2.aligned_query = "ATGGCGTACTGATTGTGA"  # C->T mutation in 4th codon
#     aln2.is_perfect_match = False
#     aln_results.append(aln2)
    
#     # Partial alignment
#     aln3 = AlignmentResult(read_pair_id = "read3")
#     aln3.read_pair_id = "read3"
#     aln3.target_start = 3
#     aln3.target_end = 15
#     aln3.aligned_query = "GCGTACTGATC"
#     aln3.is_perfect_match = True
#     aln_results.append(aln3)
    
#     # Run analysis
#     result_array, stats = batch_analyze_alignments(
#         aln_results, template_seq, start_codon_loc, stop_codon_loc)
    
#     # Print results
#     print("Analysis Statistics:")
#     for key, value in stats.items():
#         print(f"  {key}: {value}")
    
#     print("\nCodon Results:")
#     for i in range(len(result_array)):
#         codon = result_array[i]["ori_seq"]
#         wt_count = result_array[i]["wt_count"]
#         mut_count = result_array[i]["mut_total_count"]
#         print(f"  Codon {i+1} ({codon}): WT={wt_count}, Mut={mut_count}")