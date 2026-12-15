from typing import List, Tuple, Union
import re
from typing import Optional


def generate_cigar_string(aligned_query: str, aligned_target: str) -> str:
    """
    Generates a CIGAR string from aligned query and target sequences.
    Uses extended CIGAR format with '=' for match and 'X' for mismatch.
    """
    if not aligned_query or not aligned_target:
        return ""  # Return empty string if inputs are empty

    _cigar_list = []
    _current_op = None
    _count = 0

    for q_char, t_char in zip(aligned_query, aligned_target):
        if q_char == '-':
            _op = 'D'  # Deletion in query (insertion in target)
        elif t_char == '-':
            _op = 'I'  # Insertion in query (deletion in target)
        elif q_char == t_char:
            _op = '='  # Match
        else:
            _op = 'X'  # Mismatch

        if _op == _current_op:
            _count += 1
        else:
            if _current_op:
                _cigar_list.append(f"{_count}{_current_op}")
            _current_op = _op
            _count = 1

    # Add the last operation
    if _current_op:
        _cigar_list.append(f"{_count}{_current_op}")

    return ''.join(_cigar_list)


# Helper function to parse simple CIGAR strings ('=' and 'X' only)
def parse_cigar_noindel(cigar_string: str) -> Union[List[Tuple[int, str]], None]:
    """
    Parses a CIGAR string containing only '=' and 'X' operations.
    Returns a list of tuples with the length and operation type, or None if invalid.
    """
    if not cigar_string:
        return None
    # Regex to match sequences like "10=5X20=" and capture length and op
    # Ensures the entire string consists of these patterns.
    if not re.fullmatch(r"(\d+[=X])+", cigar_string):
        return None  # Contains other ops or is invalid

    return [(int(_length), _op) for _length, _op in re.findall(r"(\d+)([=X])", cigar_string)]