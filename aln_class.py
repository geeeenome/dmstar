import logging
from typing import List, Tuple, Union, Optional, Dict
from dataclasses import dataclass
from enum import IntEnum

logger = logging.getLogger(__name__)


# --- Define a common return type for core single alignment functions ---
AlnDetail = Tuple[
    Optional[int], # score
    Optional[int], # query_start (ungapped)
    Optional[int], # query_end (ungapped) (exclusive)
    Optional[int], # target_start (ungapped)
    Optional[int], # target_end (ungapped) (exclusive)
    Optional[bool],# is_perfect_match
    Optional[str], # aligned_query (gapped)
    Optional[str], # aligned_target (gapped)
    Optional[str]  # cigar_string
]

class AlignmentStatus(IntEnum):
    """Enum to track alignment success or failure reasons"""
    NOT_ATTEMPTED = 0
    MISSING_SEQUENCE = 11
    ALIGNMENT_FAILED = 12
    BELOW_THRESHOLD = 13

    # failure cases for outside aligners.
    PROCESSING_MAPPY_INITIAL = 20  # Used when entered mappy alignment initialization.
    PROCESSING_MAPPY_FOUND_PRIMARY = 21  # Used when mappy alignment found primary alignment.
    PROCESSING_MAPPY_NO_PRIMARY = 22  # Used when mappy alignment did not
    FAILED_MAPPY_NO_ALIGNMENT = 24  # Used when mappy alignment fails to find any alignment.
    FAILED_MAPPY_BAD_DIRECTION = 25  # Used when mappy alignment doesn't generate 1 or -1 as alignment directon.
    FAILED_MAPPY_LENGTH_TOO_SHORT = 26  # Used when mappy alignment fails because the length of the read is too short.

    # minimap2 CLI counterparts (mirror mappy codes +10)
    PROCESSING_MINIMAP_INITIAL = 30  # Used when entered minimap2 CLI alignment initialization.
    PROCESSING_MINIMAP_FOUND_PRIMARY = 31  # Used when minimap2 CLI found primary alignment.
    PROCESSING_MINIMAP_NO_PRIMARY = 32  # Used when minimap2 CLI did not find a primary alignment.
    FAILED_MINIMAP_NO_ALIGNMENT = 34  # Used when minimap2 CLI alignment fails to find any alignment.
    FAILED_MINIMAP_BAD_DIRECTION = 35  # Used when minimap2 CLI doesn't generate 1 or -1 as alignment direction.
    FAILED_MINIMAP_LENGTH_TOO_SHORT = 36  # Used when minimap2 CLI alignment fails because the read is too short.

    FAILED_SW_NUMBA_CPU_NO_ALIGNMENT = 40  # Used when numba CPU SW alignment fails to find any alignment.
    FAILED_SW_NUMBA_CPU_BAD_DIRECTION = 41  # Used when numba CPU SW alignment doesn't generate 1 or -1 as alignment directon.
    FAILED_SW_NUMBA_CPU_LENGTH_TOO_SHORT = 42  # Used when numba CPU SW alignment fails because the length of the read is too short.

    FAILED_SW_NUMBA_GPU_NO_ALIGNMENT = 50  # Used when numba GPU SW alignment fails to find any alignment.
    FAILED_SW_NUMBA_GPU_BAD_DIRECTION = 51  # Used when numba GPU SW alignment doesn't generate 1 or -1 as alignment directon.
    FAILED_SW_NUMBA_GPU_LENGTH_TOO_SHORT = 52  # Used when numba GPU SW alignment fails because the length of the

    # AllGPU pipeline status codes (gpu_minimap alignment in fused pipeline)
    PROCESSING_ALLGPU_MINIMAP_INITIAL = 60
    PROCESSING_ALLGPU_MINIMAP_FOUND_PRIMARY = 61
    PROCESSING_ALLGPU_MINIMAP_NO_PRIMARY = 62
    FAILED_ALLGPU_MINIMAP_NO_ALIGNMENT = 64
    FAILED_ALLGPU_MINIMAP_BAD_DIRECTION = 65
    FAILED_ALLGPU_MINIMAP_LENGTH_TOO_SHORT = 66
    FAILED_ALLGPU_MINIMAP_MERGE_FAILED = 67  # Alignment skipped because merge stage failed.

    # Biopython PairwiseAligner (experimental)
    FAILED_BIOPYTHON_NO_SEQUENCE = 71
    FAILED_BIOPYTHON_NO_ALIGNMENT = 72
    FAILED_BIOPYTHON_LENGTH_TOO_SHORT = 73

    FAILURE_OTHER = 77  # Generic failure code for other reasons.

    SUCCESS_CASES_IF_HIGHER = 80  # Used when you want to check if the alignment is successful because all
                            # the codes for failure are below this number.    
    SUCCESS = 81
    SUCCESS_MAPPY_PERFECT_MATCH = 83  # Used when mappy alignment is successful and is a perfect match.
    SUCCESS_MAPPY_FOUND_PRIMARY = 84  # Used when mappy alignment is successful and found a primary alignment.
    SUCCESS_MAPPY_NO_PRIMARY = 85  # Used when mappy alignment is successful but did not find a primary alignment.
    SUCCESS_MAPPY_FAKE_PERFECT = 86

    # success cases for minimap2 CLI aligner (mirror mappy success codes +10)
    SUCCESS_MINIMAP_PERFECT_MATCH = 93  # True perfect match for minimap2 CLI.
    SUCCESS_MINIMAP_FOUND_PRIMARY = 94  # minimap2 CLI found primary alignment.
    SUCCESS_MINIMAP_NO_PRIMARY = 95     # minimap2 CLI no primary found but considered success.
    SUCCESS_MINIMAP_FAKE_PERFECT = 96   # NM=0 but extended comparison shows mismatch for minimap2 CLI.

    # AllGPU pipeline status codes (gpu_minimap alignment in fused pipeline)
    SUCCESS_ALLGPU_MINIMAP_PERFECT_MATCH = 103
    SUCCESS_ALLGPU_MINIMAP_FOUND_PRIMARY = 104
    SUCCESS_ALLGPU_MINIMAP_NO_PRIMARY = 105
    SUCCESS_ALLGPU_MINIMAP_FAKE_PERFECT = 106

    # Biopython PairwiseAligner (experimental)
    SUCCESS_BIOPYTHON = 108

    DIRECT_READ_SAM = 110  # Used when reads are loaded directly from a SAM file.
    DIRECT_READ_FASTQ = 115  # Used when reads are loaded directly without alignment. (paired fastq)

    # Add more status codes as needed


@dataclass
class AlignmentResult:
    """Stores the result of merging and aligning a read pair."""
    read_pair_id: str
    alignment_status: int = AlignmentStatus.NOT_ATTEMPTED
    merged_sequence: Optional[str] = None   #Note: This is the ALIGNED direction but full length of the query.
    merged_len: Optional[int] = 0
    alignment_score: Optional[int] = None
    target_start: Optional[int] = -1 # Start position on template (0-based, ungapped)
    target_end: Optional[int] = -1   # End position on template (0-based, ungapped, exclusive)
    query_start: Optional[int] = -1 # Start position on query (0-based, ungapped)
    query_end: Optional[int] = -1   # End position on query (0-based, ungapped, exclusive)
    #Note on query start/end: These are the ALIGNED direction of merged_seq. 
    alignment_direction: Optional[int] = None # Direction of alignment (1=forward, -1=reverse)

    # --- FIELDS for detailed alignment ---
    is_perfect_match: bool = False # Flag for optimization
    aligned_query: Optional[str] = None # Query sequence with gaps ('-') AT THE CORRECT DIRECTION.
    aligned_target: Optional[str] = None # Target sequence with gaps ('-')
    cigar: Optional[str] = None # Alternative: Store CIGAR string

    # --- Store codon analysis (Counting) results temporarily ---
    codon_anl_status: Optional[int] = None # Status of codon analysis (Counting stage). See IntEnum.
    codon_anl_incomplete_codons: Optional[int] = None # 0: no. 10: at the front. 1: at the end. 11: both ends.

    # def to_tsv_row(self) -> str:
    #     """Formats the result as a tab-separated string for output (basic info)."""
    #     # Excludes detailed alignment strings and codon observations for brevity
    #     fields = [
    #         self.read_pair_id,
    #         self.status,
    #         self.merged_sequence if self.merged_sequence else "NA",
    #         self.merged_len if self.merged_len is not None else 0,
    #         self.alignment_score if self.alignment_score is not None else "NA",
    #         self.target_start if self.target_start is not None else -1,
    #         self.target_end if self.target_end is not None else -1,
    #         self.query_start if self.query_start is not None else -1,
    #         self.query_end if self.query_end is not None else -1,
    #         self.is_perfect_match
    #     ]
    #     return "\t".join(map(str, fields))

    # @staticmethod
    # def get_tsv_header() -> str:
    #     """Returns the header row for the basic TSV output file."""
    #     return "\t".join([
    #         "ReadPairID", "Status", "MergedSequence", "MergedLength",
    #         "AlignmentScore", "TargetStart", "TargetEnd",
    #         "QueryStart", "QueryEnd", "IsPerfectMatch"
    #     ])


