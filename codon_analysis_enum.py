from enum import IntEnum


# Define status codes for codon analysis results (Count stage in documentation)
class CodonAnalysisStatus(IntEnum):
    """Status codes indicating the outcome of codon analysis (Count stage in documentation) for an alignment."""
    UNKNOWN = 0                         # Default/initial state
    SKIPPED_EMPTY_ALIGNMENT = 1         # Alignment was empty or missing coordinates
    SKIPPED_CONTAINS_N = 2              # Alignment query contained 'N' and omit_query_with_n was True
    SKIPPED_INVALID_CHAR = 3            # Alignment query contained invalid characters (e.g., \uFFFD)
    SKIPPED_ENDS_BEFORE_CDS = 4         # Alignment ended before the start codon location
    SKIPPED_STARTS_AFTER_CDS = 5        # Alignment started after the stop codon location
    SKIPPED_CONTAINS_INDELS = 6         # Alignment contained insertions or deletions
    SKIPPED_ALN_LEN_UNMATCHED = 7       # Aligned query length did not match the template length
    SKIPPED_INVALID_ARGUMENTS = 8        # Invalid arguments provided to the analysis function
    # the skips after entering the codon analysis function (Count stage in documentation).
    ENTERED_CODON_ANALYSIS_CORE_LARGER_THAN = 20
    SKIPPED_TOO_MANY_MISMATCHES_X3 = 21    # Alignment had too many mismatches (> aa limit x3) and was skipped
    SKIPPED_TOO_MANY_MISMATCHES_CODON = 22    # Alignment had too many mismatches and was skipped
    SKIPPED_WRONG_START_END_INDEX = 23  # Alignment start or end index was invalid (e.g., out of bounds)
    SKIPPED_NO_CODON_COVERED_AFTER_CODON_TRIMS = 24  # after finding partial codon(s) at the end(s) of the alignment, no codon was covered.
    SKIPPED_INVALID_QUERY_CODON = 25  # Alignment query contained an invalid codon (e.g., 'N' or \uFFFD)
    SKIPPED_INTERNAL_ERROR_OOB_STATS = 26  # Internal error: out of bounds for the stats array
    
    SKIPPED_TOO_MANY_MISMATCHES_CODON_NUMPY = 33    # Alignment had too many mismatches and was skipped (numpy method)
    SKIPPED_TOO_MANY_MISMATCHES_CODON_NUMPY_PARA = 38    # Alignment had too many mismatches and was skipped (numpy parallel method)
    SKIPPED_TOO_MANY_MISMATCHES_CODON_GPU = 43    # Alignment had too many mismatches and was skipped (GPU method)
    SKIPPED_TOO_MANY_MISMATCHES_CODON_ALLGPU = 44

    EXCLUDED_BY_CODON_ANALYSIS_CORE_IF_SMALLER_THAN = 50  # used in numpy and GPU methods.

    ENTERED_CODON_ANALYSIS_CORE_NUMPY = 61
    ENTERED_CODON_ANALYSIS_CORE_GPU = 72 
    ENTERED_CODON_ANALYSIS_CORE_ALLGPU = 73

    #success codes > 200
    PROCESSED_SUCCESSFULLY_CODE_LARGER_THAN = 200
    PROCESSED_PERFECT_MATCH = 201         # Alignment was a perfect match and processed
    #success mismatch codes for prototype
    PROCESSED_SUCCESSFULLY_WITH_MISMATCHES_LARGER_THAN = 500    # Alignment had minimum level of mismatches and was processed
    PROCESSED_MISMATCH_NO_INDELS_CIGAR = 512    # Alignment had mismatches (no indels) and was processed using CIGAR string
    PROCESSED_MISMATCH_NO_INDELS_CIGAR_SEQCOMP = 513    # Alignment had mismatches (no indels) and failed CIGAR processing, fall back to sequence comparison
    PROCESSED_MISMATCH_NO_INDELS_SEQCOMP = 514    # Alignment had mismatches (no indels) and was processed using sequence comparison
    
    PROCESSED_NUMPY_METHOD = 601    # Alignment was processed using the numpy method
    PROCESSED_NUMPY_METHOD_WITH_MISMATCH_CODON = 602    # Alignment was processed using the numpy method with one mismatch per codon
    PROCESSED_NUMPY_METHOD_NO_MISMATCH_CODON = 603    # Alignment was processed using the numpy method with one mismatch per codon, falling back to sequence comparison

    PROCESSED_NUMPY_PARA_METHOD = 611    # Alignment was processed using the numpy parallel method
    PROCESSED_NUMPY_PARA_METHOD_WITH_MISMATCH_CODON = 612    # Alignment was processed using the numpy parallel method with 0 < mismatch <= allowed mismatch per codon
    PROCESSED_NUMPY_PARA_METHOD_NO_MISMATCH_CODON = 613    # Alignment was processed using the numpy parallel method with no mismatch

    PROCESSED_GPU_METHOD = 701    # Alignment was processed using the GPU method
    PROCESSED_GPU_METHOD_WITH_MISMATCH_CODON = 702    # Alignment was processed using the GPU method with 0 < mismatch <= allowed mismatch per codon
    PROCESSED_GPU_METHOD_NO_MISMATCH_CODON = 703   # Alignment was processed using the GPU method with no mismatch

    # AllGPU fused pipeline status codes
    PROCESSED_ALLGPU_METHOD = 801
    PROCESSED_ALLGPU_METHOD_WITH_MISMATCH_CODON = 802
    PROCESSED_ALLGPU_METHOD_NO_MISMATCH_CODON = 803


# ---------------------------------------------------------------------------
#  Convenience sets for categorising codon analysis outcomes (Count stage in documentation)
# ---------------------------------------------------------------------------

# Status codes that indicate a perfect match (no mismatched codons)
PERFECT_MATCH_STATUSES = frozenset({
    CodonAnalysisStatus.PROCESSED_PERFECT_MATCH,
    CodonAnalysisStatus.PROCESSED_NUMPY_METHOD_NO_MISMATCH_CODON,
    CodonAnalysisStatus.PROCESSED_NUMPY_PARA_METHOD_NO_MISMATCH_CODON,
    CodonAnalysisStatus.PROCESSED_GPU_METHOD_NO_MISMATCH_CODON,
    CodonAnalysisStatus.PROCESSED_ALLGPU_METHOD_NO_MISMATCH_CODON,
})

# Status codes that indicate successful processing with mismatches
WITH_MISMATCH_STATUSES = frozenset({
    CodonAnalysisStatus.PROCESSED_MISMATCH_NO_INDELS_CIGAR,
    CodonAnalysisStatus.PROCESSED_MISMATCH_NO_INDELS_CIGAR_SEQCOMP,
    CodonAnalysisStatus.PROCESSED_MISMATCH_NO_INDELS_SEQCOMP,
    CodonAnalysisStatus.PROCESSED_NUMPY_METHOD_WITH_MISMATCH_CODON,
    CodonAnalysisStatus.PROCESSED_NUMPY_PARA_METHOD_WITH_MISMATCH_CODON,
    CodonAnalysisStatus.PROCESSED_GPU_METHOD_WITH_MISMATCH_CODON,
    CodonAnalysisStatus.PROCESSED_ALLGPU_METHOD_WITH_MISMATCH_CODON,
})
