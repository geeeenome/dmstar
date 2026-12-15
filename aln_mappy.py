import mappy as mp
from typing import List, Optional
import logging

# Import necessary classes from your project structure
from pe_io import ReadPair
from aln_class import AlignmentResult, AlnDetail, AlignmentStatus
from pe_numba_utils import reverse_complement
import os
import time

logger = logging.getLogger(__name__)

def align_batch_mappy(
    query_pair_batch: List[ReadPair],
    target_seq : str,
    target_file_path: str,
    #min_score: int = 0,  # Behavior of mappy score is strange. No use. Use requirements for length.
    min_alned_length: int = 0,  # Minimum length of the aligned query to be successful.
    output_cigar: bool = True,
    # try_both_directions: bool = True  # Not used. possibly mappy does both directions by default, but this is a placeholder.
) -> List[AlignmentResult]:
    """
    Aligns a batch of query sequences against a target file using mappy.
    
    Args:
        query_pair_batch (List[ReadPair]): List of ReadPair objects containing overlap sequences.
        target_file_path (str): Path to the target file (template fasta or mappy index file) to align against.
        min_score (int): Minimum score threshold for alignment.
        output_cigar (bool): Whether to include CIGAR strings in the alignment results.
        # try_both_directions (bool): Whether to attempt alignment in both forward and reverse directions.
        
    Returns:
        List[AlignmentResult]: List of alignment results for each query pair.
    """
    results = []
    # # Timing aligner initialization
    # function_start_time = time.time()
    # init_start_time = time.time()
    # # End TIMING
    try:
        # Check if the mappy index file exists
        if os.path.exists(f"{target_file_path}.mpidx"):
            aligner_mp = mp.Aligner(fn_idx_in=f"{target_file_path}.mpidx", preset="sr")
        else:
            aligner_mp = mp.Aligner(fn_idx_in=target_file_path, preset="sr", fn_idx_out=f"{target_file_path}.mpidx")
        
        if not aligner_mp:
            raise RuntimeError("Could not initialize mappy aligner.")
        elif aligner_mp.n_seq == 0:
            raise RuntimeError(f"No sequences found by mappy aligner in the target file: {target_file_path}")

        logger.debug(f"Mappy aligner initialized with preset 'sr' for target '{target_file_path}'.")

    except Exception as e:
        logger.error(f"Failed to initialize mappy aligner: {e}")
        # Return failure results for all pairs in the batch
        for pair in query_pair_batch:
             results.append(AlignmentResult(
                 pair_id=pair.pair_id,
                 merged_sequence=pair.overlap_sequence,
                 alignment_status=AlignmentStatus.FAILURE_OTHER,
                 error_message=f"Mappy aligner init failed: {e}"
             ))
        return results
    # #TIMING
    # # init_end_time = time.time()
    # logger.warning(f"Aligner initialization took {init_end_time - init_start_time:.4f} seconds")


    # #TIMING - DETAILED
    # timing_stats = {
    #     "total_loop": [],
    #     "mappy_map": [],
    #     "find_best_alignment": [],
    #     "result_processing": [],
    #     "failed_aln_result_creation": [],
    #     "successful_aln_result_creation": []
    # }
    # #END TIMING

    for cur_query_pair in query_pair_batch:
        # #TIMING
        # pair_start_time = time.time()
        # #END TIMING

        # Extract the query sequence from the ReadPair object
        if hasattr(cur_query_pair, 'overlap_sequence') and cur_query_pair.overlap_sequence:

            cur_query_pair.alignment_status = AlignmentStatus.NOT_ATTEMPTED
            _query_seq = cur_query_pair.overlap_sequence
            _cur_best_score = -1
            _cur_aln_pattern = None
            _cur_best_pattern = None

            # #TIMING
            # mappy_map_start_time = time.time()
            # #END TIMING

            # Perform the alignment
            # It seems it also alignes the reverse complement of the query sequence.
            _cur_all_alignments = aligner_mp.map(_query_seq, cs=output_cigar)
            
            # #TIMING
            # mappy_map_end_time = time.time()
            # timing_stats["mappy_map"].append(mappy_map_end_time - mappy_map_start_time)
            # find_best_start_time = time.time()
            # #END TIMING

            # it is a generator.
            for aln in _cur_all_alignments:
                # Check if the alignment score meets the minimum threshold
                if aln.is_primary == True:
                    _cur_aln_pattern = aln
                    cur_query_pair.alignment_status = AlignmentStatus.PROCESSING_MAPPY_FOUND_PRIMARY
                    break
                else:
                    # track the alignment score
                    if aln.mapq > _cur_best_score:
                        _cur_best_score = aln.mapq
                        _cur_best_pattern = aln
            # If no one is tagged .is_primary, then we will use the best alignment.
            if _cur_aln_pattern is None and _cur_best_pattern is not None:
                logger.debug(f"No primary alignment found for {cur_query_pair.pair_id}. Using best alignment with score {_cur_best_score}.")
                _cur_aln_pattern = _cur_best_pattern
                cur_query_pair.alignment_status = AlignmentStatus.PROCESSING_MAPPY_NO_PRIMARY
            # #TIMING
            # find_best_end_time = time.time()
            # timing_stats["find_best_alignment"].append(find_best_end_time - find_best_start_time)
            # processing_start_time = time.time()
            # #END TIMING

            if _cur_aln_pattern is None:
                cur_query_pair.alignment_status = AlignmentStatus.FAILED_MAPPY_NO_ALIGNMENT
            # elif _cur_aln_pattern.mapq < min_score:
            #     cur_query_pair.alignment_status = AlignmentStatus.BELOW_THRESHOLD
            elif _cur_aln_pattern.mlen < min_alned_length:
                cur_query_pair.alignment_status = AlignmentStatus.FAILED_MAPPY_LENGTH_TOO_SHORT
            else:
                # Successful alignment
                if cur_query_pair.alignment_status == AlignmentStatus.PROCESSING_MAPPY_FOUND_PRIMARY:
                    cur_query_pair.alignment_status = AlignmentStatus.SUCCESS_MAPPY_FOUND_PRIMARY
                elif cur_query_pair.alignment_status == AlignmentStatus.PROCESSING_MAPPY_NO_PRIMARY:
                    cur_query_pair.alignment_status = AlignmentStatus.SUCCESS_MAPPY_NO_PRIMARY
                else:
                    # This should not happen, but just in case.
                    cur_query_pair.alignment_status = AlignmentStatus.SUCCESS
            

            if cur_query_pair.alignment_status < AlignmentStatus.SUCCESS_CASES_IF_HIGHER:
                # #TIMING
                # failed_aln_creation_start = time.time()
                # #END TIMING
                logger.debug(f"Alignment failed or too short for {cur_query_pair.pair_id}.")
                _cur_aln_result = AlignmentResult(
                    read_pair_id=cur_query_pair.pair_id,
                    alignment_status=cur_query_pair.alignment_status,
                    merged_sequence=_query_seq
                    )
                # #TIMING
                # failed_aln_creation_end = time.time()
                # timing_stats["failed_aln_result_creation"].append(failed_aln_creation_end - failed_aln_creation_start)
                # #END TIMING

            
            else:
                # #TIMING
                # successful_aln_creation_start = time.time()
                # #END TIMING
                # Use alignment as anchor, extend to cover the full paired-end-
                # merged query.  Clip only at template boundaries.
                if _cur_aln_pattern.strand == 1:
                    _cur_aligned_full_query = cur_query_pair.overlap_sequence
                elif _cur_aln_pattern.strand == -1:
                    _cur_aligned_full_query = reverse_complement(cur_query_pair.overlap_sequence)
                else:
                    cur_query_pair.alignment_status = AlignmentStatus.FAILED_MAPPY_BAD_DIRECTION
                    _cur_aligned_full_query = None
                    logger.error(f"Unexpected strand value {_cur_aln_pattern.strand} for read pair {cur_query_pair.pair_id}.")

                if _cur_aligned_full_query is not None:
                    _full_query_len = len(_cur_aligned_full_query)
                    # Place the full query on the template using the anchor offset.
                    # IMPORTANT: mappy q_st/q_en follow PAF convention — always on the
                    # original forward query.  For reverse-strand hits we need to convert
                    # to RC-query coordinates: rc_q_st = query_len - q_en.
                    if _cur_aln_pattern.strand == -1:
                        _q_st_on_aligned = _full_query_len - _cur_aln_pattern.q_en
                        _q_en_on_aligned = _full_query_len - _cur_aln_pattern.q_st
                    else:
                        _q_st_on_aligned = _cur_aln_pattern.q_st
                        _q_en_on_aligned = _cur_aln_pattern.q_en
                    _ext_target_start = _cur_aln_pattern.r_st - _q_st_on_aligned
                    _ext_target_end = _ext_target_start + _full_query_len

                    _new_query_start = 0
                    _new_query_end = _full_query_len
                    _new_target_start = _ext_target_start
                    _new_target_end = _ext_target_end

                    # Clip at left template boundary
                    if _new_target_start < 0:
                        _new_query_start = -_new_target_start
                        _new_target_start = 0
                    # Clip at right template boundary
                    if _new_target_end > len(target_seq):
                        _new_query_end = _full_query_len - (_new_target_end - len(target_seq))
                        _new_target_end = len(target_seq)

                    _cur_aligned_query = _cur_aligned_full_query[_new_query_start:_new_query_end]
                    _cur_aligned_target = target_seq[_new_target_start:_new_target_end]

                    # Check perfect match on the extended (full-query) region
                    _cur_aln_is_perfect_match = (_cur_aln_pattern.NM == 0)
                    if _cur_aln_is_perfect_match:
                        if _cur_aligned_query.upper() != _cur_aligned_target.upper():
                            _cur_aln_is_perfect_match = False
                            cur_query_pair.alignment_status = AlignmentStatus.SUCCESS_MAPPY_FAKE_PERFECT
                            logger.debug(f"NM=0 but extended full-query comparison shows mismatch for read pair {cur_query_pair.pair_id}.")
                        else:
                            cur_query_pair.alignment_status = AlignmentStatus.SUCCESS_MAPPY_PERFECT_MATCH

                    _cur_aln_result = AlignmentResult(
                        read_pair_id=cur_query_pair.pair_id,
                        alignment_status=cur_query_pair.alignment_status,
                        merged_sequence=_cur_aligned_full_query,
                        merged_len=len(_query_seq),
                        alignment_score=_cur_aln_pattern.mapq,
                        target_start=_new_target_start,
                        target_end=_new_target_end,
                        query_start=_new_query_start,
                        query_end=_new_query_end,
                        is_perfect_match=_cur_aln_is_perfect_match,
                        aligned_query=_cur_aligned_query,
                        aligned_target=_cur_aligned_target,
                        cigar=str(_cur_aln_pattern.cigar_str) if output_cigar else None,
                        alignment_direction=_cur_aln_pattern.strand
                    )
                else:
                    # Bad strand direction — create a minimal failed result
                    _cur_aln_result = AlignmentResult(
                        read_pair_id=cur_query_pair.pair_id,
                        alignment_status=cur_query_pair.alignment_status,
                        merged_sequence=_query_seq,
                    )
                # #TIMING
                # successful_aln_creation_end = time.time()
                # timing_stats["successful_aln_result_creation"].append(successful_aln_creation_end - successful_aln_creation_start)
                # #END TIMING
            # #TIMING
            # processing_end_time = time.time()
            # timing_stats["result_processing"].append(processing_end_time - processing_start_time)
            # #END TIMING
        else:
            # If the query sequence is not available, create a failed alignment result
            _cur_aln_result = AlignmentResult(
                alignment_status=AlignmentStatus.MISSING_SEQUENCE,
                read_pair_id=cur_query_pair.pair_id,
                merged_sequence=None,
                merged_len=0,
                alignment_score=None,
                target_start=-1,
                target_end=-1,
                query_start=-1,
                query_end=-1,
                alignment_direction=None,
                is_perfect_match=False,
                aligned_query=None,
                aligned_target=None,
                cigar=None
            )
        # #DEBUG: print the alignment result _cur_aln_result as BLAST format
        # print(f"> Read Pair ID: {_cur_aln_result.read_pair_id}\n")
        # print(f"Alignment: Score = {_cur_aln_result.alignment_score}, Status = {_cur_aln_result.alignment_status.name}\n")
        # # Check if codon_anl_status exists before printing
        # if hasattr(_cur_aln_result, 'codon_anl_status') and _cur_aln_result.codon_anl_status:
        #         print(f"Codon Analysis Status = {_cur_aln_result.codon_anl_status.name}\n")
        # else:
        #         print("Codon Analysis Status = NOT_ANALYZED\n") # Or some default
        # print("\n")
        # if _cur_aln_result.alignment_status >= AlignmentStatus.SUCCESS_CASES_IF_HIGHER:
        #     # Calculate match indicators
        #     match_line = ''
        #     for q_char, t_char in zip(_cur_aln_result.aligned_query, _cur_aln_result.aligned_target):
        #         if q_char == t_char:
        #             match_line += '|'
        #         elif q_char == '-' or t_char == '-':
        #             match_line += ' '
        #         else:
        #             match_line += '.'

        #     # Format query line
        #     query_line = f"Query: {_cur_aln_result.query_start:<4} {_cur_aln_result.aligned_query} {_cur_aln_result.query_end}\n"

        #     # Format match line with fixed indentation.
        #     match_line_formatted = f"      {' ' * 5} {match_line}\n"

        #     # Format subject line
        #     subject_line = f"Sbjct: {_cur_aln_result.target_start:<4} {_cur_aln_result.aligned_target} {_cur_aln_result.target_end}\n"

        #     print(query_line)
        #     print(match_line_formatted)
        #     print(subject_line)
        # print("\n" + "-"*60 + "\n\n")
        # --- END DEBUG ---



        results.append(_cur_aln_result)
        # #TIMING
        # pair_end_time = time.time()
        # timing_stats["total_loop"].append(pair_end_time - pair_start_time)
        # #END TIMING
        
    # #TIMING - DETAILED REPORT
    # logger.warning("--- Detailed Timing Report ---")
    # total_pairs = len(query_pair_batch)
    # for key, times in timing_stats.items():
    #     if times:
    #         total_time = sum(times)
    #         avg_time = total_time / len(times)
    #         logger.warning(f"Timing for '{key}':")
    #         logger.warning(f"  - Total time: {total_time:.4f} seconds for {len(times)} items.")
    #         logger.warning(f"  - Average time: {avg_time:.6f} seconds per item.")
    # logger.warning(f"Processed {total_pairs} pairs in this batch.")
    # logger.warning("--- End Detailed Timing Report ---")
    # #END TIMING

    return results