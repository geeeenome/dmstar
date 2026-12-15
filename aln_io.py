# IO utility functions for AlignmentResult object.
from typing import Iterator, Optional, List
import os  # Import os for file operations
import gzip
from Bio.SeqRecord import SeqRecord # Import SeqRecord for template info
from Bio import SeqIO, Align
from Bio.Align import Alignment
from aln_class import AlignmentResult, AlnDetail, AlignmentStatus
from pe_numba_utils import reverse_complement

import logging
import re # Import regex for CIGAR parsing if needed

# Get the logger from the namespace (or create a new default one).
logger = logging.getLogger(__name__)

def safe_parse_alignments_from_sam(sam_file_path: str) -> Iterator[Alignment]:
    """Wrapper that generates an iterator of Biopython parsed sam file,
    skips corrupted alignment entries in a BioPython alignment iterator."""
    
    if sam_file_path.endswith(".gz"):
        open_func = gzip.open
        mode = "rt"
    else:
        open_func = open
        mode = "r"

    with open_func(sam_file_path, mode, encoding='utf-8', errors='replace') as aln_in_opened_file:
        alignment_iterator = Align.parse(aln_in_opened_file, "sam")
        corrupted_count = 0
        while True:
            try:
                yield next(alignment_iterator)
            except ValueError as e:
                corrupted_count += 1
                # if corrupted_count % 100 == 0:
                logger.warning(f"Skipped {corrupted_count} corrupted alignment entries. Latest error: ValueError {str(e)}")
                continue
            except UnicodeDecodeError as e:
                corrupted_count += 1
                # if corrupted_count % 100 == 0:
                logger.warning(f"Skipped {corrupted_count} corrupted alignment entries. Latest error: UnicodeDecodeError {str(e)}")
                continue
            except StopIteration:
                logger.warning(f"Total corrupted alignment entries skipped: {corrupted_count}")
                break
            except Exception as e:
                logger.error(f"Unexpected error: {str(e)}")
                raise

# function to convert a BioPython Alignment object to AlignmentResult object.
def convert_biopython_alignment_to_result(alignment: Alignment) -> Optional[AlignmentResult]:
    """
    Converts a Bio.Align.Alignment object (typically from parsing a SAM file)
    into an AlignmentResult dataclass object.

    Args:
        alignment: A Bio.Align.Alignment object.

    Returns:
        An AlignmentResult object populated with data from the input alignment,
        or None if essential information is missing or conversion fails.
    """
    if not isinstance(alignment, Alignment) or len(alignment) < 2:
        logger.warning("Invalid input: Not a valid Biopython Alignment object with at least two sequences.")
        return None

    try:
        # --- Extract Core Information ---
        # In BioPython SAM parser: sequences[0] = target, sequences[1] = query
        query_record = alignment.sequences[1]
        target_record = alignment.sequences[0]

        read_pair_id = f"{query_record.id}:sam"
        query_seq_str = str(query_record.seq)

        # --- Extract Alignment Details ---
        # coordinates is a 2D numpy array: shape (2, N)
        # coordinates[0] = target positions, coordinates[1] = query positions
        coords = alignment.coordinates
        target_start = int(coords[0][0])
        target_end = int(coords[0][-1])
        query_start_raw = int(coords[1][0])
        query_end_raw = int(coords[1][-1])

        # Determine strand: if query coords are decreasing, it's reverse strand
        if query_start_raw > query_end_raw:
            alignment_direction = -1
            query_start = query_end_raw
            query_end = query_start_raw
            # For reverse strand, the actual aligned sequence is the RC of the original
            merged_sequence = reverse_complement(query_seq_str)
        else:
            alignment_direction = 1
            query_start = query_start_raw
            query_end = query_end_raw
            merged_sequence = query_seq_str

        merged_len = len(query_seq_str)

        # Score: BioPython parses AS tag into score
        alignment_score = alignment.score

        # Gapped aligned sequences — use the aligned portion
        # alignment[1] gives the query row of the alignment (may have gaps)
        aligned_query = str(alignment[1])
        # alignment[0] gives the target row — but target may be undefined in SAM
        # Use the aligned_query length for target span
        aligned_target = None  # Target seq not reliably available from SAM

        # CIGAR string — extract from SAM format output
        try:
            sam_fields = alignment.format("sam").split("\t")
            cigar = sam_fields[5] if len(sam_fields) > 5 and sam_fields[5] != '*' else None
        except Exception:
            cigar = None

        # --- Determine Perfect Match ---
        # Only all-= CIGAR guarantees no mismatches. All-M means "alignment match"
        # which may contain substitutions, so we conservatively mark it False.
        # This is safe because is_perfect_match=False just means the read goes
        # through the normal codon counting path (which handles it faithfully).
        is_perfect_match = False
        if cigar:
            if re.fullmatch(r"(\d+=)+", cigar):
                is_perfect_match = True

        # --- Create AlignmentResult ---
        result = AlignmentResult(
            read_pair_id=read_pair_id,
            alignment_status=AlignmentStatus.DIRECT_READ_SAM,
            merged_sequence=merged_sequence,
            merged_len=merged_len,
            alignment_score=alignment_score,
            target_start=target_start,
            target_end=target_end,
            query_start=query_start,
            query_end=query_end,
            alignment_direction=alignment_direction,
            is_perfect_match=is_perfect_match,
            aligned_query=aligned_query,
            aligned_target=aligned_target,
            cigar=cigar,
        )
        return result

    except IndexError:
         logger.error(f"Error converting alignment: Could not access expected sequences (query/target). Alignment data: {alignment}")
         return None
    except AttributeError as e:
         logger.error(f"Error converting alignment: Missing expected attribute ({e}). Alignment data: {alignment}")
         return None
    except Exception as e:
        logger.error(f"Unexpected error converting Biopython alignment to AlignmentResult: {e}", exc_info=True)
        return None


def write_alns_to_sam(
    alignment_results: List[AlignmentResult],
    output_sam_path: str,
    template_record: SeqRecord,
    append: bool = True,
    program_name: str = "dms-all-in-one", # Example
    program_version: str = "0.1.0" # Example version
):
    """
    Writes a list of AlignmentResult objects to a SAM file.

    Args:
        alignment_results: List of AlignmentResult objects to write.
        output_sam_path: Path to the output SAM file.
        template_record: The Bio.SeqRecord object for the template/reference sequence.
        append: If True, append to the file. If False, overwrite and write header.
        program_name: Name of the program generating the SAM file.
        program_version: Version of the program.
    """
    is_gzip = output_sam_path.endswith(".gz")
    if is_gzip:
        _mode = 'at' if append else 'wt'
        open_func = gzip.open
    else:
        _mode = 'a' if append else 'w'
        open_func = open

    _write_header = not append or not os.path.exists(output_sam_path) or os.path.getsize(output_sam_path) == 0
    _written_count = 0
    _skipped_count = 0

    try:
        with open_func(output_sam_path, _mode, encoding='utf-8') as f:
            # --- Write Header (if necessary) ---
            if _write_header:
                # Basic SAM Header
                f.write(f"@HD\tVN:1.6\tSO:unsorted\n") # SO:coordinate or SO:queryname might be better if sorted later
                # Sequence Dictionary (@SQ) - Essential for many tools
                f.write(f"@SQ\tSN:{template_record.id}\tLN:{len(template_record.seq)}\n")
                # Program Information (@PG) - Good practice
                f.write(f"@PG\tID:{program_name}\tPN:{program_name}\tVN:{program_version}\tCL:\"-\"\n") # CL (command line) can be added if available
                logger.info(f"Writing SAM header to {output_sam_path}")

            # --- Write Alignment Records ---
            for aln in alignment_results:
                # Skip results that didn't align successfully or lack essential info
                if aln.alignment_status < AlignmentStatus.SUCCESS_CASES_IF_HIGHER or \
                   aln.target_start is None or aln.merged_sequence is None:
                    logger.debug(f"Skipping SAM output for {aln.read_pair_id} due to status {aln.alignment_status.name} or missing info.")
                    _skipped_count += 1
                    continue

                # 1. QNAME: Query template NAME
                # SAM spec requires QNAME to not contain spaces or tabs.
                # Strip anything after the first space (Illumina comment field).
                qname = aln.read_pair_id.split()[0] if aln.read_pair_id else '*'

                # 2. FLAG: Bitwise FLAG
                flag = 0
                if aln.alignment_direction == -1:
                    flag |= 0x10 # SEQ being reverse complemented

                # Add other flags if applicable (e.g., 0x1 for paired, 0x40/0x80 for first/second segment)
                # For merged reads treated as single-end, 0 or 16 is usually sufficient.

                # 3. RNAME: Reference sequence NAME
                rname = template_record.id

                # 4. POS: 1-based leftmost mapping POSition
                pos = aln.target_start + 1 # SAM is 1-based

                # 5. MAPQ: MAPping Quality
                mapq = 60 # Placeholder value, common for high confidence unique alignments

                # 6. CIGAR: Will be regenerated below after SEQ is determined
                # (see "6b. Regenerate CIGAR" after SEQ assignment)


                # 7. RNEXT: Ref. name of the mate/next read
                rnext = '*' # No mate for merged reads

                # 8. PNEXT: Position of the mate/next read
                pnext = 0

                # 9. TLEN: observed Template LENgth
                tlen = 0 # Typically 0 for single-end or unknown

                # 10. SEQ: segment SEQuence
                # Use aligned_query (clipped to template boundaries) when available,
                # as it matches the alignment span indicated by POS and CIGAR.
                # Fall back to merged_sequence if aligned_query is not set.
                if aln.aligned_query:
                    seq = aln.aligned_query
                else:
                    seq = aln.merged_sequence

                # 6b. CIGAR: Preserve the original stored CIGAR when available
                # (from mappy or other aligner). Fall back to simple NM when missing.
                # For dmstar round-trip this is faithful; for external tools the
                # original CIGAR preserves indel/clip information.
                if aln.cigar:
                    cigar = aln.cigar
                else:
                    cigar = f"{len(seq)}M"

                # 11. QUAL: ASCII of Phred-scaled base QUALity+33
                # We don't store quality in AlignmentResult, use '*'
                qual = '*'

                # --- Optional Fields ---
                optional_fields = []
                # AS: Alignment score
                if aln.alignment_score is not None:
                    optional_fields.append(f"AS:i:{aln.alignment_score}")
                # NM: Edit distance (requires calculation or parsing from aligner) - skip for now
                # MD: String for mismatching positions - skip for now

                # --- Format SAM Line ---
                sam_line = "\t".join(map(str, [
                    qname, flag, rname, pos, mapq, cigar,
                    rnext, pnext, tlen, seq, qual
                ]))
                if optional_fields:
                    sam_line += "\t" + "\t".join(optional_fields)

                f.write(sam_line + "\n")
                _written_count += 1

        logger.info(f"Wrote {_written_count} alignment records to {output_sam_path}. Skipped {_skipped_count}.")

    except IOError as e:
        logger.error(f"Error writing SAM file {output_sam_path}: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error during SAM writing: {e}", exc_info=True)
        raise

def write_alns_to_blast(batch_alignment_results: List[AlignmentResult], output_blast_path: str, append: bool = False):
    """
    Writes alignment results in a BLAST-like format to a text file.

    Args:
        batch_alignment_results: A list of AlignmentResult objects for the current batch.
        output_blast_path: The path to the output BLAST-like text file.
        append: If True, appends to the file; otherwise, overwrites.
    """
    write_mode = 'a' if append else 'w'
    try:
        with open(output_blast_path, write_mode) as f:
            if not append:
                f.write("# BLAST-like alignment output\n")
                # f.write(f"# Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n") # Add timestamp

            for result in batch_alignment_results:
                f.write(f"> Read Pair ID: {result.read_pair_id}\n")
                f.write(f"Alignment: Score = {result.alignment_score}, Status = {result.alignment_status.name}\n")
                # Check if codon_anl_status exists before printing
                if hasattr(result, 'codon_anl_status') and result.codon_anl_status:
                     f.write(f"Codon Analysis Status = {result.codon_anl_status.name}\n")
                else:
                     f.write("Codon Analysis Status = NOT_ANALYZED\n") # Or some default
                f.write("\n")

                # Skip BLAST detail lines if aligned_target is not available
                # (e.g., reads imported from SAM where target seq is not stored)
                if result.aligned_target is None or result.aligned_query is None:
                    f.write(f"Query: {result.query_start} - {result.query_end} (alignment detail unavailable)\n")
                    f.write("\n" + "-"*60 + "\n\n")
                    continue

                # Calculate match indicators
                match_line = ''
                for q_char, t_char in zip(result.aligned_query, result.aligned_target):
                    if q_char == t_char:
                        match_line += '|'
                    elif q_char == '-' or t_char == '-':
                        match_line += ' '
                    else:
                        match_line += '.'

                # Format query line
                query_line = f"Query: {result.query_start:<4} {result.aligned_query} {result.query_end}\n"

                # Format match line with fixed indentation.
                match_line_formatted = f"      {' ' * 5} {match_line}\n"

                # Format subject line
                subject_line = f"Sbjct: {result.target_start:<4} {result.aligned_target} {result.target_end}\n"

                f.write(query_line)
                f.write(match_line_formatted)
                f.write(subject_line)
                f.write("\n" + "-"*60 + "\n\n")

    except IOError as e:
        # Use logging instead of print for errors
        logging.error(f"Error writing BLAST output to {output_blast_path}: {e}")
    except AttributeError as e:
        logging.error(f"Attribute error while formatting BLAST output for pair {result.read_pair_id if 'result' in locals() else 'unknown'}: {e}")
