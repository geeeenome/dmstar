from aln_class import AlignmentStatus
from pe_enum import MergeMethodStatus
from Bio import SeqIO                       # Kept only for load_template (FASTA)
import dnaio                                # Replaces SeqRecord for read1/read2
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, List
from enum import IntEnum
import os
import time
import logging
import subprocess
import gzip
import itertools
# Get the logger from the namespace (or create a new default one).
logger = logging.getLogger(__name__)





@dataclass
class ReadPair:
    """Represents a pair of sequencing reads or a directly loaded merged read."""
    read1: Optional[dnaio.SequenceRecord] = None # Make optional to allow None when direct_read_from_pair is True
    read2: Optional[dnaio.SequenceRecord] = None # Make optional
    # Flag to indicate if reads should be accessed directly from a pre-merged source
    direct_read_from_pair: bool = False
    # Autmatoically derive a common ID if possible, assuming standard Illumina naming
    pair_id: str = field(init=False)
    # Store original sequences before trimming (Not applicable for direct_read_from_pair)
    original_read1_seq: Optional[str] = field(default=None, repr=False)
    original_read2_seq: Optional[str] = field(default=None, repr=False)
    # merge result attributes
    is_merged: bool = False
    is_tried_to_merge_but_failed: bool = False
    # merge_method: 0: failed. 1,2="sliding_window", 3="lcstr", 4=direct_read
    merge_method: Optional[int] = None
    overlap_start_r1: Optional[int] = None # Not applicable for direct_read_from_pair
    overlap_start_r2: Optional[int] = None # Not applicable for direct_read_from_pair
    overlap_length: Optional[int] = None
    overlap_sequence: Optional[str] = None  # The sequence used for downstream alignment.
    # overlap_seq_quality is now a @property # Quality scores for the overlap sequence. the max of the two reads. <-- Removed field
    # Private storage for lazy/direct quality
    _overlap_seq_quality: Optional[str] = field(default=None, init=False, repr=False)
    overlap_mismatches: Optional[int] = None # Mismatches during merge (N/A for direct)
    alignment_status: int = AlignmentStatus.NOT_ATTEMPTED
    is_r1_n_trim_attempted: bool = False # Flag to indicate if R1 N-trimming was attempted (N/A for direct)
    is_r2_n_trim_attempted: bool = False # Flag to indicate if R2 N-trimming was attempted (N/A for direct)
    mismatch_and_n_positions: Optional[List[int]] = None  # List of positions where mismatches or Ns occurred (N/A for direct)
    internal_mis_n_pass: bool = False  # Flag indicating if mismatch/N validation passed (will be checked after direct reading from merged FASTQ)
    Ns: int = 0  # Count of Ns in the merged sequence (calculated separately if needed for direct)
    # Terminal trimming status: 4-digit int encoding which terminals were trimmed.
    # Digits represent: [R1-5', R1-3', R2-5', R2-3']
    # 0 = no trimming, 1000 = R1 5' trimmed, 0010 = R2 5' trimmed, etc.
    terminal_trimming_status: int = 0

    def __post_init__(self):
        # Validate that reads are provided if direct_read_from_pair is False
        if self.direct_read_from_pair:
            # Set defaults for directly loaded reads
            self.alignment_status = AlignmentStatus.DIRECT_READ_FASTQ
            self.is_merged = True # Mark as 'merged' since it's loaded directly
            self.merge_method = MergeMethodStatus.DIRECT_READ
            # Placeholder ID, will be overwritten by the reading function
            self.pair_id = "DirectReadPlaceholder:rp"
            # Ensure read1/read2 are None if created this way initially
            if self.read1 is not None or self.read2 is not None:
                 logger.warning(f"ReadPair created with direct_read_from_pair=True but read1/read2 were provided. Setting them to None.")
                 self.read1 = None
                 self.read2 = None
        else:
            # Standard paired-end read initialization
            if (self.read1 is None or self.read2 is None):
                raise ValueError("read1 and read2 must be provided if direct_read_from_pair is False")
            # Set pair_id based on read IDs
            self._set_pair_id_from_reads()

    def _set_pair_id_from_reads(self):
        """Helper method to set pair_id from read1 and read2 IDs."""
        if not self.read1 or not self.read2:
             self.pair_id = "Error:MissingReadsForID:rp"
             return
        # Handle multiple formats:
        # 1. Traditional: 'read_name/1' and 'read_name/2'
        # 2. Simple space: 'read_name 1' and 'read_name 2'
        # 3. Illumina: 'LH00157:460:22MV5CLT4:2:1101:20753:1154 1:N:0:GNCACTTA+GNGTAGAG'
        #    where '1' in '1:N:0:' indicates read 1

        # For all formats, get the part before any space
        base_id1 = self.read1.name.split()[0]
        base_id2 = self.read2.name.split()[0]
        # Remove any trailing '/1' or '/2'
        if '/' in base_id1:
            base_id1 = base_id1.rsplit('/', 1)[0]
        if '/' in base_id2:
            base_id2 = base_id2.rsplit('/', 1)[0]
        #use the name of r1 and add a tag to the end.
        if base_id1 != base_id2:
            # Handle cases with different ID formats or raise error
            logger.info(f"ReadPair__post_init__:Read IDs may not match properly: {self.read1.name} vs {self.read2.name}")
            self.pair_id = f"{self.read1.name}:rpnamemism"  # Add a tag to the ID
        else:
            # Keep the entire read1 ID and add ":rp" suffix
            self.pair_id = f"{self.read1.name}:rp"


    def __getattribute__(self, name):
        # Prevent accessing attributes irrelevant in direct_read_from_pair mode
        if name != '_overlap_seq_quality' and name != 'overlap_seq_quality': # Allow access to quality property/storage
             try:
                  # Use super() to check the flag to avoid recursion
                  is_direct = super().__getattribute__('direct_read_from_pair')
                  if is_direct and name in (
                       'read1', 'read2', 'original_read1_seq', 'original_read2_seq',
                       'overlap_start_r1', 'overlap_start_r2', 'overlap_mismatches',
                       'is_r1_n_trim_attempted', 'is_r2_n_trim_attempted',
                       'mismatch_and_n_positions'
                  ):
                       raise AttributeError(f"Cannot access '{name}' when 'direct_read_from_pair' is True.")
             except AttributeError:
                  # This can happen during initial object creation before direct_read_from_pair is set
                  pass # Let the default behavior handle it

        # Get the default value using super() to avoid recursion
        return super().__getattribute__(name)

    @property
    def overlap_seq_quality(self) -> Optional[str]:
        """
        Lazily calculates or returns the quality string for the overlap sequence.

        If direct_read_from_pair is True, returns the quality string set directly
        (usually during loading).
        If direct_read_from_pair is False, calculates the quality based on read1/read2
        overlap on first access. The quality at each position is the maximum of the
        qualities from read1 and read2.

        Returns None if calculation is not possible (e.g., not merged, missing info)
        or if quality was not set in direct_read_from_pair mode.
        """
        # If direct read mode, return the stored value (set via setter)
        if super().__getattribute__('direct_read_from_pair'): # Use super to avoid recursion
             return self._overlap_seq_quality

        # --- Calculation logic for non-direct mode ---

        # Return cached value if already calculated
        if self._overlap_seq_quality is not None:
            return self._overlap_seq_quality

        # Check prerequisites for calculation (only in non-direct mode)
        if not self.is_merged or self.overlap_length is None or \
           self.overlap_start_r1 is None or self.overlap_start_r2 is None or \
           self.read1 is None or self.read2 is None:
            return None # Cannot calculate

        # Check if quality scores are available
        try:
            if not self.read1.qualities or not self.read2.qualities:
                raise ValueError("Missing qualities")
            q1 = [ord(c) - 33 for c in self.read1.qualities]
            q2 = [ord(c) - 33 for c in self.read2.qualities]
        except (AttributeError, ValueError):
            logger.warning(f"Missing PHRED quality scores for pair {self.pair_id}. Cannot calculate overlap quality.")
            return None # Cannot calculate without quality scores

        # Ensure overlap indices are valid
        end1 = self.overlap_start_r1 + self.overlap_length
        end2 = self.overlap_start_r2 + self.overlap_length
        if end1 > len(q1) or end2 > len(q2):
             logger.warning(f"Overlap indices out of bounds for quality scores for pair {self.pair_id}. Cannot calculate overlap quality.")
             return None # Indices out of bounds

        # Extract overlapping quality scores
        q1_overlap = q1[self.overlap_start_r1 : end1]
        q2_overlap = q2[self.overlap_start_r2 : end2]

        # Calculate max quality for each position
        max_q_scores = [max(q1_val, q2_val) for q1_val, q2_val in zip(q1_overlap, q2_overlap)]

        # Convert scores to ASCII quality string (Phred+33)
        calculated_quality = "".join([chr(q + 33) for q in max_q_scores])
        self._overlap_seq_quality = calculated_quality # Cache the result
        return calculated_quality

    @overlap_seq_quality.setter
    def overlap_seq_quality(self, value: Optional[str]):
        """
        Allows setting the overlap quality string directly, ONLY if
        direct_read_from_pair is True.
        """
        # Use super() to check the flag to avoid recursion from the property getter
        if not super().__getattribute__('direct_read_from_pair'):
            raise AttributeError("Cannot set 'overlap_seq_quality' directly when 'direct_read_from_pair' is False. It is calculated automatically.")

        if value is not None:
             if not isinstance(value, str):
                  raise TypeError("overlap_seq_quality must be a string or None.")
             # Check length consistency if overlap_sequence is already set
             current_seq = super().__getattribute__('overlap_sequence')
             if current_seq is not None and len(value) != len(current_seq):
                  raise ValueError(f"Length of provided quality string ({len(value)}) does not match "
                                   f"overlap_sequence length ({len(current_seq)}) for pair {self.pair_id}.")

        self._overlap_seq_quality = value

    def apply_terminal_trim(self, r1_5p: int = 0, r1_3p: int = 0,
                            r2_5p: int = 0, r2_3p: int = 0):
        """Trim terminal bases from read1 and/or read2 before merging.

        This modifies the underlying dnaio.SequenceRecord objects by
        slicing both sequence and quality strings.  It must be called
        **before** any merge step.  For ``direct_read_from_pair`` mode
        (pre-merged FASTQ), only R1 trimming parameters are effective
        and they trim the ``overlap_sequence`` / quality directly.

        The ``terminal_trimming_status`` field is updated as a 4-digit
        integer where each digit indicates whether a trim was applied:
          thousands = R1 5', hundreds = R1 3', tens = R2 5', ones = R2 3'.

        Args:
            r1_5p: Bases to remove from read1 5' end (left).
            r1_3p: Bases to remove from read1 3' end (right).
            r2_5p: Bases to remove from read2 5' end (left).
            r2_3p: Bases to remove from read2 3' end (right).
        """
        status = 0

        if super().__getattribute__('direct_read_from_pair'):
            # For pre-merged reads: trim overlap_sequence / quality
            seq = super().__getattribute__('overlap_sequence')
            qual = self._overlap_seq_quality
            if seq and (r1_5p > 0 or r1_3p > 0):
                end = len(seq) - r1_3p if r1_3p > 0 else len(seq)
                seq = seq[r1_5p:end]
                super().__setattr__('overlap_sequence', seq)
                if qual:
                    qual = qual[r1_5p:end]
                    self._overlap_seq_quality = qual
                if r1_5p > 0:
                    status += 1000
                if r1_3p > 0:
                    status += 100
            self.terminal_trimming_status = status
            return

        # Paired-end mode: trim read1 and read2
        r1 = super().__getattribute__('read1')
        r2 = super().__getattribute__('read2')

        if r1 is not None and (r1_5p > 0 or r1_3p > 0):
            end = len(r1.sequence) - r1_3p if r1_3p > 0 else len(r1.sequence)
            new_seq = r1.sequence[r1_5p:end]
            new_qual = r1.qualities[r1_5p:end] if r1.qualities else None
            object.__setattr__(self, 'read1',
                               dnaio.SequenceRecord(r1.name, new_seq, new_qual))
            if r1_5p > 0:
                status += 1000
            if r1_3p > 0:
                status += 100

        if r2 is not None and (r2_5p > 0 or r2_3p > 0):
            end = len(r2.sequence) - r2_3p if r2_3p > 0 else len(r2.sequence)
            new_seq = r2.sequence[r2_5p:end]
            new_qual = r2.qualities[r2_5p:end] if r2.qualities else None
            object.__setattr__(self, 'read2',
                               dnaio.SequenceRecord(r2.name, new_seq, new_qual))
            if r2_5p > 0:
                status += 10
            if r2_3p > 0:
                status += 1

        self.terminal_trimming_status = status



# Function to get FASTQ file row counts
def get_fastq_row_count(fastq_file_path):
    """
    Get the number of rows in a FASTQ file.
    First checks if a xxx.fq.gz.fqinfo file exists and validates it using file size (not modification time).
    Writes the row count and file size, modification time to a .fqinfo file.
    If validation fails, counts rows using Linux command.
    Supports both regular and gzipped (.gz) FASTQ files.
    
    Args:
        fastq_file_path (str): Path to the FASTQ file
    
    Returns:
        int: Number of rows in the FASTQ file
    """
    # Define the info file path (same name but with .fqinfo extension)
    _info_file_path = f"{fastq_file_path}.fqinfo"
    
    # Get the actual file size and modification time
    try:
        _actual_file_size = os.path.getsize(fastq_file_path)
        _actual_mod_time = os.path.getmtime(fastq_file_path)
    except FileNotFoundError:
        logger.error(f"FASTQ file not found: {fastq_file_path}")
        return 0

    # Check if info file exists
    if os.path.exists(_info_file_path):
        # Read row count and validate file attributes from info file
        try:
            with open(_info_file_path, 'r') as f:
                _content = f.read().strip()
                _rows = None
                _stored_file_size = None
                # _stored_mod_time = None

                for line in _content.split('\n'):
                    if line.startswith("Rows:"):
                        _rows = int(line.split(':')[1].strip())
                    elif line.startswith("FileSize:"):
                        _stored_file_size = int(line.split(':')[1].strip())
                    # elif line.startswith("LastModified:"):
                    #     _stored_mod_time = float(line.split(':')[1].strip())

                # Validate file size and modification time
                # if _stored_file_size == _actual_file_size and _stored_mod_time == _actual_mod_time:
                if _stored_file_size == _actual_file_size:
                    logger.info(f"Validated row count from fqinfo file: {_rows} rows in {fastq_file_path}")
                    return _rows
                else:
                    logger.warning(f"fqinfo file validation failed for {fastq_file_path}. Recomputing row count.")
        except Exception as e:
            logger.warning(f"Error reading or validating info file {_info_file_path}: {e}")
    
    # Count rows using Linux command
    logger.info(f"Counting rows in {fastq_file_path}...")
    # Check if file is gzipped
    _is_gzipped = fastq_file_path.endswith('.gz')
    
    try:
        if _is_gzipped:
            # For gzipped files, pipe zcat to wc -l without shell=True
            _zcat_proc = subprocess.Popen(
                ['zcat', fastq_file_path],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            _wc_proc = subprocess.Popen(
                ['wc', '-l'],
                stdin=_zcat_proc.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            _zcat_proc.stdout.close()
            _wc_out, _ = _wc_proc.communicate()
            if _wc_proc.returncode != 0:
                raise subprocess.CalledProcessError(_wc_proc.returncode, 'wc -l')
            _row_count = int(_wc_out.strip())
        else:
            # For regular files, use wc -l directly
            _result = subprocess.run(
                ['wc', '-l', fastq_file_path], 
                capture_output=True, text=True, check=True
            )
            _row_count = int(_result.stdout.split()[0])
        
        # Write the info to the .fqinfo file
        with open(_info_file_path, 'w') as f:
            f.write(f"Filename: {os.path.basename(fastq_file_path)}\n")
            f.write(f"Rows: {_row_count}\n")
            f.write(f"FileSize: {_actual_file_size}\n")
            f.write(f"LastModified: {_actual_mod_time}\n")
            f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Compressed: {_is_gzipped}\n")
        
        logger.info(f"Counted {_row_count} rows in {fastq_file_path}")
        return _row_count
    except subprocess.CalledProcessError as e:
        logger.error(f"Error counting rows in {fastq_file_path}: {e}")
        return 0


# --- Functions for reading ---

def read_paired_fastq(r1_path: str, r2_path: str, entry_read_error_allow_n: int = 0):
    """Generator that yields ReadPair objects from paired FASTQ files.

    Args:
        r1_path: Path to forward reads FASTQ file (.fastq or .fastq.gz)
        r2_path: Path to reverse reads FASTQ file (.fastq or .fastq.gz)
        entry_read_error_allow_n: Number of FASTQ entry read errors to tolerate.
            0 means any error stops immediately. >0 allows that many errors before stopping.

    Yields:
        ReadPair: Paired read objects with sequences from both files
                  (direct_read_from_pair=False).
    """
    # Determine if files are gzipped based on extension
    _is_gzipped_r1 = r1_path.endswith('.gz')
    _is_gzipped_r2 = r2_path.endswith('.gz')

    # Open the files with appropriate method
    _open_func_r1 = gzip.open if _is_gzipped_r1 else open
    _open_func_r2 = gzip.open if _is_gzipped_r2 else open

    # Track statistics for logging
    # dnaio.open with file2= reads both files in lockstep and handles .gz transparently
    _pair_count = 0
    _error_count = 0  # Consecutive ReadPair creation errors
    _format_error_count = 0  # Total FASTQ entry read / format errors from dnaio
    _format_errors_log = []  # Collect format error details for end-of-run report

    with dnaio.open(r1_path, file2=r2_path) as reader:
        _reader_iter = iter(reader)
        while True:
            # --- Catch dnaio entry-level read errors (e.g. FastqFormatError) ---
            try:
                _rec1, _rec2 = next(_reader_iter)
            except StopIteration:
                break
            except Exception as e:
                _format_error_count += 1
                _err_msg = f"FASTQ entry read error near pair #{_pair_count + 1}: {e}"
                logger.error(_err_msg)
                _format_errors_log.append(_err_msg)
                if entry_read_error_allow_n > 0 and _format_error_count <= entry_read_error_allow_n:
                    logger.warning(f"Entry read error {_format_error_count}/{entry_read_error_allow_n} tolerated. Attempting to continue...")
                    continue
                else:
                    logger.error(f"Entry read error limit exceeded ({_format_error_count} errors, allowed: {entry_read_error_allow_n}). Stopping.")
                    raise RuntimeError(
                        f"FASTQ entry read failed: {e}. Total format errors: {_format_error_count}."
                    ) from e

            _pair_count += 1

            if _error_count >= 2:
                logger.error(f"Consecutive errors reached threshold (2). Stopping due to potential data issues.")
                raise RuntimeError(f"ReadPair creation failed after {_error_count} consecutive errors.")

            try:
                yield ReadPair(read1=_rec1, read2=_rec2)
                _error_count = 0
            except ValueError as e:
                logger.error(f"Error creating ReadPair for pair #{_pair_count}: {e}. Skipping.")
                _error_count += 1
                continue
            except Exception as e:
                logger.error(f"Unexpected error at pair #{_pair_count}: {e}. Skipping.")
                _error_count += 1
                continue

            if _pair_count % 100000 == 0:
                logger.info(f"Processed {_pair_count} read pairs. Errors: {_error_count}")

    logger.info(f"Finished reading {_pair_count} read pairs from {r1_path} and {r2_path}.")
    logger.info(f"Successfully processed {_pair_count-_error_count} pairs. {_error_count} ReadPair errors occurred.")
    if _format_error_count > 0:
        logger.warning(f"FASTQ entry read errors encountered: {_format_error_count} total.")
        for _err in _format_errors_log:
            logger.warning(f"  - {_err}")


def _load_file_list(list_path: str) -> list:
    """Read a text file containing one FASTQ file path per line.

    Blank lines and lines starting with '#' are skipped.

    Added in v0.15.0
    Updated in v0.15.1.
    
    Args:
        list_path: Path to a .txt or .fqlist file.

    Returns:
        List of file paths (strings).

    Raises:
        ValueError: If the file extension is not .txt or .fqlist.
        FileNotFoundError: If the list file does not exist.
    """
    ext = os.path.splitext(list_path)[1].lower()
    if ext not in ('.txt', '.fqlist'):
        raise ValueError(
            f"File list must be .txt or .fqlist (got '{ext}'): {list_path}"
        )
    if not os.path.isfile(list_path):
        raise FileNotFoundError(f"File list not found: {list_path}")

    paths = []
    with open(list_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            paths.append(line)
    return paths


def read_paired_fastq_multi(
    r1_list_path: str,
    r2_list_path: str,
    entry_read_error_allow_n: int = 0,
):
    """Generator that yields ReadPair objects from multiple paired R1/R2 FASTQ files.

    This is the multi-file counterpart of ``read_paired_fastq()``. Instead of
    a single R1 and a single R2 path, it accepts text file lists that enumerate
    multiple R1 and R2 FASTQ paths (one per line).  The files are read
    sequentially in the listed order; the yielded ReadPair stream is seamless
    across file boundaries — downstream code (batching, overlap, alignment)
    works identically to the single-file path.

    Before reading, the function validates that:
      1. Every listed file exists.
      2. Each R1–R2 pair has matching row counts (via ``.fqinfo`` cache files
         previously created by ``get_fastq_row_count()``).

    Added in v0.15.0

    Architecture:
        For each (r1, r2) pair, ``dnaio.open(r1, file2=r2)`` is opened in
        sequence.  Records are yielded one by one, so memory usage is the same
        as the single-file path regardless of how many files are listed.

    Args:
        r1_list_path: Path to a .txt/.csv/.tsv file listing R1 FASTQ paths.
        r2_list_path: Path to a .txt/.csv/.tsv file listing R2 FASTQ paths.
        entry_read_error_allow_n: Number of FASTQ entry read errors to
            tolerate per file pair (passed through to dnaio iteration).

    Yields:
        ReadPair: Paired read objects (``direct_read_from_pair=False``), in
        the order the files are listed.

    Raises:
        ValueError: If file lists have different lengths, or a pair has
            mismatching row counts.
        FileNotFoundError: If any listed FASTQ file does not exist.
    """
    r1_files = _load_file_list(r1_list_path)
    r2_files = _load_file_list(r2_list_path)

    if len(r1_files) != len(r2_files):
        raise ValueError(
            f"R1 list has {len(r1_files)} entries but R2 list has "
            f"{len(r2_files)} entries. They must match."
        )
    if not r1_files:
        raise ValueError("File lists are empty — nothing to read.")

    logger.info(
        f"read_paired_fastq_multi: {len(r1_files)} file pairs from "
        f"{r1_list_path} / {r2_list_path}"
    )

    # ── Pre-flight: existence + row-count validation ─────────────
    missing = []
    for path in r1_files + r2_files:
        if not os.path.isfile(path):
            missing.append(path)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} FASTQ file(s) not found:\n"
            + "\n".join(f"  {p}" for p in missing)
        )

    for idx, (r1, r2) in enumerate(zip(r1_files, r2_files)):
        r1_rows = get_fastq_row_count(r1)
        r2_rows = get_fastq_row_count(r2)
        if r1_rows != r2_rows:
            raise ValueError(
                f"Row count mismatch in file pair [{idx+1}]: "
                f"R1 '{r1}' has {r1_rows} rows, R2 '{r2}' has {r2_rows} rows."
            )
        logger.info(f"  Pair [{idx+1}/{len(r1_files)}] rows OK: {r1_rows}")

    # ── Stream records from each file pair ───────────────────────
    _total_pairs = 0
    _total_errors = 0

    for file_idx, (r1_path, r2_path) in enumerate(zip(r1_files, r2_files)):
        logger.info(
            f"[{file_idx+1}/{len(r1_files)}] Opening R1={r1_path}  R2={r2_path}"
        )
        _pair_count = 0
        _error_count = 0
        _format_error_count = 0

        with dnaio.open(r1_path, file2=r2_path) as reader:
            _reader_iter = iter(reader)
            while True:
                try:
                    _rec1, _rec2 = next(_reader_iter)
                except StopIteration:
                    break
                except Exception as e:
                    _format_error_count += 1
                    logger.error(
                        f"FASTQ entry read error near pair #{_total_pairs + _pair_count + 1} "
                        f"in file pair [{file_idx+1}]: {e}"
                    )
                    if (entry_read_error_allow_n > 0
                            and _format_error_count <= entry_read_error_allow_n):
                        continue
                    else:
                        raise RuntimeError(
                            f"FASTQ entry read failed in file pair # [{file_idx+1}]: {e}. "
                            f"Format errors in this file: {_format_error_count} count."
                        ) from e

                _pair_count += 1
                try:
                    yield ReadPair(read1=_rec1, read2=_rec2)
                    _error_count = 0
                except (ValueError, Exception) as e:
                    logger.error(
                        f"Error creating ReadPair #{_total_pairs + _pair_count} "
                        f"in file pair [{file_idx+1}]: {e}. Skipping."
                    )
                    _error_count += 1
                    if _error_count >= 2:
                        raise RuntimeError(
                            f"ReadPair creation failed after {_error_count} "
                            f"consecutive errors in file pair [{file_idx+1}]."
                        )
                    continue

        logger.info(
            f"[{file_idx+1}/{len(r1_files)}] Finished: {_pair_count:,} pairs "
            f"({_format_error_count} format errors)"
        )
        _total_pairs += _pair_count
        _total_errors += _format_error_count

    logger.info(
        f"read_paired_fastq_multi complete: {_total_pairs:,} total pairs "
        f"from {len(r1_files)} file pairs. {_total_errors} total format errors."
    )


def read_merged_fastq(merged_fastq_path: str, entry_read_error_allow_n: int = 0):
    """
    Generator that yields ReadPair objects from a single FASTQ file
    containing pre-merged sequences, or just experiments with single-end reads.
    IMPORTANT: after reading, need to check internal_mis_n_pass for quality validation.
    
    Args:
        merged_fastq_path: Path to the merged FASTQ file (.fastq or .fastq.gz)
        entry_read_error_allow_n: Number of FASTQ entry read errors to tolerate.
            0 means any error stops immediately. >0 allows that many errors before stopping.

    Yields:
        ReadPair: ReadPair objects with direct_read_from_pair=True,
                  overlap_sequence and overlap_seq_quality set directly.
    """
    _record_count = 0
    _error_count = 0
    _format_error_count = 0  # Total FASTQ entry read / format errors from dnaio
    _format_errors_log = []  # Collect format error details for end-of-run report

    logger.info(f"Reading merged sequences from {merged_fastq_path}...")

    with dnaio.open(merged_fastq_path) as reader:
        _reader_iter = iter(reader)
        while True:
            # --- Catch dnaio entry-level read errors (e.g. FastqFormatError) ---
            try:
                record = next(_reader_iter)
            except StopIteration:
                break
            except Exception as e:
                _format_error_count += 1
                _err_msg = f"FASTQ entry read error near record #{_record_count + 1}: {e}"
                logger.error(_err_msg)
                _format_errors_log.append(_err_msg)
                if entry_read_error_allow_n > 0 and _format_error_count <= entry_read_error_allow_n:
                    logger.warning(f"Entry read error {_format_error_count}/{entry_read_error_allow_n} tolerated. Attempting to continue...")
                    continue
                else:
                    logger.error(f"Entry read error limit exceeded ({_format_error_count} errors, allowed: {entry_read_error_allow_n}). Stopping.")
                    raise RuntimeError(
                        f"FASTQ entry read failed: {e}. Total format errors: {_format_error_count}."
                    ) from e

            _record_count += 1

            if _error_count >= 2:
                logger.error(f"Consecutive errors reached threshold (2). Stopping due to potential data issues.")
                raise RuntimeError(f"ReadPair creation failed after {_error_count} consecutive errors.")

            try:
                rp = ReadPair(direct_read_from_pair=True)
                rp.pair_id = record.name
                rp.overlap_sequence = record.sequence
                # dnaio .qualities is already the ASCII Phred+33 string
                if record.qualities:
                    rp.overlap_seq_quality = record.qualities
                else:
                    logger.warning(f"Missing quality scores for record {record.name}. Quality set to None.")
                    rp.overlap_seq_quality = None

                _error_count = 0
                yield rp

            except ValueError as e:
                logger.error(f"Error creating ReadPair for record #{_record_count} (ID: {record.name}): {e}. Skipping.")
                _error_count += 1
                continue
            except Exception as e:
                logger.error(f"Error processing record #{_record_count} (ID: {record.name}): {e}. Skipping.")
                _error_count += 1
                continue

            if _record_count % 100000 == 0:
                logger.info(f"Processed {_record_count:,} merged records. Errors: {_error_count}")

    logger.info(f"Finished reading {_record_count:,} merged records from {merged_fastq_path}.")
    logger.info(f"Successfully processed {_record_count-_error_count:,} records. {_error_count} ReadPair errors occurred.")
    if _format_error_count > 0:
        logger.warning(f"FASTQ entry read errors encountered: {_format_error_count} total.")
        for _err in _format_errors_log:
            logger.warning(f"  - {_err}")    
def check_merged_ns_for_direct_load(pair: ReadPair, edge_tolerance_range: int = 0):
    """
    Checks for N bases in the overlap_sequence of a directly loaded ReadPair.
    Trims Ns found only within the specified edge tolerance zones.
    Sets internal_mis_n_pass based on whether ANY internal Ns are found.
    Edits the ReadPair object in place.

    Args:
        pair: The ReadPair object to check (must have direct_read_from_pair=True).
        edge_tolerance_range: Number of bases at each end considered the "edge zone", will trim to N (incl.) if present.
    """
    if not pair.direct_read_from_pair:
        logger.warning(f"Pair {pair.pair_id}: Called check_merged_ns_for_direct_load on non-direct pair. Skipping.")
        return

    if not pair.overlap_sequence:
        logger.debug(f"Pair {pair.pair_id}: No overlap sequence to check for Ns.")
        pair.internal_mis_n_pass = False # Cannot pass without a sequence
        return

    _seq = pair.overlap_sequence.upper()
    _seq_len = len(_seq)
    pair.internal_mis_n_pass = True # Assume pass initially

    # Find all N positions
    n_positions = [i for i, base in enumerate(_seq) if base == 'N']

    if not n_positions:
        logger.debug(f"Pair {pair.pair_id}: No Ns found in overlap sequence.")
        pair.Ns = 0
        # internal_mis_n_pass remains True
        return

    # Check for internal Ns
    _internal_ns = [pos for pos in n_positions
                    if edge_tolerance_range <= pos < _seq_len - edge_tolerance_range]

    if _internal_ns:
        pair.internal_mis_n_pass = False
        pair.Ns = len(n_positions) # Store total N count even on failure
        logger.debug(f"Pair {pair.pair_id}: Internal Ns found at positions {_internal_ns}. Failed N check.")
        return

    # Only edge Ns found, proceed with trimming calculation
    _edge_ns = [pos for pos in n_positions
                if pos < edge_tolerance_range or pos >= _seq_len - edge_tolerance_range]

    if not _edge_ns:
        # This case should technically be covered by the initial check, but included for safety
        logger.debug(f"Pair {pair.pair_id}: No edge Ns found (only internal Ns checked).")
        pair.Ns = len(n_positions) # Should be 0 here
        # internal_mis_n_pass remains True
        return

    # Calculate trim points based on edge Ns
    _left_trim = 0
    _right_trim = _seq_len

    _max_left_n = -1
    for pos in _edge_ns:
        if pos < edge_tolerance_range:
            _max_left_n = max(_max_left_n, pos)
        else:
            break # Ns are sorted, no need to check further left Ns
    if _max_left_n != -1:
        _left_trim = _max_left_n + 1

    _min_right_n = _seq_len
    for pos in reversed(_edge_ns):
        if pos >= _seq_len - edge_tolerance_range:
            _min_right_n = min(_min_right_n, pos)
        else:
            break # Ns are sorted, no need to check further right Ns
    if _min_right_n != _seq_len:
        _right_trim = _min_right_n

    # Check if trimming is necessary and valid
    if _left_trim >= _right_trim:
        # Trimming would result in an empty sequence
        logger.debug(f"Pair {pair.pair_id}: Edge N trimming would leave empty sequence.")
        pair.internal_mis_n_pass = False
        pair.overlap_sequence = ""
        pair.overlap_length = 0
        pair.Ns = 0 # No sequence left
        # Also clear quality if it exists
        if hasattr(pair, '_overlap_seq_quality'):
             pair._overlap_seq_quality = ""
        return
    elif _left_trim > 0 or _right_trim < _seq_len:
        # Apply trimming
        _original_len = _seq_len
        pair.overlap_sequence = pair.overlap_sequence[_left_trim:_right_trim]
        pair.overlap_length = len(pair.overlap_sequence)
        pair.Ns = pair.overlap_sequence.upper().count('N') # Recalculate Ns on trimmed sequence

        # Trim quality string if it exists
        if hasattr(pair, '_overlap_seq_quality') and pair._overlap_seq_quality:
             if len(pair._overlap_seq_quality) == _original_len:
                  pair._overlap_seq_quality = pair._overlap_seq_quality[_left_trim:_right_trim]
             else:
                  logger.warning(f"Pair {pair.pair_id}: Quality string length mismatch during N trimming. Quality cleared.")
                  pair._overlap_seq_quality = None # Invalidate quality

        logger.debug(f"Pair {pair.pair_id}: Trimmed edge Ns [{_left_trim}:{_right_trim}]. "
                     f"Length changed from {_original_len} to {pair.overlap_length}. Remaining Ns: {pair.Ns}.")
        # internal_mis_n_pass remains True
    else:
        # No trimming was actually needed (e.g., Ns were present but didn't require changing bounds)
        pair.Ns = len(n_positions)
        logger.warning(f"Pair {pair.pair_id}: Edge Ns found but no trimming required. Total Ns: {pair.Ns}.")
        # internal_mis_n_pass remains True



def load_template(_fasta_path: str):
    """Loads the template sequence from a FASTA file."""
    _template_seq_all = list(SeqIO.parse(_fasta_path, "fasta"))
    if len(_template_seq_all) != 1:
        raise ValueError("There should be only one sequence in the template file.")
    else:
        _template_seq = _template_seq_all[0].upper() #template is now upper case.
        logger.warning(f"The template read successfully: {_template_seq.description}")
    del(_template_seq_all)
    logger.warning(f"Template sequence length: {len(_template_seq)}")
    return _template_seq

# --- Functions for writing ---
def create_output_directories(base_output_dir: str = "output",
                              prefix: str = "run",
                              suffix: str = ""):
    """
    Creates output directories for the pipeline results with timestamp.
    
    Final folder name: {prefix}_{timestamp}_{suffix}  (trailing _ omitted if suffix is empty).
    
    Returns:
        str: Path to the main output directory
    """
    # Create a timestamp-based directory name
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    
    if suffix:
        output_dir = os.path.join(base_output_dir, f"{prefix}_{timestamp}_{suffix}")
    else:
        output_dir = os.path.join(base_output_dir, f"{prefix}_{timestamp}")
    
    # Create the main output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create subdirectories for different output types
    # subdirs = ["alignments", "plots", "stats"]
    # for subdir in subdirs:
    #     os.makedirs(os.path.join(output_dir, subdir), exist_ok=True)
    
    logger.info(f"Created output directory: {output_dir}")
    return output_dir

# Function to write overlap sequences to FASTQ file
def write_ov_seqs_to_fastq(read_pairs: List[ReadPair], output_file: str, append: bool = True):
    """
    Write overlap sequences and their calculated qualities from merged read pairs to a FASTQ file.

    Args:
        read_pairs: List of ReadPair objects.
        output_file: Path to output FASTQ file.
        append: If True, append to file, otherwise overwrite.
    """
    _mode = 'a' if append else 'w'
    _written_count = 0
    _skipped_no_qual = 0
    _skipped_other = 0

    with open(output_file, _mode) as _f:
        for _read_pair in read_pairs:
            # Only write pairs that are successfully merged and have an overlap sequence
            if _read_pair.is_merged and _read_pair.overlap_sequence:
                try:
                    # Access the lazily calculated overlap quality property
                    _quality_str = _read_pair.overlap_seq_quality

                    if _quality_str is None:
                        # Handle cases where quality couldn't be calculated (e.g., missing input quality)
                        logger.warning(f"Overlap quality not available for pair {_read_pair.pair_id}. Using placeholder 'I'.")
                        _quality_str = "I" * len(_read_pair.overlap_sequence)
                        _skipped_no_qual += 1
                    elif len(_quality_str) != len(_read_pair.overlap_sequence):
                         # Sanity check: Lengths should match if quality was calculated
                         logger.error(f"Sequence length ({len(_read_pair.overlap_sequence)}) and quality length ({len(_quality_str)}) mismatch for pair {_read_pair.pair_id}. Skipping.")
                         _skipped_other += 1
                         continue

                    # Write FASTQ record
                    _f.write(f"@{_read_pair.pair_id}_mm_{_read_pair.merge_method}_aln_{_read_pair.alignment_status}\n")
                    _f.write(f"{_read_pair.overlap_sequence}\n")
                    _f.write("+\n")
                    _f.write(f"{_quality_str}\n")
                    _written_count += 1

                except AttributeError as e:
                    # This might happen if trying to access quality on a direct_read_from_pair, though the is_merged check should prevent it.
                    logger.error(f"AttributeError accessing quality for pair {_read_pair.pair_id}: {e}. Skipping.")
                    _skipped_other += 1
                except Exception as e:
                    logger.error(f"Unexpected error writing pair {_read_pair.pair_id}: {e}. Skipping.")
                    _skipped_other += 1
            else:
                # Skip pairs that weren't merged or lack an overlap sequence
                _skipped_other += 1

    logger.info(f"Wrote {_written_count} overlap sequences to {output_file}.")
    if _skipped_no_qual > 0:
        logger.warning(f"{_skipped_no_qual} pairs written with placeholder quality due to missing calculation.")
    if _skipped_other > 0:
        logger.info(f"Skipped {_skipped_other} pairs (not merged, no sequence, or other errors).")

# Write failed pairs to two FASTQ files
# Define function to write failed pairs to separate FASTQ files
def write_ov_failed_pairs_to_separate_fastq(read_pairs, r1_file, r2_file, append=True):
    """
    Write reads from failed merge pairs to separate R1 and R2 FASTQ files
    
    Args:
        read_pairs: List of ReadPair objects that failed to merge
        r1_file: Path to output R1 FASTQ file
        r2_file: Path to output R2 FASTQ file
        append: If True, append to files, otherwise overwrite
    """
    _mode = 'a' if append else 'w'
    
    # Write R1 reads
    with open(r1_file, _mode) as _f1:
        for _read_pair in read_pairs:
            if hasattr(_read_pair, 'read1') and _read_pair.read1:
                _f1.write(f"@{_read_pair.pair_id}_R1_failed_mm_{_read_pair.merge_method}_aln_{_read_pair.alignment_status}\n")
                _f1.write(f"{_read_pair.read1.sequence}\n")
                _f1.write("+\n")
                if _read_pair.read1.qualities:
                    _f1.write(f"{_read_pair.read1.qualities}\n")
                else:
                    _f1.write("I" * len(_read_pair.read1.sequence) + "\n")

    # Write R2 reads
    with open(r2_file, _mode) as _f2:
        for _read_pair in read_pairs:
            if hasattr(_read_pair, 'read2') and _read_pair.read2:
                _f2.write(f"@{_read_pair.pair_id}_R2_failed_mm_{_read_pair.merge_method}_aln_{_read_pair.alignment_status}\n")
                _f2.write(f"{_read_pair.read2.sequence}\n")
                _f2.write("+\n")
                if _read_pair.read2.qualities:
                    _f2.write(f"{_read_pair.read2.qualities}\n")
                else:
                    _f2.write("I" * len(_read_pair.read2.sequence) + "\n")