# -*- coding: utf-8 -*-
from dataclasses import dataclass, fields, asdict
from typing import Optional
import logging
import yaml
import os
# Get the logger from the namespace (or create a new default one).
logger = logging.getLogger(__name__)


# --- Mode validation constants (module-level) ---
# Merge (overlap) modes
STABLE_OV_MODES = {'numba_cpu_batch', 'numba_gpu'}
EXPERIMENTAL_OV_MODES = {'numba_cpu'}
VALID_OV_MODES = STABLE_OV_MODES | EXPERIMENTAL_OV_MODES

# Alignment modes
STABLE_ALN_MODES = {'mappy'}
EXPERIMENTAL_ALN_MODES = {'minimap', 'gpu_minimap'}
VALID_ALN_MODES = STABLE_ALN_MODES | EXPERIMENTAL_ALN_MODES

# Input modes that require unstable_exp_mode
EXPERIMENTAL_INPUT_MODES = {'fastq_pair_allgpu', 'fastq_pair_list_allgpu'}
STABLE_INPUT_MODES = {'fastq', 'fastq_merged', 'fastq_paired_list',
                      'fastq_file_block', 'fastq_list_block'}

# Codon analysis modes ("Count" stage)
STABLE_CDN_MODES = {'numba_cpu_para', 'numba_gpu'}
EXPERIMENTAL_CDN_MODES = set()
VALID_CDN_MODES = STABLE_CDN_MODES | EXPERIMENTAL_CDN_MODES

# the default test config and data paths are defined here for prompt_for_test_config below 
# when no config file is provided;
# and also imported into conftest.py for use in tests.
DEFAULT_TEST_CONFIG = "tests/config_test_SURF4_cpu.yaml"
DEFAULT_TEST_R1 = "tests/SURF4-fastq/E6_input_R1_50k.fastq.gz"
DEFAULT_TEST_R2 = "tests/SURF4-fastq/E6_input_R2_50k.fastq.gz"
DEFAULT_TEST_OUTPUT = "output"


# - dataclass for configuration settings
@dataclass
class Config:
    # --- CDS Region ---
    cdn_template_cds_start: int = 0  # Start position of the CDS in the template sequence.
    cdn_template_cds_end: Optional[int] = None # End position of the CDS in the template sequence. If None, use the full length of the template.

    # --- Template ---
    template_file_path: Optional[str] = None  # Path to template file. Example: tests/SURF4-template/template-surf4.fasta

    # --- Input ---
    input_mode: str = 'fastq' # Input mode: 'fastq', 'fastq_merged', 'fastq_paired_list',
                                #or block modes like 'fastq_file_block' or 'fastq_list_block'. 
                                # 'fastq' expects r1_file_path and r2_file_path. 'fastq_merged' expects r1_file_path as the merged fastq. 
                                # 'fastq_pair_allgpu', A unique workflow that runs on GPU, expect r1_file_path and r2_file_path as the paired fastq files.
                                # 'fastq_pair_list_allgpu'. A unique workflow that runs on GPU, expect r1_list_path and r2_list_path as the paired fastq files.
                                # 'fastq_paired_list' expects r1_list_path and r2_list_path which are .txt/.fqlist files listing paired fastq paths.
                                # 'subworker' mode is for the worker process in block-parallel workflow, which will ignore the input_mode validation and just process the assigned block of reads.
    r1_file_path: Optional[str] = None  # Path to R1 FASTQ file
    r2_file_path: Optional[str] = None  # Path to R2 FASTQ file
    r1_list_path: Optional[str] = None  # Path to a .txt/.fqlist file listing R1 FASTQ paths (for input_mode 'fastq_paired_list')
    r2_list_path: Optional[str] = None  # Path to a .txt/.fqlist file listing R2 FASTQ paths (for input_mode 'fastq_paired_list')

    # --- Processing Modes ---
    ov_mode: str = 'numba_cpu_batch'  # Overlap mode: 'numba_cpu_batch', 'numba_gpu'. Experimental: 'numba_cpu'.
    aln_mode: str = 'mappy'  # Alignment mode: 'mappy'. Experimental: 'minimap', 'gpu_minimap'.
    codon_anl_mode: str = 'numba_cpu_para'  # Codon analysis mode (Count stage in documentation): 'numba_cpu_para', 'numba_gpu'. Experimental: 'numba_cpu'.

    # --- Merge Parameters ---
    ov_min_overlap: int = 30  # Minimum overlap length for merging reads
    ov_max_mismatches_allowed: int = 0  # Number of mismatches threshold for overlap Stage 1. Usually use 0 or 1. 
                                        # Use 0 when degbugging because usually save more read pairs.
                                        # Use 0 with numba ov functions.

    # Edge length (bp) where mismatches and Ns are trimmed rather than counted in merge stage.
    ov_edge_length_for_mismatches: int = 5

    ov_r1_5p_trim_length: int = 0  # Length to trim from the 5' end of reads before overlap
    ov_r2_5p_trim_length: int = 0  # Length to trim from the 5' end of reads before overlap

    # --- Alignment Parameters ---
    # aln_max_ov_mismatches: int = 0  # this should always be 0. Maximum number of mismatches allowed for the merged seq to go for alignment.
    aln_min_aln_length: int = 20  # Minimum aligned length for alignment to be considered valid
                                    #Note: minimap2 sr preset minqlen = max(k*1.5, 1) = 31 with sr preset k=21.
    aln_minimap_use_primary_only: bool = True  # When True, always use minimap2_cli's primary alignment and discard supplementary/chimeric records. When False, use deterministic tiebreak among all candidates.
    aln_minimap_cli_n_threads: int = 1  # Number of threads passed to minimap2 via -t flag.
                                           # 1 = more deterministic (default): forces single-threaded
                                           #     mapping inside minimap2, eliminating ~1e-8 relative
                                           #     non-determinism from thread scheduling.
                                           # 3 = slightly faster but maybe non-deterministic (maybe) due to work-stealing
                                           #       in minimap2's kt_for thread pool.

    # gpu_minimap optional sensitivity thresholds (all default 0 = no filtering).
    # gpu_minimap is intentionally more sensitive than minimap2 sr preset and aligns
    # a strict superset of reads (~3.3% more on typical DMS libraries).  Extra reads are
    # either (a) short 30-50 bp perfect/near-perfect matches dropped by minimap2's
    # -m 40 / -s 80 / -n 3 filters, or (b) junk reads past CDS that get filtered by
    # downstream codon analysis (Count stage in documentation; TOO_MANY_MISMATCHES).  Set non-zero values to restrict
    # sensitivity (note: gpu_minimap scoring is not directly comparable to minimap2).
    aln_gpu_minimap_min_chain_score: int = 0    # Min chaining score (0 = no filter; cf. minimap2 -m 40)
    aln_gpu_minimap_min_dp_score: int = 0       # Min DP alignment score (0 = no filter; cf. minimap2 -s 80)
    aln_gpu_minimap_min_chain_count: int = 0    # Min minimizers per chain (0 = no filter; cf. minimap2 -n 3)

    # --- Performance ---
    batch_size: int = 1  # Batch size for processing reads
    benchmark_try_first_batches: int = 0    # Number of batches to process (for benchmarking/testing).
                                            # 0: process entire dataset.
    entry_read_error_allow_n: int = 0  # Number of FASTQ entry read errors (e.g. dnaio format errors) to tolerate.
                                       # 0: any entry read error stops the program immediately.
                                       # >0: allow up to this many errors, skip and report them at the end. Exceeding stops the program.

    # Block-parallel settings (used by main_workflow_blocks.py)
    block_max_workers: int = 3  # Number of parallel worker processes for block mode.
    block_max_retries: int = 0  # Maximum retries for failed blocks.

    # --- Output Options ---
    # Final output folder: {base_output_dir}/{out_folder_prefix}_{timestamp}
    base_output_dir: str = "output"  # Base directory for output files.
    out_folder_prefix: str = "run"  # Prefix for the output folder name, which will be suffixed with a timestamp. 
    out_folder_suffix: Optional[str] = None  # Optional suffix for the output folder name.
    output_merged_fastq: Optional[bool] = False  # Whether to output FASTQ format
    output_failed_fastq: Optional[bool] = False  # Whether to output failed FASTQ format
    output_aln_sam: Optional[bool] = False  # Whether to output SAM format
    output_aln_blast: Optional[bool] = False  # Whether to output BLAST format
    output_db_csvgz: Optional[bool] = False  # Whether to write per-read results to gzipped CSV
    output_db_parquet: Optional[bool] = False  # [Experimental] Write per-read results to Parquet format.
                                               # Requires pyarrow. Independent of output_db_csvgz.
                                               # Produces results.parquet in the output directory.

    # --- Misc ---
    skip_paired_length_match_check: bool = False  # Skip check for paired read lengths
    comments_to_this_run: Optional[str] = None  # Comments for the configuration file. It will create a blank file with this comment as the name. 
    config_loaded_from_file: bool = False  # Flag to indicate if config was loaded from file
    unstable_exp_mode: bool = False  # When True, allows selection of experimental modes. GUI will warn at pre-run check.


    def __post_init__(self):
        if self.input_mode == 'sam':
            raise ValueError("SAM input is disabled. Use FASTQ input.")

        # --- Merge (overlap) mode validation ---
        if self.ov_mode not in VALID_OV_MODES:
            logger.warning(f"Invalid ov_mode '{self.ov_mode}'. Defaulting to 'numba_cpu_batch'. Valid options: {sorted(VALID_OV_MODES)}")
            self.ov_mode = 'numba_cpu_batch'
        if self.ov_mode in EXPERIMENTAL_OV_MODES:
            if not self.unstable_exp_mode:
                logger.warning(f"ov_mode '{self.ov_mode}' is experimental and requires unstable_exp_mode=True. Defaulting to 'numba_cpu_batch'.")
                self.ov_mode = 'numba_cpu_batch'
            else:
                logger.info(f"ov_mode '{self.ov_mode}' is experimental (single-threaded). Consider 'numba_cpu_batch' for better performance.")

        # --- Alignment mode validation ---
        if self.aln_mode not in VALID_ALN_MODES:
            logger.warning(f"Invalid aln_mode '{self.aln_mode}'. Defaulting to 'mappy'. Valid options: {sorted(VALID_ALN_MODES)}")
            self.aln_mode = 'mappy'
        if self.aln_mode in EXPERIMENTAL_ALN_MODES:
            if not self.unstable_exp_mode:
                logger.warning(f"aln_mode '{self.aln_mode}' is experimental and requires unstable_exp_mode=True. Defaulting to 'mappy'.")
                self.aln_mode = 'mappy'
            else:
                logger.info(f"aln_mode '{self.aln_mode}' is experimental. Note: may produce non-deterministic results. Use 'mappy' for deterministic alignment.")

        # --- Codon analysis mode validation (Count stage in documentation) ---
        if self.codon_anl_mode not in VALID_CDN_MODES:
            logger.warning(f"Invalid codon_anl_mode '{self.codon_anl_mode}'. Defaulting to 'numba_cpu_para'. Valid options: {sorted(VALID_CDN_MODES)}")
            self.codon_anl_mode = 'numba_cpu_para'
        if self.codon_anl_mode in EXPERIMENTAL_CDN_MODES:
            if not self.unstable_exp_mode:
                logger.warning(f"codon_anl_mode '{self.codon_anl_mode}' is experimental and requires unstable_exp_mode=True. Defaulting to 'numba_cpu_para'.")
                self.codon_anl_mode = 'numba_cpu_para'
        
        
        if self.input_mode not in ['fastq', 'fastq_merged', 'fastq_paired_list',
                                       'fastq_file_block', 'fastq_list_block', 'subworker',
                                       'fastq_pair_allgpu', 'fastq_pair_list_allgpu']:
            logger.error("Invalid input_mode. Defaulting to 'fastq'. Valid options are 'fastq', 'fastq_merged', 'fastq_paired_list', 'fastq_file_block', 'fastq_list_block', 'subworker', 'fastq_pair_allgpu', 'fastq_pair_list_allgpu'.")
            self.input_mode = 'fastq'
        if self.input_mode in EXPERIMENTAL_INPUT_MODES and not self.unstable_exp_mode:
            logger.warning(f"input_mode '{self.input_mode}' is experimental (AllGPU pipeline) and requires unstable_exp_mode=True. Defaulting to 'fastq'.")
            self.input_mode = 'fastq'
        if self.input_mode == 'subworker':
            logger.info("Input mode 'subworker' is for block-parallel worker processes. It will skip input validation in __post_init__. Make sure to set the correct input_mode in the main orchestrator config (e.g. 'fastq_file_block') and not 'subworker'.")
            pass
        elif self.input_mode == 'fastq_merged':
            if not self.r1_file_path:
                raise ValueError("R1 file path must be provided when input_mode is 'fastq_merged'.")
            if self.r2_file_path:
                logger.error("R2 file path will be ignored when input_mode is 'fastq_merged'.")
        elif self.input_mode == 'fastq_file_block':
            if not self.r1_file_path or not self.r2_file_path:
                raise ValueError("R1 and R2 file paths must be provided when input_mode is 'fastq_file_block'.")
        elif self.input_mode == 'fastq_pair_allgpu':
            if not self.r1_file_path or not self.r2_file_path:
                raise ValueError("R1 and R2 file paths must be provided when input_mode is 'fastq_pair_allgpu'.")
            # Force GPU modes for allgpu pipeline
            self.ov_mode = 'numba_gpu'
            self.aln_mode = 'gpu_minimap'
            self.codon_anl_mode = 'numba_gpu'
            logger.info("AllGPU mode: forcing ov_mode='numba_gpu', aln_mode='gpu_minimap', codon_anl_mode='numba_gpu'.")
        elif self.input_mode == 'fastq_list_block':
            if not self.r1_list_path or not self.r2_list_path:
                raise ValueError("r1_list_path and r2_list_path must be provided when input_mode is 'fastq_list_block'.")
        elif self.input_mode == 'fastq_pair_list_allgpu':
            if not self.r1_list_path or not self.r2_list_path:
                raise ValueError("r1_list_path and r2_list_path must be provided when input_mode is 'fastq_pair_list_allgpu'.")
            _valid_list_exts = ('.txt', '.fqlist')
            r1_ext = os.path.splitext(self.r1_list_path)[1].lower()
            r2_ext = os.path.splitext(self.r2_list_path)[1].lower()
            if r1_ext not in _valid_list_exts:
                raise ValueError(f"r1_list_path must be a .txt or .fqlist file (got '{r1_ext}'): {self.r1_list_path}")
            if r2_ext not in _valid_list_exts:
                raise ValueError(f"r2_list_path must be a .txt or .fqlist file (got '{r2_ext}'): {self.r2_list_path}")
            # Force GPU modes for allgpu pipeline
            self.ov_mode = 'numba_gpu'
            self.aln_mode = 'gpu_minimap'
            self.codon_anl_mode = 'numba_gpu'
            logger.info("AllGPU mode: forcing ov_mode='numba_gpu', aln_mode='gpu_minimap', codon_anl_mode='numba_gpu'.")
        elif self.input_mode == 'fastq_paired_list':
            if not self.r1_list_path or not self.r2_list_path:
                raise ValueError("r1_list_path and r2_list_path must be provided when input_mode is 'fastq_paired_list'.")
            _valid_list_exts = ('.txt', '.fqlist')
            r1_ext = os.path.splitext(self.r1_list_path)[1].lower()
            r2_ext = os.path.splitext(self.r2_list_path)[1].lower()
            if r1_ext not in _valid_list_exts:
                raise ValueError(f"r1_list_path must be a .txt or .fqlist file (got '{r1_ext}'): {self.r1_list_path}")
            if r2_ext not in _valid_list_exts:
                raise ValueError(f"r2_list_path must be a .txt or .fqlist file (got '{r2_ext}'): {self.r2_list_path}")

        # Add checks for other input modes if necessary
        # Example: elif self.input_mode == 'fastq_merged' and not self.merged_file_path: raise ValueError(...)
        if self.batch_size <= 0:
            logger.warning("Batch size must be a positive integer. Using 1 as default.")
            self.batch_size = 1
        #if no cdn_template_cds_start and end is provided, use the full length of the template sequence.

    @property
    def effective_out_folder_suffix(self) -> str:
        """Return the effective output folder suffix.
        
        If out_folder_suffix was explicitly set, use that value.
        Otherwise, auto-generate from processing modes: {ov_mode}_{aln_mode}_{codon_anl_mode}.
        This property is NOT written to YAML (to_yaml writes the raw out_folder_suffix field).
        """
        if self.out_folder_suffix is not None:
            return self.out_folder_suffix
        return f"{self.ov_mode}_{self.aln_mode}_{self.codon_anl_mode}"

    @staticmethod
    def _discard_legacy_sam_path(config_data):
        sam_path = config_data.pop('sam_file_path', None)
        if sam_path is None:
            return
        if isinstance(sam_path, str) and sam_path.strip().lower() in ('', 'none', 'null', '~'):
            return
        raise ValueError(
            "SAM input is disabled. Remove the non-empty sam_file_path from your config YAML."
        )

    @classmethod
    def from_yaml(cls, file_path: str, verbose: bool = False):
        """Loads configuration settings from a YAML file."""
        try:
            with open(file_path, 'r') as f:
                config_data = yaml.safe_load(f)
        except FileNotFoundError:
            logger.error(f"Configuration file not found: {file_path}")
            raise
        except yaml.YAMLError as e:
            logger.error(f"Error parsing YAML file {file_path}: {e}")
            raise

        if config_data is None:
            config_data = {}
        cls._discard_legacy_sam_path(config_data)

        # Filter config_data to only include keys that are fields in the Config dataclass
        valid_keys = {f.name for f in fields(cls)}
        filtered_config_data = {k: v for k, v in config_data.items() if k in valid_keys}

        # Check for missing keys and warn about defaults
        missing_keys = valid_keys - set(filtered_config_data.keys())
        if missing_keys:
            logger.info(f"Keys missing from config, using defaults: {', '.join(sorted(missing_keys))}")

        if verbose:
            logger.info(f"Loaded configuration from {file_path}: {filtered_config_data}")

        # Warn about unrecognized keys
        unrecognized_keys = set(config_data.keys()) - valid_keys
        if unrecognized_keys:
            logger.warning(f"Unrecognized configuration keys in {file_path}: {', '.join(unrecognized_keys)}")
            
        # Create config and mark as loaded from file
        config = cls(**filtered_config_data)
        config.config_loaded_from_file = True
        return config

    @classmethod
    def from_yaml_cmd(cls, file_path: str, args, verbose: bool = False):
        """
        Loads configuration settings from both a YAML file and command line arguments.
        
        Args:
            file_path (str): Path to the YAML configuration file
            args: Parsed command line arguments (from argparse)
            verbose (bool): Whether to log verbose information
        
        Returns:
            Config: Configuration object with values from YAML and command line
        
        Raises:
            ValueError: If a required configuration key is missing from both sources
        """
        # Load YAML data
        try:
            with open(file_path, 'r') as f:
                config_data = yaml.safe_load(f)
        except FileNotFoundError:
            logger.error(f"Configuration file not found: {file_path}")
            raise
        except yaml.YAMLError as e:
            logger.error(f"Error parsing YAML file {file_path}: {e}")
            raise

        if config_data is None:
            config_data = {}  # Handle empty YAML file
        cls._discard_legacy_sam_path(config_data)

        # Convert args to dictionary, excluding None values and non-Config keys
        args_dict = {k: v for k, v in vars(args).items() if v is not None and k != 'config'}
        
        # Filter config_data to only include keys that are fields in the Config dataclass
        valid_keys = {f.name for f in fields(cls)}
        filtered_config_data = {k: v for k, v in config_data.items() if k in valid_keys}
        # Also filter args_dict to valid Config keys (CLI-only flags like --dry_run are not Config fields)
        args_dict = {k: v for k, v in args_dict.items() if k in valid_keys}
        
        # Check for keys present in both YAML and command line
        overlapping_keys = set(filtered_config_data.keys()) & set(args_dict.keys())
        if overlapping_keys:
            for key in overlapping_keys:
                logger.warning(f"Overriding YAML value for '{key}' with command line argument: {args_dict[key]}")
        
        # Verbose reporting for key parameters (r1_file_path, r2_file_path, base_output_dir)
        _key_params = ['r1_file_path', 'r2_file_path', 'base_output_dir']
        for _kp in _key_params:
            if _kp in args_dict:
                if _kp in filtered_config_data:
                    pass  # Already logged above as override
                else:
                    logger.warning(f"Parameter '{_kp}' supplied via command line: {args_dict[_kp]}")
            elif _kp in filtered_config_data:
                logger.warning(f"Parameter '{_kp}' loaded from config YAML as: {filtered_config_data[_kp]}")
            else:
                logger.warning(f"Parameter '{_kp}' not provided in YAML or command line; using default.")
        
        # Merge YAML and command line arguments (command line takes precedence)
        merged_data = {**filtered_config_data, **args_dict}
        
        # Warn about unrecognized keys in YAML
        unrecognized_keys = set(config_data.keys()) - valid_keys
        if unrecognized_keys:
            logger.warning(f"Unrecognized configuration keys in {file_path}: {', '.join(unrecognized_keys)}")
        
        if verbose:
            logger.info(f"Merged configuration from {file_path} and command line: {merged_data}")
        
        # Create config and mark as loaded from file
        config = cls(**merged_data)
        config.config_loaded_from_file = True
        return config

    def to_yaml(self, file_path: str):
        """Saves the current configuration settings to a YAML file."""
        try:
            with open(file_path, 'w') as f:
                yaml.dump(asdict(self), f, default_flow_style=False, sort_keys=False)
            logger.info(f"Configuration saved to {file_path}")
        except IOError as e:
            logger.error(f"Error writing configuration file {file_path}: {e}")
            raise

    def print_dry_run_summary(self, load_template_fn=None):
        """Print a human-readable parameter summary and CDS slice to stdout.

        This is called when --dry_run is passed on the command line.
        It does NOT create any output files or directories.

        NOTE: --dry_run is a CLI-only flag and is NOT part of the Config
        dataclass. It will never appear in saved config YAML files.

        Args:
            load_template_fn: A callable that takes a file path and returns
                a template SeqRecord. If None, a basic stub is used.
        """
        sep = "=" * 70
        print(sep)
        print("  dmstar — DRY RUN (no data will be processed)")
        print(sep)

        # --- 1. Finalized parameters ---
        print("\n--- Finalized Configuration Parameters ---")
        for f in fields(self):
            val = getattr(self, f.name)
            print(f"  {f.name}: {val}")

        # --- 2. Input file checks ---
        print("\n--- Input File Status ---")
        _file_fields = [
            ('template_file_path', self.template_file_path),
            ('r1_file_path', self.r1_file_path),
            ('r2_file_path', self.r2_file_path),
            ('r1_list_path', self.r1_list_path),
            ('r2_list_path', self.r2_list_path),
        ]
        for name, path in _file_fields:
            if path:
                exists = os.path.isfile(path)
                status = "OK" if exists else "NOT FOUND"
                print(f"  {name}: {path}  [{status}]")
            else:
                print(f"  {name}: (not set)")

        # --- 3. Template + CDS info ---
        print("\n--- Template & CDS Region ---")
        if load_template_fn is None:
            print("  (template loader not provided — skipping CDS display)")
            print(sep)
            print("  Dry run complete. No files were created.")
            print(sep)
            return

        try:
            template_seq = load_template_fn(self.template_file_path)
            tseq = str(template_seq.seq)
            tlen = len(tseq)
            print(f"  Template name: {template_seq.description}")
            print(f"  Template length: {tlen} nt")

            cds_start = self.cdn_template_cds_start
            cds_end = self.cdn_template_cds_end if self.cdn_template_cds_end is not None else tlen

            cds_seq = tseq[cds_start:cds_end]
            cds_len = len(cds_seq)
            cds_codons = cds_len // 3
            cds_remainder = cds_len % 3

            print(f"  CDS start (0-based): {cds_start}")
            print(f"  CDS end   (0-based, exclusive): {cds_end}")
            print(f"  CDS length: {cds_len} nt  ({cds_codons} complete codons", end="")
            if cds_remainder:
                print(f" + {cds_remainder} extra nt", end="")
            print(")")
            print(f"  First codon (positions {cds_start}-{cds_start+2}): {tseq[cds_start:cds_start+3]}")
            if cds_len >= 3:
                last_codon_start = cds_start + (cds_codons - 1) * 3
                print(f"  Last  codon (positions {last_codon_start}-{last_codon_start+2}): {tseq[last_codon_start:last_codon_start+3]}")

            print(f"\n  Indexing convention: Python half-open [start:end)")
            print(f"  CDS nucleotides = template_seq[{cds_start}:{cds_end}]")

            # Full template with CDS markers
            print(f"\n--- Full Template Sequence (CDS region in UPPERCASE, flanking in lowercase) ---")
            flanking_5 = tseq[:cds_start].lower()
            cds_region = tseq[cds_start:cds_end].upper()
            flanking_3 = tseq[cds_end:].lower()
            annotated = flanking_5 + cds_region + flanking_3

            # Print with position numbering, 80 chars per line
            LINE_W = 80
            for i in range(0, tlen, LINE_W):
                chunk = annotated[i:i + LINE_W]
                print(f"  {i:>5d}  {chunk}")
            print(f"  {tlen:>5d}  (end)")

            # --- 4. Warnings ---
            warnings = []
            if cds_start == 0 and cds_end == tlen:
                warnings.append(
                    "CDS covers the full template sequence (start=0, end=template length). "
                    "Did you forget to set cdn_template_cds_start / cdn_template_cds_end? "
                    "Ignore this if your template FASTA is already CDS-only.")
            if cds_remainder:
                warnings.append(
                    f"CDS length ({cds_len} nt) is NOT a multiple of 3 "
                    f"({cds_remainder} extra nt). The last partial codon will be ignored "
                    f"during codon analysis.")
            if warnings:
                print(f"\n{'!'*70}")
                print(f"  WARNINGS ({len(warnings)}):")
                for wi, w in enumerate(warnings, 1):
                    print(f"    {wi}. {w}")
                print(f"{'!'*70}")

        except Exception as e:
            print(f"  ERROR loading template: {e}")

        print(sep)
        print("  Dry run complete. No files were created.")
        print(sep)


#     def __str__(self):
#         return (f"Config(mode={self.mode}, "
#                 f"r1_file_path={self.r1_file_path}, "
#                 f"r2_file_path={self.r2_file_path}, "
#                 f"batch_size={self.batch_size})")
#     def __repr__(self):
#         return (f"Config(mode={self.mode!r}, "
#                 f"r1_file_path={self.r1_file_path!r}, "
#                 f"r2_file_path={self.r2_file_path!r}, "
#                 f"batch_size={self.batch_size!r})")
# # Example usage
# if __name__ == "__main__":
#     config = Config()
#     print(config)
#     # Output: Config(mode='cpu', r1_file_path='samples/R1.fastq', r2_file_path='samples/R2.fastq', batch_size=1)
#     print(repr(config))
#     # Output: Config(mode='cpu', r1_file_path='samples/R1.fastq', r2_file_path='samples/R2.fastq', batch_size=1)
#     config = Config(mode='gpu', r1_file_path='samples/R1.fastq', r2_file_path='samples/R2.fastq', batch_size=10)
#     print(config) 
#     # Output: Config(mode='gpu', r1_file_path='samples/R1.fastq', r2_file_path='samples/R2.fastq', batch_size=10)


# ---------------------------------------------------------------------------
#  Shared CLI help text (used by main_workflow*.py argument parsers)
# ---------------------------------------------------------------------------

COMMON_CLI_HELP = """\
Configuration:
  All parameters are read from a YAML config file (--config).
  CLI flags override the corresponding YAML values.

Common Options:
  --config, -c          Path to YAML configuration file.
  --base_output_dir     Base directory for output files.
  --r1_file_path        Path to R1 FASTQ file.
  --r2_file_path        Path to R2 FASTQ file (for paired fastq modes).
  --r1_list_path        Path to R1 file list (.txt/.fqlist) for fastq_paired_list mode.
  --r2_list_path        Path to R2 file list (.txt/.fqlist) for fastq_paired_list mode.
  --input_mode          Input mode override: fastq | fastq_merged | fastq_paired_list.
  --ov_mode             Merge mode: numba_cpu_batch (CPU) | numba_gpu (GPU).
  --aln_mode            Alignment mode: mappy (default) | gpu_minimap (experimental).
  --codon_anl_mode      Codon analysis mode: numba_cpu_para (CPU) | numba_gpu (GPU).
  --dry_run             Validate parameters and print summary without processing.

Examples:
  # Minimal run with config file:
  python {script_name} --config config.yaml \\
      --r1_file_path reads_R1.fq.gz --r2_file_path reads_R2.fq.gz \\
      --base_output_dir output

  # Multiple FASTQ pairs (list mode):
  python {script_name} --config config.yaml \\
      --input_mode fastq_paired_list \\
      --r1_list_path r1_files.txt --r2_list_path r2_files.txt \\
      --base_output_dir output

See quickstart/config_template.yaml for a minimal configuration template.
See quickstart/config_template_all_parameters.yaml for all available options.
"""


def prompt_for_test_config(timeout: int = 60) -> "Config":
    """Interactively ask the user whether to load the test config.

    Waits up to *timeout* seconds for a response on stdin.  If stdin is
    not a TTY (e.g. running under pytest/subprocess), or the user does not
    respond in time, returns ``None`` so the caller can abort.

    Returns
    -------
    Config or None
        A populated Config object if the user confirms, else None.
    """
    import sys
    import select

    test_config_path = DEFAULT_TEST_CONFIG
    prompt_msg = (
        f"\n[dmstar] No configuration supplied.\n"
        f"  Load test config from {test_config_path}?\n"
        f"  (y/N, {timeout}s timeout): "
    )

    if not sys.stdin.isatty():
        return None

    print(prompt_msg, end="", flush=True)
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if not ready:
        print("\n[dmstar] No response received within timeout.")
        return None

    answer = sys.stdin.readline().strip().lower()
    if answer in ("y", "yes"):
        cfg = Config.from_yaml(test_config_path)
        cfg.r1_file_path = DEFAULT_TEST_R1
        cfg.r2_file_path = DEFAULT_TEST_R2
        cfg.base_output_dir = DEFAULT_TEST_OUTPUT
        logger.info("Loaded test config from %s", test_config_path)
        return cfg

    return None
