# dmstar

A lightweight bioinformatics pipeline for processing Illumina paired-end sequencing reads from Deep Mutational Scanning (DMS) experiments and generating variant codon counts.

## What It Does

dmstar takes raw FASTQ files and a reference template, then produces codon-level mutation frequency tables suitable for downstream fitness scoring tools (DimSum, Enrich2, Rosace). Merging and codon counting use Numba JIT compilation with optional CUDA GPU acceleration; alignment runs on CPU using minimap2 via mappy. Each task uses ~500 MB of memory and processes 15,000–20,000 paired reads/s, so multiple samples run concurrently on a consumer computer without requiring HPC. A GUI and AI agent instructions (see `agent-skills-for-this-program/`) are provided for both human and machine-friendly operation.

**Versatile by design:** The pipeline's three-stage architecture (merge -> align -> count) defines clear input/output schemas at each boundary. This modularity means alternative alignment algorithms or read-merging programs can be substituted without modifying the rest of the pipeline. The codon-counting stage is fast enough on GPU due to parallel atomic operations, but the upstream stages are deliberately interchangeable - making dmstar adaptable to evolving sequencing technologies and aligner improvements.

## Pipeline

```
FASTQ R1 + R2 --> [Merge paired reads] --> [Align to WT template] --> [Codon Counting]
  --> mutation_summary.csv
```

1. **Merge paired reads** — Overlap paired-end reads via sliding-window comparison; resolves tiebreaks by longest overlap, fewest internal mismatches, fewest total mismatches.
2. **Align to WT template** — Map merged reads to reference on CPU using minimap2 (mappy).
3. **Codon Counting** — Walk CIGAR-aligned reads along the CDS, tally mutations per codon position.

See the [technical note](technical-note/Tech-note.md) for illustrated examples of read merging and codon counting, plus benchmarks against Dumpling.

## Installation

**Requires Python 3.12+.** A virtual environment (venv or conda) is recommended.

For detailed step-by-step instructions (including Windows, macOS, WSL2, and GPU setup), see [`agent-skills-for-this-program/dmstar-env-setup/SKILL.md`](agent-skills-for-this-program/dmstar-env-setup/SKILL.md).

### Quick Install

```bash
# Clone and create virtual environment
git clone https://github.com/<owner>/dmstar.git
cd dmstar
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

Choose a setup mode and install dependencies:

| Mode | Command | Use Case |
|---|---|---|
| `core` | `pip install -r agent-skills-for-this-program/dmstar-env-setup/requirements-core.txt` | Pipeline only (`main_workflow.py`) |
| `full` | `pip install -r agent-skills-for-this-program/dmstar-env-setup/requirements-full.txt` | Everything: GUI + downstream |
| `debug` | `pip install -r agent-skills-for-this-program/dmstar-env-setup/requirements-debug.txt` | Full + testing and experimental visualization tools |

### GPU Acceleration (Optional)

GPU acceleration requires an NVIDIA GPU with CUDA Compute Capability ≥ 5.0 and CUDA toolkit ≥ 11.2 installed on the system. After installing the base mode above and setting up CUDA:

```bash
pip install -r agent-skills-for-this-program/dmstar-env-setup/requirements-gpu-addon.txt
```

See the [GPU Setup section in the installation guide](agent-skills-for-this-program/dmstar-env-setup/SKILL.md#gpu-setup-add-on) for full instructions.

## Quick Start

### Single sample
```bash
python main_workflow.py --config config.yaml \
    --r1_file_path reads_R1.fq --r2_file_path reads_R2.fq \
    --base_output_dir output/sample1
```

### Batch processing with Graphical task manager (human interface, downstream script generator)
```bash
python task_manager_gui.py
```

### (Tip) Running on a remote server (session persistence)

When running on a cluster or remote server over SSH, use a terminal multiplexer such as `tmux` or `screen` to prevent losing the session on disconnect.


## Entry Points

| Script | Purpose |
|---|---|
| `main_workflow.py` | Single-task pipeline |
| `main_workflow_blocks.py` | Block-parallel single-task pipeline |
| `task_manager_gui.py` | PySide6 GUI for managing concurrent tasks |

## Task-level configuration

Each task is excuted with a main_workflow.py or main_workflow_blocks.py call, which takes a YAML config file and a few overriding parameters as input. The YAML config can define all parameters for that task, including input paths, processing modes, and output options. See `quickstart/config_template.yaml` for a minimal example and `quickstart/config_template_all_parameters.yaml` for a full reference of all available parameters.

### Processing Modes

| Stage | CPU Mode | GPU Mode |
|---|---|---|
| Merge | `numba_cpu_batch` (default) | `numba_gpu` |
| Alignment | `mappy` (default) | — |
| Count | `numba_cpu_para` (default) | `numba_gpu` |

### Configuration

All parameters are set in a YAML file. Copy `quickstart/config_template.yaml` for a minimal starting point, or `quickstart/config_template_all_parameters.yaml` for a full reference.

### Key Parameters

| Parameter | Description | Default |
|---|---|---|
| `input_mode` | Input type: `fastq`, `fastq_merged`, `fastq_paired_list`, `fastq_file_block`, `fastq_list_block` | `fastq` |
| `template_file_path` | Path to reference template FASTA (single sequence) | *(required)* |
| `cdn_template_cds_start` | CDS start position in template (0-based) | `0` |
| `cdn_template_cds_end` | CDS end position (exclusive, 0-based); `null` = full template length | `null` |
| `ov_mode` | Merge mode: `numba_cpu_batch` (CPU) · `numba_gpu` (GPU) | `numba_cpu_batch` |
| `aln_mode` | Alignment mode: `mappy` | `mappy` |
| `codon_anl_mode` | Codon counting mode: `numba_cpu_para` (CPU) · `numba_gpu` (GPU) | `numba_cpu_para` |
| `ov_min_overlap` | Minimum overlap length (bp) for paired-end merging | `30` |
| `ov_max_mismatches_allowed` | Max mismatches in overlap region (0 recommended for Numba modes) | `0` |
| `batch_size` | Read pairs per batch; larger = faster but uses more memory | `60000` in default settings template yaml |
| `output_merged_fastq` | Write successfully merged reads as FASTQ | `false` |
| `output_aln_sam` | Write alignments as SAM | `false` |
| `output_db_csvgz` | Write per-read results to gzipped CSV | `false` |

CLI overrides (passed to `main_workflow.py`): `--r1_file_path`, `--r2_file_path`, `--base_output_dir`.

### Output

The output directory is named `{base_output_dir}/{prefix}_{timestamp}_{suffix}/` and contains:

### Standard Output Files (always produced)

| File | Description |
|---|---|
| `result_mutation_summary.csv` | Codon-level mutation frequency table — primary output for downstream analysis |
| `result_mutation_codon_frequencies.csv` | Per-position codon frequency breakdown |
| `cumulative_analysis_stats.txt` | Run summary: read counts, input paths, mode settings, and timing |
| `pipeline_stats.csv` | Per-batch pipeline statistics |
| `pipeline_stats_cumulative_transposed.csv` | Cumulative statistics (transposed format) |
| `pipeline_stats_rolling_transpose.csv` | Rolling statistics across batches |
| `config_final_*.yaml` | Snapshot of the resolved configuration used for this run |
| `progress.yaml` | Machine-readable progress state (used by task manager) |
| `program exit normally` | Sentinel file indicating successful completion |

### Optional Output Files (enabled via config flags)

| File | Enabled by | Description |
|---|---|---|
| `ov_success_sequences.fastq` | `output_merged_fastq: true` | Successfully merged reads |
| `ov_failed_R1.fastq` / `ov_failed_R2.fastq` | `output_failed_fastq: true` | Read pairs that failed merging |
| `aln_generated_alignments.sam` | `output_aln_sam: true` | Alignments in SAM format |
| `aln_generated_alignments_blast.txt` | `output_aln_blast: true` | Alignments in BLAST-like format |
| `results.csv.gz` | `output_db_csvgz: true` | Per-read detailed results (gzipped CSV) |

## Downstream Analysis

Feed `result_mutation_summary.csv` into DimSum, Enrich2, or Rosace for fitness scoring. Use the Downstream Script generator (available in GUI) to produce ready-to-run analysis scripts.

Rosace-AA scripts normalize each replicate to pooled detected alternative-synonymous
counts, excluding exact-WT codons but retaining controls without post-fit centering.
All three models and SLR remain; plots use model 3. Use a configured environment
and fresh output directories. Runs refuse overwrites and save audits, source
hashes, raw chains and diagnostics.

## Citation

<!-- TODO: add BibTeX entry after preprint submission -->

This software was used in our preprint:
Deep mutational scanning identifies individual residue contributions to SURF4 cargo receptor function
doi: https://doi.org/10.64898/2026.12.11.770608


## License

Copyright (c) 2026. All rights reserved.
<!-- TODO: add license  -->
