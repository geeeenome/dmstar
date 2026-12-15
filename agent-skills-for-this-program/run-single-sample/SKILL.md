# Skill: Run dmstar Single-Sample Pipeline

Run `main_workflow.py` directly to process one DMS sample through the full merge → align → count pipeline. Independent samples can run concurrently with separate output directories.

## When to Use
- User wants to process a single sample of paired-end FASTQ files.
- User wants a quick test run, or several independent sample runs on a shared CPU/GPU.
- User provides R1/R2 file paths and a template FASTA.

## Prerequisites
- Python 3.12+ with virtual environment activated (`.venv/`).
- Required packages: numpy, pandas, numba, biopython, dnaio, mappy, PyYAML, psutil, tqdm.
- A YAML config file (see Configuration section) or use defaults with CLI overrides.
- A reference template FASTA file.
- Paired-end FASTQ files (R1 + R2).

## Command

```bash
python main_workflow.py --config <config.yaml> \
    --r1_file_path <reads_R1.fq> \
    --r2_file_path <reads_R2.fq> \
    --base_output_dir <output_dir>
```

### CLI Arguments

| Argument | Required | Description |
|---|---|---|
| `--config`, `-c` | Yes (recommended) | Path to YAML configuration file |
| `--r1_file_path` | Conditional | Path to R1 FASTQ file (required for `fastq`/`fastq_merged` modes) |
| `--r2_file_path` | Conditional | Path to R2 FASTQ file (required for `fastq` mode; not used for `fastq_merged`) |
| `--base_output_dir` | Yes | Output directory for results |
| `--input_mode` | No | `fastq` (default), `fastq_merged`, `fastq_paired_list` |
| `--r1_list_path` | No | R1 file list for `fastq_paired_list` mode |
| `--r2_list_path` | No | R2 file list for `fastq_paired_list` mode |
| `--ov_mode` | No | Override merge mode: `numba_cpu_batch` or `numba_gpu` |
| `--aln_mode` | No | Alignment mode: `mappy` |
| `--codon_anl_mode` | No | Override codon counting mode: `numba_cpu_para` or `numba_gpu` |
| `--dry_run` | No | Print parameter summary and CDS slice, then exit without processing. No files are created. |

CLI arguments override values in the YAML config file.
> **Note:** `sam` input mode is not supported at this moment.

## Configuration (YAML)

Create a config YAML with at minimum these fields:

```yaml
# CDS boundaries in the template (REQUIRED — must match your gene)
cdn_template_cds_start: 110
cdn_template_cds_end: 920

# Template FASTA (REQUIRED)
template_file_path: path/to/template.fasta

# Processing modes (defaults shown)
ov_mode: numba_cpu_batch      # numba_cpu_batch (default) | numba_gpu
aln_mode: mappy               # Alignment stays on CPU
codon_anl_mode: numba_cpu_para # numba_cpu_para (default) | numba_gpu
batch_size: 60000             # Reads per batch (tune to GPU memory)

# Merge parameters
ov_min_overlap: 30
ov_max_mismatches_allowed: 0

# Input/output
input_mode: fastq
output_merged_fastq: false
output_failed_fastq: false
output_aln_sam: false
output_db_csvgz: false

# Output folder naming: {base_output_dir}/{out_folder_prefix}_{timestamp}_{suffix}
# out_folder_prefix: run        # Default: "run". Prefix for the output folder.
# out_folder_suffix: null       # Default: auto-generated from modes (e.g. numba_cpu_batch_mappy_numba_cpu_para).
                                # If explicitly set, the given string is used instead.
```

### Output Folder Naming Convention
The output folder is named `{prefix}_{timestamp}_{suffix}` inside `base_output_dir`.
- `out_folder_prefix` defaults to `"run"`.
- `out_folder_suffix` defaults to `null`, which auto-generates from processing modes.

**The prefix and suffix should generally not be tied to individual experiments.**
Each experiment (sample) should be distinguished by its `base_output_dir`, which can
contain many runs at different times. This supports the recommended practice of sharing
a single YAML config across a batch of runs over multiple samples (as the task manager
GUI facilitates).

### Key Parameters to Set for Each Experiment
- `cdn_template_cds_start` / `cdn_template_cds_end`: Nucleotide positions of the CDS region in the template FASTA. These are **not** genome coordinates — they are positions within the amplicon template.
  - If `cdn_template_cds_end` is omitted (null), the full template length is used.
  - If the CDS length is not a multiple of 3, a WARNING is shown in dry-run summaries. Incomplete boundary codons are counted separately in the front/end incomplete-codon columns, not in complete-codon counts.
- `template_file_path`: Path to the FASTA file containing the full amplicon sequence. **Required** — the workflow raises `ValueError` if unset.
- `batch_size`: Default 60000 in default settings template yaml. Reduce if GPU runs out of memory.

## Output Files

| File | Description |
|---|---|
| `result_mutation_summary.csv` | **Primary output** — per-codon-position mutation frequency table |
| `pipeline_stats.csv` | Per-batch processing statistics |
| `pipeline_stats_cumulative_transposed.csv` | Cumulative stats summary |
| `config_final_<timestamp>.yaml` | Snapshot of the resolved configuration used for this run |
| `progress.yaml` | Machine-readable progress (for task manager integration) |

## Example: Minimal Run

```bash
cd /path/to/dmstar
source .venv/bin/activate

# CPU-only run
python main_workflow.py --config config.yaml \
    --r1_file_path data/sample_R1.fq.gz \
    --r2_file_path data/sample_R2.fq.gz \
    --base_output_dir output/sample1 \
    --ov_mode numba_cpu_batch \
    --aln_mode mappy \
    --codon_anl_mode numba_cpu_para

# GPU merge and counting; mappy alignment stays on CPU
python main_workflow.py --config config.yaml \
    --r1_file_path data/sample_R1.fq.gz \
    --r2_file_path data/sample_R2.fq.gz \
    --base_output_dir output/sample1 \
    --ov_mode numba_gpu \
    --aln_mode mappy \
    --codon_anl_mode numba_gpu
```

## List Input Mode (Multi-File)

When sequencing data is split across multiple FASTQ files (e.g. multiple lanes),
use `fastq_paired_list` mode instead of concatenating files manually.

### 1. Create list files

Create two plain text files listing R1 and R2 paths, one per line, paired by line number:

```
# r1_files.txt
/data/sampleA_lane1_R1.fq.gz
/data/sampleA_lane2_R1.fq.gz
```

```
# r2_files.txt
/data/sampleA_lane1_R2.fq.gz
/data/sampleA_lane2_R2.fq.gz
```

- File extensions: `.txt` or `.fqlist`
- Paths can be absolute or relative to the working directory.
- Each line in `r1_files.txt` must correspond to the same-line entry in `r2_files.txt`.


### 2. Run with list mode

```bash
python main_workflow.py --config config.yaml \
    --input_mode fastq_paired_list \
    --r1_list_path r1_files.txt \
    --r2_list_path r2_files.txt \
    --base_output_dir output/sample1
```

### 3. Task manager integration

In the task CSV for `task_manager_gui.py`, the `r1_file_path`
and `r2_file_path` columns are used for **both** direct file paths and list file paths.
The task manager selects the correct CLI argument (`--r1_file_path` vs `--r1_list_path`)
based on the task's `input_mode_override` column:

| `input_mode_override` | `r1_file_path` column contains | CLI argument used |
|---|---|---|
| `fastq` (or empty) | Path to R1 FASTQ | `--r1_file_path` |
| `fastq_paired_list` | Path to R1 list file | `--r1_list_path` |
| `fastq_file_block` | Path to R1 FASTQ | `--r1_file_path` |
| `fastq_list_block` | Path to R1 list file | `--r1_list_path` |

## Common Pitfalls
- `cdn_template_cds_start` and `cdn_template_cds_end` must match positions within the template FASTA, not genome coordinates.
- The template FASTA must contain the full amplicon (including flanking regions outside CDS).
- GPU modes require a CUDA-capable GPU with numba CUDA support.
- A 4 GB NVIDIA Quadro P1000 can run several small GPU tasks concurrently; 8 GB VRAM is not a minimum. Memory use depends on read lengths, `batch_size` and enabled GPU stages. Reduce batch size or concurrency when needed, and leave RAM/VRAM headroom.
- If no `--config` is provided and no file path arguments are given, the program prompts interactively or aborts with an error.
- `--dry_run` is a CLI-only flag — it is **not** a Config field and is never written to YAML files.
