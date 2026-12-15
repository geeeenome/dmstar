# Skill: Run dmstar Batch Queue

Set up batch processing of multiple DMS samples.

## When to Use
- User wants to process multiple DMS samples in batch.
- User wants to set up a queue of pipeline tasks for concurrent execution.
- User wants to generate a task CSV for the GUI (`task_manager_gui.py`) to import.

## Batch Options

- **Manual:** Add tasks directly in `task_manager_gui.py`, export and import task lists, or prepare a task list elsewhere and import it into the GUI, as described below.
- **Automatic:** Agents can assemble individual run configurations and their own batch caller of `main_workflow.py`. See [Run Single Sample](../run-single-sample/SKILL.md) for workflow setup.

## Task CSV Format

The CSV (or TSV) file has one row per sample with a required header row.

### Required Columns

| Column | Description |
|---|---|
| `task_name` | Human-readable label for this task (e.g., `Sample_A_rep1`) |
| `config_path` | Path to the YAML config file for this task |
| `base_output_dir` | Output directory for this task's results |
| `r1_file_path` | Path to R1 FASTQ file |
| `r2_file_path` | Path to R2 FASTQ file (leave empty for `fastq_merged` mode) |
> **Note:** `sam` input mode is not supported at this moment.
### Optional Columns

| Column | Description |
|---|---|
| `input_mode_override` | Per-task input mode override (empty = follow YAML). Values: `fastq`, `fastq_merged`, `fastq_paired_list`, `fastq_file_block`, `fastq_list_block` |

> **Note on list modes:** For `fastq_paired_list` or `fastq_list_block`, put the path to
> the R1 list file in `r1_file_path` and the R2 list file in `r2_file_path`. The task
> manager automatically passes them as `--r1_list_path`/`--r2_list_path` based on the
> input mode.

### Example CSV

```csv
task_name,config_path,base_output_dir,r1_file_path,r2_file_path
Sample_A,config.yaml,output/A,/data/A_R1.fq.gz,/data/A_R2.fq.gz
Sample_B,config.yaml,output/B,/data/B_R1.fq.gz,/data/B_R2.fq.gz
Sample_C,config.yaml,output/C,/data/C_R1.fq.gz,/data/C_R2.fq.gz
```

### Example TSV (use .tsv extension)

```tsv
task_name	config_path	base_output_dir	r1_file_path	r2_file_path
Sample_A	config.yaml	output/A	/data/A_R1.fq.gz	/data/A_R2.fq.gz
```

### Tips for Generating the CSV
- All tasks can share the same `config_path` if processing parameters are identical.
- Each task should have a unique `base_output_dir`.
- File paths can be absolute or relative to the working directory.
- Use `input_mode_override` only when a specific task needs a different input mode than the YAML config specifies.

## Using with the GUI

The GUI (`task_manager_gui.py`) can import the same CSV format:
1. Launch: `python task_manager_gui.py`
2. Click `[^] Import CSV` in the toolbar.
3. Select the generated CSV file.
4. Adjust modes and settings in the GUI as needed.
5. Click `> Start Queue`.

## Output

Each task produces its own output directory containing:
- `result_mutation_summary.csv` — primary mutation frequency table
- `pipeline_stats.csv` — per-batch statistics
- `config_final_<timestamp>.yaml` — resolved configuration snapshot
- `progress.yaml` — machine-readable progress

The GUI also produces:
- A session snapshot CSV in the temp folder.
- A results CSV (`.csv.rslt`) with task completion status, elapsed time, and error messages.
