# Quick Start Guide

## 1. Import Tasks

### Option A: Import from CSV
1. Click **[^] Import CSV** in the toolbar.
2. Select a `.csv` or `.tsv` file with columns: `task_name`, `config_path`, `base_output_dir`, `r1_file_path`, `r2_file_path`.
3. Tasks appear in the queue table above.

### Option B: Add a task by hand
1. Go to the **Add Task to Queue** tab.
2. Fill in the task name, config YAML path, output directory, and R1/R2 FASTQ file paths.
3. Click **Add to Queue**.

### Option C: Create a CSV from Excel
1. In Excel / Google Sheets, create columns: `task_name`, `config_path`, `base_output_dir`, `r1_file_path`, `r2_file_path`.
2. Fill one row per sample.
3. Save as CSV (File → Save As → CSV UTF-8).
4. Import using Option A above.

**Tip:** You can also ask an AI agent to generate the CSV for you — provide sample names, config path, and file locations.

## 2. Configure Processing Modes

- Use the **Configuration** tab to review and edit the YAML config for each task.
- Use the toolbar mode dropdowns to override merge, alignment, and codon counting modes for all tasks.
- The **Pre-Run Check** tab validates file paths and GPU availability before starting (automatic when Queue is started).

## 3. Start the Queue

1. Click **▶ Start Queue** in the toolbar.
2. Monitor progress in the task table (status, progress bar, ETA).
3. Click on any task row to see detailed properties, console output, and configuration.

## 4. After Completion

- **Review results:** Each task's output directory contains `result_mutation_summary.csv` (the primary output) and pipeline statistics.
- **Quick preview:** Use the **Codon Heatmap** tab to visualize mutation patterns.
- **Connect to Downstream:** Go to the **Downstream Script** tab to generate DimSum, Enrich2, and/or Rosace AA scripts for downstream fitness analysis.

## 5. Save and Resume

- **Save snapshot:** Toolbar → **Save Snapshot** saves the current queue state to a `.csv.rslt` file.
- **Load snapshot:** Use **[^] Import CSV** to re-import a snapshot and resume or review previous runs.
