# Multiple FASTQ Files

Process multiple FASTQ files with list input mode, without concatenating them.

## When to Use

- Your sequencing data is split across multiple FASTQ files (e.g., multiple lanes).
- You want to process the files as one sample.

## How to Use

1. Create two text files listing R1 and R2 FASTQ paths, one path per line, paired by line number.
2. Set `input_mode: fastq_paired_list` in the YAML config, or use the task's input mode override.
3. In the **Add Task to Queue** tab or task CSV, use the R1 and R2 list files as the R1/R2 paths.
4. Run **Pre-Run Check**, then **Start Queue**.

## Notes

- Both gzipped (`.fq.gz`, `.fastq.gz`) and uncompressed FASTQ files are supported.
- Files are read in list order; verify that each R1 path matches the same-line R2 path.
- See [Run Single Sample](../run-single-sample/SKILL.md#list-input-mode-multi-file) for CLI examples.
