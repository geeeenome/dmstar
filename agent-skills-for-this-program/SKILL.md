# dmstar — Agent Skill Index

**dmstar** is a lightweight bioinformatics pipeline for processing Illumina paired-end reads from Deep Mutational Scanning (DMS) experiments into codon-level mutation count tables. It runs on CPU with optional GPU acceleration, and comes with an optional GUI.

These skill documents are written in plain Markdown for both humans and machine agents. Run commands from the project root.

## Available Skills

| Skill | Path | Description |
|---|---|---|
| **Environment Setup** | [dmstar-env-setup/SKILL.md](dmstar-env-setup/SKILL.md) | Install Python, create a venv, install `core` / `full` / `debug` dependencies and optional GPU support |
| **Run Single Sample** | [run-single-sample/SKILL.md](run-single-sample/SKILL.md) | Process one sample; independent samples can run concurrently |
| **Run Batch Queue** | [run-batch-queue/SKILL.md](run-batch-queue/SKILL.md) | Generate a task CSV for the task manager |
| **GUI Instructions** | [run-gui-instructions/AGENT.md](run-gui-instructions/AGENT.md) | Launch the GUI, import queues, save/load snapshots |
| **Run Tests** | [run-program-test/SKILL.md](run-program-test/SKILL.md) | Run the bundled paired-read, block, list-input and downstream tests |
| **Downstream** | [downstream/SKILL.md](downstream/SKILL.md) | Downstream analysis guidance |

## Quick Orientation

```
FASTQ R1 + R2 ──▶ [Merge] ──▶ [Align] ──▶ [Codon Counting] ──▶ result_mutation_summary.csv
```

- **First time?** Start with the **Environment Setup** skill.
- **Single sample analysis?** Use the **Run Single Sample** skill.
- **Multiple samples?** Use the **Run Batch Queue** skill, or read the single sample skill and adapt it for multiple runs (write your own slurm).
- **Verify code integrity?** Use the **Run Tests** skill.

## Key Files

| File | Role |
|---|---|
| [main_workflow.py](../main_workflow.py) | Core pipeline (single-process) |
| [main_workflow_blocks.py](../main_workflow_blocks.py) | Block-parallel pipeline with multiple worker processes |
| [task_manager_gui.py](../task_manager_gui.py) | PySide6 GUI |
| [config.py](../config.py) | Configuration dataclass and YAML/CLI validation |
| [AGENTS.md](../AGENTS.md) | Project-wide agent instructions |
