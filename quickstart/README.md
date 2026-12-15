# Getting Started with dmstar

This folder contains template files to help you set up a new dmstar analysis:

- **`config_template.yaml`** — A minimal configuration template with all essential fields and descriptive comments. Copy this and fill in your project-specific values.
- **`config_template_all_parameters.yaml`** — A full reference listing every available parameter with defaults and descriptions.
- **`queue_template.csv`** — A task queue CSV template with the required header row. Use this with the GUI to define your batch of analysis tasks.

## Installation

See the main [README.md](../README.md) for a quick-start, or [`agent-skills-for-this-program/dmstar-env-setup/SKILL.md`](../agent-skills-for-this-program/dmstar-env-setup/SKILL.md) for full step-by-step instructions. In brief:

```bash
pip install -r agent-skills-for-this-program/dmstar-env-setup/requirements-core.txt      # Core (CPU-only)
pip install -r agent-skills-for-this-program/dmstar-env-setup/requirements-full.txt      # Full (GUI + downstream)
pip install -r agent-skills-for-this-program/dmstar-env-setup/requirements-gpu-addon.txt # GPU add-on (after CUDA setup)
```

## Quick Start

1. Copy `config_template.yaml` to your project directory and edit it with your template FASTA path, CDS coordinates, and processing mode preferences.
2. Copy `queue_template.csv` and add one row per sample you wish to process.
3. Launch: `python task_manager_gui.py` and import your task CSV.
4. Run Pre-Run Check, then Start Queue.

## Test Example

For a complete working example with test data, see the **`tests/`** folder:

- `tests/config_test_*_cpu.yaml` — Fully configured YAML for the test dataset (CPU modes).
- `tests/config_test_*_gpu.yaml` — Same dataset, GPU modes enabled.

You can run the test with:
```bash
python main_workflow.py --config tests/config_test_SURF4_cpu.yaml \
    --r1_file_path tests/SURF4-fastq/E6_input_R1_50k.fastq.gz \
    --r2_file_path tests/SURF4-fastq/E6_input_R2_50k.fastq.gz \
    --base_output_dir output
```

## All Parameters

For a comprehensive reference of all configuration parameters (most with sensible defaults), see `config_template_all_parameters.yaml` in this folder. See the main `README.md` for key parameters and output file descriptions.

The [Merge section of the technical note](../technical-note/Tech-note.md#merge) illustrates how overlap and mismatch settings affect read merging.
