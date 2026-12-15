# dmstar Task Manager GUI — About

The graphical interface for managing and running dmstar pipeline tasks.

## Features

- **Task Queue** — Import tasks from CSV/TSV, add manually, monitor with live status and ETA
- **Pre-Run Check** — Validate paths, templates, mode compatibility, GPU availability
- **Codon Heatmap** — Live-updating mutation pattern visualization
- **Downstream Script Generator** — Generate analysis scripts for DimSum, Enrich2, Rosace
- **Config Editor** — Edit YAML configs with mode validation
- **Dry Run** — Test pipeline without writing output

## Quick Start

1. Launch: `python task_manager_gui.py`
2. Import a task CSV or add tasks via the Add Task tab
3. Run Pre-Run Check to validate inputs
4. Click Start Queue to begin processing
5. Use Help tab → README for full documentation
