# dmstar — About

A lightweight bioinformatics pipeline for Deep Mutational Scanning (DMS) read processing and codon variant counting. 

**Pipeline:** FASTQ R1+R2 → Merge paired reads → Align to WT template → Codon Counting → mutation_summary.csv

**Key features:**
- Numba JIT (CPU) and optional CUDA GPU acceleration for merging and codon counting; CPU alignment via mappy
- Lightweight (~500 MB RAM per task) — runs on consumer computers without requiring HPC
- Typical throughput: 15,000–20,000 paired reads/s per task, 5+ tasks in parallel
- Batch task management with concurrent scheduling (GUI)
- Human and AI agent-friendly interfaces with structured documentation
- Downstream script generation for DimSum, Enrich2, and Rosace

**Entry points:** `main_workflow.py` (single sample), `task_manager_gui.py` (GUI)

See [README.md](README.md) for installation, usage, and configuration details, or the [technical note](technical-note/Tech-note.md) for workflow diagrams and benchmarks.

## License

Copyright (c) 2026. All rights reserved.
