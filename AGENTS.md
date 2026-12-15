# dmstar Agent Instructions

- Read [README.md](README.md) and the [skill index](agent-skills-for-this-program/SKILL.md). Load only the guidance needed for the user's task.
- Work from this folder as the project root. Use Python 3.12+ in a virtual environment and the bundled dependency profiles.
- Confirm input paths, template sequence, CDS coordinates, processing modes and output location before running. Use `--dry_run` or the GUI pre-run checks when appropriate.
- Default to CPU merging/counting and mappy alignment. Optional GPU merging/counting can run on a 4 GB Quadro P1000; choose batch sizes and concurrent task counts with RAM/VRAM headroom.
- Keep each sample's outputs separate. Do not overwrite inputs, previous results or golden references without permission.
- Validate changes with the relevant bundled tests. Use three workers: `python -m pytest tests/ -n 3 --dist loadgroup --no-gpu`. For limited memory, use `-o addopts=` without `-n` to run serially.
- Downstream fitness tools require their own configured environments. Generate their scripts without launching long fits unless requested.
