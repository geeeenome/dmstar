# Skill: Generate Downstream Analysis Scripts

Generate experiment design files and per-tool bash scripts for downstream DMS fitness scoring tools (DimSum, Enrich2, Rosace-AA) from dmstar's `result_mutation_summary.csv` output.

## When to Use
- User has completed dmstar pipeline runs and wants to run fitness scoring.
- User wants to set up DimSum, Enrich2, or Rosace-AA analysis.
- User wants to generate experiment design files and launch scripts.
- User wants a heatmap plot from any of the three scoring tools.

## Entry Points

### CLI (single experiment pair)
```bash
python task_manager_downstream_generator.py \
    --project GroupEE \
    --output-folder d_GoF \
    --input-name E6-EE1 \
    --exp-name E6-EE4 \
    --input-dir path/to/input_run_dir \
    --exp-dir path/to/exp_run_dir \
    --dimsum --enrich2 --rosaceaa \
    --cds-start 110 --cds-end 920 \
    --wt-dna "ATG..." --wt-aa "M..." \
    --brackets "24 47 63 85 90 111"
```

Use `--dimsum`, `--enrich2`, `--rosaceaa` to select which tools to generate scripts for.
If none are specified, all three are generated.

Alternatively, pass `--config path/to/config.yaml` to auto-detect CDS boundaries and WT sequences from the pipeline YAML + template FASTA.

### Programmatic (multi-experiment, called by task_manager_gui.py)
```python
from task_manager_downstream_generator import generate_downstream_scripts

paths = generate_downstream_scripts(
    project="GroupEE",
    output_folder="d_GoF",
    experiments=[
        {"exp_name": "E3aF77", "input_sample": "E3aF77input",
         "exp_sample": "E3aF77high10",
         "input_dir": "/path/to/input_run", "exp_dir": "/path/to/exp_run"},
        # ... more experiment pairs ...
    ],
    dimsum=True,
    enrich2=True,
    rosace_aa=True,
    wt_dna="ATG...",
    wt_aa="M...",
    brackets="24 47 63 85",
    cds_start=110,
    cds_end=920,
)
```

### GUI
Use the **Downstream Script** tab in `task_manager_gui.py`. Check the boxes for DimSum, Enrich2, and/or Rosace-AA before clicking Generate.

## Output Structure

Each selected tool produces its own shell script (.sh on Linux/macOS):

```
{output_folder}/{project}/
├── dimsum_ExpDesign-low-{project}_{date}.txt   # DimSum experiment design
├── analysis_{project_lower}_dimsum.sh          # DimSum script
├── Enrich_config_low-{project_lower}.json      # Enrich2 config
├── analysis_{project_lower}_enrich2.sh         # Enrich2 script
├── run_rosace_{project}.R                      # Rosace R analysis script
└── analysis_{project_lower}_rosace.sh          # Rosace wrapper (R + heatmap)
```

`project_lower` is the project name converted to lowercase. The project directory,
DimSum design filename and Rosace R filename preserve the supplied case.

Run each script from the dmstar project root in its respective environment:
- **DimSum script**: run in the DimSum conda environment
- **Enrich2 script**: run in the Enrich2 venv
- **Rosace script**: run in the rosace-aa conda environment

Set `PYTHON_EXECUTABLE` and the relevant `DIMSUM_EXECUTABLE`, `ENRICH2_MAIN`, or
`RSCRIPT_EXECUTABLE` near the top of the generated script, or supply them as
environment variables. The script warns about missing paths, continues, and
waits for Enter if a subsequent command fails.

All scripts include a final Python heatmap-plotting step that produces consistent
matplotlib-based heatmaps (same style across all three tools).

## Heatmap Drawing Scripts

Use [downstream_draw_my_heatmap.py](../../downstream_draw_my_heatmap.py) for all three tools.

| Tool | Input Format | Usage |
|--------|-------------|-------|
| DimSum | `fitness_singles_MaveDB.csv` | `python downstream_draw_my_heatmap.py <csv> <wt_aa> --format dimsum -o out.png --brackets ...` |
| Enrich2 | `main_synonymous_scores.tsv` | `python downstream_draw_my_heatmap.py <tsv> <wt_aa> --format enrich2 -o out.png --brackets ...` |
| Rosace-AA | `scores_model3_variant.csv` | `python downstream_draw_my_heatmap.py <csv> <wt_aa> --format rosace -o out.png --brackets ...` |

## Parameters

| Parameter | Description |
|-----------|-------------|
| `project` | Project name, used for directory and file naming |
| `output_folder` | Top-level output directory |
| `experiments` | List of dicts with keys: `exp_name`, `input_sample`, `exp_sample`, `input_dir`, `exp_dir` |
| `wt_dna` | Wild-type CDS DNA sequence |
| `wt_aa` | Wild-type amino acid sequence (1-letter code) |
| `brackets` | Space-separated bracket positions for heatmap domain annotations |
| `cds_start` | CDS start position in template (0-based nucleotide offset) |
| `cds_end` | CDS end position (0-based, exclusive) |

## Notes
- The `generate_downstream_scripts()` function is the unified entry point.
- SURF4 sequences are still available as `SURF4_STORED_WT_DNA`, `SURF4_STORED_WT_AA`,
  `SURF4_STORED_BRACKETS` for the GUI's "Load SURF4 Settings" button.
