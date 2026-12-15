# -*- coding: utf-8 -*-
"""Downstream analysis script generator for dmstar.

Generates DimSum experiment design files, Enrich2 config JSONs, Rosace R scripts,
and per-tool bash/bat analysis scripts from completed pipeline runs.

Each analysis tool (DimSum, Enrich2, Rosace-AA) gets its own shell script so
they can be run independently in their respective environments.

Standalone usage (single experiment pair)
-----------------------------------------
    python task_manager_downstream_generator.py \\
        --project       GroupEE \\
        --output-folder d_GoF \\
        --input-name    E6-EE1 \\
        --exp-name      E6-EE4 \\
        --input-dir     CO-14228-E6-F77-1111/E6-EE1_202503xx_xxxxxx \\
        --exp-dir       CO-14228-E6-F77-1111/E6-EE4_202503xx_xxxxxx \\
        --dimsum --enrich2 --rosaceaa

    Use --dimsum, --enrich2, --rosaceaa to select which analysis scripts to
    generate.  If none are specified, all three are generated.

Programmatic usage (multi-experiment)
-------------------------------------
    from task_manager_downstream_generator import generate_downstream_scripts

    paths = generate_downstream_scripts(
        project="GroupEE",
        output_folder="d_GoF",
        experiments=[
            {"exp_name": "E3aF77", "input_sample": "E3aF77input",
             "exp_sample": "E3aF77high10",
             "input_dir": "/path/to/input_run", "exp_dir": "/path/to/exp_run"},
        ],
        dimsum=True, enrich2=True, rosace_aa=True,
        wt_dna="ATG...", wt_aa="M...", brackets="24 47 63 85",
        cds_start=110, cds_end=920,
    )
    # paths is a list of generated file paths
"""

import argparse
import json
import os
import platform
import stat
import time
from typing import List, Optional


def _script_ext() -> str:
    """Return '.bat' on Windows, '.sh' otherwise."""
    return '.bat' if platform.system() == 'Windows' else '.sh'


def _script_header() -> str:
    """Return appropriate script header for the platform."""
    if platform.system() == 'Windows':
        return '@echo off\nREM '
    return '#!/bin/bash\n# '


def _make_executable(path: str) -> None:
    """Make script executable on Unix-like systems (no-op on Windows)."""
    if platform.system() != 'Windows':
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP)

# ── Stored SURF4 sequences (example data for GUI "Load SURF4 Settings" button) ──

SURF4_STORED_WT_DNA = (
    "ATGGGCCAGAACGACCTGATGGGCACGGCCGAGGACTTCGCCGACCAGTTCCTCCGTGTCACAAAGCAG"
    "TACCTGCCCCACGTGGCGCGCCTCTGTCTGATCAGCACCTTCCTGGAGGACGGCATCCGTATGTGGTTC"
    "CAGTGGAGCGAGCAGCGCGACTACATCGACACCACCTGGAACTGCGGCTACCTGCTGGCCTCGTCCTTC"
    "GTCTTCCTCAACTTGCTGGGACAGCTGACTGGCTGCGTCCTGGTGTTGAGCAGGAACTTCGTGCAGTA"
    "CGCCTGCTTCGGGCTCTTTGGAATCATAGCTCTGCAGACGATTGCCTACAGCATTTTATGGGACTTGAA"
    "GTTTTTGATGAGGAACCTGGCCCTGGGAGGAGGCCTGTTGCTGCTCCTAGCAGAATCCCGTTCTGAAGG"
    "GAAGAGCATGTTTGCGGGCGTCCCCACCATGCGTGAGAGCTCCCCCAAACAGTACATGCAGCTCGGAGG"
    "CAGGGTCTTGCTGGTTCTGATGTTCATGACCCTCCTTCACTTTGACGCCAGCTTCTTTTCTATTGTCCAG"
    "AACATCGTGGGCACAGCTCTGATGATTTTAGTGGCCATTGGTTTTAAAACCAAGCTGGCTGCTTTGACTC"
    "TTGTTGTGTGGCTCTTTGCCATCAACGTATATTTCAACGCCTTCTGGACCATTCCAGTCTACAAGCCCAT"
    "GCATGACTTCCTGAAATACGACTTCTTCCAGACCATGTCGGTGATTGGGGGCTTGCTCCTGGTGGTGGC"
    "CCTGGGCCCTGGGGGTGTCTCTATGGATGAGAAGAAGAAGGAGTGGTAA"
)

SURF4_STORED_WT_AA = (
    "MGQNDLMGTAEDFADQFLRVTKQYLPHVARLCLISTFLEDGIRMWFQWSEQRDYIDTTWNCGYLLASS"
    "FVFLNLLGQLTGCVLVLSRNFVQYACFGLFGIIALQTIAYSILWDLKFLMRNLALGGGLLLLLAESRS"
    "EGKSMFAGVPTMRESSPKQYMQLGGRVLLVLMFMTLLHFDASFFSIVQNIVGTALMILVAIGFKTKLAA"
    "LTLVVWLFAINVYFNAFWTIPVYKPMHDFLKYDFFQTMSVIGGLLLVVALGPGGVSMDEKKKEW*"
)

SURF4_STORED_BRACKETS = "24 47 63 85 90 111 114 134 155 175 179 199 202 225 232 259"

# Empty defaults — functions will raise ValueError if WT sequences are needed but not provided
DEFAULT_WT_DNA = ""
DEFAULT_WT_AA = ""
DEFAULT_BRACKETS = ""


# ── Enrich2 config builder ──────────────────────────────────────────

def _build_enrich2_config(project_name: str,
                                experiments: list,
                                enrich2_input_dir: str,
                                output_folder: str,
                                wt_dna: str = "") -> dict:
    """Build an Enrich2 config dict with multiple selections (one per experiment).

    Parameters
    ----------
    experiments : list of dict
        Each dict has keys: ``exp_name``, ``input_sample``, ``exp_sample``.
    """
    seq = wt_dna or DEFAULT_WT_DNA

    def _make_library(name, timepoint, counts_file):
        return {
            "name": name,
            "timepoint": timepoint,
            "counts file": f"{enrich2_input_dir}/{counts_file}",
            "report filtered reads": False,
            "barcodes": {
                "map file": f"{enrich2_input_dir}/barcode_variant_map.tsv"
            },
            "fastq": {"filters": {}, "reads": None, "reverse": False},
            "variants": {
                "use aligner": False,
                "wild type": {
                    "coding": True,
                    "reference offset": 0,
                    "sequence": seq,
                }
            }
        }

    selections = []
    for exp in experiments:
        selections.append({
            "name": exp["exp_name"],
            "libraries": [
                _make_library(exp["input_sample"], 0,
                              f"{exp['input_sample']}_counts.tsv"),
                _make_library(exp["exp_sample"], 1,
                              f"{exp['exp_sample']}_counts.tsv"),
            ]
        })

    return {
        "name": f"{project_name} Enrich2",
        "output directory": f"{output_folder}/{project_name}/Enrich2_Results/",
        "conditions": [{
            "name": f"{project_name}_condition",
            "selections": selections,
        }]
    }


# ── Per-tool script builders ─────────────────────────────────────────

def _build_external_tool_setup(tool: str) -> str:
    settings, checks = {
        "dimsum": (
            'DIMSUM_EXECUTABLE="${DIMSUM_EXECUTABLE:-DiMSum}"',
            'check_executable DIMSUM_EXECUTABLE "$DIMSUM_EXECUTABLE"',
        ),
        "enrich2": (
            'ENRICH2_MAIN="${ENRICH2_MAIN:-path/to/Enrich2/enrich2/main.py}"',
            '''if [[ ! -f "$ENRICH2_MAIN" ]]; then
    printf 'ERROR: Enrich2 source not found: %s\\nSet ENRICH2_MAIN near the top of this script.\\n' "$ENRICH2_MAIN" >&2
fi''',
        ),
        "rosace": (
            'RSCRIPT_EXECUTABLE="${RSCRIPT_EXECUTABLE:-Rscript}"',
            'check_executable RSCRIPT_EXECUTABLE "$RSCRIPT_EXECUTABLE"',
        ),
    }[tool]
    return '''# Set paths below, or override them with environment variables.
# Run with Bash; use /mnt/c/... in WSL or /c/... in Git Bash for Windows paths.
PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE:-python}"
''' + settings + r'''

set -eE

pause_on_error() {
    local status="$1"
    trap - ERR
    printf '\nERROR: Command failed (status %s). Review the messages above.\n' "$status" >&2
    printf 'Press Enter to close this script... ' >&2
    read -r response || true
    exit "$status"
}
trap 'pause_on_error $?' ERR

check_executable() {
    if ! command -v "$2" >/dev/null 2>&1; then
        printf 'ERROR: Executable not found: %s\nSet %s near the top of this script or activate its environment.\n' "$2" "$1" >&2
    fi
}

check_executable PYTHON_EXECUTABLE "$PYTHON_EXECUTABLE"
''' + checks + '\n'


def _build_dimsum_script(project: str, project_lower: str,
                         experiments: list,
                         dimsum_design_name: str,
                         output_folder: str,
                         wt_dna: str, wt_aa: str, brackets: str,
                         cds_start: int, cds_end: int) -> str:
    """Build a DimSum-only bash/bat script."""
    base = f"{output_folder}/{project}"
    count_files = []
    column_names = []
    for exp in experiments:
        count_files.append(f"{exp['input_dir']}/result_mutation_summary.csv")
        count_files.append(f"{exp['exp_dir']}/result_mutation_summary.csv")
        column_names.append(exp["input_sample"])
        column_names.append(exp["exp_sample"])
    count_files_str = " \\\n                  ".join(count_files)
    column_names_str = " ".join(column_names)

    exp_list_comment = "\n".join(
        f"#   {i+1}. {e['exp_name']}: {e['input_sample']} (input) vs {e['exp_sample']} (exp)"
        for i, e in enumerate(experiments))

    return f"""#!/bin/bash
# DimSum analysis script for {project}
# Generated by dmstar on {time.strftime('%Y-%m-%d %H:%M:%S')}
#
# Experiments ({len(experiments)} pairs):
{exp_list_comment}
# Output folder:  {base}
#
# NOTE: Run this script in the DimSum conda environment

{_build_external_tool_setup("dimsum")}

# ══════════════════════════════════════════════════════════════════════
# Step 1: Generate DimSum input from codon count tables
# ══════════════════════════════════════════════════════════════════════
"$PYTHON_EXECUTABLE" downstream_create_dimsum_input.py \\
    --count_files {count_files_str} \\
    --column_names {column_names_str} \\
    --output_file {base}/dimsum_input-low-{project_lower}.tsv \\
    --start {cds_start} --end {cds_end} \\
    --include_wt

# ══════════════════════════════════════════════════════════════════════
# Step 2: Run DimSum
# ══════════════════════════════════════════════════════════════════════
"$DIMSUM_EXECUTABLE" --countPath {base}/dimsum_input-low-{project_lower}.tsv \\
       --outputPath {base}/ \\
       --experimentDesignPath {base}/{dimsum_design_name} \\
       --mutagenesisType codon --startStage 4 --numCores 2 \\
       --wildtypeSequence {wt_dna}

# ══════════════════════════════════════════════════════════════════════
# Step 3: Plot DimSum heatmap
# ══════════════════════════════════════════════════════════════════════
mkdir -p {base}/plots/
cp {base}/DiMSum_Project/fitness_singles_MaveDB.csv \\
   {base}/plots/fitness_singles_MaveDB.csv

"$PYTHON_EXECUTABLE" downstream_draw_my_heatmap.py \\
    {base}/plots/fitness_singles_MaveDB.csv \\
    {wt_aa} \\
    -o {base}/plots/{project}-DiMSum_output_heatmap.png \\
    --format dimsum \\
    --brackets {brackets}

echo "DimSum analysis for {project} completed."
"""


def _build_enrich2_script(project: str, project_lower: str,
                          experiments: list,
                          enrich2_config_name: str,
                          output_folder: str,
                          wt_dna: str, wt_aa: str, brackets: str,
                          cds_start: int, cds_end: int) -> str:
    """Build an Enrich2-only bash/bat script."""
    base = f"{output_folder}/{project}"
    enrich2_exp_dir = f"{project}_Enrich2"
    count_files = []
    column_names = []
    for exp in experiments:
        count_files.append(f"{exp['input_dir']}/result_mutation_summary.csv")
        count_files.append(f"{exp['exp_dir']}/result_mutation_summary.csv")
        column_names.append(exp["input_sample"])
        column_names.append(exp["exp_sample"])
    count_files_str = " \\\n                  ".join(count_files)
    column_names_str = " ".join(column_names)

    exp_list_comment = "\n".join(
        f"#   {i+1}. {e['exp_name']}: {e['input_sample']} (input) vs {e['exp_sample']} (exp)"
        for i, e in enumerate(experiments))

    return f"""#!/bin/bash
# Enrich2 analysis script for {project}
# Generated by dmstar on {time.strftime('%Y-%m-%d %H:%M:%S')}
#
# Experiments ({len(experiments)} pairs):
{exp_list_comment}
# Output folder:  {base}
#
# NOTE: Run this script in the Enrich2 venv

{_build_external_tool_setup("enrich2")}

# ══════════════════════════════════════════════════════════════════════
# Step 1: Generate Enrich2 input from codon count tables
# ══════════════════════════════════════════════════════════════════════
"$PYTHON_EXECUTABLE" downstream_create_enrich2_input.py \\
    --count_files {count_files_str} \\
    --column_names {column_names_str} \\
    --output_dir {base}/Enrich2_input/ \\
    --start {cds_start} --end {cds_end} \\
    --include_wt

# ══════════════════════════════════════════════════════════════════════
# Step 2: Run Enrich2
# ══════════════════════════════════════════════════════════════════════
"$PYTHON_EXECUTABLE" "$ENRICH2_MAIN" \\
    {base}/{enrich2_config_name} ratios wt

# ══════════════════════════════════════════════════════════════════════
# Step 3: Plot Enrich2 heatmap
# ══════════════════════════════════════════════════════════════════════
mkdir -p {base}/plots/
cp {base}/Enrich2_Results/plots/{enrich2_exp_dir}_exp/sequence_function_map_aa.png \\
   {base}/plots/Enrich2_sequence_function_map_aa.png
cp {base}/Enrich2_Results/tsv/{enrich2_exp_dir}_exp/main_synonymous_scores.tsv \\
   {base}/plots/main_synonymous_scores.tsv

"$PYTHON_EXECUTABLE" downstream_draw_my_heatmap.py \\
    {base}/plots/main_synonymous_scores.tsv \\
    {wt_aa} \\
    -o {base}/plots/{project}-Enrich2_output_heatmap.png \\
    --format enrich2 \\
    --brackets {brackets}

echo "Enrich2 analysis for {project} completed."
"""


def _build_rosace_bash_script(project: str,
                              output_folder: str,
                              wt_aa: str, brackets: str) -> str:
    """Build a Rosace-AA bash/bat wrapper that runs the R script + heatmap."""
    base = f"{output_folder}/{project}"
    r_script_name = f"run_rosace_{project}.R"

    return f"""#!/bin/bash
# Rosace-AA analysis script for {project}
# Generated by dmstar on {time.strftime('%Y-%m-%d %H:%M:%S')}
#
# NOTE: Run this script in the rosace-aa conda environment
# and cd into the rosace working directory if needed.

{_build_external_tool_setup("rosace")}

# ══════════════════════════════════════════════════════════════════════
# Step 1: Run Rosace R analysis
# ══════════════════════════════════════════════════════════════════════
"$RSCRIPT_EXECUTABLE" {base}/{r_script_name}

# ══════════════════════════════════════════════════════════════════════
# Step 2: Plot Rosace heatmap (same style as DimSum/Enrich2)
# ══════════════════════════════════════════════════════════════════════
mkdir -p {base}/plots/

"$PYTHON_EXECUTABLE" downstream_draw_my_heatmap.py \\
    scores/{project}/scores_model3_variant.csv \\
    {wt_aa} \\
    -o {base}/plots/{project}-Rosace_output_heatmap.png \\
    --format rosace \\
    --brackets {brackets}

echo "Rosace-AA analysis for {project} completed."
"""


# ── Unified generation API ───────────────────────────────────────────

def generate_downstream_scripts(
    project: str,
    output_folder: str,
    experiments: list,
    dimsum: bool = True,
    enrich2: bool = True,
    rosace_aa: bool = True,
    wt_dna: str = "",
    wt_aa: str = "",
    brackets: str = "",
    cds_start: int = 0,
    cds_end: int = 0,
) -> List[str]:
    """Generate downstream analysis scripts for selected tools.

    This is the primary programmatic entry point.  Each selected analysis tool
    gets its own shell script (.sh on Unix, .bat on Windows) plus any required
    config/design files.

    Parameters
    ----------
    project : str
        Project name (e.g. "Try4LoF").
    output_folder : str
        Top-level output folder.  Files go into ``{output_folder}/{project}/``.
    experiments : list of dict
        Each dict must have keys: ``exp_name``, ``input_sample``, ``exp_sample``,
        ``input_dir``, ``exp_dir``.
    dimsum : bool
        Generate DimSum experiment design + script.
    enrich2 : bool
        Generate Enrich2 config JSON + script.
    rosace_aa : bool
        Generate Rosace R script + bash wrapper with heatmap.
    wt_dna : str
        Wild-type CDS DNA sequence.
    wt_aa : str
        Wild-type amino acid sequence (1-letter code).
    brackets : str
        Space-separated bracket positions for heatmap plots.
    cds_start, cds_end : int
        CDS boundaries (nt, 0-based).

    Returns
    -------
    list of str
        Paths to all generated files.
    """
    if not experiments:
        raise ValueError("experiments list must not be empty.")
    if not dimsum and not enrich2 and not rosace_aa:
        raise ValueError("At least one analysis tool must be selected.")

    wt_dna = wt_dna or DEFAULT_WT_DNA
    wt_aa = wt_aa or DEFAULT_WT_AA
    brackets = brackets or DEFAULT_BRACKETS

    project_lower = project.lower()
    date_str = time.strftime("%Y%m%d")
    output_folder = output_folder.rstrip("/")
    ext = _script_ext()

    project_dir = os.path.join(output_folder, project)
    os.makedirs(project_dir, exist_ok=True)

    generated_files = []

    # ── DimSum ──
    if dimsum:
        # Experiment design file
        dimsum_design_name = f"dimsum_ExpDesign-low-{project}_{date_str}.txt"
        dimsum_design_path = os.path.join(project_dir, dimsum_design_name)
        design_lines = [
            "sample_name\texperiment_replicate\tselection_id\t"
            "selection_replicate\ttechnical_replicate"
        ]
        for i, exp in enumerate(experiments, 1):
            design_lines.append(f"{exp['input_sample']}\t{i}\t0\t\t1")
            design_lines.append(f"{exp['exp_sample']}\t{i}\t1\t1\t1")
        with open(dimsum_design_path, 'w') as f:
            f.write("\n".join(design_lines) + "\n")
        generated_files.append(dimsum_design_path)

        # DimSum script
        script_path = os.path.join(project_dir, f"analysis_{project_lower}_dimsum{ext}")
        content = _build_dimsum_script(
            project=project, project_lower=project_lower,
            experiments=experiments, dimsum_design_name=dimsum_design_name,
            output_folder=output_folder,
            wt_dna=wt_dna, wt_aa=wt_aa, brackets=brackets,
            cds_start=cds_start, cds_end=cds_end,
        )
        with open(script_path, 'w') as f:
            f.write(content)
        _make_executable(script_path)
        generated_files.append(script_path)

    # ── Enrich2 ──
    if enrich2:
        # Config JSON
        enrich2_config_name = f"Enrich_config_low-{project_lower}.json"
        enrich2_config_path = os.path.join(project_dir, enrich2_config_name)
        enrich2_input_dir = f"{output_folder}/{project}/Enrich2_input"
        enrich2_config = _build_enrich2_config(
            project_name=project,
            experiments=experiments,
            enrich2_input_dir=enrich2_input_dir,
            output_folder=output_folder,
            wt_dna=wt_dna,
        )
        with open(enrich2_config_path, 'w') as f:
            json.dump(enrich2_config, f, indent=2)
        generated_files.append(enrich2_config_path)

        # Enrich2 script
        script_path = os.path.join(project_dir, f"analysis_{project_lower}_enrich2{ext}")
        content = _build_enrich2_script(
            project=project, project_lower=project_lower,
            experiments=experiments, enrich2_config_name=enrich2_config_name,
            output_folder=output_folder,
            wt_dna=wt_dna, wt_aa=wt_aa, brackets=brackets,
            cds_start=cds_start, cds_end=cds_end,
        )
        with open(script_path, 'w') as f:
            f.write(content)
        _make_executable(script_path)
        generated_files.append(script_path)

    # ── Rosace-AA ──
    if rosace_aa:
        # R script
        r_script_name = f"run_rosace_{project}.R"
        r_script_path = os.path.join(project_dir, r_script_name)
        r_content = build_rosace_r_script(
            project=project,
            experiments=experiments,
            cds_start=cds_start,
            cds_end=cds_end,
        )
        with open(r_script_path, 'w') as f:
            f.write(r_content)
        _make_executable(r_script_path)
        generated_files.append(r_script_path)

        # Rosace bash wrapper (runs R + heatmap)
        script_path = os.path.join(project_dir, f"analysis_{project_lower}_rosace{ext}")
        content = _build_rosace_bash_script(
            project=project,
            output_folder=output_folder,
            wt_aa=wt_aa,
            brackets=brackets,
        )
        with open(script_path, 'w') as f:
            f.write(content)
        _make_executable(script_path)
        generated_files.append(script_path)

    return generated_files


# ── Rosace AA R script builder ───────────────────────────────────────

def build_rosace_r_script(
    project: str,
    experiments: list,
    cds_start: int = 0,
    cds_end: int = 0,
    experiment_type: str = "growth",
) -> str:
    """Build a parameterized Rosace AA R script from experiment pairs.

    Parameters
    ----------
    project : str
        Project name, used as experiment_key and directory names.
    experiments : list of dict
        Each dict must have: ``exp_name``, ``input_dir``, ``exp_dir``.
    cds_start : int
        CDS start position (nt, 0-based).
    cds_end : int
        CDS end position (nt, 0-based).
    experiment_type : str
        "growth" for both GoF and LoF (rosaceAA convention).

    Returns
    -------
    str
        Complete R script content.
    """
    # Build experiment_pairs R list
    pair_entries = []
    for exp in experiments:
        input_csv = f"{exp['input_dir']}/result_mutation_summary.csv"
        exp_csv = f"{exp['exp_dir']}/result_mutation_summary.csv"
        pair_entries.append(
            f'  list(\n'
            f'    name = "{exp["exp_name"]}",\n'
            f'    input = "{input_csv}",\n'
            f'    selected = "{exp_csv}"\n'
            f'  )'
        )
    pairs_r = ",\n".join(pair_entries)

    return f'''#!/usr/bin/env Rscript
# =============================================================================
# run_rosace_{project}.R
# =============================================================================
# PURPOSE:
#   Analyze {len(experiments)} DMS experiment pair(s) together as replicates
#   using rosaceAA's AssaySet workflow.
#   Exclude exact-WT codons and normalize against detected alternative synonyms.
#   Retain all three original models; use model 3 for the default plots.
#
# Generated by DMS Task Manager on {time.strftime('%Y-%m-%d %H:%M:%S')}
#
# USAGE:
#   Rscript run_rosace_{project}.R
# =============================================================================

library(rosaceAA)
library(dplyr)
library(tidyr)
library(readr)

# =============================================================================
# CONFIGURATION
# =============================================================================

experiment_pairs <- list(
{pairs_r}
)

# CDS boundaries
cds_start <- {cds_start}
cds_end   <- {cds_end}

# Shared experiment key
experiment_key  <- "{project}"
experiment_type <- "{experiment_type}"

# Output directories
results_dir <- "results/{project}"
plots_dir   <- "plots/{project}"
scores_dir  <- "scores/{project}"

output_dirs <- c(results_dir, plots_dir, scores_dir)
if (any(file.exists(output_dirs))) {{
    stop("Output directory already exists. Use a new project name or working directory.")
}}
for (directory in output_dirs) dir.create(directory, recursive = TRUE)

# =============================================================================
# GENETIC CODE
# =============================================================================

codon_table <- c(
  TTT="F", TTC="F", TTA="L", TTG="L",
  CTT="L", CTC="L", CTA="L", CTG="L",
  ATT="I", ATC="I", ATA="I", ATG="M",
  GTT="V", GTC="V", GTA="V", GTG="V",
  TCT="S", TCC="S", TCA="S", TCG="S",
  CCT="P", CCC="P", CCA="P", CCG="P",
  ACT="T", ACC="T", ACA="T", ACG="T",
  GCT="A", GCC="A", GCA="A", GCG="A",
  TAT="Y", TAC="Y", TAA="*", TAG="*",
  CAT="H", CAC="H", CAA="Q", CAG="Q",
  AAT="N", AAC="N", AAA="K", AAG="K",
  GAT="D", GAC="D", GAA="E", GAG="E",
  TGT="C", TGC="C", TGA="*", TGG="W",
  CGT="R", CGC="R", CGA="R", CGG="R",
  AGT="S", AGC="S", AGA="R", AGG="R",
  GGT="G", GGC="G", GGA="G", GGG="G"
)

all_codons <- c(
  "AAA","AAT","AAC","AAG","ATA","ATT","ATC","ATG",
  "ACA","ACT","ACC","ACG","AGA","AGT","AGC","AGG",
  "TAA","TAT","TAC","TAG","TTA","TTT","TTC","TTG",
  "TCA","TCT","TCC","TCG","TGA","TGT","TGC","TGG",
  "CAA","CAT","CAC","CAG","CTA","CTT","CTC","CTG",
  "CCA","CCT","CCC","CCG","CGA","CGT","CGC","CGG",
  "GAA","GAT","GAC","GAG","GTA","GTT","GTC","GTG",
  "GCA","GCT","GCC","GCG","GGA","GGT","GGC","GGG"
)

# =============================================================================
# FUNCTION: Convert codon count CSV to amino acid counts per position
# =============================================================================

convert_codon_csv_to_aa_counts <- function(csv_path, cds_start, cds_end) {{

  cat("Reading codon count table:", csv_path, "\\n")
  df <- read_csv(csv_path, show_col_types = FALSE)

  df <- df %>% filter(codon_location >= cds_start & codon_location <= cds_end)
  df <- df %>% mutate(aa_position = (codon_location - cds_start) %/% 3 + 1)
    df <- df %>% mutate(wt_codon = toupper(ori_seq), wt_aa = codon_table[wt_codon])

  result_list <- list()

  for (i in seq_len(nrow(df))) {{
    row <- df[i, ]
    aa_pos <- row$aa_position
    wt_aa  <- row$wt_aa
        wt_codon <- row$wt_codon

    for (codon in all_codons) {{
            if (codon == wt_codon) next
      count_val <- as.numeric(row[[codon]])
      if (is.na(count_val) || count_val == 0) next

      mut_aa <- codon_table[codon]

      result_list[[length(result_list) + 1]] <- data.frame(
        aa_position = aa_pos,
        wt_aa = wt_aa,
        mut_aa = mut_aa,
        count = count_val,
        stringsAsFactors = FALSE
      )
    }}
  }}

    if (length(result_list) == 0) {{
        return(data.frame(aa_position = integer(), wt_aa = character(),
                                            mut_aa = character(), count = numeric()))
    }}
  result <- bind_rows(result_list)

  result <- result %>%
    group_by(aa_position, wt_aa, mut_aa) %>%
    summarize(count = sum(count), .groups = "drop")

  cat("  Positions:", max(result$aa_position), "\\n")
  cat("  Total variants:", nrow(result), "\\n")

  return(result)
}}

# =============================================================================
# FUNCTION: Build count matrix from one experiment pair
# =============================================================================

build_count_matrix <- function(pair, cds_start, cds_end) {{

  aa_input    <- convert_codon_csv_to_aa_counts(pair$input, cds_start, cds_end)
  aa_selected <- convert_codon_csv_to_aa_counts(pair$selected, cds_start, cds_end)

  aa_input <- aa_input %>%
    mutate(variant = paste0("p.(", wt_aa, aa_position, mut_aa, ")"))
  aa_selected <- aa_selected %>%
    mutate(variant = paste0("p.(", wt_aa, aa_position, mut_aa, ")"))

  all_variants <- union(aa_input$variant, aa_selected$variant)

  count_df <- data.frame(variant = all_variants, stringsAsFactors = FALSE) %>%
    left_join(aa_input  %>% select(variant, count) %>% rename(c_0 = count), by = "variant") %>%
    left_join(aa_selected %>% select(variant, count) %>% rename(c_1 = count), by = "variant")

  count_df$c_0[is.na(count_df$c_0)] <- 0
  count_df$c_1[is.na(count_df$c_1)] <- 0

  return(count_df)
}}

annotate_variants <- function(variants) {{
    inner <- sub("^p\\\\.\\\\((.*)\\\\)$", "\\\\1", variants)
    wildtype <- substr(inner, 1, 1)
    mutation <- sub(".*[0-9]", "", inner)
    data.frame(variant = variants, position = as.integer(gsub("[^0-9]", "", inner)),
        wildtype = wildtype, mutation = mutation,
        type = ifelse(wildtype == mutation, "synonymous",
                                    ifelse(mutation == "*", "nonsense", "missense")))
}}

# =============================================================================
# STEPS 1-2: Build count matrices and preprocess each Assay
# =============================================================================

cat("\\n========================================\\n")
cat("STEPS 1-2: Converting and normalizing counts ({len(experiments)} replicates)\\n")
cat("========================================\\n\\n")

rosace <- NULL
reference_rows <- list()
reference_summary <- list()
normalization_checks <- list()

for (rep_id in seq_along(experiment_pairs)) {{
  pair <- experiment_pairs[[rep_id]]
  cat("\\n--- Replicate", rep_id, "(", pair$name, ") ---\\n")

  count_df <- build_count_matrix(pair, cds_start, cds_end)

    if (anyNA(count_df) || anyDuplicated(count_df$variant)) {{
        stop("Invalid or duplicate variant counts for replicate: ", pair$name)
    }}
    write_csv(count_df, file.path(results_dir, paste0(pair$name, "_counts.csv")))
  cat("  Count matrix:", nrow(count_df), "variants x 2 time points\\n")

  count_mat <- as.matrix(count_df[, c("c_0", "c_1")])
  var_names <- count_df$variant

    labels <- annotate_variants(var_names)
    reference_names <- var_names[labels$type == "synonymous" &
        labels$position >= 1 & !labels$wildtype %in% c("M", "W", "*")]
    if (length(reference_names) == 0) {{
        stop("No detected alternative-synonymous protein reference for replicate: ", pair$name)
    }}

  assay <- CreateAssayObject(
    counts    = count_mat,
    var.names = var_names,
    key       = experiment_key,
    rep       = rep_id,
    type      = experiment_type
  )

    assay <- FilterData(assay, na.rmax = 0.5, min.count = 5)
    assay <- ImputeData(assay, impute.method = "knn", na.rmax = 0.5)
    reference_index <- match(reference_names, assay@var.names)
    if (anyNA(reference_index)) {{
        stop("Synonymous reference did not survive constructor/filtering for replicate: ", pair$name)
    }}
    reference_counts <- assay@counts[reference_index, , drop = FALSE]
    expected_reference <- count_mat[match(reference_names, var_names), , drop = FALSE]
    if (!identical(unname(reference_counts), unname(expected_reference))) {{
        stop("Synonymous reference counts changed during filtering/imputation: ", pair$name)
    }}
    reference_total <- colSums(reference_counts)
    if (any(!is.finite(reference_total)) || any(reference_total <= 0)) {{
        stop("Pooled synonymous reference must be positive in both samples: ", pair$name)
    }}
    assay <- NormalizeData(
        assay,
        normalization.method = "wt",
        wt.var.names = reference_names,
        wt.rm = FALSE
    )
    expected_normalized <- log(sweep(assay@counts + 0.5, 2, reference_total + 0.5, "/"))
    expected_normalized <- sweep(expected_normalized, 1, expected_normalized[, 1], "-")
    normalization_error <- max(abs(unname(assay@norm.counts) - unname(expected_normalized)))
    if (!is.finite(normalization_error) || normalization_error > 1e-10) {{
        stop("Pooled-reference normalization check failed for replicate: ", pair$name)
    }}
    reference_rows[[rep_id]] <- data.frame(
        replicate = pair$name, variant = reference_names,
        position = labels$position[match(reference_names, var_names)],
        c_0 = reference_counts[, 1], c_1 = reference_counts[, 2]
    )
    reference_summary[[rep_id]] <- data.frame(
        replicate = pair$name, n_reference = length(reference_names),
        input_syn_sum = reference_total[1], selected_syn_sum = reference_total[2]
    )
    normalization_checks[[rep_id]] <- data.frame(
        replicate = pair$name, max_normalization_error = normalization_error
    )
    cat("  Pooled reference:", length(reference_names), "alternative-synonymous rows\\n")

  if (is.null(rosace)) {{
    rosace <- CreateRosaceObject(object = assay)
  }} else {{
    rosace <- AddAssayData(object = rosace, assay = assay)
  }}

  cat("  Assay", paste0(experiment_key, "_", rep_id), "added\\n")
}}

cat("\\nAll", length(experiment_pairs), "Assays created.\\n")
cat("Assay names:", paste(names(rosace@assays), collapse = ", "), "\\n")
cat("Normalization complete\\n")
write_csv(bind_rows(reference_rows), file.path(results_dir, "normalization_reference_rows.csv"))
write_csv(bind_rows(reference_summary), file.path(results_dir, "normalization_reference_summary.csv"))
write_csv(bind_rows(normalization_checks), file.path(results_dir, "normalization_checks.csv"))

# =============================================================================
# STEP 3: Integrate into AssaySet
# =============================================================================

cat("\\n========================================\\n")
cat("STEP 3: Integrating replicates into AssaySet\\n")
cat("========================================\\n\\n")

rosace <- IntegrateData(object = rosace, key = experiment_key)
cat("Integration complete. AssaySet name:", names(rosace@assay.sets), "\\n")

# =============================================================================
# STEP 4: Parse variant metadata
# =============================================================================

cat("\\n========================================\\n")
cat("STEP 4: Parsing variant metadata\\n")
cat("========================================\\n\\n")

labels <- annotate_variants(rosace@var.data$variants)
rosace@var.data <- rosace@var.data %>%
  mutate(
        wildtype = labels$wildtype,
        position = labels$position,
        mutation = labels$mutation,
        type = labels$type
  )

cat("Variant metadata:\\n")
print(head(rosace@var.data, 10))
cat("\\nMutation type counts:\\n")
print(table(rosace@var.data$type))

write_csv(ExtractVarAssaySet(rosace, experiment_key), file.path(results_dir, "variant_metadata.csv"))
saveRDS(rosace, file.path(results_dir, "prepared_rosace.rds"))
source_files <- unlist(lapply(experiment_pairs, function(pair) c(pair$input, pair$selected)),
                                             use.names = FALSE)
script_argument <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
source_files <- unique(c(source_files, sub("^--file=", "", script_argument)))
source_files <- normalizePath(source_files, mustWork = TRUE)
write_csv(data.frame(path = source_files, md5 = unname(tools::md5sum(source_files))),
                    file.path(results_dir, "source_manifest.csv"))
capture.output(sessionInfo(), file = file.path(results_dir, "R_session_info.txt"))
namespace <- asNamespace("rosaceAA")
capture.output(for (name in c("NormalizeData.matrix", "wtNormalize", "RunRosace.Rosace",
    "helperRunRosaceGrowth", "MCMCRunStan", "GenRosaceInput.AssaySetGrowth", "imputeAssaysCountKNN")) {{
        cat("\\n", name, "\\n"); print(get(name, namespace))
    }}, file = file.path(results_dir, "installed_fit_functions.txt"))
writeLines(c(
    "Reference: pooled detected alternative-synonymous codons; exact-WT codons excluded; wt.rm=FALSE",
    "Protein reference excludes M/W and terminal stop positions; other terminal variant rows retained",
    "No design whitelist, inferred error removal, or post-fit zero-centering",
    "Original ROSACE1/ROSACE2/ROSACE3 and SLR retained; default plots use ROSACE3",
    "Package sampler defaults unchanged; inspect each model's actual_sampler_metadata.txt and diagnostics",
    paste("rosaceAA_version", packageVersion("rosaceAA")),
    paste("cmdstan_version", cmdstanr::cmdstan_version())
), file.path(results_dir, "settings.txt"))

save_fit_evidence <- function(result, directory) {{
    result$fit$save_output_files(dir = directory)
    capture.output(result$fit$diagnostic_summary(), file = file.path(directory, "sampler_diagnostics.txt"))
    capture.output(str(result$fit$metadata()), file = file.path(directory, "actual_sampler_metadata.txt"))
    write_csv(result$fit$summary(), file.path(directory, "posterior_diagnostics.csv"))
}}

# =============================================================================
# STEP 5: Run RosaceAA models on the integrated AssaySet
# =============================================================================

cat("\\n========================================\\n")
cat("STEP 5: Running RosaceAA Bayesian model (AssaySet)\\n")
cat("========================================\\n\\n")

options(cmdstanr_write_stan_file_dir = normalizePath(results_dir))

# Model 1: Position-specific effects
cat("Running Model 1 (position effects)...\\n")
fit_result <- RunRosace(
  object    = rosace,
  name      = experiment_key,
  type      = "AssaySet",
  savedir   = file.path(results_dir, "model1"),
  pos.col   = "position",
  ctrl.col  = "type",
  ctrl.name = "synonymous",
  stop.col  = "type",
  stop.name = "nonsense",
    install   = FALSE,
    debug     = TRUE
)
save_fit_evidence(fit_result, file.path(results_dir, "model1"))
rosace <- AddScoreData(rosace, score = fit_result$score)
cat("Model 1 complete\\n")

# Model 2: Position + BLOSUM substitution effects (global)
cat("Running Model 2 (position + BLOSUM, global)...\\n")
fit_result <- RunRosace(
  object    = rosace,
  name      = experiment_key,
  type      = "AssaySet",
  savedir   = file.path(results_dir, "model2"),
  pos.col   = "position",
  ctrl.col  = "type",
  ctrl.name = "synonymous",
  stop.col  = "type",
  stop.name = "nonsense",
  wt.col    = "wildtype",
  mut.col   = "mutation",
  aa.code   = "single",
  pos.act   = FALSE,
    install   = FALSE,
    debug     = TRUE
)
save_fit_evidence(fit_result, file.path(results_dir, "model2"))
rosace <- AddScoreData(rosace, score = fit_result$score)
cat("Model 2 complete\\n")

# Model 3: Position + BLOSUM substitution effects (position-activated)
cat("Running Model 3 (position + BLOSUM, activated)...\\n")
fit_result <- RunRosace(
  object    = rosace,
  name      = experiment_key,
  type      = "AssaySet",
  savedir   = file.path(results_dir, "model3"),
  pos.col   = "position",
  ctrl.col  = "type",
  ctrl.name = "synonymous",
  stop.col  = "type",
  stop.name = "nonsense",
  wt.col    = "wildtype",
  mut.col   = "mutation",
  aa.code   = "single",
  pos.act   = TRUE,
    install   = FALSE,
    debug     = TRUE
)
save_fit_evidence(fit_result, file.path(results_dir, "model3"))
rosace <- AddScoreData(rosace, score = fit_result$score)
cat("Model 3 complete\\n")
model_sources <- list.files(results_dir, pattern = "\\\\.stan$", full.names = TRUE)
write_csv(data.frame(path = model_sources, md5 = unname(tools::md5sum(model_sources))),
                    file.path(results_dir, "model_source_manifest.csv"))

# =============================================================================
# STEP 6: Extract and save scores
# =============================================================================

cat("\\n========================================\\n")
cat("STEP 6: Extracting scores\\n")
cat("========================================\\n\\n")

scores_m1 <- OutputScore(
  rosace,
  name = paste0(experiment_key, "_ROSACE1"),
  pos.info = TRUE,
  sig.test = 0.05
)

scores_m2 <- OutputScore(
  rosace,
  name = paste0(experiment_key, "_ROSACE2"),
  pos.info = TRUE,
  blosum.info = TRUE,
  sig.test = 0.05
)

scores_m3 <- OutputScore(
  rosace,
  name = paste0(experiment_key, "_ROSACE3"),
  pos.info = TRUE,
  blosum.info = TRUE,
  sig.test = 0.05
)

write_csv(scores_m1$df_variant, file.path(scores_dir, "scores_model1_variant.csv"))
write_csv(scores_m1$df_position, file.path(scores_dir, "scores_model1_position.csv"))
write_csv(scores_m2$df_variant, file.path(scores_dir, "scores_model2_variant.csv"))
write_csv(scores_m2$df_position, file.path(scores_dir, "scores_model2_position.csv"))
write_csv(scores_m3$df_variant, file.path(scores_dir, "scores_model3_variant.csv"))
write_csv(scores_m3$df_position, file.path(scores_dir, "scores_model3_position.csv"))

cat("Score tables saved to:", scores_dir, "\\n")
cat("\\nModel 3 variant scores (first 10):\\n")
print(head(scores_m3$df_variant, 10))

# =============================================================================
# STEP 7: Generate plots
# =============================================================================

cat("\\n========================================\\n")
cat("STEP 7: Generating plots\\n")
cat("========================================\\n\\n")

cat("Generating heatmap...\\n")
scoreHeatmap(
    data      = scores_m3$df_variant,
  savedir   = plots_dir,
  pos.col   = "position",
  wt.col    = "wildtype",
  mut.col   = "mutation",
  type.col  = "type",
  score.col = "mean",
  ctrl.name = "synonymous",
  npos      = 50,
  ncol      = 1,
  pos.step  = 5,
  c.pallete = "RdBu",
  c.scale   = list(mid = 0, rev = TRUE),
  ht        = 11,
  wd        = 20,
  name      = "{project}_enrichment_heatmap",
  savepdf   = TRUE,
  show      = FALSE
)
cat("Heatmap saved\\n")

cat("Generating violin plots...\\n")
scoreVlnplot(
    data      = scores_m3$df_variant,
  savedir   = plots_dir,
  pos.col   = "position",
  wt.col    = "wildtype",
  score.col = "mean",
  jitter    = TRUE,
  c.fill    = "lightblue",
  npos      = 50,
  ncol      = 1,
  pos.step  = 1,
  name      = "{project}_violin",
  savepdf   = TRUE,
  show      = FALSE
)
cat("Violin plots saved\\n")

cat("Generating density plot...\\n")
scoreDensity(
    data      = scores_m3$df_variant,
  savedir   = plots_dir,
  type.col  = "type",
  score.col = "mean",
  name      = "{project}_density",
  savepdf   = TRUE
)
cat("Density plot saved\\n")

# =============================================================================
# STEP 8: SLR baseline
# =============================================================================

cat("\\n========================================\\n")
cat("STEP 8: Running SLR baseline\\n")
cat("========================================\\n\\n")

rosace <- runSLR(
  rosace,
  name = experiment_key,
  type = "AssaySet"
)

scores_slr <- OutputScore(rosace, name = paste0(experiment_key, "_SLR"))
write_csv(scores_slr, file.path(scores_dir, "scores_SLR.csv"))
cat("SLR scores saved\\n")

# Save the Rosace object
saveRDS(rosace, file = file.path(results_dir, "rosace_object.rds"))
cat("Rosace object saved\\n")

# =============================================================================
# SUMMARY
# =============================================================================

cat("\\n========================================\\n")
cat("ANALYSIS COMPLETE ({len(experiments)} replicates, integrated AssaySet — {project})\\n")
cat("========================================\\n")
cat("\\nReplicates analyzed jointly:\\n")
for (i in seq_along(experiment_pairs)) {{
  cat("  Rep", i, ":", experiment_pairs[[i]]$name, "\\n")
}}
cat("\\nOutput files:\\n")
cat("  Score tables:  ", scores_dir, "/\\n")
cat("  Plots:         ", plots_dir, "/\\n")
cat("  MCMC results:  ", results_dir, "/\\n")
cat("\\nModels run:\\n")
cat("  Model 1 (ROSACE1): Position effects only\\n")
cat("  Model 2 (ROSACE2): Position + BLOSUM, global\\n")
cat("  Model 3 (ROSACE3): Position + BLOSUM, position-activated\\n")
cat("  SLR:               Simple linear regression baseline\\n")
'''


# ── HGVS-compatible CSV export ───────────────────────────────────────

def _load_mutation_summary(csv_path: str):
    """Load a result_mutation_summary.csv into a list of row dicts."""
    import csv
    rows = []
    with open(csv_path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


# Standard codon table (1-letter)
_CODON_TO_AA1 = {
    'GCT': 'A', 'GCC': 'A', 'GCA': 'A', 'GCG': 'A',
    'CGT': 'R', 'CGC': 'R', 'CGA': 'R', 'CGG': 'R', 'AGA': 'R', 'AGG': 'R',
    'AAT': 'N', 'AAC': 'N',
    'GAT': 'D', 'GAC': 'D',
    'TGT': 'C', 'TGC': 'C',
    'GAA': 'E', 'GAG': 'E',
    'CAA': 'Q', 'CAG': 'Q',
    'GGT': 'G', 'GGC': 'G', 'GGA': 'G', 'GGG': 'G',
    'CAT': 'H', 'CAC': 'H',
    'ATT': 'I', 'ATC': 'I', 'ATA': 'I',
    'TTA': 'L', 'TTG': 'L', 'CTT': 'L', 'CTC': 'L', 'CTA': 'L', 'CTG': 'L',
    'AAA': 'K', 'AAG': 'K',
    'ATG': 'M',
    'TTT': 'F', 'TTC': 'F',
    'CCT': 'P', 'CCC': 'P', 'CCA': 'P', 'CCG': 'P',
    'TCT': 'S', 'TCC': 'S', 'TCA': 'S', 'TCG': 'S', 'AGT': 'S', 'AGC': 'S',
    'ACT': 'T', 'ACC': 'T', 'ACA': 'T', 'ACG': 'T',
    'TGG': 'W',
    'TAT': 'Y', 'TAC': 'Y',
    'GTT': 'V', 'GTC': 'V', 'GTA': 'V', 'GTG': 'V',
    'TAA': 'X', 'TAG': 'X', 'TGA': 'X',  # Stop → X for 1-letter
}

# 3-letter table
_CODON_TO_AA3 = {
    'GCT': 'Ala', 'GCC': 'Ala', 'GCA': 'Ala', 'GCG': 'Ala',
    'CGT': 'Arg', 'CGC': 'Arg', 'CGA': 'Arg', 'CGG': 'Arg', 'AGA': 'Arg', 'AGG': 'Arg',
    'AAT': 'Asn', 'AAC': 'Asn',
    'GAT': 'Asp', 'GAC': 'Asp',
    'TGT': 'Cys', 'TGC': 'Cys',
    'GAA': 'Glu', 'GAG': 'Glu',
    'CAA': 'Gln', 'CAG': 'Gln',
    'GGT': 'Gly', 'GGC': 'Gly', 'GGA': 'Gly', 'GGG': 'Gly',
    'CAT': 'His', 'CAC': 'His',
    'ATT': 'Ile', 'ATC': 'Ile', 'ATA': 'Ile',
    'TTA': 'Leu', 'TTG': 'Leu', 'CTT': 'Leu', 'CTC': 'Leu', 'CTA': 'Leu', 'CTG': 'Leu',
    'AAA': 'Lys', 'AAG': 'Lys',
    'ATG': 'Met',
    'TTT': 'Phe', 'TTC': 'Phe',
    'CCT': 'Pro', 'CCC': 'Pro', 'CCA': 'Pro', 'CCG': 'Pro',
    'TCT': 'Ser', 'TCC': 'Ser', 'TCA': 'Ser', 'TCG': 'Ser', 'AGT': 'Ser', 'AGC': 'Ser',
    'ACT': 'Thr', 'ACC': 'Thr', 'ACA': 'Thr', 'ACG': 'Thr',
    'TGG': 'Trp',
    'TAT': 'Tyr', 'TAC': 'Tyr',
    'GTT': 'Val', 'GTC': 'Val', 'GTA': 'Val', 'GTG': 'Val',
    'TAA': 'Ter', 'TAG': 'Ter', 'TGA': 'Ter',  # Stop → Ter for 3-letter
}

# Canonical amino acid order for HGVS output rows
_AA1_ORDER = list("ACDEFGHIKLMNPQRSTVWYX")
_AA3_ORDER = [
    "Ala", "Cys", "Asp", "Glu", "Phe", "Gly", "His", "Ile", "Lys", "Leu",
    "Met", "Asn", "Pro", "Gln", "Arg", "Ser", "Thr", "Val", "Trp", "Tyr", "Ter",
]


def _summarize_csv_to_aa_counts(csv_path: str, codon_table: dict,
                                cds_start: int = 0, cds_end: int = 0) -> dict:
    """Read a mutation_summary.csv and return {aa_pos_1indexed: {aa_label: count}}.

    Codon-level counts are summed per amino acid.  The WT codon row's ori_seq
    is translated to determine the WT amino acid at each position.

    If cds_start < cds_end, only codon_location values within [cds_start, cds_end)
    are included, and amino acid positions are numbered relative to the CDS start.
    Otherwise all positions with codon_location >= 0 are included.

    Returns also the wt_aa per position.
    """
    rows = _load_mutation_summary(csv_path)
    # All 64 codon column names
    nucleotides = ['A', 'T', 'C', 'G']
    all_codons = [n1 + n2 + n3 for n1 in nucleotides for n2 in nucleotides for n3 in nucleotides]

    use_cds_filter = cds_end > cds_start

    aa_counts = {}  # pos (1-indexed) -> {aa_label: count}
    wt_aa_map = {}  # pos (1-indexed) -> wt_aa_label
    pos_idx = 0

    for row in rows:
        codon_loc = int(row['codon_location'])
        if codon_loc < 0:
            continue  # skip metadata rows

        if use_cds_filter:
            if codon_loc < cds_start or codon_loc >= cds_end:
                continue
            pos_idx = (codon_loc - cds_start) // 3 + 1
        else:
            pos_idx += 1

        ori_seq = row['ori_seq'].upper()
        wt_aa = codon_table.get(ori_seq, '?')
        wt_aa_map[pos_idx] = wt_aa

        # Sum codon counts by amino acid
        aa_sum = {}
        for codon in all_codons:
            if codon not in row:
                continue
            count = int(row[codon])
            aa = codon_table.get(codon, '?')
            if aa == '?':
                continue
            aa_sum[aa] = aa_sum.get(aa, 0) + count

        aa_counts[pos_idx] = aa_sum

    return aa_counts, wt_aa_map


def generate_hgvs_csv(
    project: str,
    output_folder: str,
    experiments: list,
    use_three_letter: bool = False,
    cds_start: int = 0,
    cds_end: int = 0,
) -> str:
    """Generate an HGVS-compatible CSV with flattened mutation rows and sample columns.

    Each row is a mutation like A1S (1-letter) or Ala1Ser (3-letter).
    Each column (after the mutation label) is a sample from the experiment pairs.
    Values are summed amino-acid-level counts from the codon-level mutation_summary.csv.

    When cds_start < cds_end, only codon positions within the CDS region are
    included and amino acid positions are numbered relative to the CDS start.

    Parameters
    ----------
    project : str
        Project name (used in output filename).
    output_folder : str
        Top-level output folder.
    experiments : list of dict
        Each dict has keys: exp_name, input_sample, exp_sample, input_dir, exp_dir.
    use_three_letter : bool
        If True, use 3-letter AA codes (e.g. Ala1Ser); if False, 1-letter (e.g. A1S).
    cds_start : int
        CDS start nucleotide offset (0-based). 0 means not set.
    cds_end : int
        CDS end nucleotide offset (0-based, exclusive). 0 means not set.

    Returns
    -------
    str
        Path to the generated CSV file.
    """
    import csv as csv_mod

    codon_table = _CODON_TO_AA3 if use_three_letter else _CODON_TO_AA1
    aa_order = _AA3_ORDER if use_three_letter else _AA1_ORDER

    # Collect all sample dirs and names
    # Each experiment pair contributes two samples: input and exp
    samples = []  # list of (sample_label, csv_path)
    for exp in experiments:
        inp_label = f"{exp['exp_name']}_{exp['input_sample']}"
        exp_label = f"{exp['exp_name']}_{exp['exp_sample']}"
        inp_csv = os.path.join(exp['input_dir'], "result_mutation_summary.csv")
        exp_csv = os.path.join(exp['exp_dir'], "result_mutation_summary.csv")
        samples.append((inp_label, inp_csv))
        samples.append((exp_label, exp_csv))

    # Deduplicate: if same CSV path appears multiple times, keep first label
    seen_paths = {}
    unique_samples = []
    for label, path in samples:
        if path not in seen_paths:
            seen_paths[path] = label
            unique_samples.append((label, path))
    samples = unique_samples

    # Load AA counts for each sample
    sample_data = {}  # label -> (aa_counts, wt_aa_map)
    n_positions = 0
    for label, csv_path in samples:
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"mutation_summary.csv not found: {csv_path}")
        aa_counts, wt_aa_map = _summarize_csv_to_aa_counts(
            csv_path, codon_table, cds_start=cds_start, cds_end=cds_end)
        sample_data[label] = (aa_counts, wt_aa_map)
        n_positions = max(n_positions, max(aa_counts.keys()) if aa_counts else 0)

    if n_positions == 0:
        raise ValueError("No codon positions found in the mutation summary files.")

    # Use WT from the first sample to define row labels
    first_label = samples[0][0]
    _, ref_wt_map = sample_data[first_label]

    # Build row order: for each position, for each possible mutant AA (excluding WT)
    row_labels = []
    for pos in range(1, n_positions + 1):
        wt_aa = ref_wt_map.get(pos, '?')
        for mut_aa in aa_order:
            if mut_aa == wt_aa:
                continue  # skip WT→WT (synonymous)
            row_labels.append((pos, wt_aa, mut_aa))

    # Write CSV
    project_dir = os.path.join(output_folder, project)
    os.makedirs(project_dir, exist_ok=True)
    letter_tag = "3letter" if use_three_letter else "1letter"
    out_path = os.path.join(project_dir, f"hgvs_{project}_{letter_tag}.csv")

    sample_labels = [label for label, _ in samples]

    with open(out_path, 'w', newline='') as f:
        writer = csv_mod.writer(f)
        writer.writerow(["mutation"] + sample_labels)

        for pos, wt_aa, mut_aa in row_labels:
            mutation_name = f"{wt_aa}{pos}{mut_aa}"
            row_values = [mutation_name]
            for label, _ in samples:
                aa_counts, _ = sample_data[label]
                pos_data = aa_counts.get(pos, {})
                count = pos_data.get(mut_aa, 0)
                row_values.append(count)
            writer.writerow(row_values)

    return out_path


# ── CLI ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate downstream analysis scripts for a DMS project.\n\n"
                    "Each selected tool gets its own shell script plus any required\n"
                    "config/design files.  If none of --dimsum, --enrich2, --rosaceaa\n"
                    "are specified, all three are generated.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--project", required=True,
                        help="Project name (e.g. GroupEE)")
    parser.add_argument("--output-folder", default="d_GoF",
                        help="Top-level output folder (default: d_GoF). "
                             "Files are created in {output-folder}/{project}/")
    parser.add_argument("--input-name", required=True,
                        help="Input sample name (e.g. E6-EE1)")
    parser.add_argument("--exp-name", required=True,
                        help="Experiment sample name (e.g. E6-EE4)")
    parser.add_argument("--input-dir", required=True,
                        help="Pipeline run directory for input sample")
    parser.add_argument("--exp-dir", required=True,
                        help="Pipeline run directory for experiment sample")
    # Tool selection flags
    parser.add_argument("--dimsum", action="store_true",
                        help="Generate DimSum analysis script + design file.")
    parser.add_argument("--enrich2", action="store_true",
                        help="Generate Enrich2 analysis script + config JSON.")
    parser.add_argument("--rosaceaa", action="store_true",
                        help="Generate Rosace-AA R script + bash wrapper with heatmap.")
    # Sequence parameters
    parser.add_argument("--wt-dna", default="",
                        help="Wild-type CDS DNA sequence. If not provided, "
                             "attempts to read from --config YAML + template FASTA.")
    parser.add_argument("--wt-aa", default="",
                        help="Wild-type amino acid sequence (1-letter code). "
                             "If not provided, translated from --wt-dna.")
    parser.add_argument("--brackets", default="",
                        help="Space-separated bracket positions for heatmap plots.")
    parser.add_argument("--cds-start", type=int, default=0,
                        help="CDS start position in template (0-based, default: 0).")
    parser.add_argument("--cds-end", type=int, default=0,
                        help="CDS end position in template (0-based exclusive, "
                             "default: 0 = full length).")
    parser.add_argument("--config", default="",
                        help="Path to pipeline config YAML. Used to auto-detect "
                             "template_file_path, cds_start, cds_end, and derive "
                             "WT sequences when --wt-dna is not provided.")
    args = parser.parse_args()

    # If no tool flags specified, generate all
    gen_dimsum = args.dimsum
    gen_enrich2 = args.enrich2
    gen_rosace = args.rosaceaa
    if not gen_dimsum and not gen_enrich2 and not gen_rosace:
        gen_dimsum = gen_enrich2 = gen_rosace = True

    # Resolve WT sequences: CLI flags > config YAML + template FASTA > empty
    wt_dna = args.wt_dna
    wt_aa = args.wt_aa
    cds_start = args.cds_start
    cds_end = args.cds_end
    brackets = args.brackets

    if args.config and os.path.isfile(args.config):
        import yaml as _yaml
        with open(args.config, 'r') as _cf:
            _cfg = _yaml.safe_load(_cf) or {}
        if cds_start == 0 and 'cdn_template_cds_start' in _cfg:
            cds_start = _cfg['cdn_template_cds_start']
        if cds_end == 0 and _cfg.get('cdn_template_cds_end') is not None:
            cds_end = _cfg['cdn_template_cds_end']
        if not wt_dna:
            _tpl_path = _cfg.get('template_file_path', '')
            if _tpl_path and os.path.isfile(_tpl_path):
                _seq_lines = []
                with open(_tpl_path, 'r') as _tf:
                    for _line in _tf:
                        _line = _line.strip()
                        if not _line or _line.startswith('>'):
                            continue
                        _seq_lines.append(_line)
                _full_seq = ''.join(_seq_lines).upper()
                _effective_end = cds_end if cds_end > 0 else len(_full_seq)
                wt_dna = _full_seq[cds_start:_effective_end]

    # Auto-translate DNA to AA if not provided
    if wt_dna and not wt_aa:
        from codon_analysis_util import CODON_TO_AA
        _aa_3to1 = {
            'Ala': 'A', 'Arg': 'R', 'Asn': 'N', 'Asp': 'D', 'Cys': 'C',
            'Glu': 'E', 'Gln': 'Q', 'Gly': 'G', 'His': 'H', 'Ile': 'I',
            'Leu': 'L', 'Lys': 'K', 'Met': 'M', 'Phe': 'F', 'Pro': 'P',
            'Ser': 'S', 'Thr': 'T', 'Trp': 'W', 'Tyr': 'Y', 'Val': 'V',
            'Stop': '*', 'Xaa': 'X',
        }
        _aa_list = []
        for _i in range(0, len(wt_dna) - 2, 3):
            _codon = wt_dna[_i:_i+3]
            _aa3 = CODON_TO_AA.get(_codon, 'Xaa')
            _aa_list.append(_aa_3to1.get(_aa3, 'X'))
        wt_aa = ''.join(_aa_list)

    # Build single experiment as list for the unified API
    experiments = [{
        "exp_name": f"{args.input_name}_vs_{args.exp_name}",
        "input_sample": args.input_name,
        "exp_sample": args.exp_name,
        "input_dir": args.input_dir,
        "exp_dir": args.exp_dir,
    }]

    paths = generate_downstream_scripts(
        project=args.project,
        output_folder=args.output_folder,
        experiments=experiments,
        dimsum=gen_dimsum,
        enrich2=gen_enrich2,
        rosace_aa=gen_rosace,
        wt_dna=wt_dna,
        wt_aa=wt_aa,
        brackets=brackets,
        cds_start=cds_start,
        cds_end=cds_end,
    )
    print(f"Generated {len(paths)} file(s) in {args.output_folder}/{args.project}/:")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
