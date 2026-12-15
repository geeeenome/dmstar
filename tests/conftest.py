"""Shared fixtures and configuration for dmstar pytest suite.

Markers
-------
- ``cpu``        : CPU-only tests (always collected).
- ``gpu``        : Requires a CUDA GPU; skipped when ``--no-gpu`` is passed
                   or when no CUDA device is detected.
- ``blocks``     : Tests for the block-parallel orchestrator.
- ``list_input`` : Tests for the list (multi-file) input mode.

Usage
-----
Run CPU tests only (fast, no GPU needed)::

    python -m pytest tests/ -m cpu

Run all tests including GPU::

    python -m pytest tests/

Skip GPU tests explicitly::

    python -m pytest tests/ --no-gpu

Parallel execution (2 workers, GPU tests share one worker)::

    python -m pytest tests/ -n 2 --dist loadgroup
"""

import os
import sys
import csv
import subprocess
import shutil

import pytest

# ---------------------------------------------------------------------------
#  CLI option: --no-gpu
# ---------------------------------------------------------------------------

def pytest_addoption(parser):
    parser.addoption(
        "--no-gpu", action="store_true", default=False,
        help="Skip tests marked with @pytest.mark.gpu",
    )
    parser.addoption(
        "--keep-output", action="store_true", default=False,
        help="Retain pipeline output directories after tests finish "
             "(default: remove on success).",
    )


def pytest_configure(config):
    """Register custom markers."""
    # markers are also declared in pytest.ini; this is a fallback
    for m in ("cpu", "gpu", "blocks", "list_input"):
        config.addinivalue_line("markers", m)


def pytest_collection_modifyitems(config, items):
    """Auto-skip gpu-marked tests when --no-gpu or no CUDA device."""
    skip_gpu = config.getoption("--no-gpu")
    if not skip_gpu:
        # Try to detect CUDA
        try:
            from numba import cuda
            cuda.gpus.lst  # raises if no device
        except Exception:
            skip_gpu = True

    if skip_gpu:
        reason = pytest.mark.skip(reason="GPU not available or --no-gpu passed")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(reason)


# ---------------------------------------------------------------------------
#  Shared constants
# ---------------------------------------------------------------------------

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Test data paths
TEST_CONFIG_CPU = os.path.join(REPO_ROOT, "tests", "config_test_SURF4_cpu.yaml")
TEST_CONFIG_GPU = os.path.join(REPO_ROOT, "tests", "config_test_SURF4_gpu.yaml")
R1_PATH = os.path.join(REPO_ROOT, "tests", "SURF4-fastq", "E6_input_R1_50k.fastq.gz")
R2_PATH = os.path.join(REPO_ROOT, "tests", "SURF4-fastq", "E6_input_R2_50k.fastq.gz")
R1_20K_PATH = os.path.join(REPO_ROOT, "tests", "SURF4-fastq", "E6_input_R1_20k.fastq.gz")
R2_20K_PATH = os.path.join(REPO_ROOT, "tests", "SURF4-fastq", "E6_input_R2_20k.fastq.gz")
R1_30K_PATH = os.path.join(REPO_ROOT, "tests", "SURF4-fastq", "E6_input_R1_30k.fastq.gz")
R2_30K_PATH = os.path.join(REPO_ROOT, "tests", "SURF4-fastq", "E6_input_R2_30k.fastq.gz")
R1_LIST_PATH = os.path.join(REPO_ROOT, "tests", "SURF4-fastq", "E6_input_R1_list.txt")
R2_LIST_PATH = os.path.join(REPO_ROOT, "tests", "SURF4-fastq", "E6_input_R2_list.txt")
SAM_PATH = os.path.join(REPO_ROOT, "tests", "SURF4-fastq", "E6_input_50k_alignments.sam.gz")
MERGED_PATH = os.path.join(REPO_ROOT, "tests", "SURF4-fastq", "E6_input_50k_merged.fastq.gz")
TEST_CONFIG_SAM = os.path.join(REPO_ROOT, "tests", "config_test_SURF4_sam.yaml")
TEST_CONFIG_MERGED = os.path.join(REPO_ROOT, "tests", "config_test_SURF4_merged.yaml")

# Golden output directories
GOLDEN_CPU_DIR = os.path.join(
    REPO_ROOT, "tests", "golden_output", "E6_input_50k_cpu",
    "golden_cpu_50k_20260518",
)
GOLDEN_GPU_DIR = os.path.join(
    REPO_ROOT, "tests", "golden_output", "E6_input_50k_gpu",
    "golden_gpu_50k_20260518",
)

# Challenge test data paths
CHALLENGE_DIR = os.path.join(REPO_ROOT, "tests", "challenge-test-fastq")
CHALLENGE_CONFIG_STRICT = os.path.join(REPO_ROOT, "tests", "config_test_challenge_strict.yaml")
CHALLENGE_CONFIG_RELAXED = os.path.join(REPO_ROOT, "tests", "config_test_challenge_relaxed.yaml")

# Challenge golden output directories
_CHALLENGE_GOLDEN_BASE = os.path.join(REPO_ROOT, "tests", "golden_output", "challenge")
GOLDEN_CHALLENGE_PERFECT_STRICT = os.path.join(
    _CHALLENGE_GOLDEN_BASE, "perfect_strict",
    "golden_perfect_strict_20260518",
)
GOLDEN_CHALLENGE_N_INJECT_STRICT = os.path.join(
    _CHALLENGE_GOLDEN_BASE, "n_inject_strict",
    "golden_n_inject_strict_20260518",
)
GOLDEN_CHALLENGE_MISMATCH_STRICT = os.path.join(
    _CHALLENGE_GOLDEN_BASE, "mismatch_strict",
    "golden_mismatch_strict_20260518",
)
GOLDEN_CHALLENGE_N_INJECT_RELAXED = os.path.join(
    _CHALLENGE_GOLDEN_BASE, "n_inject_relaxed",
    "golden_n_inject_relaxed_20260518",
)
GOLDEN_CHALLENGE_MISMATCH_RELAXED = os.path.join(
    _CHALLENGE_GOLDEN_BASE, "mismatch_relaxed",
    "golden_mismatch_relaxed_20260518",
)
GOLDEN_CHALLENGE_CODON_POS_STRICT = os.path.join(
    _CHALLENGE_GOLDEN_BASE, "codon_pos_strict",
    "golden_codon_pos_strict_20260518",
)


# ---------------------------------------------------------------------------
#  Helper functions
# ---------------------------------------------------------------------------

def find_run_dir(base_dir: str) -> str:
    """Find the single run_* directory inside base_dir."""
    candidates = [
        d for d in os.listdir(base_dir)
        if d.startswith("run_") and os.path.isdir(os.path.join(base_dir, d))
    ]
    assert len(candidates) == 1, (
        f"Expected 1 run dir in {base_dir}, found {len(candidates)}: {candidates}"
    )
    return os.path.join(base_dir, candidates[0])


def parse_cumulative_stats(path: str) -> dict:
    """Parse cumulative_analysis_stats.txt into a dict."""
    stats = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("---"):
                break
            if ":" in line:
                key, val = line.split(":", 1)
                stats[key.strip()] = val.strip()
    return stats


def load_mutation_csv(path: str) -> list:
    """Load result_mutation_summary.csv as a list of dicts."""
    with open(path) as f:
        reader = csv.DictReader(f)
        return list(reader)


def run_pipeline(script: str, args: list, timeout: int = 300) -> subprocess.CompletedProcess:
    """Run a pipeline script and return the CompletedProcess."""
    cmd = [sys.executable, os.path.join(REPO_ROOT, script)] + args
    result = subprocess.run(
        cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout,
    )
    return result


# ---------------------------------------------------------------------------
#  Shared fixtures
# ---------------------------------------------------------------------------

def _make_pipeline_fixture(script, args_fn, timeout=300):
    """Factory for pipeline-running fixtures with automatic cleanup.

    Returns a module-scoped fixture that:
    1. Creates a temp dir, runs the pipeline, yields the run dir.
    2. On teardown, removes the output dir unless ``--keep-output`` was passed.
    """
    @pytest.fixture(scope="module")
    def _fixture(tmp_path_factory, request):
        out_base = str(tmp_path_factory.mktemp("pipeline_out"))
        result = run_pipeline(script, args_fn(out_base), timeout=timeout)
        assert result.returncode == 0, (
            f"Pipeline {script} failed (rc={result.returncode}).\n"
            f"STDOUT:\n{result.stdout[-2000:]}\n"
            f"STDERR:\n{result.stderr[-2000:]}"
        )
        run_dir = find_run_dir(out_base)
        yield run_dir
        if not request.config.getoption("--keep-output"):
            shutil.rmtree(out_base, ignore_errors=True)
    return _fixture


cpu_run_dir = _make_pipeline_fixture("main_workflow.py", lambda out: [
    "--config", TEST_CONFIG_CPU,
    "--base_output_dir", out,
    "--r1_file_path", R1_PATH,
    "--r2_file_path", R2_PATH,
])


# Key stats fields checked across all regression tests
REGRESSION_STATS_FIELDS = [
    "total_input_batch_alignments",
    "total_processed",
    "perfect_matches",
    "matched_length_with_mutations",
    "empty_alignments",
    "alignments_with_indels",
    "alignments_with_n",
    "alignments_end_before_cds",
    "alignments_start_after_cds",
]


merged_run_dir = _make_pipeline_fixture("main_workflow.py", lambda out: [
    "--config", TEST_CONFIG_MERGED,
    "--base_output_dir", out,
    "--r1_file_path", MERGED_PATH,
])
