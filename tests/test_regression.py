#!/usr/bin/env python3
"""Regression tests for dmstar CPU and GPU pipelines.

Runs the pipeline on the 50k-read test set and compares key outputs
against golden reference files in tests/golden_output/.

Usage:
    python -m pytest tests/test_regression.py -v
    python -m pytest tests/test_regression.py -v -m cpu      # CPU only
    python -m pytest tests/test_regression.py -v -m gpu      # GPU only
"""

import os
import sys
import shutil

import pytest

# Group GPU-containing files onto the same xdist worker to avoid VRAM contention
pytestmark = pytest.mark.xdist_group("gpu")

from conftest import (
    GOLDEN_CPU_DIR, GOLDEN_GPU_DIR,
    TEST_CONFIG_CPU, TEST_CONFIG_GPU,
    R1_PATH, R2_PATH,
    find_run_dir, parse_cumulative_stats, load_mutation_csv,
    run_pipeline, REGRESSION_STATS_FIELDS,
)


# ---------------------------------------------------------------------------
#  CPU Regression
# ---------------------------------------------------------------------------

@pytest.mark.cpu
class TestCPURegression:
    """Compare CPU pipeline output against golden reference."""

    def test_exit_sentinel_exists(self, cpu_run_dir):
        assert os.path.exists(os.path.join(cpu_run_dir, "program exit normally"))

    def test_cumulative_stats_match(self, cpu_run_dir):
        actual = parse_cumulative_stats(
            os.path.join(cpu_run_dir, "cumulative_analysis_stats.txt")
        )
        golden = parse_cumulative_stats(
            os.path.join(GOLDEN_CPU_DIR, "cumulative_analysis_stats.txt")
        )
        for field in REGRESSION_STATS_FIELDS:
            assert actual.get(field) == golden.get(field), (
                f"Mismatch for '{field}': actual={actual.get(field)}, "
                f"golden={golden.get(field)}"
            )

    def test_mutation_summary_shape(self, cpu_run_dir):
        actual = load_mutation_csv(
            os.path.join(cpu_run_dir, "result_mutation_summary.csv")
        )
        golden = load_mutation_csv(
            os.path.join(GOLDEN_CPU_DIR, "result_mutation_summary.csv")
        )
        assert len(actual) == len(golden)

    def test_mutation_summary_values(self, cpu_run_dir):
        actual = load_mutation_csv(
            os.path.join(cpu_run_dir, "result_mutation_summary.csv")
        )
        golden = load_mutation_csv(
            os.path.join(GOLDEN_CPU_DIR, "result_mutation_summary.csv")
        )
        for i, (a_row, g_row) in enumerate(zip(actual, golden)):
            assert a_row == g_row, f"Row {i} mismatch.\nActual:  {a_row}\nGolden:  {g_row}"

    def test_codon_frequencies_exist(self, cpu_run_dir):
        assert os.path.exists(
            os.path.join(cpu_run_dir, "result_mutation_codon_frequencies.csv")
        )

    def test_pipeline_stats_exist(self, cpu_run_dir):
        for fname in ["pipeline_stats.csv", "pipeline_stats_cumulative_transposed.csv"]:
            assert os.path.exists(os.path.join(cpu_run_dir, fname)), f"Missing: {fname}"


# ---------------------------------------------------------------------------
#  GPU Regression
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def gpu_run_dir(tmp_path_factory, request):
    """Run the GPU pipeline once and return the output run directory."""
    out_base = str(tmp_path_factory.mktemp("gpu_output"))
    result = run_pipeline("main_workflow.py", [
        "--config", TEST_CONFIG_GPU,
        "--base_output_dir", out_base,
        "--r1_file_path", R1_PATH,
        "--r2_file_path", R2_PATH,
    ])
    assert result.returncode == 0, (
        f"GPU pipeline failed (rc={result.returncode}).\n"
        f"STDOUT:\n{result.stdout[-2000:]}\n"
        f"STDERR:\n{result.stderr[-2000:]}"
    )
    yield find_run_dir(out_base)
    if not request.config.getoption("--keep-output"):
        shutil.rmtree(out_base, ignore_errors=True)


@pytest.mark.gpu
class TestGPURegression:
    """Compare GPU pipeline output against golden reference."""

    def test_exit_sentinel_exists(self, gpu_run_dir):
        assert os.path.exists(os.path.join(gpu_run_dir, "program exit normally"))

    def test_cumulative_stats_match(self, gpu_run_dir):
        actual = parse_cumulative_stats(
            os.path.join(gpu_run_dir, "cumulative_analysis_stats.txt")
        )
        golden = parse_cumulative_stats(
            os.path.join(GOLDEN_GPU_DIR, "cumulative_analysis_stats.txt")
        )
        for field in REGRESSION_STATS_FIELDS:
            assert actual.get(field) == golden.get(field), (
                f"Mismatch for '{field}': actual={actual.get(field)}, "
                f"golden={golden.get(field)}"
            )

    def test_mutation_summary_shape(self, gpu_run_dir):
        actual = load_mutation_csv(
            os.path.join(gpu_run_dir, "result_mutation_summary.csv")
        )
        golden = load_mutation_csv(
            os.path.join(GOLDEN_GPU_DIR, "result_mutation_summary.csv")
        )
        assert len(actual) == len(golden)

    def test_mutation_summary_values(self, gpu_run_dir):
        actual = load_mutation_csv(
            os.path.join(gpu_run_dir, "result_mutation_summary.csv")
        )
        golden = load_mutation_csv(
            os.path.join(GOLDEN_GPU_DIR, "result_mutation_summary.csv")
        )
        for i, (a_row, g_row) in enumerate(zip(actual, golden)):
            assert a_row == g_row, f"Row {i} mismatch.\nActual:  {a_row}\nGolden:  {g_row}"

    def test_codon_frequencies_exist(self, gpu_run_dir):
        assert os.path.exists(
            os.path.join(gpu_run_dir, "result_mutation_codon_frequencies.csv")
        )

    def test_pipeline_stats_exist(self, gpu_run_dir):
        for fname in ["pipeline_stats.csv", "pipeline_stats_cumulative_transposed.csv"]:
            assert os.path.exists(os.path.join(gpu_run_dir, fname)), f"Missing: {fname}"


# ---------------------------------------------------------------------------
#  Direct execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
