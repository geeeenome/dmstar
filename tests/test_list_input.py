#!/usr/bin/env python3
"""Tests for list input mode (fastq_paired_list).

Runs main_workflow.py with --input_mode fastq_paired_list using split
20k+30k FASTQ files listed in text files. The combined result should
match the 50k single-pair golden output (CPU).

Usage:
    python -m pytest tests/test_list_input.py -v
"""

import os
import sys
import shutil

import pytest

from conftest import (
    GOLDEN_CPU_DIR,
    TEST_CONFIG_CPU,
    R1_LIST_PATH, R2_LIST_PATH,
    find_run_dir, parse_cumulative_stats, load_mutation_csv,
    run_pipeline, REGRESSION_STATS_FIELDS,
)


# ---------------------------------------------------------------------------
#  Fixture: run list-mode pipeline (CPU)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def list_cpu_run_dir(tmp_path_factory, request):
    """Run the CPU pipeline in list input mode and return the run directory."""
    out_base = str(tmp_path_factory.mktemp("list_cpu_output"))
    result = run_pipeline("main_workflow.py", [
        "--config", TEST_CONFIG_CPU,
        "--base_output_dir", out_base,
        "--input_mode", "fastq_paired_list",
        "--r1_list_path", R1_LIST_PATH,
        "--r2_list_path", R2_LIST_PATH,
    ])
    assert result.returncode == 0, (
        f"List-mode CPU pipeline failed (rc={result.returncode}).\n"
        f"STDOUT:\n{result.stdout[-2000:]}\n"
        f"STDERR:\n{result.stderr[-2000:]}"
    )
    yield find_run_dir(out_base)
    if not request.config.getoption("--keep-output"):
        shutil.rmtree(out_base, ignore_errors=True)


# ---------------------------------------------------------------------------
#  Tests
# ---------------------------------------------------------------------------

@pytest.mark.cpu
@pytest.mark.list_input
class TestListInputCPU:
    """List input mode (20k+30k) should produce same results as single 50k pair."""

    def test_exit_sentinel_exists(self, list_cpu_run_dir):
        assert os.path.exists(os.path.join(list_cpu_run_dir, "program exit normally"))

    def test_cumulative_stats_match_golden(self, list_cpu_run_dir):
        """Key stats from list mode should match the 50k golden CPU output."""
        actual = parse_cumulative_stats(
            os.path.join(list_cpu_run_dir, "cumulative_analysis_stats.txt")
        )
        golden = parse_cumulative_stats(
            os.path.join(GOLDEN_CPU_DIR, "cumulative_analysis_stats.txt")
        )
        for field in REGRESSION_STATS_FIELDS:
            assert actual.get(field) == golden.get(field), (
                f"Mismatch for '{field}': actual={actual.get(field)}, golden={golden.get(field)}"
            )

    def test_mutation_summary_matches_golden(self, list_cpu_run_dir):
        """Mutation summary from list mode should match golden CPU output."""
        actual = load_mutation_csv(
            os.path.join(list_cpu_run_dir, "result_mutation_summary.csv")
        )
        golden = load_mutation_csv(
            os.path.join(GOLDEN_CPU_DIR, "result_mutation_summary.csv")
        )
        assert len(actual) == len(golden), (
            f"Row count: actual={len(actual)}, golden={len(golden)}"
        )
        for i, (a_row, g_row) in enumerate(zip(actual, golden)):
            assert a_row == g_row, f"Row {i} mismatch.\nActual:  {a_row}\nGolden:  {g_row}"

    def test_output_files_exist(self, list_cpu_run_dir):
        for fname in [
            "result_mutation_summary.csv",
            "result_mutation_codon_frequencies.csv",
            "pipeline_stats.csv",
            "pipeline_stats_cumulative_transposed.csv",
        ]:
            assert os.path.exists(os.path.join(list_cpu_run_dir, fname)), f"Missing: {fname}"


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
