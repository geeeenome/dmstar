#!/usr/bin/env python3
"""Tests for the block-parallel workflow (main_workflow_blocks.py).

Tests cover:
- Paired input (CPU): fastq_file_block mode
- List input (CPU): fastq_list_block mode
- Paired input (GPU): fastq_file_block mode with GPU merge/analysis

All results are compared against the CPU golden output for the 50k test set.

Usage:
    python -m pytest tests/test_blocks.py -v
    python -m pytest tests/test_blocks.py -v -m "blocks and cpu"
    python -m pytest tests/test_blocks.py -v -m "blocks and gpu"
"""

import os
import sys
import shutil

import pytest

# Group GPU-containing files onto the same xdist worker to avoid VRAM contention
pytestmark = pytest.mark.xdist_group("gpu")

from conftest import (
    GOLDEN_CPU_DIR,
    TEST_CONFIG_CPU, TEST_CONFIG_GPU,
    R1_PATH, R2_PATH,
    R1_LIST_PATH, R2_LIST_PATH,
    find_run_dir, parse_cumulative_stats, load_mutation_csv,
    run_pipeline, REGRESSION_STATS_FIELDS,
)


# ---------------------------------------------------------------------------
#  Fixtures
# ---------------------------------------------------------------------------

def _block_config(config_path, out_base):
    from config import Config

    config = Config.from_yaml(config_path)
    config.batch_size = 5000
    block_config_path = os.path.join(out_base, "blocks_config.yaml")
    config.to_yaml(block_config_path)
    return block_config_path


@pytest.fixture(scope="module")
def blocks_cpu_paired_run_dir(tmp_path_factory, request):
    """Run block-parallel CPU pipeline with paired input."""
    out_base = str(tmp_path_factory.mktemp("blocks_cpu_paired"))
    result = run_pipeline("main_workflow_blocks.py", [
        "--config", _block_config(TEST_CONFIG_CPU, out_base),
        "--base_output_dir", out_base,
        "--r1_file_path", R1_PATH,
        "--r2_file_path", R2_PATH,
        "--input_mode", "fastq_file_block",
        "--max_workers", "2",
    ], timeout=600)
    assert result.returncode == 0, (
        f"Block CPU paired pipeline failed (rc={result.returncode}).\n"
        f"STDOUT:\n{result.stdout[-2000:]}\n"
        f"STDERR:\n{result.stderr[-2000:]}"
    )
    yield find_run_dir(out_base)
    if not request.config.getoption("--keep-output"):
        shutil.rmtree(out_base, ignore_errors=True)


@pytest.fixture(scope="module")
def blocks_cpu_list_run_dir(tmp_path_factory, request):
    """Run block-parallel CPU pipeline with list input."""
    out_base = str(tmp_path_factory.mktemp("blocks_cpu_list"))
    result = run_pipeline("main_workflow_blocks.py", [
        "--config", _block_config(TEST_CONFIG_CPU, out_base),
        "--base_output_dir", out_base,
        "--input_mode", "fastq_list_block",
        "--r1_list_path", R1_LIST_PATH,
        "--r2_list_path", R2_LIST_PATH,
        "--max_workers", "2",
    ], timeout=600)
    assert result.returncode == 0, (
        f"Block CPU list pipeline failed (rc={result.returncode}).\n"
        f"STDOUT:\n{result.stdout[-2000:]}\n"
        f"STDERR:\n{result.stderr[-2000:]}"
    )
    yield find_run_dir(out_base)
    if not request.config.getoption("--keep-output"):
        shutil.rmtree(out_base, ignore_errors=True)


@pytest.fixture(scope="module")
def blocks_gpu_paired_run_dir(tmp_path_factory, request):
    """Run block-parallel GPU pipeline with paired input."""
    out_base = str(tmp_path_factory.mktemp("blocks_gpu_paired"))
    result = run_pipeline("main_workflow_blocks.py", [
        "--config", _block_config(TEST_CONFIG_GPU, out_base),
        "--base_output_dir", out_base,
        "--r1_file_path", R1_PATH,
        "--r2_file_path", R2_PATH,
        "--input_mode", "fastq_file_block",
        "--max_workers", "2",
    ], timeout=600)
    assert result.returncode == 0, (
        f"Block GPU paired pipeline failed (rc={result.returncode}).\n"
        f"STDOUT:\n{result.stdout[-2000:]}\n"
        f"STDERR:\n{result.stderr[-2000:]}"
    )
    yield find_run_dir(out_base)
    if not request.config.getoption("--keep-output"):
        shutil.rmtree(out_base, ignore_errors=True)


# ---------------------------------------------------------------------------
#  Block-Parallel CPU Paired Input Tests
# ---------------------------------------------------------------------------

@pytest.mark.cpu
@pytest.mark.blocks
class TestBlocksCPUPaired:
    """Block-parallel CPU pipeline with paired fastq input."""

    def test_exit_sentinel_exists(self, blocks_cpu_paired_run_dir):
        assert os.path.exists(
            os.path.join(blocks_cpu_paired_run_dir, "program exit normally")
        )

    def test_cumulative_stats_match_golden(self, blocks_cpu_paired_run_dir):
        actual = parse_cumulative_stats(
            os.path.join(blocks_cpu_paired_run_dir, "cumulative_analysis_stats.txt")
        )
        golden = parse_cumulative_stats(
            os.path.join(GOLDEN_CPU_DIR, "cumulative_analysis_stats.txt")
        )
        for field in REGRESSION_STATS_FIELDS:
            assert actual.get(field) == golden.get(field), (
                f"Mismatch for '{field}': actual={actual.get(field)}, golden={golden.get(field)}"
            )

    def test_mutation_summary_matches_golden(self, blocks_cpu_paired_run_dir):
        actual = load_mutation_csv(
            os.path.join(blocks_cpu_paired_run_dir, "result_mutation_summary.csv")
        )
        golden = load_mutation_csv(
            os.path.join(GOLDEN_CPU_DIR, "result_mutation_summary.csv")
        )
        assert len(actual) == len(golden)
        for i, (a_row, g_row) in enumerate(zip(actual, golden)):
            assert a_row == g_row, f"Row {i} mismatch.\nActual:  {a_row}\nGolden:  {g_row}"

    def test_output_files_exist(self, blocks_cpu_paired_run_dir):
        for fname in [
            "result_mutation_summary.csv",
            "result_mutation_codon_frequencies.csv",
            "pipeline_stats.csv",
        ]:
            assert os.path.exists(
                os.path.join(blocks_cpu_paired_run_dir, fname)
            ), f"Missing: {fname}"

@pytest.mark.cpu
@pytest.mark.blocks
class TestParentBlockReader:
    def test_preloaded_worker_does_not_open_fastq(self, monkeypatch):
        from main_workflow_blocks import _process_single_block
        import pe_io_block_reader

        def unexpected_read(*args, **kwargs):
            pytest.fail("A preloaded worker must not read FASTQ files")

        monkeypatch.setattr(pe_io_block_reader, "read_paired_fastq_block", unexpected_read)
        monkeypatch.setattr(pe_io_block_reader, "read_merged_fastq_block", unexpected_read)

        result = _process_single_block(
            block_id=0,
            r1_path="unused_R1.fastq",
            r2_path="unused_R2.fastq",
            start_record=0,
            end_record=1,
            config_dict={},
            template_seq_str="ATG",
            num_codons=1,
            read_pairs=[],
        )

        assert result["error"] is None
        assert result["n_records_read"] == 0

    @pytest.mark.parametrize("file_count, stop_early", [(1, False), (2, False), (2, True)])
    def test_parent_reads_consecutive_blocks_once(self, monkeypatch, file_count, stop_early):
        import dnaio
        import pe_io_block_reader
        from main_workflow_blocks import _read_blocks

        opened = []
        consumed = []
        closed = []

        class Reader:
            def __enter__(self):
                self.records = iter(
                    (dnaio.SequenceRecord(f"read{index}", "ATG", "III"),
                     dnaio.SequenceRecord(f"read{index}", "CAT", "III"))
                    for index in range(7)
                )
                return self

            def __iter__(self):
                return self

            def __next__(self):
                records = next(self.records)
                consumed.append(records[0].name)
                return records

            def __exit__(self, *args):
                closed.append(self)

        def open_reader(*args, **kwargs):
            reader = Reader()
            opened.append(reader)
            return reader

        def unexpected_readpair(*args, **kwargs):
            pytest.fail("The parent must transfer raw records, not construct ReadPair objects")

        pe_io_block_reader._close_paired_cache()
        monkeypatch.setattr(pe_io_block_reader.dnaio, "open", open_reader)
        monkeypatch.setattr(pe_io_block_reader, "ReadPair", unexpected_readpair)
        blocks = [dict(
            block_id=file_index * 4 + index,
            r1_path=f"R1_{file_index}.fastq",
            r2_path=f"R2_{file_index}.fastq",
            start_record=start,
            end_record=min(start + 2, 7),
            is_merged_input=False,
        ) for file_index in range(file_count)
          for index, start in enumerate(range(0, 7, 2))]

        block_reader = _read_blocks(blocks)
        try:
            batches = [next(block_reader)] if stop_early else list(block_reader)
        finally:
            block_reader.close()

        assert len(opened) == (1 if stop_early else file_count)
        expected_names = [f"read{index}" for index in range(2 if stop_early else 7)]
        assert consumed == expected_names * (1 if stop_early else file_count)
        expected_sizes = [2] if stop_early else [2, 2, 2, 1] * file_count
        assert [len(batch) for _, batch, _ in batches] == expected_sizes
        assert [index for index, _, _ in batches] == list(range(len(expected_sizes)))
        assert closed == opened

    @pytest.mark.parametrize("failure", [None, "error", "crash", "submit_crash", "exhausted"])
    def test_bounded_dispatch_and_buffered_retries(self, monkeypatch, tmp_path, failure):
        import logging
        from concurrent.futures import Future
        from concurrent.futures.process import BrokenProcessPool
        from types import SimpleNamespace
        import numpy as np
        import main_workflow_blocks as workflow

        config = workflow.Config(input_mode="subworker")
        config.input_mode = "fastq_file_block"
        config.template_file_path = "unused.fasta"
        config.r1_file_path = "unused_R1.fastq"
        config.r2_file_path = "unused_R2.fastq"
        config.cdn_template_cds_start = 1
        config.cdn_template_cds_end = 3
        config.batch_size = 1
        config.block_max_workers = 2
        config.block_max_retries = 1
        config.output_db_csvgz = False
        config.output_db_parquet = False

        read_blocks = []
        reader_closed = []
        submissions = {}
        pools = []
        waits = []

        def read_source(blocks, **kwargs):
            try:
                for index, block in enumerate(blocks):
                    batch = [object()]
                    read_blocks.append(batch)
                    yield index, batch, 0.01
            finally:
                reader_closed.append(True)

        class Pool:
            def __init__(self, max_workers):
                assert max_workers == 2
                self.broken = False
                self.closed = False
                pools.append(self)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.shutdown()

            def shutdown(self, wait=True):
                self.closed = True

            def submit(self, func, **kwargs):
                if self.broken:
                    raise BrokenProcessPool("simulated broken pool")
                if failure == "submit_crash" and len(pools) == 1 and kwargs["block_id"] == 4:
                    self.broken = True
                    raise BrokenProcessPool("simulated submission failure")
                assert func is workflow._process_single_block
                future = Future()
                submissions[future] = (self, kwargs)
                return future

        def complete_one(futures):
            futures = list(futures)
            assert len(futures) <= 4
            if not waits:
                assert len(read_blocks) == 4
            waits.append(len(futures))
            first_attempt = next((
                future for future in futures
                if submissions[future][1]["block_id"] == 0
                and sum(args["block_id"] == 0 for _, args in submissions.values()) == 1
            ), futures[-1])
            pool, args = submissions[first_attempt]
            if pool.broken or (failure == "crash" and len(waits) == 1):
                pool.broken = True
                first_attempt.set_exception(BrokenProcessPool("simulated worker crash"))
            elif failure == "exhausted" or (failure == "error" and len(waits) == 1):
                first_attempt.set_result({"error": "simulated block failure"})
            else:
                first_attempt.set_result(dict(
                    error=None,
                    n_records_read=1,
                    n_merged=1,
                    n_aligned=1,
                    mutation_array=np.ones((args["num_codons"], 68), dtype=np.int32),
                    analysis_stats={"total_processed": 1},
                    timings={"read": args["read_time"], "total": 0.1},
                ))
            return iter([first_attempt])

        monkeypatch.setattr(workflow, "create_output_directories", lambda **kwargs: str(tmp_path))
        monkeypatch.setattr(workflow, "load_template", lambda path: SimpleNamespace(seq="ATG"))
        monkeypatch.setattr(workflow, "get_fastq_row_count", lambda path: 40)
        monkeypatch.setattr(workflow, "_read_blocks", read_source)
        monkeypatch.setattr(workflow, "ProcessPoolExecutor", Pool)
        monkeypatch.setattr(workflow, "as_completed", complete_one)
        root_logger = logging.getLogger()
        old_handlers = root_logger.handlers[:]
        monkeypatch.setattr(root_logger, "handlers", root_logger.handlers[:])
        monkeypatch.setattr(root_logger, "level", root_logger.level)
        try:
            if failure == "exhausted":
                with pytest.raises(SystemExit) as raised:
                    workflow.main(config)
                assert raised.value.code == 1
            else:
                workflow.main(config)
        finally:
            for handler in root_logger.handlers:
                if handler not in old_handlers:
                    handler.close()

        assert len(read_blocks) == 10
        assert reader_closed == [True]
        assert all(pool.closed for pool in pools)
        assert len(pools) == (2 if failure in ("crash", "submit_crash") else 1)
        for _, args in submissions.values():
            assert args["read_pairs"] is read_blocks[args["block_id"]]
        assert (tmp_path / "program exit normally").exists() == (failure != "exhausted")
        progress = workflow.yaml.safe_load((tmp_path / "progress.yaml").read_text())
        assert progress["current"] == (0 if failure == "exhausted" else 10)
        assert progress["status"] == ("failed" if failure == "exhausted" else "completed")

# ---------------------------------------------------------------------------
#  Block-Parallel CPU List Input Tests
# ---------------------------------------------------------------------------

@pytest.mark.cpu
@pytest.mark.blocks
@pytest.mark.list_input
class TestBlocksCPUList:
    """Block-parallel CPU pipeline with list input (20k+30k)."""

    def test_exit_sentinel_exists(self, blocks_cpu_list_run_dir):
        assert os.path.exists(
            os.path.join(blocks_cpu_list_run_dir, "program exit normally")
        )

    def test_cumulative_stats_match_golden(self, blocks_cpu_list_run_dir):
        actual = parse_cumulative_stats(
            os.path.join(blocks_cpu_list_run_dir, "cumulative_analysis_stats.txt")
        )
        golden = parse_cumulative_stats(
            os.path.join(GOLDEN_CPU_DIR, "cumulative_analysis_stats.txt")
        )
        for field in REGRESSION_STATS_FIELDS:
            assert actual.get(field) == golden.get(field), (
                f"Mismatch for '{field}': actual={actual.get(field)}, golden={golden.get(field)}"
            )

    def test_mutation_summary_matches_golden(self, blocks_cpu_list_run_dir):
        actual = load_mutation_csv(
            os.path.join(blocks_cpu_list_run_dir, "result_mutation_summary.csv")
        )
        golden = load_mutation_csv(
            os.path.join(GOLDEN_CPU_DIR, "result_mutation_summary.csv")
        )
        assert len(actual) == len(golden)
        for i, (a_row, g_row) in enumerate(zip(actual, golden)):
            assert a_row == g_row, f"Row {i} mismatch.\nActual:  {a_row}\nGolden:  {g_row}"


# ---------------------------------------------------------------------------
#  Block-Parallel GPU Paired Input Tests
# ---------------------------------------------------------------------------

@pytest.mark.gpu
@pytest.mark.blocks
class TestBlocksGPUPaired:
    """Block-parallel GPU pipeline with paired fastq input."""

    def test_exit_sentinel_exists(self, blocks_gpu_paired_run_dir):
        assert os.path.exists(
            os.path.join(blocks_gpu_paired_run_dir, "program exit normally")
        )

    def test_cumulative_stats_match_golden(self, blocks_gpu_paired_run_dir):
        actual = parse_cumulative_stats(
            os.path.join(blocks_gpu_paired_run_dir, "cumulative_analysis_stats.txt")
        )
        golden = parse_cumulative_stats(
            os.path.join(GOLDEN_CPU_DIR, "cumulative_analysis_stats.txt")
        )
        for field in REGRESSION_STATS_FIELDS:
            assert actual.get(field) == golden.get(field), (
                f"Mismatch for '{field}': actual={actual.get(field)}, golden={golden.get(field)}"
            )

    def test_mutation_summary_matches_golden(self, blocks_gpu_paired_run_dir):
        actual = load_mutation_csv(
            os.path.join(blocks_gpu_paired_run_dir, "result_mutation_summary.csv")
        )
        golden = load_mutation_csv(
            os.path.join(GOLDEN_CPU_DIR, "result_mutation_summary.csv")
        )
        assert len(actual) == len(golden)
        for i, (a_row, g_row) in enumerate(zip(actual, golden)):
            assert a_row == g_row, f"Row {i} mismatch.\nActual:  {a_row}\nGolden:  {g_row}"


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
