# Skill: Run dmstar Test Suite

Run the pytest-based test suite for the dmstar DMS analysis pipeline.

## When to Use
- User wants to run the full test suite or a subset of tests.
- User wants to verify pipeline correctness after code changes.
- User wants to regenerate golden output or add new test cases.
- User wants to debug a failing test.

## Prerequisites
- Python 3.12+ with a virtual environment activated:
  ```bash
   source .venv/bin/activate
  ```
- Working directory: this project's root folder.
- Install test dependencies: `pip install pytest pytest-xdist`.
- Test data present in `tests/SURF4-fastq/` and `tests/SURF4-template/`.
- Golden output present in `tests/golden_output/`.

## Commands

### Run Bundled CPU Tests (Three Workers, No GPU Required)
```bash
python -m pytest tests/ -n 3 --dist loadgroup -v --no-gpu
```

### Run Bundled Tests Including GPU
```bash
python -m pytest tests/ -n 3 --dist loadgroup -v
```

The bundled pytest configuration defaults to three workers. GPU tests share
one worker via `xdist_group("gpu")`. Leave free RAM for the block workflow's
own subprocesses. For serial execution on memory-limited systems, use
`python -m pytest tests/ -o addopts= -v --no-gpu`.

### Run by Marker
```bash
python -m pytest tests/ -o addopts= -v -m cpu
python -m pytest tests/ -o addopts= -v -m gpu
python -m pytest tests/ -o addopts= -v -m blocks
python -m pytest tests/ -o addopts= -v -m list_input
```

### Run a Single Test File
```bash
python -m pytest tests/test_regression.py -o addopts= -v --no-gpu
python -m pytest tests/test_blocks.py -o addopts= -v --no-gpu
python -m pytest tests/test_list_input.py -o addopts= -v
python -m pytest tests/test_downstream_generator.py -o addopts= -v
```

### Retain Output Directories for Debugging
By default, pipeline output directories are cleaned up after tests pass. Use `--keep-output` to retain them:
```bash
python -m pytest tests/ -n 3 --dist loadgroup -v --no-gpu --keep-output
```

### Stop on First Failure
```bash
python -m pytest tests/ -n 3 --dist loadgroup -v --no-gpu -x
```

## Test Markers

| Marker | Description |
|---|---|
| `cpu` | CPU-only tests (always collected) |
| `gpu` | Requires CUDA GPU; auto-skipped if unavailable or `--no-gpu` passed |
| `blocks` | Block-parallel workflow (`main_workflow_blocks.py`) tests |
| `list_input` | Multi-file list input mode tests |

## CLI Flags

| Flag | Description |
|---|---|
| `--no-gpu` | Skip all `@pytest.mark.gpu` tests |
| `--keep-output` | Retain pipeline output dirs after tests finish (default: remove) |
| `-o addopts=` | Clear default parallel options for serial execution |
| `-n 3 --dist loadgroup` | Three-worker execution (default). GPU tests share one worker via `xdist_group("gpu")` |

## Test File Structure

| File | Description |
|---|---|
| `tests/conftest.py` | Shared fixtures, constants, CLI options and helper functions |
| `tests/test_regression.py` | CPU/GPU paired-read regression against 50k golden output |
| `tests/test_blocks.py` | Block-parallel regression, bounded parent reading and retry checks |
| `tests/test_list_input.py` | List-input mode: 20k+30k reads match the 50k golden output |
| `tests/test_downstream_generator.py` | Rosace-AA script generation and preparation checks |

Rosace-AA behavior checks need `Rscript` with rosaceAA, dplyr, tidyr and readr;
they skip when that optional environment is unavailable. Set `ROSACE_RSCRIPT`
to select a configured R executable. These checks do not run MCMC fits.

## Fixture Cleanup Behavior

All pipeline-running fixtures use `yield` with teardown:
1. Create a temp directory, run the pipeline, yield the `run_*` output directory.
2. On teardown, `shutil.rmtree()` removes the output directory.
3. If `--keep-output` is passed, cleanup is skipped.

Fixtures affected: `cpu_run_dir` (conftest), `gpu_run_dir` (test_regression), `blocks_cpu_paired_run_dir`, `blocks_cpu_list_run_dir`, `blocks_gpu_paired_run_dir` (test_blocks), and `list_cpu_run_dir` (test_list_input).

## Golden Output

Golden output lives in `tests/golden_output/` and is checked into the repo.

### Directory Layout
```
tests/golden_output/
├── E6_input_50k_cpu/
│   └── golden_cpu_50k_20260518/
└── E6_input_50k_gpu/
   └── golden_gpu_50k_20260518/
```

### Naming Convention
Golden directories use the prefix `golden_` followed by a descriptive name and date: `golden_<description>_YYYYMMDD`.

### Regenerating Golden Output
1. Run the relevant pytest regression with `--keep-output`, for example `python -m pytest tests/test_regression.py -o addopts= --no-gpu --keep-output`. This is a pytest option, not a pipeline CLI option.
2. Inspect the output to confirm correctness.
3. Move the `run_*` dir into the appropriate `tests/golden_output/` subdirectory, renaming with the `golden_` prefix convention.
4. Update the path constant in `tests/conftest.py`.

## Preliminary Test Scope

The bundled suite covers paired-end reads, block processing, list inputs and
downstream script generation. Development challenge tests and dedicated
SAM/merged-input tests are not included. SAM input is disabled; merged FASTQ
input remains supported but has no dedicated regression fixture in this package.

## Typical Workflow After Code Changes

1. Run the fast CPU suite first:
   ```bash
   python -m pytest tests/ -n 3 --dist loadgroup -v --no-gpu -x
   ```
2. If all pass, run the full suite (including GPU if available):
   ```bash
   python -m pytest tests/ -n 3 --dist loadgroup -v -x
   ```
3. If a test fails, re-run with `--keep-output` to inspect outputs:
   ```bash
   python -m pytest tests/test_regression.py -o addopts= -v --no-gpu --keep-output -x
   ```
4. Compare outputs against golden:
   ```bash
      diff <actual_run_dir>/result_mutation_summary.csv \
         tests/golden_output/E6_input_50k_cpu/golden_cpu_50k_20260518/result_mutation_summary.csv
   ```
