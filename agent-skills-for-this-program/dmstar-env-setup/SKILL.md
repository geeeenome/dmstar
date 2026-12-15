# Skill: dmstar Environment Setup

Set up a working dmstar environment from scratch on a fresh machine.

## Human example prompts (edit as needed for your use case):
Using "/dmstar-env-setup" or your equivalent way to refer to this skill.
For any system, to use the Graphical User Interface (GUI) of dmstar:.
```
/dmstar-env-setup
I want to set up dmstar on my computer with the full setup option. I have pure Linux without GPU. Please guide me through installation.
```
or to add GPU option:
```
/dmstar-env-setup
I want to set up dmstar on my computer with the full setup plus GPU option. I am using WSL2 Ubuntu through Windows 11 with an NVIDIA GPU. I have already installed the NVIDIA driver on Windows. I have already installed Python 3.12. Please guide me through the rest of the installation, including the GPU add-on.
```
or on a cluster node virtual machine without GPU: install the "core" mode. GPU setup is also possible but probably not worth the trouble.
```
/dmstar-env-setup
I want to set up dmstar on my computing cluster with the core setup option. I am using Linux without GPU. I have already installed Python 3.12. Please guide me through the rest of the installation.
```

## When to Use
- Setting up dmstar on a new computer (Windows, Linux/WSL2, or macOS).
- An AI agent needs to bootstrap a working environment from an empty folder.
- A new user wants to install and verify dmstar for the first time.

## Overview

This skill guides you through:
1. Installing Python (if not present).
2. Downloading the dmstar repository.
3. Creating a virtual environment.
4. Installing dependencies based on your chosen **setup mode**.
5. Verifying the installation with a test run.

---

## Step 1: Choose a Setup Mode

| Mode | Description | Use Case |
|---|---|---|
| `core` | Pipeline only: `main_workflow.py`, `main_workflow_blocks.py` | Direct CLI analysis — no task manager |
| `full` | Everything: GUI + downstream scripts | Full workstation setup |
| `debug` | Full + testing, experimental visualization, notebooks | Development and testing |

**Add-on — `gpu`:** Adds CUDA support for GPU-accelerated merge and codon counting via `numba.cuda`. Alignment runs on CPU via `mappy`. See the GPU Setup section below. GPU is optional; all modes default to CPU.

---

## Step 2: Install Python

dmstar requires **Python 3.12+** (developed on Python 3.12 with Numba 0.61.2; also tested on Python 3.14 with Numba 0.65.1). Compatible with Python 3.10+ when using an appropriate Numba version — refer to https://numba.readthedocs.io/en/stable/user/installing.html for the Numba–Python compatibility matrix.

A virtual environment (venv or conda) is recommended.

### Linux / WSL2
```bash
# Ubuntu/Debian
sudo apt update && sudo apt install -y python3 python3-pip python3-venv

# Verify
python3 --version
```

### macOS
```bash
# Homebrew (recommended)
brew install python@3.12

# Or download from https://www.python.org/downloads/
```

### Windows
Download and install from https://www.python.org/downloads/  
**Important:** Check "Add Python to PATH" during installation.

---

## Step 3: Download the Repository

### Option A: With git
```bash
git clone https://github.com/<owner>/dmstar.git
cd dmstar
```

### Option B: Without git (curl/wget)
```bash
# Linux / macOS / WSL2
curl -L https://github.com/<owner>/dmstar/archive/refs/heads/main.zip -o dmstar.zip
unzip dmstar.zip && cd dmstar-main

# Windows (PowerShell)
Invoke-WebRequest -Uri "https://github.com/<owner>/dmstar/archive/refs/heads/main.zip" -OutFile dmstar.zip
Expand-Archive dmstar.zip -DestinationPath . ; cd dmstar-main
```

> **Note:** TODO: Replace `<owner>` with the actual GitHub organization/user when the repo is published.

---

## Step 4: Create Virtual Environment

```bash
# Linux / macOS / WSL2
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Windows (cmd)
python -m venv .venv
.venv\Scripts\activate.bat
```

All subsequent `pip install` commands run inside this `.venv`.

---

## Step 5: Install Dependencies

Use the requirements files in this skill folder, or install manually.

### Installation Mode: `core`
```bash
pip install -r agent-skills-for-this-program/dmstar-env-setup/requirements-core.txt
```

### Installation Mode: `full`
```bash
pip install -r agent-skills-for-this-program/dmstar-env-setup/requirements-full.txt
```

### Installation Mode: `debug`
```bash
pip install -r agent-skills-for-this-program/dmstar-env-setup/requirements-debug.txt
```

### `GPU` add-on (any mode, after CUDA toolkit is installed)
```bash
pip install -r agent-skills-for-this-program/dmstar-env-setup/requirements-gpu-addon.txt
```

### Manual Install (any mode)
See the package lists in the Dependency Reference section below.

---

## Step 6: Verify Installation

Run the pipeline in CPU mode on the bundled test data:

```bash
python main_workflow.py \
    --config tests/config_test_SURF4_cpu.yaml \
    --r1_file_path tests/SURF4-fastq/E6_input_R1_50k.fastq.gz \
    --r2_file_path tests/SURF4-fastq/E6_input_R2_50k.fastq.gz \
    --base_output_dir /tmp/dmstar_verify
```

Compare the output against the golden reference:

```bash
diff <(sort /tmp/dmstar_verify/*/result_mutation_summary.csv) \
    <(sort tests/golden_output/E6_input_50k_cpu/golden_cpu_50k_20260518/result_mutation_summary.csv)
```

If the diff is empty (no output), the installation is successful.

---

## GPU Setup Add-on

GPU acceleration is **optional**. It requires:
1. An NVIDIA GPU with CUDA Compute Capability ≥ 5.0, CUDA ≥ 11.2.
2. NVIDIA drivers installed on the host OS.
3. CUDA toolkit installed and compatible with your numba version. Currently, CUDA ≥ 11.2 for numba-cuda v0.30.2.

### Step 1 — Verify the GPU driver is installed

Run `nvidia-smi` in a terminal. If it shows your GPU, the driver is ready and you can skip to Step 2.

```
nvidia-smi
```

> **WSL2 note:** The NVIDIA driver must be installed **on Windows**, not inside the Linux subsystem. Once the Windows driver is installed, `nvidia-smi` will work in both Windows PowerShell/cmd and inside the WSL2 terminal — no separate Linux driver install is needed.

If `nvidia-smi` is not found or fails:
- **Windows:** Download and install the latest driver from https://www.nvidia.com/Download/index.aspx, then reboot.
- **Linux (bare metal):** Follow the driver installation guide at https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/latest/index.html.
- **WSL2:** Install the Windows driver (above). Do not install a separate Linux GPU driver inside WSL2.
- **macOS:** CUDA is not supported on macOS. Use CPU modes only.

### Step 2 — Install the CUDA Toolkit

Once `nvidia-smi` succeeds, install the CUDA Toolkit to enable `numba.cuda`.

**Download and installation instructions:** https://developer.nvidia.com/cuda-downloads  
Select your OS, architecture, and distribution. The page generates the exact install commands for your platform.

For detailed per-distro instructions (Ubuntu, Debian, RHEL, Fedora, SUSE, WSL2, etc.) and post-installation environment setup (`PATH`, `LD_LIBRARY_PATH`), see the official guide:  
https://docs.nvidia.com/cuda/cuda-installation-guide-linux/

Key notes:
- **WSL2:** Follow the WSL-specific section of the guide (§4.7). Only the CUDA toolkit needs to be installed inside WSL2 — the driver is already provided by Windows.
- **numba compatibility:** Install a CUDA version that numba supports. Check https://numba.readthedocs.io/en/stable/cuda/overview.html for the current compatibility matrix.
- After installing, you may need to add `/usr/local/cuda-<version>/bin` to your `PATH` and `/usr/local/cuda-<version>/lib64` to your `LD_LIBRARY_PATH` (see post-installation section of the guide).

### Step 3 — Install `numba-cuda`

Numba's built-in CUDA target is deprecated as of numba 0.61; active development has moved to the separate `numba-cuda` package maintained by NVIDIA. Install it after the CUDA toolkit is in place:

```bash
pip install numba-cuda
```

Or using the GPU add-on requirements file:

```bash
pip install -r agent-skills-for-this-program/dmstar-env-setup/requirements-gpu-addon.txt
```

No code changes are required — `numba-cuda` continues to implement functionality under the `numba.cuda` namespace. See https://numba.readthedocs.io/en/stable/cuda/overview.html for details.

### Step 4 — Verify numba can see the GPU

```bash
python -c "from numba import cuda; cuda.detect()"
```

If this reports your GPU, you're ready to use `ov_mode: numba_gpu` and `codon_anl_mode: numba_gpu`, with `aln_mode: mappy` for CPU alignment.

> **Note:** GPU setup varies by OS, driver version and hardware. Follow the official NVIDIA and Numba guides linked above. For GPU-specific issues, NVIDIA's forum is at https://forums.developer.nvidia.com/c/accelerated-computing/cuda/206

---

## Dependency Reference

### `core` — Pipeline Only
| Package | Purpose |
|---|---|
| numpy | Array operations |
| pandas | DataFrames for mutation tables |
| numba | JIT compilation for CPU merge/codon counting |
| dnaio | Fast FASTQ/FASTA I/O |
| mappy | Python binding for minimap2 (alignment) |
| biopython | Codon tables, sequence utilities |
| PyYAML | Configuration file parsing |
| tqdm | Progress bars |

### `full` — Core + GUI + Downstream
All of `core`, plus:
| Package | Purpose |
|---|---|
| psutil | CPU/memory monitoring for task scheduling |
| PySide6 | Qt6 GUI framework |
| matplotlib | Plotting (heatmaps, downstream visualization) |
| seaborn | Statistical visualization (heatmap color palettes) |

### `debug` — Full + Testing & Experimental
All of `full`, plus:
| Package | Purpose |
|---|---|
| pytest | Test framework |
| pytest-xdist | Parallel test execution (`-n 2 --dist loadgroup`) |
| scipy | Statistical functions (correlation plots) |
| scikit-learn | PCA analysis (experimental visualization) |
| plotly | Interactive plots (experimental) |
| adjustText | Label placement in scatter plots |

### `gpu` add-on (any mode)
Install after base mode + CUDA toolkit:
| Package | Purpose |
|---|---|
| numba-cuda | NVIDIA-maintained CUDA target for numba |

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'numba'` | Ensure `.venv` is activated and `pip install numba` succeeded |
| `numba` install fails on Python 3.13+ | Check numba's release notes for current Python support; 3.12 is the verified development baseline |
| `numba-cuda` not found | Requires numba ≥ 0.58; install with `pip install numba-cuda` after CUDA toolkit is set up |
| `mappy` install fails | Ensure C compiler is available: `sudo apt install build-essential` (Linux) or Xcode CLI tools (macOS) |
| `PySide6` not needed | Use `core` mode — PySide6 is only for the GUI |
| CUDA not detected | Check `nvidia-smi` output; ensure CUDA toolkit version matches numba requirements |
| Permission denied on `.venv` | Use `python3 -m venv .venv` (not `sudo`) |
