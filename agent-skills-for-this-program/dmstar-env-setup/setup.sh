#!/usr/bin/env bash
# dmstar quick setup script
# Usage: bash setup.sh [core|full|debug]
# Creates .venv and installs dependencies for the chosen mode.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
MODE="${1:-core}"

echo "=== dmstar environment setup ==="
echo "Repository: $REPO_DIR"
echo "Setup mode: $MODE"
echo ""

# Validate mode
case "$MODE" in
    core|full|debug) ;;
    *)
        echo "ERROR: Unknown mode '$MODE'. Choose from: core, full, debug"
        exit 1
        ;;
esac

# Map mode to requirements file
case "$MODE" in
    core)    REQ_FILE="$SCRIPT_DIR/requirements-core.txt" ;;
    full)    REQ_FILE="$SCRIPT_DIR/requirements-full.txt" ;;
    debug)   REQ_FILE="$SCRIPT_DIR/requirements-debug.txt" ;;
esac

# Check Python
if command -v python3 &>/dev/null; then
    PYTHON=python3
elif command -v python &>/dev/null; then
    PYTHON=python
else
    echo "ERROR: Python not found. Install Python 3.12 or newer first."
    echo "  Ubuntu/Debian: sudo apt install python3 python3-pip python3-venv"
    echo "  macOS:         brew install python@3.12"
    echo "  Windows:       https://www.python.org/downloads/"
    exit 1
fi

PY_VERSION=$($PYTHON --version 2>&1 | grep -oP '\d+\.\d+')
echo "Python: $($PYTHON --version)"

# Check Python version >= 3.12
PY_MAJOR=$(echo "$PY_VERSION" | cut -d. -f1)
PY_MINOR=$(echo "$PY_VERSION" | cut -d. -f2)
if [[ "$PY_MAJOR" -lt 3 ]] || { [[ "$PY_MAJOR" -eq 3 ]] && [[ "$PY_MINOR" -lt 12 ]]; }; then
    echo "ERROR: Python >= 3.12 required (found $PY_VERSION)."
    exit 1
fi

# Create venv (with countdown so user can interrupt)
VENV_DIR="$REPO_DIR/.venv"
echo ""
echo "Next step: create a Python virtual environment at $VENV_DIR"
echo "           and install '$MODE' dependencies into it."
echo ""
echo "Press Ctrl+C within 15 seconds to abort if you prefer a different setup."
for i in $(seq 15 -1 1); do
    printf "\r  Continuing in %2d seconds... " "$i"
    sleep 1
done
printf "\r  Proceeding now.                \n"
echo ""

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment at $VENV_DIR ..."
    $PYTHON -m venv "$VENV_DIR"
else
    echo "Virtual environment already exists at $VENV_DIR"
fi

# Activate and install
source "$VENV_DIR/bin/activate"
echo "Installing dependencies ($MODE mode) ..."
pip install --upgrade pip
pip install -r "$REQ_FILE"

echo ""
echo "=== Setup complete ==="
echo "Activate with:  source $VENV_DIR/bin/activate"
echo ""
echo "Verify with:"
echo "  python main_workflow.py \\"
echo "      --config tests/config_test_SURF4_cpu.yaml \\"
echo "      --r1_file_path tests/SURF4-fastq/E6_input_R1_50k.fastq.gz \\"
echo "      --r2_file_path tests/SURF4-fastq/E6_input_R2_50k.fastq.gz \\"
echo "      --base_output_dir /tmp/dmstar_verify"
