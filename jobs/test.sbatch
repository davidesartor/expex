#!/bin/bash -l
#SBATCH --job-name=expex-tests
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail
hostname; date
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
uv run --extra test which python
uv run --extra test python --version
# one argument narrows the run (e.g. tests/core/test_decorator_sizes.py); default: the full suite
uv run --extra test pytest -q -n "${SLURM_CPUS_PER_TASK:-1}" "${1:-tests}"
