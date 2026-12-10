#!/bin/bash -l
#SBATCH --job-name=polar-express-ref
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
set -euo pipefail
hostname; date
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
src="${TMPDIR:-/tmp}/polar-express-$SLURM_JOB_ID"
git clone -q https://github.com/NoahAmsel/PolarExpress "$src"
git -C "$src" checkout -q f717e2c6b3ef6f67a5e00ab7f5371a85377e6fbe
run="uv run --no-project --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --with torch --with numpy"
$run which python
$run python --version
$run python examples/polar_express/run_original.py "$src" tests/data/polar_express_reference.npz
rm -rf "$src"
