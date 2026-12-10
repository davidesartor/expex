#!/bin/bash -l
#SBATCH --job-name=expex-tests-gpu
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=gpu,gpu-preempt
#SBATCH --constraint=1080ti
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
set -euo pipefail
hostname; date
nvidia-smi --query-gpu=name,memory.total --format=csv
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
# several pytest workers share the one GPU
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_ALLOCATOR=platform
# the CUDA build of JAX is layered on the project environment for this run only
run=(uv run --extra test --with "jax[cuda12]")
"${run[@]}" which python
"${run[@]}" python -c 'import jax; print(jax.__version__, jax.devices())'
# one argument narrows the run; default: the full suite
"${run[@]}" pytest -q -n "${SLURM_CPUS_PER_TASK:-1}" "${1:-tests}"
