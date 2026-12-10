#!/bin/bash -l
#SBATCH --job-name=expex-release-tests
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err
#SBATCH --partition=cpu,cpu-preempt
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
# The test suite of release 0.<array index>.0, run from an export of its tree against the project's environment.
set -euo pipefail
hostname; date
repo="$PWD"
ref="${REF_PREFIX:-v}0.${SLURM_ARRAY_TASK_ID}.0"
# with REVS_FILE, task N tests the commit on its line N instead
[ -z "${REVS_FILE:-}" ] || ref="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$REVS_FILE")"
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
tree="$(mktemp -d)"
trap 'rm -rf "$tree"' EXIT
git archive "$ref" | tar -x -C "$tree"
cd "$tree"
git -C "$repo" log -1 --format='%h %s' "$ref"
# the project environment's pytest11 entry point names the plugin where the current tree has it
# (expex.dev.pytest_plugin since 0.4.0): load the one this commit has instead
plugin="-p no:expex"
if [ -f src/expex/dev/pytest_plugin.py ]; then plugin="$plugin -p expex.dev.pytest_plugin"
elif [ -f src/expex/pytest_plugin.py ]; then plugin="$plugin -p expex.pytest_plugin"; fi
[ -f src/expex/__init__.py ] || { echo "no package at this commit"; exit 0; }
# with TESTS, only those of its paths that exist at this commit
paths=""
for t in ${TESTS:-tests}; do [ -e "$t" ] && paths="$paths $t"; done
[ -n "$paths" ] || { echo "none of the requested tests exist at this commit"; exit 0; }
export PYTHONPATH="$tree/src"
uv run --no-sync --project "$repo" python -c 'import expex; print(expex.__file__, expex.__version__)'
uv run --no-sync --project "$repo" pytest -q -p no:cacheprovider $plugin -n "${SLURM_CPUS_PER_TASK:-1}" $paths || { status=$?; [ "$status" = 5 ] && echo "no tests collected" || exit "$status"; }
