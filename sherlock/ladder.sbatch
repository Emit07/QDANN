#!/bin/bash
# The scale ladder (data/llp/ladder.py), one array task per (rung, fold, seed), 90 in all,
# ~5-10 min each. It runs from its own copy of the repo, $HOME/qdann_ladder, so the main
# checkout (and any array running from it) is never touched. That copy holds .git (for
# tune.provenance), src/, data/llp/ladder.py and the ladder's inputs, rsynced from the laptop.
# It borrows the main checkout's py.sif and .venv; PYTHONPATH puts this copy's src/ first.
# Apptainer drops a host PYTHONPATH, so it is passed with --env (ladder.py checks it took).
#
#   cd $HOME/qdann_ladder && mkdir -p logs && sbatch --array=0-89 sherlock/ladder.sbatch
# Then, once all are done (a rerun skips finished tasks):
#   rsync sherlock:'$SCRATCH/qdann/ladder_v1/' data/llp/ladder_sherlock/   (on the laptop)
#   uv run python data/llp/ladder.py summary --out data/llp/ladder_sherlock
#
#SBATCH --job-name=qdann-ladder
#SBATCH --partition=normal,owners
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=1:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/ladder_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1
apptainer exec --env PYTHONPATH="$PWD/src" "$HOME/qdann/py.sif" "$HOME/qdann/.venv/bin/python" data/llp/ladder.py run \
    --task "$SLURM_ARRAY_TASK_ID" --steps "${STEPS:-5000}" --out "$SCRATCH/qdann/ladder_v1"
