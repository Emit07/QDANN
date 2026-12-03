#!/bin/bash
# The aggregation-shift synthetic sweep (`python -m qdann.synth --sweep`), one array task per
# (cell, seed) of `synth.sweep_cells()`, 33 in all, ~7 min each on the laptop. Each task
# writes its own jsonl, so no two nodes append to one file. Nothing here reads data/.
#
# Once, on a login node, after pulling the commit that adds this file:
#   n=$(apptainer exec py.sif .venv/bin/python -m qdann.synth --n-cells)   # 33
#   mkdir -p logs && j=$(sbatch --parsable --array=0-$((n - 1)) sherlock/synth_sweep.sbatch)
# To run it ahead of your own pending jobs (the US array is older, so it would go first):
#   scontrol top $j          # if Sherlock allows it for users; otherwise hold the US array's
#   scontrol hold <us_job>   # pending tasks (running ones keep running) and, once
#   scontrol release <us_job>  # `squeue -j $j` shows the sweep running, release them.
# Short (45 min), 1 CPU and 2 GB, so the tasks also backfill into gaps.
# Then, once all tasks are done (a rerun skips cells already in a task's file):
#   cat $SCRATCH/qdann/synth/cell_*.jsonl > $HOME/qdann_synth_sweep.jsonl
# and copy it to the laptop's data/synth/sweep.jsonl.
#
#SBATCH --job-name=qdann-synth
#SBATCH --partition=normal,owners
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=0:45:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/synth_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python="apptainer exec py.sif .venv/bin/python"
mkdir -p "$SCRATCH/qdann/synth"
$python -m qdann.synth --sweep "$SCRATCH/qdann/synth/cell_${SLURM_ARRAY_TASK_ID}.jsonl" \
    --cell "$SLURM_ARRAY_TASK_ID" --steps "${STEPS:-6000}"
