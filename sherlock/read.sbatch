#!/bin/bash
# MPC county means (Landsat green/NIR series) for a list of county-years, one array task per
# county, county means only (no target pixels). Used for Stage 2 (KS/MO/SD, 2008-2023) and
# the US run (data/us/build.py). The list is $LIST (default data/stage2/reads.txt), one line
# per county: "<fips> <year range> ...", only the county-years with a NASS label; $CROP
# (default maize). A task skips years already on disk, so resubmitting the same array reruns
# only what is missing. Slurm caps an array's indices (MaxArraySize, `scontrol show config`),
# so a longer list goes in chunks: task i reads line OFFSET + i + 1.
#
# Landsat 7 out after 2021 (AMBIGUITIES #30), as in the reads behind the shipped Iowa table
# (source_mpc_maize_2008_2023_l7_2021.parquet).
# %50 caps one array's MPC readers at 50. Iowa ran at 25, a number never measured against
# MPC's throttling: grep the first logs for 429 and timeouts, and if they show up, lower the
# cap with `scontrol update ArrayTaskThrottle=25 JobId=<job>`.
#
# Once, on a login node, after pulling the commit that adds this file:
#   apptainer exec py.sif uv sync --frozen
#   # CropScape's CDL for 2022-2023 (mpc.MPC_CDL_LAST), fetched once here rather than by
#   # every task at once:
#   apptainer exec py.sif .venv/bin/python -c "from qdann import mpc; [mpc.cropscape(y, s) for y in (2022, 2023) for s in ('20', '29', '46')]"
#   # data/ is not in git: copy the laptop's list into the same place
#   scp data/stage2/reads.txt <sherlock>:<repo>/data/stage2/
#   n=$(wc -l < data/stage2/reads.txt)
#   mkdir -p logs && sbatch --array=0-$((n - 1))%50 sherlock/read.sbatch
#
# The US run (data/us/build.py), e.g. crop=maize. First CropScape's CDL for 2022-2023 for every
# state, ~20-40 GB, once and on $SCRATCH (tasks would each fetch their state's file at once).
# `ln -sfn` into an existing data/cdl directory makes data/cdl/cdl instead, so move it first:
#   [ -d data/cdl ] && [ ! -L data/cdl ] && mkdir -p $SCRATCH/qdann/cdl && \
#     mv data/cdl/* $SCRATCH/qdann/cdl/ && rmdir data/cdl
#   mkdir -p $SCRATCH/qdann/cdl && ln -sfn $SCRATCH/qdann/cdl data/cdl && readlink data/cdl
#   c=$(sbatch --parsable --job-name=qdann-cdl --mem=4G --time=6:00:00 --output=logs/cdl_%j.out \
#     --wrap "apptainer exec py.sif .venv/bin/python -c \"from qdann import mpc; \
#     [mpc.cropscape(y, s) for y in (2022, 2023) for s in open('data/us/$crop/states.txt').read().split()]\"")
# then the reads in chunks of 1000 (MaxArraySize), each after the last, so 50 readers in all:
#   n=$(wc -l < data/us/$crop/reads.txt); dep=$c
#   for o in $(seq 0 1000 $((n - 1))); do
#     dep=$(CROP=$crop LIST=data/us/$crop/reads.txt OFFSET=$o sbatch --parsable --export=ALL \
#       --dependency=afterany:$dep --array=0-$((n - o > 1000 ? 999 : n - o - 1))%50 sherlock/read.sbatch)
#   done
# and copy $SCRATCH/qdann/mpc_l7_2021/<state> for the new states to the laptop's
# data/mpc_l7_2021/ before `build.py --join`.
#
# Afterwards: grep logs/state_*.out for "skipping unreadable scene", copy
# $SCRATCH/qdann/mpc_l7_2021/{20,29,46} to the laptop's data/mpc_l7_2021/, and run
# data/stage2/build.py there (fit, completeness check, join).
#
#SBATCH --job-name=qdann-state
#SBATCH --partition=normal,owners
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --output=logs/state_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python="apptainer exec py.sif .venv/bin/python"
crop=${CROP:-maize}
read -r fips ranges < <(sed -n "$((${OFFSET:-0} + SLURM_ARRAY_TASK_ID + 1))p" "${LIST:-data/stage2/reads.txt}") || true
[ -n "$fips" ] || { echo "no line $((${OFFSET:-0} + SLURM_ARRAY_TASK_ID + 1))"; exit 1; }
out="$SCRATCH/qdann/mpc_l7_2021/${fips:0:2}/$fips"
for years in $ranges; do
    $python -m qdann.mpc --crop "$crop" --years "$years" --county "$fips" --out "$out" \
        --landsat7-last 2021
done
