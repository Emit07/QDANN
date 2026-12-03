#!/bin/bash
# Iowa v1: every crop pixel of every Iowa county, 2008-2023, with the shipped model. One
# array task per county runs its 16 years; `predict` skips a county-year whose json is on
# disk, so resubmitting the same array reruns only what is missing.
#
# Outputs go to $SCRATCH/qdann/predict/<fips>: per county-year the 30 m COG (a few MB), the
# features (~80 MB) and the json. About 130 GB in all; copy the COGs and jsons somewhere
# durable once the frames are built ($SCRATCH purges files unmodified for 90 days). The
# features go through data/bags/sample.py before the purge (Iowa v1: ~late Feb 2027).
#
# Once, on a login node, after the container setup in the README:
#   scp data/models/qdann_maize.pt data/nass_maize.parquet from the laptop into data/
#   the frames step's NASS totals: fetch them once on the laptop (`predict.nass_totals`) and
#   copy nass_totals_maize_19.parquet into $SCRATCH/qdann/predict/: no API key on Sherlock
#   gridMET for 2008-2023 is ~10 GB, too big for $HOME, so it lives on $SCRATCH:
#     mkdir -p $SCRATCH/qdann/gridmet && ln -sfn $SCRATCH/qdann/gridmet data/gridmet
#   and is fetched by one job first (tasks must not download it: 25 at once would race on
#   the same .part file; a 10 GB download is not login-node work):
#     g=$(sbatch --parsable --job-name=qdann-gridmet --mem=4G --time=3:00:00 \
#       --output=logs/gridmet.out --wrap "apptainer exec py.sif .venv/bin/python -c \
#       \"from qdann import weather; [weather.gridmet_file(v, y) for y in range(2008, 2024) for v in weather.VARIABLES]\"")
#
#   CDL for 2022-2023 comes from CropScape's state files, data/cdl/CDL_{2022,2023}_19.tif:
#   copy them in too, or the tasks each download them.
#
#   mkdir -p logs && jid=$(sbatch --parsable --dependency=afterok:$g sherlock/predict.sbatch)
#   sbatch --dependency=afterok:$jid --job-name=qdann-frames --mem=8G --time=2:00:00 \
#     --output=logs/frames.out --wrap 'for y in $(seq 2008 2023); do apptainer exec py.sif \
#     .venv/bin/python -m qdann.predict --crop maize --year $y --out $SCRATCH/qdann/predict \
#     || exit 1; done'
#   The frames refuse a year with a county missing or from another model. If a task fails
#   or times out, the frames job stays pending: find the cause, resubmit the array (done
#   county-years are skipped), then submit the frames job by hand. Never run two arrays on
#   one --out at once: they would write the same files.
#
#SBATCH --job-name=qdann-predict
#SBATCH --partition=normal,owners
#SBATCH --array=0-98%25
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=8:00:00
# owners jobs can be preempted; a requeued task skips the county-years already done
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/predict_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
for year in $(seq 2008 2023); do for v in pr srad tmmn tmmx vpd; do
    [ -s "data/gridmet/${v}_${year}.nc" ] || { echo "no data/gridmet/${v}_${year}.nc: prefetch first"; exit 1; }
done; done
python="apptainer exec py.sif .venv/bin/python"
fips=$($python -c "from qdann import mpc; print(sorted(mpc.state_counties('19'))[$SLURM_ARRAY_TASK_ID])")
# a failed year doesn't stop the others, but fails the task, so the frames job (afterok)
# never runs on a partial set
failed=0
for year in $(seq 2008 2023); do
    $python -m qdann.predict --crop maize --year "$year" --county "$fips" --no-frames \
        --out "$SCRATCH/qdann/predict" || { echo "FAILED $fips $year"; failed=1; }
done
exit $failed
