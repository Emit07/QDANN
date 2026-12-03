#!/bin/bash
# The US run: every crop pixel of every county in $LIST (data/us/<crop>/counties.txt, from
# data/us/build.py), years $FIRST-$LAST (default 2014-2023, jdLUC's YIELD_YEARS), with the
# CONUS model $MODEL. One array task per county; `predict` skips a county-year whose json
# names this model, so resubmitting reruns only what is missing. A county without the crop in
# a year is not read and gets a json with crop_pixels 0.
#
# Outputs go to $SCRATCH/qdann/us/$CROP/<state>/<fips>, one --out per state because
# `predict`'s anchoring works a state at a time: per county-year the 30 m COG, the features
# (~80 MB) and the json; then the anchor step's 30 m anchored COG. Copy the anchored COGs and
# jsons somewhere durable ($SCRATCH purges files unmodified for 90 days). KEEP the features
# until data/bags/sample.py has sampled them (the bag-loss and nested-label tests need them;
# re-reading them costs the whole Landsat read again). Delete them only after that.
#
# Once, on a login node (container setup in docs/reproduce.md; data/ is not in git):
#   crop=maize; model=data/models/qdann_${crop}_us_2008_2023_l7_2021.pt
#   scp from the laptop: $model, data/us/$crop/{counties.txt,states.txt,nass_${crop}_2008_2023.parquet},
#     data/us/$crop/totals/ (one NASS pull per state, made by build.py)
#   # each state's county and state totals into its --out: the anchor step reads them there,
#   # never the API (the state row anchors counties in no county or pooled unit, #35)
#   for s in $(cat data/us/$crop/states.txt); do mkdir -p $SCRATCH/qdann/us/$crop/$s && \
#     cp data/us/$crop/totals/nass_{,state_}totals_${crop}_$s.parquet $SCRATCH/qdann/us/$crop/$s/; done
#   gridMET 2014-2023 is on $SCRATCH/qdann/gridmet from Iowa v1 (data/gridmet -> it); TIGER is
#   cached by the container setup. CropScape's CDL for 2022-2023 for every state is fetched
#   once, before the training reads (read.sbatch's header), into $SCRATCH/qdann/cdl via the
#   data/cdl link; check `readlink data/cdl` before submitting, or ~20-40 GB lands in $HOME.
#
# Submit, in chunks of 1000 (Slurm's MaxArraySize; task i reads line OFFSET + i + 1), each
# chunk after the last so %50 caps the MPC readers at 50 in all (grep the first logs for 429s
# and timeouts, as read.sbatch):
#   n=$(wc -l < data/us/$crop/counties.txt); mkdir -p logs; dep=""
#   for o in $(seq 0 1000 $((n - 1))); do
#     dep=$(CROP=$crop MODEL=$model LIST=data/us/$crop/counties.txt OFFSET=$o sbatch --parsable \
#       --export=ALL ${dep:+--dependency=afterany:$dep} \
#       --array=0-$((n - o > 1000 ? 999 : n - o - 1))%50 sherlock/predict_us.sbatch)
#   done
#
# Then the anchor step, one task per state, once every chunk has finished with no failure
# (it refuses a state with a county missing or from another model; resubmit the failed
# tasks first):
#   m=$(wc -l < data/us/$crop/states.txt)
#   sbatch --array=0-$((m - 1)) --job-name=qdann-us-anchor --mem=16G --time=4:00:00 \
#     --partition=normal,owners --output=logs/us_anchor_${crop}_%A_%a.out --wrap "s=\$(sed -n \
#     \"\$((SLURM_ARRAY_TASK_ID + 1))p\" data/us/$crop/states.txt); for y in \$(seq 2014 2023); do \
#     apptainer exec py.sif .venv/bin/python -m qdann.predict --crop $crop --model $model \
#     --year \$y --anchored-30m --out \$SCRATCH/qdann/us/$crop/\$s || exit 1; done"
# <state>/anchor_<crop>_<year>.json records which NASS level anchored each county: county,
# pool (district or statewide combined row), state (#35), or none (no NASS row at all).
#
#SBATCH --job-name=qdann-us
#SBATCH --partition=normal,owners
#SBATCH --cpus-per-task=1
# Iowa v1 peaked at 2.95 GB; memory grows with crop pixels x dates (the US's largest maize
# county has ~2x Iowa's) and ~0.07 GB per million pixels of the crop's box
#SBATCH --mem=16G
#SBATCH --time=12:00:00
# owners jobs can be preempted; a requeued task skips the county-years already done
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/us_%x_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${CROP:?}" "${MODEL:?}" "${LIST:?}"
first=${FIRST:-2014}; last=${LAST:-2023}
line=$((${OFFSET:-0} + SLURM_ARRAY_TASK_ID + 1))
# "<fips>" runs FIRST-LAST; "<fips> <year>" (a huge county box, build.py's BIG_PX) runs that year
read -r fips year < <(sed -n "${line}p" "$LIST") || true
[ -n "$fips" ] || { echo "no line $line in $LIST"; exit 1; }
[ -n "$year" ] && first=$year && last=$year
out="$SCRATCH/qdann/us/$CROP/${fips:0:2}"
labels="data/us/$CROP/nass_${CROP}_2008_2023.parquet"
# all checked before any read: a task fails in seconds, not after its Landsat reads
for f in "$MODEL" "$labels"; do [ -s "$f" ] || { echo "no $f"; exit 1; }; done
for t in nass_totals nass_state_totals; do
    [ -s "$out/${t}_${CROP}_${fips:0:2}.parquet" ] || { echo "no $t in $out: copy them first"; exit 1; }
done
for year in $(seq "$first" "$last"); do for v in pr srad tmmn tmmx vpd; do
    [ -s "data/gridmet/${v}_${year}.nc" ] || { echo "no data/gridmet/${v}_${year}.nc: prefetch first"; exit 1; }
done; done
python="apptainer exec py.sif .venv/bin/python"
# a failed year doesn't stop the others, but fails the task, so the anchor step waits for a rerun
failed=0
for year in $(seq "$first" "$last"); do
    $python -m qdann.predict --crop "$CROP" --model "$MODEL" --labels "$labels" --year "$year" \
        --county "$fips" --no-frames --out "$out" || { echo "FAILED $fips $year"; failed=1; }
done
exit $failed
