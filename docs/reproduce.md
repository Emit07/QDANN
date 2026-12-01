# Reproduce the results

This guide tells how to run the pipeline on your computer. Part 1 makes sure that the
installation works. Part 2 makes one map with the shipped model. Part 3 builds v1 again from
the raw data.

All commands start in the root folder of the repository. `data/` is not in git. The commands
make it.

## What you need

| Item | Why |
|---|---|
| Linux or macOS, with `uv` | `uv` installs Python 3.14 and the locked packages. |
| No GPU | The model has about 50,000 parameters. Torch is pinned to the CPU build (`torch==2.9.1+cpu`) through an explicit index. |
| A NASS Quick Stats API key | For the labels and the NASS totals. Get it free from NASS. |
| A Google Cloud project with Earth Engine | For the county weather only (Part 3). |
| Internet access to Microsoft Planetary Computer | For Landsat and CDL. No account is necessary. |
| Disk space | About 1 GB for Part 2. More than 150 GB for Part 3. |

## Part 1: Install and do the tests

1. Install the packages:

   ```bash
   uv sync
   ```

2. Copy `.env.example` to `.env`.
3. In `.env`, write your NASS key and your Earth Engine project.
4. Do the tests. They take about 70 s:

   ```bash
   uv run pytest -q
   ```

All tests must pass.

## Part 2: Make one map with the shipped model

1. Download the model from the
   [v1.0.0 release](https://github.com/Emit07/QDANN/releases/tag/v1.0.0) and check it:

   ```bash
   mkdir -p data/models
   curl -L -o data/models/qdann_maize.pt https://github.com/Emit07/QDANN/releases/download/v1.0.0/qdann_maize.pt
   curl -L -o data/models/SHA256SUMS https://github.com/Emit07/QDANN/releases/download/v1.0.0/SHA256SUMS
   (cd data/models && grep qdann_maize.pt SHA256SUMS | sha256sum -c)
   ```

   On macOS, use `shasum -a 256 -c` in place of `sha256sum -c`. The check must print `OK`.
   The model file is a pickle, so do not load it if the check fails.

2. Get the NASS labels. `predict` compares its result with them:

   ```bash
   uv run python -m qdann.nass --crop maize --state 19 --years 2008-2023
   ```

3. Predict Story County (19169) for 2018:

   ```bash
   uv run python -m qdann.predict --crop maize --year 2018 --county 19169 --no-frames
   ```

The first run downloads the gridMET files for 2018 (about 700 MB). It then reads Landsat from
MPC, which takes 3 to 13 minutes for one county-year. The outputs go to `data/predict/19169/`:

- `qdann_maize_2018.tif`: the 30 m map, with the bands q50, lo and hi in t/ha.
- `predict_maize_2018.json`: the mean prediction against NASS and the predicted share.

To make the 5′ frames from a subset of counties, add `--allow-partial` and remove
`--no-frames`. This step calls NASS for the totals.

## Part 3: Build v1 again

Part 3 has many hours of reads. Do steps 4 and 8 on Sherlock if possible (see "Run on
Sherlock" below).

To train on the exact v1 inputs, skip steps 1 to 6: download
`source_mpc_maize_2008_2023_l7_2021.parquet` from the
[v1.0.0 release](https://github.com/Emit07/QDANN/releases/tag/v1.0.0) into `data/`, and
check it against `SHA256SUMS` as in Part 2.

CAUTION: STEPS 1, 3 AND 6 WRITE TO FIXED PATHS IN `data/`. IN A COPY OF THE REPOSITORY THAT
ALREADY HAS DATA, THEY CAN REPLACE THE FILES BEHIND THE SHIPPED MODEL. USE A NEW CLONE.

1. Get the NASS labels, as in Part 2, step 2. This writes `data/nass_maize.parquet`.

2. Authenticate Earth Engine one time with `uv run earthengine authenticate`.
3. Get the county weather:

   ```bash
   uv run python -m qdann.weather --crop maize --state 19 --years 2008-2023
   ```

   This writes `data/gridmet_maize.parquet`.

4. Read the Landsat county series. Each county-year takes 3 to 13 minutes, so the 1,584
   county-years take some days on one computer:

   ```bash
   for f in $(uv run python -c "from qdann import mpc; print(*sorted(mpc.state_counties('19')))"); do
       uv run python -m qdann.mpc --crop maize --years 2008-2023 --county "$f" \
           --landsat7-last 2021 --out "data/mpc/19/$f"
   done
   ```

   A read skips each year that is already on disk. If a read stops, start it again.

5. Fit Eq. 2 to the series:

   ```bash
   uv run python -m qdann.mpc --crop maize --fit data/mpc/19
   ```

   This writes `data/mpc/19/gcvi_mpc_maize.parquet`.

6. Join the labels, the harmonics and the weather into the source table:

   ```bash
   uv run python -c "
   import pathlib
   from qdann import weather
   d = pathlib.Path('data')
   t = weather.join(labels=weather.read(d / 'nass_maize.parquet'),
                    gcvi=weather.read(d / 'mpc/19/gcvi_mpc_maize.parquet'),
                    weather=weather.read(d / 'gridmet_maize.parquet'), crop='maize')
   t.to_parquet(d / 'source_mpc_maize_2008_2023_l7_2021.parquet', index=False)
   print(len(t))"
   ```

   Keep this file name. `predict` uses `mpc` and `_l7_2021` in the name to find the reader
   and the last Landsat 7 year. The table must have 1,526 rows.

7. Train and score the model:

   ```bash
   uv run python -m qdann.tune --crop maize --source data/source_mpc_maize_2008_2023_l7_2021.parquet
   ```

   This step does about 130 short training runs. It writes each finished run to
   `data/tune_maize.jsonl`, so a stopped run can continue. The scores go to
   `data/tune_maize.json`, and the 3-seed model goes to `data/models/qdann_maize.pt`. If that
   model file exists, `tune` stops. Add `--name <name>` to save under a different name.

8. Predict each county-year. Each county-year takes 3 to 4 minutes on Sherlock and needs about
   2 GB of memory. All of Iowa makes about 130 GB of outputs:

   ```bash
   for y in $(seq 2008 2023); do
       uv run python -m qdann.predict --crop maize --year "$y" --no-frames \
           --county $(uv run python -c "from qdann import mpc; print(*sorted(mpc.state_counties('19')))")
   done
   ```

   A county-year with a json is done, and a new run skips it.

9. Make the 5′ frames and the 30 m anchored maps for each year:

   ```bash
   for y in $(seq 2008 2023); do
       uv run python -m qdann.predict --crop maize --year "$y"
       uv run python -m qdann.predict --crop maize --year "$y" --anchored-30m
   done
   ```

   The frames stop if a county is missing or comes from a different model.

10. Make the county table for jdLUC with `train.jdluc_yields`. Its input is the
    `filled_mean_q50` of each county-year json.

## Differences from the shipped v1

- **The margin.** `tune` calibrates the interval margin on single heads: 0.31 t/ha. The shipped
  model has the margin of the 3-seed ensemble, 0.28 t/ha. The script for that step
  (`data/ship/ensemble.py`) is not in git.
- **The county table and the checks.** The scripts that built the jdLUC table and the v1
  checks (`data/ship/`) and the comparison with Ma's map (`data/compare/`) are not in git.
  The finished jdLUC table is on the release.
- **NASS revisions.** NASS can change its values. v1 used a NASS pull from 2026-11-25.
- **Small numeric differences.** `train.fit` sets the seeds and uses one thread. Results on a
  different computer can still differ by a small amount.

To compare your model with the shipped model, compare the scores in `data/tune_maize.json`.
Do not compare the weights.

## Run on Sherlock

Sherlock's glibc (2.17) is older than the torch, pyproj and rasterio wheels need. Thus the
environment is built and run inside a container. Do this one time, on a login node, from the
root folder of the repository:

```bash
apptainer pull py.sif docker://ghcr.io/astral-sh/uv:python3.14-bookworm
apptainer exec py.sif uv sync --frozen
apptainer exec py.sif uv run --no-sync python -c "from qdann import mpc; mpc.state_counties('19')"  # caches county shapes
```

Then submit jobs from the root folder (`sbatch sherlock/<job>.sbatch`):

- `read.sbatch`: the Landsat county reads (Part 3, step 4). It takes its county-year list from
  `data/stage2/reads.txt`, which is not in git.
- `predict.sbatch`: the 30 m maps and 5′ frames (Part 3, steps 8 and 9).

The header of each job lists its inputs and setup. Outputs go to `$SCRATCH`, which is purged
after 90 days, so copy the results somewhere durable.
