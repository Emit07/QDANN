# Reproduce the results

This guide tells how to run the pipeline on your computer. It has three parts. Do them in
order. Most users need only Parts 1 and 2.

| Part | What it does | Time | Main output |
|---|---|---|---|
| [1. Install and test](#part-1-install-and-test) | Installs the packages and runs the tests | A few minutes | None. The tests pass. |
| [2. Make one map](#part-2-make-one-map-with-the-shipped-model) | Downloads the shipped model and maps one county-year | About 15 minutes | A 30 m yield map of Story County, 2018 |
| [3. Build v1 again](#part-3-build-v1-again) | Builds the training table, trains the model, and maps all of Iowa, 2008–2023 | Days (less on Sherlock) | The model, the 30 m maps, the 5′ frames and the jdLUC table |

All commands start in the root folder of the repository. `data/` is not in git. The commands
make it.

## What you need

| Item | Why | Parts |
|---|---|---|
| Linux or macOS, with `uv` | `uv` installs Python 3.14 and the locked packages. | All |
| A NASS Quick Stats API key | For the labels and the NASS totals. Get it free from NASS. | 2, 3 |
| Internet access to Microsoft Planetary Computer (MPC) | For Landsat and CDL. No account is necessary. | 2, 3 |
| A Google Cloud project with Earth Engine | For the county weather only. | 3A |
| Disk space | About 1 GB for Part 2. More than 150 GB for Part 3. | 2, 3 |

## Part 1: Install and test

1. Install the packages:

   ```bash
   uv sync
   ```

2. Copy `.env.example` to `.env`.
3. In `.env`, write your NASS key and your Earth Engine project.
4. Run the tests. They take about 70 s:

   ```bash
   uv run pytest -q
   ```

**Output:** none. All tests must pass.

## Part 2: Make one map with the shipped model

1. Download the model from the
   [v1.0.0 release](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.0.0) and check it:

   ```bash
   mkdir -p data/models
   curl -L -o data/models/qdann_maize.pt https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/download/v1.0.0/qdann_maize.pt
   curl -L -o data/models/SHA256SUMS https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/download/v1.0.0/SHA256SUMS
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

   The first run downloads the gridMET files for 2018 (about 700 MB). It then reads Landsat
   from MPC, which takes 3 to 13 minutes for one county-year.

**Outputs:**

| File | Contents |
|---|---|
| `data/models/qdann_maize.pt` | The shipped model (step 1) |
| `data/nass_maize.parquet` | The NASS county yields for Iowa, 2008–2023 (step 2) |
| `data/gridmet/<variable>_2018.nc` | The gridMET weather files for 2018, kept for later runs (step 3) |
| `data/predict/19169/qdann_maize_2018.tif` | **The map.** 30 m, with the bands q50, lo and hi in t/ha. NaN off the maize pixels and on pixels with fewer than 15 clear dates. |
| `data/predict/19169/predict_maize_2018.json` | The county mean of the prediction against NASS, the predicted share, and the model sha256 |
| `data/predict/19169/features_maize_2018.npz` | The 27 features of each pixel, so other weights can run without a new read |

To make the 5′ frames from a subset of counties, add `--allow-partial` and remove
`--no-frames`. This step calls NASS for the totals.

## Part 3: Build v1 again

Part 3 has three stages:

| Stage | What it does | Output |
|---|---|---|
| [3A. Build the training table](#part-3a-build-the-training-table) | Reads NASS, weather and Landsat for each county-year | `data/source_mpc_maize_2008_2023_l7_2021.parquet` |
| [3B. Train the model](#part-3b-train-the-model) | Tunes, scores and trains the 3-seed model | `data/models/qdann_maize.pt` |
| [3C. Map all of Iowa](#part-3c-map-all-of-iowa) | Predicts each county-year and makes the frames | The 30 m maps, the 5′ frames and the jdLUC table |

> [!CAUTION]
> Stage 3A writes to fixed paths in `data/`. In a copy of the repository that already has data,
> it can replace the files behind the shipped model. Use a new clone.

### Part 3A: Build the training table

**Shortcut:** to train on the exact v1 inputs, skip this stage. Download
`source_mpc_maize_2008_2023_l7_2021.parquet` from the
[v1.0.0 release](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.0.0) into `data/`, and
check it against `SHA256SUMS` as in Part 2, step 1. Then go to Part 3B.

<details>
<summary><b>Show the preprocessing steps and the Sherlock setup</b></summary>

&nbsp;

The Landsat reads (step 4) take some days on one computer. Do them on Sherlock if possible
(see "Run the reads on Sherlock" at the end of this section).

1. Get the NASS labels, as in Part 2, step 2.

2. Authenticate Earth Engine one time:

   ```bash
   uv run earthengine authenticate
   ```

3. Get the county weather:

   ```bash
   uv run python -m qdann.weather --crop maize --state 19 --years 2008-2023
   ```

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

6. Join the labels, the harmonics and the weather into the training table:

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

**Outputs:**

| File | Contents | Step |
|---|---|---|
| `data/nass_maize.parquet` | NASS county yields | 1 |
| `data/gridmet_maize.parquet` | County weather: `pr`, `srad`, `tmmn`, `tmmx`, `vpd` for May–August | 3 |
| `data/mpc/19/<fips>/` | The Landsat green and NIR series of each county-year | 4 |
| `data/mpc/19/gcvi_mpc_maize.parquet` | The 7 harmonic terms of each county-year | 5 |
| `data/source_mpc_maize_2008_2023_l7_2021.parquet` | **The training table.** 1,526 county-years: labels, harmonics and weather | 6 |

#### Run the reads on Sherlock

Sherlock's glibc (2.17) is older than the torch, pyproj and rasterio wheels need. Thus the
environment is built and run inside a container. Do this one time, on a login node, from the
root folder of the repository:

```bash
apptainer pull py.sif docker://ghcr.io/astral-sh/uv:python3.14-bookworm
apptainer exec py.sif uv sync --frozen
apptainer exec py.sif uv run --no-sync python -c "from qdann import mpc; mpc.state_counties('19')"  # caches county shapes
```

Then submit jobs from the root folder (`sbatch sherlock/<job>.sbatch`):

- `read.sbatch`: the Landsat reads (step 4). It takes its county-year list from
  `data/stage2/reads.txt`, which is not in git.
- `predict.sbatch`: the per-county predictions of Part 3C, step 1. It uses the same container.

The header of each job lists its inputs and setup. Outputs go to `$SCRATCH`, which is purged
after 90 days, so copy the results somewhere durable.

</details>

### Part 3B: Train the model

Train and score the model:

```bash
uv run python -m qdann.tune --crop maize --source data/source_mpc_maize_2008_2023_l7_2021.parquet
```

This step does about 130 short training runs. A stopped run can continue: each finished run
is in `data/tune_maize.jsonl`. If `data/models/qdann_maize.pt` exists, `tune` stops. Add
`--name <name>` to save under a different name.

**Outputs:**

| File | Contents |
|---|---|
| `data/tune_maize.jsonl` | One line for each finished training run, for resume |
| `data/tune_maize.json` | The chosen settings and the scores on the held-out folds |
| `data/models/qdann_maize.pt` | **The 3-seed model** |
| `data/models/qdann_maize.json` | The model's provenance: git commit, seeds, settings, input sha256 |

### Part 3C: Map all of Iowa

1. Predict each county-year. Each county-year takes 3 to 4 minutes on Sherlock and needs about
   2 GB of memory. On Sherlock, use `predict.sbatch` (see the Sherlock setup in Part 3A).

   ```bash
   for y in $(seq 2008 2023); do
       uv run python -m qdann.predict --crop maize --year "$y" --no-frames \
           --county $(uv run python -c "from qdann import mpc; print(*sorted(mpc.state_counties('19')))")
   done
   ```

   A county-year with a json is done, and a new run skips it.

2. Make the 5′ frames and the 30 m anchored maps for each year:

   ```bash
   for y in $(seq 2008 2023); do
       uv run python -m qdann.predict --crop maize --year "$y"
       uv run python -m qdann.predict --crop maize --year "$y" --anchored-30m
   done
   ```

   The frames stop if a county is missing or comes from a different model.

3. Make the county table for jdLUC with `train.jdluc_yields`. Its input is the
   `filled_mean_q50` of each county-year json.

**Outputs** (about 130 GB in all). `<year>` is 2008 to 2023. `docs/model.md` describes each
file in full.

| File | Contents | Step |
|---|---|---|
| `data/predict/<fips>/qdann_maize_<year>.tif` | 30 m raw map: q50, lo and hi in t/ha | 1 |
| `data/predict/<fips>/predict_maize_<year>.json` | The county mean against NASS, and the run statistics | 1 |
| `data/predict/<fips>/features_maize_<year>.npz` | The 27 features of each pixel | 1 |
| `data/predict/qdann-anchored_<year>_P_MAIZ.tif` | **5′ production frame, anchored to NASS.** Use this one. | 2 |
| `data/predict/qdann-raw_<year>_P_MAIZ.tif` | 5′ production frame, not anchored. For comparison only. | 2 |
| `data/predict/qdann_<year>_{H,cov,Ylo,Yhi}_MAIZ.tif` | 5′ harvested area, coverage, and low and high yield | 2 |
| `data/predict/<fips>/qdann-anchored_maize_<year>.tif` | 30 m anchored map: yield in t/ha, and a flag for own prediction or county fill | 2 |
| `qdann_yields_maize_v1.parquet` (you choose the path) | The jdLUC county table (99 counties × 16 years) | 3 |

## Differences from the shipped v1

- **The margin.** `tune` calibrates the interval margin on single heads: 0.31 t/ha. The shipped
  model has the margin of the 3-seed ensemble, 0.28 t/ha. The script for that step
  (`data/ship/ensemble.py`) is not in git.
- **The county table and the checks.** The scripts that built the jdLUC table and the v1
  checks (`data/ship/`) and the comparison with Ma's map (`data/compare/`) are not in git.
  The finished jdLUC table is on the release.
- **NASS revisions.** NASS can change its values. v1 used a NASS pull from 2026-11-25. The
  training table on the release has that pull.
- **Small numeric differences.** `train.fit` sets the seeds and uses one thread. Results on a
  different computer can still differ by a small amount.

To compare your model with the shipped model, compare the scores in `data/tune_maize.json`.
Do not compare the weights.
