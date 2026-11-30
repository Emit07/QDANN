# QDANN: from Iowa prototype to a yield layer for jdLUC and the lab explorer

## Context

**Where QDANN is now.** It trains on Iowa maize, 2008–2018, and scores held-out counties. Several gaps keep it from being used:
- Nothing writes pixel maps.
- Model weights are never saved.
- Train and held-out R2 are both about 0.64, so the head underfits.
- The VAE filter breaks the full model (ablation R2 −0.157).
- The yield head has one output (`model.py:86`), trained with Eq. 7's weighted sum of three pinball losses. This is the paper's bias-correction device (Eqs. 8–11 rebalance w₀.₁/w₀.₉). It does **not** produce intervals, which corrects what I said earlier.

**Consumer 1: jdLUC.** Yields enter only in `trace.derive_jurisdictional_production_kg` (`jdluc/trace.py:91`).
- Production = jdLUC's CDL `crop_hectares` × county yield.
- States are rebuilt from their counties (`trace.py:34`), so county yields already move state factors. No new area plumbing is needed.
- The fallback chain is COUNTY → AGRICULTURAL_DISTRICT → STATE. One tier is chosen per (county, crop), and yields are averaged over `YIELD_YEARS` 2014–2023 (`usda_nass_quickstats.py:356`).
- Counties NASS withholds are small-acreage, "where conversion happens", so they take the district or state yield. These are the counties a QDANN tier would serve.

**Consumer 2: the lab explorer** (`docs/yield_layer_plan.md`).
- **What they want:** production and harvested area per crop and year, on their global 5′ frame. The frame is 2160×4320, −180..180 / −90..90, and `griddedlm.io.read_grid` enforces the shape.
- **Uncertainty:** per-cell uncertainty or a quality flag.
- **Coherence:** production must come with its own area. Their PALE V2 was incoherent without it.
- **Where the value is:** in time (PALE V3 moves 0.5–0.7 Gt; residues and Tier 2 SOC).
- **The US gap:** with CDL masks on, US production is spread by area (uniform yield) in `pipeline/export_explorer_cells.py:611`.
- **Blocked:** their Phase 1 waits on answers to the five "Questions for Ale".

**Ma et al.'s published maps.** They publish 30 m QDANN maps for US maize, soy and winter wheat from 2008 (GEE `projects/sat-io/open-datasets/lobell-lab/VAE_QDANN_YIELD_MAP/*`). They are CC-BY-NC-SA and have no uncertainty.

**What your version adds:**
- an open licence;
- calibrated intervals;
- recent years;
- transfer outside the US. You chose "US, then beyond".

**Where QDANN pays off.** In the US, NASS state and county statistics already give most of the admin-1 pattern; at the lab's admin-1 level, NASS state yields are exact. QDANN pays off in three places:
1. inside counties (5′ cells);
2. in withheld counties;
3. in places with only coarse statistics.

So the plan delivers a **statistics-only baseline first**, and validates QDANN where truth exists by training on coarse units and testing on fine ones.

---

## Stage A: NASS baseline layer (no model; unblocks the lab now)

- New `src/qdann/export.py`. Input: one yield per CDL crop pixel. Here that yield is the county's NASS yield.
- **Area:** CDL pixel area scaled so each county's total equals NASS harvested area. For withheld counties, use each district's county-998 "other combined counties" row (both production and area), spread by CDL area.
  - `nass.fetch` already queries AREA HARVESTED and PRODUCTION. `nass.to_yield_t_ha` needs to keep the area, and the combined rows need to be kept. They carry no `county_ansi`, so `get_fips` (`nass.py:85`) returns None; key them by state plus `asd_code` instead.
  - Yield is per **harvested** ha of grain. Silage corn is excluded; this is a caveat in dairy states.
- **Output:**
  - `P` (t) and `H` (ha) GeoTIFFs per crop and year on the lab's 5′ global frame, 0 outside the covered area;
  - a `cov` grid (fraction of the cell's CDL pixels covered);
  - SPAM-style names, e.g. `qdann_nass_{year}_P_MAIZ.tif`.
- **Pixels to cells:** use pyproj pixel centres and `numpy.bincount`. No reprojection library.
- **Inputs:** reuse `nass.fetch` and the `mpc.cropland` / `cdl_tiles` readers.
- **README:** answers the lab's five questions. This baseline is what QDANN has to beat, on the lab's own Phase 0 metric (share of production placed differently from uniform yield).
- **Cross-check `H`** against the lab's own `pipeline/build_cdl_5min.py` grids for 2008, 2013 and 2018.
- **Check:** `tests/test_export.py`, which asserts:
  - pixel sums equal the county total;
  - cell sums equal the state total;
  - the output shape is 2160×4320.

## Stage 0: Fix the model (Iowa maize, pooled years)

1. **Fix the underfit head.** Pick dropout {0.1, 0.2, 0.3} × epochs {1000, 3000} on an inner validation split of the training counties.
   - Re-baseline random forest and ridge first. All old numbers predate the 2026-11-24 speedup.
2. **Sync `config.toml`** to the chosen values; today it says `epochs=400` and the CLI says 1000. Keep the file: README and AMBIGUITIES use its provenance tags.
3. **Add intervals without touching the paper's head.**
   - Add two extra outputs (q10, q90) to the yield head's last Linear.
   - Train them with plain `losses.pinball`. Output 0 keeps Eq. 7 and Eqs. 8–11 unchanged.
   - Weight the auxiliary loss so it can be set to 0, which keeps `ablation.py` reproducing the paper.
   - At inference: lo = min(q10, point), hi = max(q90, point).
   - Record this as `AMBIGUITIES.md` #23.
4. **Calibrate.** Conformalized quantile regression (Romano 2019): split held-out counties into calibration and test. Report coverage on test, averaged over the 5 seed folds.
   - Labels are county means, so the intervals are calibrated for **county-scale** error. State that, and aggregate to 5′ cells with cell means of pixel quantiles, not sums. Pixel-level coverage cannot be checked.
5. **Save weights:** `torch.save` the `state_dict` plus feature scalers.
6. **Add metrics** to `train.scores`:
   - within-year R2;
   - leave-one-year-out R2;
   - test coverage.

**Gate:**
- held-out R2 at least matches the re-baselined random forest;
- q10–q90 test coverage within ±5 pp of 80%.

## Stage 1: Full target and wall-to-wall inference (Iowa)

1. **Read every CDL crop pixel in one pass.** `mpc.date_means` (`mpc.py:375-379`) already holds the full county `green`/`nir` arrays for each date.
   - Keep each county-year's per-pixel GCVI series in memory: about 600k crop pixels × about 60 dates × 4 B ≈ 150–300 MB.
   - Fit Eq. 2 per pixel, vectorised. `harmonics.design` is shared.
   - Apply the same `gee.clean` and `target.MIN_OBSERVATIONS` floor the target uses. Pixels below the floor get no prediction and lower `cov`.
   - The same arrays give target sampling for free: draw 50 CDL pixels per county-year (AMBIGUITIES #19). This removes the EE dependency in `mpc.points` (`mpc.py:454`).
2. **Weather for pixels.** gridMET is about 4 km, so compute weather features once per gridMET cell per county-year and look up each pixel's cell.
   - Source: Climatology Lab annual netCDFs. EE stays as the cross-check, as GCVI already does with `mpc.compare`.
3. **New `src/qdann/predict.py`.**
   - Loads saved weights.
   - Writes a q50 30 m COG per county-year for inspection.
   - Passes pixel yields and intervals to `export.py` for the 5′ products. Use the `raw` variant, plus an `anchored` variant rescaled so each county averages its NASS yield where one exists.
4. **Pooled-year model on the full target, VAE fit on all years.** This removes the 2018-only VAE cause without one model per year: Iowa has only about 99 counties per year.
   - Re-run `ablation.py`. Keep the VAE only if it helps.
5. **Agreement with Ma et al.** For 3–5 counties × 2 years, export once from EE (non-commercial research use).
   - Compute within-county correlation and variance ratio.
   - This is **agreement, not accuracy**: both models share DANN, so it can't test the compression hypothesis.
6. **Measure cost.** Record wall-clock time and memory per county-year on Sherlock, and project the US run (about 2,000 counties × 16 years × crops) before Stage 2.

**Gate:**
- Stage 0 metrics hold on the full target;
- the 5′ `raw` layer beats the Stage A baseline on held-out counties (production placed per cell vs NASS county);
- the cost projection fits the Sherlock allocation.

## Stage 2: Scale across the US

- **Order:** maize in KS/MO/SD (next_steps) → Corn Belt → every state with NASS county data. Then soy, then winter wheat.
- **Years:** 2008–2023. CDL is national from 2008, and 2019–2023 is needed for jdLUC's 2014–2023 window.
- **Remove the Iowa hard-codes:**
  - `train.py:47` `STATE_NAMES`: derive from TIGER.
  - `--state "19"` defaults: make the argument required.
  - `sherlock.sbatch:24` `--array=0-98`: size it from the county list.
- **Add crop entries** in `gee.py:36`, `weather.py:32` and `nass.py:40`.
  - Winter wheat has a season that crosses the calendar year.
  - `CROP_TO_CDL_CODE` holds one code per crop, so CDL double-crop classes (wheat/soy and others) are missed. Make it a set of codes.
- **Re-test one model per year** once there are at least 4 states (about 400+ counties per year). Keep it only if it beats pooled years.
- **Scale-transfer test with truth (the key validation):**
  - Train on Crop Reporting District yields (NASS district tier, to 2019); test on NASS county yields.
  - District features come at no extra cost: county-date means weighted by `n_clear` give the district-date mean, then `gee.fit_table` as usual.
  - Score accuracy and **variance ratio**, predicted vs true county spread within districts. This tests the FUTURE.md compression hypothesis where truth exists.
  - Caveat: about 10:1 aggregation, not 10⁶:1.
- **Irrigation (AMBIGUITIES #33):** western KS corn is largely irrigated, but neither the label nor the features say which fields are. Report KS results by crop reporting district and plot residuals against the census irrigated share before reading a weak result as a bug. Feature or mask fixes are Ale's call.
- **Withheld-county proxy:** score separately on the smallest-acreage published counties. Withheld counties look like these, and they are out-of-distribution for a model trained on published counties.

**Gate:**
- Stage 0/1 metrics for each state and crop;
- district→county test beats assigning the district yield to every county;
- small-county error reported.

## Stage 3: Hand off to consumers

**jdLUC:**
- Add a `QDANN` member to `YieldTier` **between COUNTY and AGRICULTURAL_DISTRICT** (`usda_nass_quickstats.py:69`). Enum order is the fallback order in `iter_county_yields`.
- Measured NASS county yields stay first. QDANN replaces only the district and state fallback.
- Loader reads the county table. `train.jdluc_yields` (`train.py:248`) already writes the schema; extend it from held-out counties to every county.
- Update the `yield_tier` docs (`docs/data.md:97`).
- Run `trace.py ... USA` with and without the tier.

**jdLUC gate:**
- share of county `crop_hectares` priced at the district or state tier drops to about 0;
- state and national factor shifts reported;
- QDANN covers all of 2014–2023 for the states shipped.

**Lab:**
- Ship annual `P`/`H`/`P_q10`/`P_q90`/`cov` grids for both variants, plus the Stage A baseline and the README.
- **Check before shipping (added 2026-11-27, Ale): the 3-seed ensemble's interval coverage.** The 80% q10–q90 claim (Stage 0: 82.8%) and the conformal margin (0.29–0.31 t/ha) were calibrated on single-seed models, but the saved model now averages three seeds (#32). The low/high grids can't carry "80%" until it's rechecked.
  - How: rerun `tune`'s held-out folds with each fold's model a 3-seed ensemble, then refit the margin and report coverage. That's 5 folds × 3 seeds = 15 fits, about 1–2 h on the laptop or one Sherlock job.
  - If it isn't done, the README must call the intervals unverified.
  - **Done 2026-11-27** (#32, `data/ship/ensemble.json`). Ensemble coverage is 83.3% (folds 79.7–89.3%), margin 0.276 t/ha, width 1.36. For single heads it is 84.4%, 0.332 and 1.47. The 80% claim stands at county scale.
  - **County scale only (README must say so).** The recheck scores NASS county yields. The per-pixel and per-5′-cell low/high grids carry the same county-sized margin. A cell varies more than a county average, so its true range is probably wider, and Iowa has no pixel truth to test it. README wording: "80% for county-average yield; at cell scale a lower bound on the uncertainty, not a calibrated 80% interval" (`predict.py` docstring, `notes/lab_handoff.md` §4).
- They run Phase 1 (the denominator, and the CDL path at line 611), then Phase 2 (PALE V3, residues).
- Map-only until your paper is out.

**Licence:** your call, e.g. CC-BY 4.0. First confirm each input's terms (gridMET, CDL, NASS, Landsat); the README states none today.

## Stage 4: Brazil (first country outside the US)

| Input | US | Brazil |
|---|---|---|
| Labels | NASS county | IBGE PAM municipal (SIDRA table 1612) |
| Mask | CDL | MapBiomas annual soybean class |
| Weather | gridMET (CONUS only) | ERA5-Land or TerraClimate |
| Season | calendar year | Oct–Mar soy, safrinha maize double crop |

1. **Feasibility first (cheap):** clear-observation counts per municipality-season. Soy season is the cloudy season, so HLS (from 2013) may be needed alongside Landsat. Stop here if the harmonic fits are starved.
2. Add country-keyed label, mask and weather sources at that point, not before. NASS, CDL and gridMET stay the US path.
3. **The scale-transfer test again:** train on microregion or state labels, test on municipal labels. This is the case the lab cares about globally: countries with only coarse statistics.

**Gate:**
- coarse→fine test beats the coarse-yield baseline;
- comparison against SPAM within Brazil on the lab's Phase 0 metric. This shows where QDANN disagrees with SPAM by more than 6–12%.

## Research thread, alongside

FUTURE.md's aggregation-shift paper uses:
- the Stage 2 district→county variance ratio;
- the Jensen gap: source features are harmonics of the county-mean series (`mpc.date_means` means, then `gee.fit_table`), while target features are harmonics of each pixel's series.

Then an aggregation-consistency loss runs as an ablation. The calibration side project is Stage 0 step 4.

## Assumptions and risks to check early

- **Memory:** holding full per-pixel series fits in memory per county-year. Measure in Stage 1; fall back to accumulating XᵀX/Xᵀy only if not.
- **gridMET netCDF** for 2008–2023 is downloadable on Sherlock without EE.
- **Mask area vs grain area:** CDL corn includes silage. Scaling to NASS grain-harvested area fixes the totals but not which pixels are silage.
- **CDL on MPC stops at 2021 (found 2026-11-25).** `mpc.cdl_tiles` for Story County (19169) returns tiles for 2019–2021 and none for 2022 or 2023. jdLUC needs 2014–2023, so 2022–2023 have no crop mask on the current path.
  - **Fixed 2026-11-26 (AMBIGUITIES #29).** Confirmed statewide: the collection's extent ends 2021-12-31. Years after 2021 read CropScape's per-state GeoTIFF (`mpc.cropscape`); in 2021 it gives the same maize mask as MPC (0–4 pixels differ per county, 4 counties).
  - Stage 1's runs (2016–2021) are unaffected.
- **Withheld counties** are out-of-distribution. Error there is estimated by proxy, not measured.
- **Maintenance:** the lab's admin-1 factors for the US barely move with QDANN, since NASS state yields are exact. Its US value is at cell level and over time, so this is worth saying in the README to set expectations.

## Verification

- `uv run pytest -v` after each stage. New tests:
  - `tests/test_export.py`: sums, frame shape, quantile order;
  - one test for the extra head outputs in the existing model tests.
- **Stage A:** run on Iowa 2018. `read_grid` from the lab repo loads the file. Cell sums equal NASS state production.
- **Stage 0:** `uv run python -m qdann.train --crop maize --state 19` prints within-year R2, leave-one-year-out R2 and coverage against the gates.
- **Stage 1:** `predict` on 2 Iowa counties for one year on Sherlock. Open the COG in QGIS. Check the county means against NASS.
- **Stage 3:** jdLUC `trace.py` with and without the tier; diff `emissions-factors.parquet`.
- No commits by Claude; commit messages go in chat (CLAUDE.md).

## Critical files

- QDANN:
  - `src/qdann/model.py`, `losses.py`, `train.py`, `mpc.py`, `harmonics.py`, `weather.py`, `nass.py`, `ablation.py`;
  - new `export.py` and `predict.py`;
  - `config.toml`, `sherlock.sbatch`, `AMBIGUITIES.md`.
- jdLUC: `jdluc/datasets/usda_nass_quickstats.py` (`YieldTier`), `jdluc/trace.py`.
- Lab (read-only): `docs/yield_layer_plan.md`, `src/griddedlm/io.py`, `analysis/yield_spam_test.py`, `pipeline/export_explorer_cells.py`.

---

## Status (2026-11-24)

**Stage A: done.**
- `src/qdann/export.py`, `nass.totals` / `nass.fetch_rows` / `nass.get_asd`, and `tests/test_export.py` are committed (5b97ac0, 2f0450b).
- Iowa 2018 maize places 63,477,531 t, which equals the NASS total. H/CDL = 0.980.
- NASS rows are fetched over 2008–2023, one state per query, so withheld counties find their district.
- Lab note: `notes/lab_handoff.md`. The **[Ale]** items (licence, timeline, citation) are still open.
- Uncertainty is **planned, not available** (`notes/next_steps.md`).

**H cross-check against the lab's `build_cdl_5min.py`: done (2026-11-25).**
- Method: the lab script (commit e8706d5) on the NASS national CDL, compared with our MPC CDL maize counts on the 2,174 5′ cells wholly inside Iowa. Driver: `data/lab_check/check_h.py`; results in `check_h.json`.

  | year | ours / lab (Mha) | cell correlation | median cell difference | p95 |
  |---|---|---|---|---|
  | 2008 | 4.809 / 4.812 | 0.991 | 3.4% | 12.1% |
  | 2013 | 5.159 / 5.162 | 0.988 | 3.4% | 12.5% |
  | 2018 | 5.100 / 5.102 | 0.989 | 3.4% | 12.1% |

  The totals agree within 0.05%. The cell spread is consistent with the lab script's per-pixel nearest-cell assignment against our UTM-to-geographic pixel centres. That is a sub-cell shift; neither total moves. (Cells over 100 ha only.)

**Stage 0: run 2026-11-24, both gates pass** (`qdann.tune`, results in `data/tune_maize.json`,
weights in `data/models/qdann_maize.pt`). Held-out counties, mean of 5 folds:

| | R2 | within-year R2 |
|---|---|---|
| QDANN head, dropout 0.1, 1000 epochs, with q10/q90 | **0.903** | 0.722 |
| same, point only | 0.900 | 0.714 |
| MSE DNN, dropout 0.1 | 0.899 | 0.716 |
| random forest | 0.881 | 0.676 |
| ridge | 0.846 | 0.581 |
| per-year mean | 0.468 | −0.059 |
| leave-one-year-out (QDANN head) | 0.629 | 0.140 |

- **Inner grid:** dropout 0.5 scores 0.474. Dropout 0.1–0.3 score 0.862–0.871, a spread that is noise; 3000 epochs never helps.
- **Intervals:** raw q10–q90 coverage is 57%; after conformal calibration it is 82.8% (gate 80 ± 5). Mean width is 1.51 t/ha; the conformal margin is 0.32 t/ha per side. The auxiliary outputs do not hurt the point estimate.
- **Adopted:** dropout 0.1 and 1000 epochs are now the defaults (`model.DROPOUT`, `config.toml`, AMBIGUITIES #24).
- **Dropped (2026-11-25):** the full 0.5-vs-0.1 comparison. The inner grid settles it (0.474 against 0.86–0.87); `--dropout 0.5` remains if needed.
- **Risk for jdLUC:** leave-one-year-out within-year R2 is 0.14, so an unseen year's county pattern is weak. That matters for 2019–2023. Recheck it on the full target in Stage 1.

**Stage 0 was run locally, not on Sherlock.** Timings on this laptop (4 CPUs, 7 GB):
- `train --epochs 1000`: about 60 s per seed (R2 0.632);
- `--epochs 100`: 9 s;
- `--target --epochs 200`: 34 s.

The grid is 3 dropouts × {1000, 3000} epochs × 5 seeds = 30 fits, about 1–2 h locally. Sherlock's `sherlock_fit.sbatch` is 1 CPU, so it would need an array, and the queue wait cancels the gain. Use Sherlock from Stage 1 on (full-target MPC reads, wall-to-wall prediction).

**Stage 1: in progress (laptop, 2026-11-25).**
- **Steps 1–3 are written:**
  - `mpc.county_means(full=True)` returns every crop pixel's green/NIR series;
  - `harmonics.fit_many` fits Eq. 2 to all pixels at once and matches `fit` row by row;
  - `weather.cell_means` reads gridMET from the Climatology Lab files (AMBIGUITIES #25);
  - `qdann.predict` writes a 30 m COG per county-year and the 5′ `raw` and `anchored` P, plus H, cov and Ylo/Yhi (AMBIGUITIES #26).
  - Tests: `tests/test_predict.py`, and `fit_many` in `tests/test_harmonics.py`.
- **2-county run (Story 19169 and Boone 19015, 2018), on this laptop:**
  - 7 min in all: 391 s reading 66 dates, about 12 s per county to fit and predict.
  - About 0.86 GB received; peak memory 2.5 GB. A re-run gave identical output.
- **2-county results** (uses the Stage 0 model, which was trained without a target domain):

  | | Story | Boone |
  |---|---|---|
  | crop pixels | 718k | 692k |
  | with a prediction (≥ 20 clear dates) | 92% | 65% |
  | mean q50 (t/ha) | 12.76 | 12.72 |
  | NASS (t/ha) | 12.07 | 12.16 |
  | pixel SD (t/ha) | 1.38 | 1.16 |

  - Pixel means run about 5% above NASS.
  - Boone had fewer clear dates (20 dates over half clear, against 25 for Story). The 20-date floor (#18) is the trade-off to revisit for wall-to-wall coverage.
- **The earlier "30–50 min per county" figure** came from `--target` runs. Their per-point 1×1 reads (`mpc.sample`) are the slow part; a county read without them takes about 3 min.
- **Read speedups tested and dropped:**
  - 4 dates in flight, and `GDAL_HTTP_MERGE_CONSECUTIVE_RANGES`, were each slower over 12 dates × 3 rounds (median 55 s sequential, against 73–91 s).
  - The Landsat blobs (West Europe) speak HTTP/1.1 only, so HTTP/2 multiplexing is out.
- **Weather check:** local gridMET county means match Earth Engine's for 2018, correlation ≥ 0.9993 on all 20 features.
- **Full Iowa target built:**
  - `mpc --fit data/mpc/19` then `target --join` give 28,388 pixel-years, of 54,450 sampled, after the 20-date floor. They are in `data/target_mpc_maize.parquet`.
  - `data/target_maize.parquet`, the 89-row check, is unchanged. Replacing it is Ale's decision (next_steps).
  - 2012 keeps only 101 pixels: Landsat 7 was the only Landsat flying.
- **Rough cost for the US (step 6), from this laptop's numbers; Sherlock still to measure:**
  - About 200 s and 0.43 GB per county-year read. The US maize run, about 2,000 counties × 16 years = 32k county-years, comes to roughly 1,800 process-hours and about 14 TB pulled from MPC.
  - One read could serve every crop if `date_means` took one mask per crop. Landsat is the same for all crops, so that cuts the soy and wheat runs to the cost of their masks.
  - The 14 TB is the number to raise with the lab before Stage 2.
- **Step 4, ablation and leave-one-year-out on the full target** (laptop, 2026-11-25; `data/stage1/full_target.py`, results in `full_target.json`, one row per fit in `full_target.jsonl`). 1000 epochs, dropout 0.1, 5 seeds, the Stage 0 folds. `pixel_county_rmse` is the target pixels' mean per held-out county-year against NASS, in t/ha.

  | arm (with the target) | R2 | within-year R2 | pixel→county RMSE | LOYO R2 | LOYO within-year R2 |
  |---|---|---|---|---|---|
  | full QDANN | 0.856 | 0.633 | 0.767 | 0.255 | −1.22 |
  | − adversarial | 0.864 | 0.582 | 0.753 | | |
  | − VAE filter | 0.898 | 0.713 | 0.833 | 0.015 | −2.20 |
  | − quantile loss | 0.861 | 0.650 | 0.780 | | |
  | source only (− both) | 0.896 | 0.710 | **0.717** | 0.278 | −1.19 |
  | Stage 0 head, no target (`mix_target=False`) | 0.900 | 0.714 | 0.776 | **0.629** | 0.140 |

  - **What each column tests.** The only ground truth is NASS county yields; there is no pixel truth.
    - R2 and within-year R2 are **county-in, county-out**: the model gets a held-out county's mean features and predicts its NASS yield. No pixels are involved. Domain adaptation (DA) exists for the pixel transfer, so these columns do not test what it is for.
    - Pixel→county RMSE uses **real pixels**: about 28k sampled 30 m Landsat pixel-years, about 25 per county-year. Each is predicted, averaged per held-out county-year and compared with NASS. It is the only column that touches DA's purpose, and it checks only that pixels average to the right county number, not the pattern within a county.
  - **On the pixel column the arms are close.** RMSE 0.72 source-only, 0.75–0.78 for the rest, 0.83 without the VAE filter, from 5 seeds and about 190 county-years. That is weak evidence either way: **this run neither shows DA helps nor shows it doesn't.**
  - **The firmer findings:**
    - **The VAE filter** is slow (about 850 s per fit, against 110 s without) and helps on no column in seen years.
    - **Every arm trained with the target does badly on an unseen year.** LOYO R2 is 0.02–0.28, against 0.63 without a target. 2016 is the worst year (within-year R2 −6 to −8; 2016 was Iowa's record yield). This is a county-level score, but it matters for unlabelled years such as jdLUC's 2019–2023.
      - With both switches off, the only change from Stage 0 is that each batch is half target pixels, which BatchNorm normalises together (`train.fit`, AMBIGUITIES #6). So the mixed BatchNorm statistics are the likely cause. A guess, not tested: pixel-level spread swamps the county-level weather signal that carries the year.
      - Noise: 20 held-out counties per LOYO year make single years jumpy; the five seeds for 2016 range from −3.6 to −15.9. Differences between the LOYO arms are unresolved; the gap to 0.63 is not.
  - **No decision on dropping DA yet.**
    - Iowa has little domain shift to fix (the target is pixels of the same counties), so it does not test QDANN's case: spatial transfer to new states and Brazil.
    - Only pixel-level truth or an independent pixel-level reference can settle whether DA's pixels are better. See the comparison step below.
    - `qdann.predict` currently uses the Stage 0 no-target head. Dropping DA would depart from the paper and is **Ale's decision**.
- **Step 5, comparison with published maps (comparison only).** These maps are used to score our output and never enter training, features or any shipped layer.
  - **Ma et al. QDANN**, 30 m, 2008 on (GEE `projects/sat-io/open-datasets/lobell-lab/VAE_QDANN_YIELD_MAP/*`, CC-BY-NC-SA, non-commercial research use).
    - Export 3–5 Iowa counties × 2 years once.
    - Compare within-county correlation and variance ratio against our 30 m COG.
    - This is **agreement, not accuracy**: both are DANN models trained on NASS.
  - **SCYM** (Deines et al. 2021; Lobell et al. 2020): the better reference, because it is an independent method (crop-model simulations, no NASS training) validated against about 1M yield-monitor fields. Full recipe in **Step 5b** below; run 2026-11-25, results in **Step 5c**.
- **Step 5b, SCYM comparison recipe (run 2026-11-25; results in Step 5c).**
  - **Question.** Does domain adaptation give a better *within-county* yield pattern than the plain head? NASS cannot answer this, because it fixes only the county mean. SCYM at 10 km can, between 10 km cells inside a county. It cannot judge field-scale patterns.
  - **Rule.** SCYM is used only to score. It never enters training, features, model selection inside a fit, or any shipped layer. The only use allowed afterwards is choosing which arm ships, and that choice is reported as made against SCYM.
  - **Data.**
    - [Zenodo 4267589](https://zenodo.org/records/4267589), CC-BY-4.0. Files are `{year}_scym2020_20201107_10000m.tif`, 1999–2018, about 20 small GeoTIFFs.
    - Grid: 10 km, EPSG:5070 (CONUS Albers), t/ha, nodata −999. Nodata covers cells outside the study area and cells with under 1% SCYM coverage.
    - The maps use CDL to pick maize pixels for 2008–2018, as we do.
    - Download from `https://zenodo.org/records/4267589/files/<name>?download=1` to `data/scym/` (gitignored). Cite Deines et al. 2020 (RSE, doi:10.1016/j.rse.2020.112174) and Lobell et al. 2020 (Nature Food 1:729–735).
  - **Arms to map.** Each is trained on every county; seed 0 first, then 3 seeds per arm if the arms land within 0.05 r of each other.
    1. No-target head: the existing `data/models/qdann_maize.pt` from `tune.save`.
    2. Source-only, target mixed in, no adversarial branch, no VAE filter.
    3. Full QDANN (adversarial and VAE filter).
    4. Optional: without the VAE filter.
  - **Code needed** (small; none of it exists yet):
    - **`tune.save` per arm.** Add `target`, `adversarial`, `vae_filter` and an output name, and write `data/models/qdann_maize_<arm>.pt`.
      - The VAE filter currently runs inside `train.evaluate`, not `train.fit`, so `save` has to repeat that step: `vae.fit` on the target, `reconstruction_error`, `filter_threshold`, keep and weight by 1/L.
      - Keep the same scalers and conformal margin as now.
    - **Cache pixel features in `qdann.predict`.** Write `data/predict/<fips>/features_<year>.npz` with the (pixels, 27) feature matrix after harmonics and weather, the row/col of each pixel, and the grid.
      - Size is about 80 MB per county-year.
      - Then applying any model is offline: no second MPC read when an arm or seed is added.
    - **`--model` option on `qdann.predict`, or a small `apply` helper,** to run a named weight file on the cached features. Write `<fips>/qdann_maize_<year>_<arm>.tif`, or only the q50 band.
    - **Script `data/scym/compare.py`, kept out of git like the other one-off drivers:**
      1. Transform each 30 m pixel centre to EPSG:5070 and floor-index it on the SCYM raster's transform.
      2. Take the mean of our q50 per 10 km cell with `numpy.bincount`. This is like with like: SCYM's cell is also a mean over CDL maize pixels.
      3. Keep a cell only if SCYM has a value; our predicted pixels are ≥ 50% of our crop pixels in it (the cloud floor drops pixels); and ≥ 90% of its maize pixels lie in one run county. Assign the cell to that county.
      4. Score each arm, with each county-year's mean removed from both maps:
         - Pearson r against SCYM: does the pattern agree?
         - SD ratio, ours over SCYM: under 1 means our map is flatter, the compression hypothesis.
         - OLS slope.
         - Also report the same numbers without demeaning, and n cells.
      5. Write `data/scym/compare.json` and a few lines in this Status section.
  - **Counties and years.**
    - A contiguous central-Iowa block, so most 10 km cells lie inside the run: Story 19169, Boone 19015, Polk 19153, Marshall 19127, Hamilton 19079, Hardin 19083, Jasper 19099, Dallas 19049, Webster 19187, Grundy 19075.
    - An Iowa county is about 40 km across, so expect roughly 6–10 usable cells per county, about 80 per year.
    - Years 2018 and 2016 (2016 was the record yield, the worst LOYO year). Skip 2012: Landsat 7 only.
  - **Cost on the laptop (4 CPUs, 7 GB).**
    - Memory is the limit. The full series is about 0.38 GB per county (Story: 718k pixels × 66 dates × 2 bands × 4 B), and 2 counties peaked at 2.5 GB. So run `qdann.predict` **3 counties at a time**: 4 runs per year, 8 in all.
    - Time: the 2-county run took 7 min, so expect about 3–4 min per county-year read, about 1.2 h for 10 counties × 2 years.
    - Training arms 2–3: about 2 min and about 15 min each (the VAE is the slow part).
    - Scoring takes seconds.
    - All of it fits on the laptop; Sherlock is not needed for this step.
  - **How to read the result.**
    - **DA helps the pixel pattern** if an arm's demeaned r beats the no-target head's by more than its seed spread.
    - **Flatness:** if every arm has an SD ratio well under 1, all our maps are flatter than SCYM's, whatever the arm.
    - **Caveat:** SCYM is a model too, not truth. Look up its field-scale accuracy against yield-monitor data in Deines et al. before quoting it. So a high r means agreement with an independent method, and a low r does not by itself say which map is wrong.
- **Step 5c, results (2026-11-25, laptop).** Drivers in `data/compare/` (`run_predict.sh`, `arms.py`, `compare.py`); numbers in `compare.json`, log in `compare.log`.
  - **What was run.**
    - The 10 counties of Step 5b, 2016 and 2018. Pixel features are cached (`predict.save_features`), so further arms apply offline.
    - 4 arms × 3 seeds, each trained on every county. Each arm is also trained without 2016's county labels (`_no2016`; target pixels kept, as in step 4's leave-one-year-out). That gives 24 models.
    - Ma et al. b1 fetched with `computePixels` onto our exact 30 m UTM grid (nearest; native is EPSG:4326 at 0.000269°). Scored at 30 m on a fixed 10% sample, and on 300 m block means.
  - **Deviations from 5b.**
    - SCYM cells are kept when ≥ 90% of the cell's *area* lies in one run county, rather than ≥ 90% of its maize pixels. Our pixels cannot see maize outside the run.
    - Coverage: Marshall (1.6% / 4.7% of crop pixels predicted, 2018 / 2016) and Jasper (1.0% / 40%) are mostly under the 20-date floor (#18), so few of their cells pass. That leaves 110 SCYM cells (59 in 2016, 51 in 2018) and about 7M Ma pixels.
  - **Within-county pattern, demeaned r (mean of 3 seeds, [min–max]):**

    | arm | SCYM 10 km | Ma 30 m | Ma 300 m | SD ratio vs SCYM |
    |---|---|---|---|---|
    | no-target head | **0.83** [0.81–0.85] | **0.77** [0.75–0.80] | **0.88** | 0.43 |
    | source only (target mixed in) | 0.79 [0.79–0.80] | 0.74 | 0.85 | 0.45 |
    | full QDANN | 0.68 [0.63–0.72] | 0.68 | 0.78 | 0.39 |
    | adversarial, no VAE filter | 0.54 [0.45–0.64] | 0.44 | 0.51 | 0.42 |

  - **Unseen year (the `_no2016` arms on 2016, against the same arm with 2016's labels):**

    | arm | SCYM r, 2016 labels in / out | mean offset vs SCYM, t/ha, in / out |
    |---|---|---|
    | no-target head | 0.81 / 0.81 | −0.02 / −0.49 |
    | source only | 0.76 / 0.76 | −0.18 / −0.80 |
    | full QDANN | 0.61 / 0.52 | −0.48 / −1.56 |
    | adversarial, no VAE filter | 0.30 / 0.34 | −0.70 / −2.92 |

  - **Reading.**
    - **Domain adaptation (DA) gives a worse within-county pattern here, not a better one.** It does so against both references, and by more than the seed spread. Target mixing alone costs a little (0.83 → 0.79). The adversarial branch costs more, most of all without the VAE filter.
    - **Our full QDANN agrees with Ma et al.'s QDANN less than our plain head does** (0.68 against 0.77 at 30 m). So our DA arm is not reproducing theirs. That points at our implementation (mixed-batch BatchNorm, #6; adversarial training on 860 county-years), not at DA as such. The paper's code is not public, so this cannot be checked against it.
    - **On an unseen year the plain head keeps its pattern** (r 0.81 both ways) and shifts its level by about 0.5 t/ha. The DA arms lose level badly (−1.6 to −2.9 t/ha), consistent with step 4's leave-one-year-out collapse. For jdLUC's 2019–2023 this favours the plain head.
    - **Every map is flatter than SCYM's** (SD ratio 0.25–0.65, around 0.45 pooled) and flatter than Ma's (0.65–1.0). DA does not change this. It fits FUTURE.md's compression hypothesis, but SCYM is a model, so it is not proof.
    - **Limits.** Iowa only, 2 years, about 7 counties with coverage, one 10 km reference. None of this tests spatial transfer to new states or Brazil, which is DA's real case.
  - **Implication.** Keep shipping the no-target head (`qdann.predict` already does). Keep DA in the code, behind its switches, for the Stage 4 coarse-to-fine test, where finer labels can referee it. An Iowa version of that test (train on 9 crop-reporting-district labels, score on county labels) is cheap and could run first. Whether to drop DA from the shipped path is **Ale's decision**.
- **Step 5d, was the DA rebuilt properly? (2026-11-25, laptop).** Goal set by Ale: match Ma et al.'s map for the within-county pattern and NASS for the county level. Ma's map runs about 0.63 t/ha above NASS in the test counties. Drivers are scratch scripts. Their outputs: `data/models/qdann_maize_v{2,3,4}_*`, `data/district/`, `data/stage1/loyo_mpc.json{,l}`.
  - **The code matches the paper.** Eqs. 3–16, the architecture and the GRL were checked line by line. The flaws were in the data fed to it (AMBIGUITIES #27):
    1. **Two readers.** The county source was Earth Engine (`source_maize.parquet`); the target and `predict` pixels were MPC. Same county-years, coefficient correlation 0.67–0.93, `c` +0.39 SD.
    2. **Year mix.** 2012 is 101 of 28,388 target pixels (0.4%; Landsat 7 SLC-off only, under the 20-date floor), so G_d can spot "source" from drought weather. The target's weather SD is 0.6–0.85× the source's, which aggregation cannot explain.
    3. Diagnostics: a boosted classifier separates source from target at AUC 0.92 on raw features. In the trained full arm, G_d's own AUC is 0.56, but a fresh probe on G_f's output still gets 0.70.
  - **Fixes tried** (3 seeds each): v2 = MPC county harmonics as source (`data/source_mpc_maize.parquet`) and the target resampled to the source's year shares. v3 = MPC source and same-year pairing (`train.same_year`).
  - **Within-county r and SD ratio vs Ma 30 m, pooled 2016+2018, mean [min–max]:**

    | arm | r | SD ratio |
    |---|---|---|
    | plain head, GEE source (shipped) | 0.77 [0.75–0.80] | 0.69 [0.67–0.71] |
    | plain head, MPC source | **0.80** [0.80–0.80] | **0.96** [0.86–1.03] |
    | source only, MPC, same-year | 0.79 | 1.05 |
    | full QDANN, GEE | 0.68 | 0.65 |
    | full QDANN, MPC + resampled years | 0.77 [0.75–0.79] | 0.76 |
    | full QDANN, MPC + same-year | 0.76 [0.74–0.78] | 0.76 |
    | pixel `agg` (county mean of pixel predictions fit to NASS) | 0.50 | 0.60 |
    | Ma vs SCYM, for scale | 0.86 vs SCYM | 0.61 vs SCYM |

  - **Iowa district→county test** (train on 99 district-years, score 1,089 county-years within district-year vs NASS; 2000 epochs; `data/district/results_2000.json`):

    | arm | r | RMSE t/ha | k_opt |
    |---|---|---|---|
    | every county = its district | 0 | 0.76 | – |
    | plain head | 0.64 | 0.66 | 0.91 |
    | source only | 0.62 | 0.68 | 0.86 |
    | full QDANN | 0.52 | 0.81 | 0.74 |
    | no VAE | 0.62 | 0.67 | 0.96 |
    | no VAE, same-year | 0.65 | 0.65 | 1.02 |
    | `agg` (district mean of county predictions fit to district) | **0.68** | **0.58** | 0.92 |

  - **County-scale holdout, GEE vs MPC source** (Stage 0 folds, 5 seeds): held-out R² 0.900 → 0.906, within-year 0.714 → 0.733. Leave-one-year-out: R² 0.629 vs 0.599, within-year 0.140 vs 0.133. MPC has the lower RMSE in 7 of 11 years. The pixel-scale unseen-2016 check (9 counties) had MPC worse (r vs Ma 0.69 against 0.80), but at county scale MPC is better in 2016 (RMSE 0.55 against 0.68).
  - **Reading.**
    - **The two-reader mismatch was the main rebuild flaw.** Fixing it lifts full QDANN from 0.68 to 0.77 against Ma, and the plain head's flatness against Ma goes away (SD ratio 0.96). The flatness was mostly regression dilution from the noisier GEE features. Against SCYM all maps stay flatter, but so does Ma's (0.61).
    - **DA still doesn't beat the plain head** on any split, nor at district→county, where real finer labels referee it. Same-year pairing adds nothing over resampling. The VAE filter hurts at district→county.
    - **`agg` helps at district→county but fails at pixel scale.** About 30 noisy sampled pixels per county-year pin the county mean but not the spread inside it.
    - **Stretching the maps isn't warranted.** At district→county, k_opt is about 0.9 for every arm, so the predictions are not too flat for their accuracy.
    - On unseen years the two sources tie at county scale. Both are weak there (within-year R² about 0.14), which is the known jdLUC risk.
  - **Recommendation.** Retrain the shipped head on `source_mpc_maize.parquet` (`tune` reads `source_<crop>.parquet`, so point it at the MPC table) and keep DA off. Swapping `data/models/qdann_maize.pt` is **Ale's decision**. For level: where NASS publishes a county-year, rescale the pixel map to the NASS county mean; elsewhere use the model's NASS-trained level.
- **Still open (Stage 1):** whether target-pixel BatchNorm statistics can be kept for the pixels without hurting unseen years, for example by mixing only the year being mapped.
  - Moot while DA is off: the shipped head never sees target pixels. Revisit with DA at Stage 4.
- **Step 7, Stage 1 gate and the pixel floor (overnight 2026-11-25, laptop).** Drivers in `data/gate/` (gitignored): `read.py` saves each county-year's raw green/NIR series (float16, `series/`); `queue.sh` runs the reads one at a time; `gate.py train|score <floor>`; `floor.py`. Raw-series features match Step 5's cache (same pixels predicted; coefficients within 0.004, SD about 0.6).
  - **Grundy (19075) is not a bad fetch.** Read alone it gets 34 dates in 2018 against 66–81 for its neighbours, likely because it lies in one Landsat path rather than an overlap. No Grundy pixel reaches 20 clear dates, so it gets 0% coverage. Marshall (2%), Jasper (1%) and Webster (4%) in 2018 are the same problem at the 20-date floor (#18).
  - **Gate method.** Leave-one-county-out heads, built like the shipped one (MPC source, DA off, dropout 0.1, 1000 epochs, seeds 0–2; `data/models/qdann_maize_gate_no<fips>_s<seed>.pt`). The county's raw yield is the mean pixel q50 over crop pixels. This is exactly what raw P sums to over the county, since H is NASS area spread over CDL. Baselines: the district yield without the county (the Stage A fallback for a withheld county) and the state yield without it. "Misplaced share" is half the summed absolute difference in each county's share of the test counties' production, per year.
  - **Gate at floor 20,** 18 county-years (9 central counties × 2016/2018; Grundy has no pixels), `gate_f20.json`:

    | | RMSE t/ha | bias | misplaced share |
    |---|---|---|---|
    | raw 5′ layer | **0.57** | −0.31 | **1.3%** |
    | same heads on county-mean features | 0.49 | −0.22 | 1.2% |
    | district without the county | 0.90 | +0.23 | 2.5% |
    | state without the county | 0.81 | −0.22 | 2.3% |

    **The gate passes on this sample:** the raw layer roughly halves the fallback's error. It is a small sample, all central Iowa. The district's within-year r (−0.96) is an artefact: removing a county from its own district's mean anti-correlates with that county. The raw layer runs about 0.3 t/ha low (Stage 1's anchored variant removes this where NASS publishes). Its worst misses are the low-coverage county-years (Jasper 2018: 11.99 against NASS 13.72, from 1% of its pixels).
  - **Pixel floor study** (`floor.json`; 10 central counties, 2018; shipped head; Ma 30 m as the yardstick). Real pixels are grouped by their own clear-date count. "Transplant" gives well-observed pixels (≥ 30 dates) a real sparse pixel's observation mask from the same county, then refits. Its error against the pixel's own full fit is pure fit noise. Within-county q50 SD is 1.3–2.4 t/ha.

    | clear dates | r vs Ma (pooled, demeaned) | SD ratio vs Ma | transplant RMSE vs full fit, t/ha | transplant bias |
    |---|---|---|---|---|
    | 7–10 | 0.27 | 2.15 | 12.4 (breaks down) | −1.10 |
    | 10–12 | 0.66 | 0.91 | 1.12 | −0.42 |
    | 12–15 | 0.73 | 0.87 | 0.80 | −0.17 |
    | 15–20 | **0.81** | 0.92 | 0.59 | −0.07 |
    | 20–25 / 25–30 / 30+ | 0.82 / 0.83 / 0.85 | 0.94–0.97 | – | – |

    Coverage by floor (share of crop pixels predicted), the counties that move:

    | county | 20 | 15 | 12 | 10 |
    |---|---|---|---|---|
    | Webster 19187 | 4% | 85% | 99% | 100% |
    | Jasper 19099 | 1% | 38% | 84% | 97% |
    | Marshall 19127 | 2% | 9% | 72% | 97% |
    | Grundy 19075 | 0% | 11% | 82% | 99% |
    | Boone 19015 | 65% | 88% | 99% | 100% |

  - **County gate by floor, 2018 only** (10 county-years; 9 at floor 20). `raw_fill` gives unpredicted pixels the county-feature prediction instead of the predicted pixels' mean:

    | floor | raw | raw_fill | county features | district | state |
    |---|---|---|---|---|---|
    | 20 | 0.70 | **0.58** | 0.64 | 1.23 | 1.07 |
    | 15 | 0.72 | **0.58** | 0.63 | 1.25 | 1.17 |
    | 12 | 0.68 | 0.65 | 0.63 | 1.25 | 1.17 |

    At n = 10 the floors are within noise of each other. Every variant beats both fallbacks.
  - **Reading.**
    - **The 20-date floor is too strict for the pixel map.** Pixels with 15–20 dates agree with Ma almost as well as those above 20 (r 0.81 against 0.82), with fit noise of 0.6 t/ha against a within-county SD of about 1.5 and a level about 0.1–0.2 t/ha low. Below 12 the fit degrades fast, and below 10 it breaks.
    - #18's argument (the third harmonic is 2.2× noisier at 17 dates) was about the target's *feature variance* for G_d. With DA off that reason is gone; what matters now is the error of the map itself.
    - **Suggested:** floor 15 for `predict`, and fill pixels still unpredicted from the county-feature prediction (the county's mean series, always available) rather than the predicted pixels' mean. Floor 12 only with a flag in `cov`. This is **Ale's call**, because it departs from #18.
  - **Full scoring (2026-11-26 morning, on Ale's go).** The queue finished at 01:01 with no failures: 45 county-year series and 75 leave-one-county-out heads. Results are in `gate_f20.json` and `gate_f15.json`. RMSE t/ha (bias), and the share of production misplaced:

    | | n | raw | raw_fill | county features | district | state |
    |---|---|---|---|---|---|---|
    | 2016, floor 20 | 9 | 0.40 (−0.29), 0.8% | 0.34, 0.7% | 0.28 | 0.33, 1.0% | 0.42, 0.9% |
    | 2018, floor 20, 24 counties | 24 | 0.54 (−0.07), 1.8% | **0.47**, 1.6% | 0.51 | 0.93, 3.1% | 0.96, 3.1% |
    | 2018, floor 15, 25 counties | 25 | 0.54 (−0.12), 1.8% | **0.46**, 1.5% | 0.51 | 0.95, 3.3% | 1.01, 3.4% |
    | 2019 (unseen year), floor 20 | 9 | 1.49 (−1.36), 2.1% | – | – | **0.63**, 1.8% | 0.61, 1.7% |
    | 2021 (unseen year), floor 20 | 9 | 0.85 (−0.66), 1.5% | – | – | **0.57**, 1.7% | 0.64, 1.6% |

    On the unseen years the shipped head (county seen, year not) is no better: 1.66 and 0.88. **Level removed per year** (RMSE of demeaned values; "flat" = every county gets the year's mean):

    | year | NASS SD | raw | raw_fill | district | flat |
    |---|---|---|---|---|---|
    | 2016 | 0.30 | 0.27 | 0.23 | 0.33 | 0.30 |
    | 2018 | 0.94 | 0.54 | **0.46** | 0.89 | 0.94 |
    | 2019 | 0.57 | 0.62 | – | 0.62 | 0.57 |
    | 2021 | 0.51 | 0.54 | – | 0.57 | 0.51 |

  - **Reading.**
    - **Seen years: the gate passes across Iowa.** On the 25 counties of 2018 (15 drawn at random statewide), raw halves the fallback error: 0.54 against 0.93–0.96, misplaced share 1.8% against 3.1%. `raw_fill` is best on every seen year. Floor 15 costs nothing at county scale and covers one more county-year (Grundy).
    - **Unseen years: it fails, on level and on pattern.** In 2019 and 2021 the heads run 0.7–1.4 t/ha below NASS. With level removed they are no better than flat (r about 0.1). This is not coverage: 2021 is 88–100% covered. It matches the county-scale leave-one-year-out (within-year R² 0.14). Caveat: 10 central counties, 2 years, and a small NASS spread (SD about 0.5), so there is little pattern to find.
    - **What this means for jdLUC.** "Unseen year" only has to happen for years without NASS county data. NASS publishes county yields for 2019–2023 for most counties. So the fix is to **extend the source table to 2019–2023** (MPC county means; CDL to 2021 on MPC, see Assumptions and risks for 2022–2023). Then a withheld county in 2019–2023 is the seen-year case, which passes. Until then, the QDANN tier should cover only years in the training table (2008–2018 today), with the district fallback kept after.
  - **Decided (Ale, 2026-11-26).**
    - **Pixel floor lowered to 15.** `predict.MIN_OBSERVATIONS = 15`, with unpredicted pixels in the 5′ products filled from the county-feature prediction (`predict.county_inputs`). AMBIGUITIES #28. The DA target keeps 20 (#18).
    - **Extend the source table to 2019–2023, to run later on Sherlock.** Read MPC county means for every Iowa county in 2019–2021 (as `mpc --fit` built `source_mpc_maize.parquet`), join NASS county yields and gridMET, and retrain the shipped head.
      - 2022–2023 need a second CDL source first (see Assumptions and risks).
      - Then re-score `data/gate` on 2019/2021: those years become seen, which is the case that passes.
      - Until then the jdLUC QDANN tier covers 2008–2018 only.
  - **(Done, see above.) Cut short when memory ran short at about 22:25.** Claude Code stopped the gate scoring (floor 10 not scored) and two helper commands. The read queue and the breadth training were outside it and kept running.
    - Still to score once the queue finishes: the 15 random breadth counties for 2018 (`queue.sh`'s `wide`), and the 10 central counties for 2019 and 2021. Those two years are outside the source table, so they test an unseen year: the jdLUC 2019–2023 case.
    - Command: `uv run python data/gate/gate.py score 20` and `score 15`. Rows with years > 2018 also carry `shipped`, the shipped head's prediction.
- **Step 8, Sherlock run ready: source table to 2019–2023 (2026-11-26, laptop prep; not run).**
  - **CDL.** MPC's `usda-cdl` ends 2021-12-31 statewide. 2022+ reads CropScape's state GeoTIFF (AMBIGUITIES #29), the same maize mask as MPC in 2021 (0 pixels differ in 6 counties, 4 in Woodbury).
  - **Labels and weather fetched** (`data/extend/fetch.py`): NASS 451 county-years (88/95/84/97/87), EE gridMET 99 × 5, same definitions as the old files (data-auditor refetch: diff 0).
  - **Truncated MPC assets.** 11 green/NIR assets of 2022 Iowa scenes are ~14 kB (none in 2019–2021). `county_means` now drops a scene whose assets don't open and logs `skipping unreadable scene`.
  - **Landsat 7 drift (AMBIGUITIES #30, Ale's call).** Overpass 16:55 UTC in 2016, about 14:40 in 2023; off WRS-2 from April 2022. Must be chosen before the read. **Decided (Ale): leave it out from 2022**, `L7_LAST=2021`, the scripts' default.
  - **Smoke tests.** Story 2022–2023 read end to end (70/91 dates, 39/66 after the sliver rule, 0.67 GB, 8–13 min a year on the laptop); its 2022 `a1` (2.82) and 2023 `c` (3.70) sit just above Story's 2008–2018 range. `join.py` on synthetic harmonics: 1,526 rows, 2008–2023. `tune --scale 0.01 --name` on that table: completes in 145 s, writes only the named files.
  - **To run:** `sherlock_extend.sbatch` (99 tasks × 5 years) then `sherlock_extend_fit.sbatch` (fit, join, Stage 0 on 16 CPUs). Setup steps are in the sbatch header.
  - **After it:** check per-year SD and means of the harmonics (`join.py` prints them) for a 2022–2023 jump; measure the Landsat 7 / OLI offset on 2019–2021 dates; re-score `data/gate` on 2019/2021 with heads trained on the new table; shipping the new model is Ale's call.
  - **Open, found by the data-auditor, not yet checked by me:** from 2020 NASS pools withheld counties into a state-level "OTHER COUNTIES" row (asd 99), which `export.spread` (district pooling only) would drop for 2020+. Missing label counties lean low-yield (southern Iowa) and the 2020 derecho counties (Tama 0.62 of normal) are label shocks the weather can't explain; flag 2020 in leave-one-year-out.

- **Step 8 results (run 2026-11-26 evening; written up 2026-11-27).** The extension ran: `data/source_mpc_maize_2008_2023_l7_2021.parquet` (1,526 rows), `data/models/qdann_maize_2008_2023_l7_2021.pt` (clean provenance, commit 6228559), `data/tune_maize_2008_2023_l7_2021.json`, and gate heads for the 10 core counties (`GATE_TABLE=2008_2023_l7_2021`). Core-county gate results are kept as `data/gate/gate_f{15,20}_2008_2023_l7_2021_core.json`.
  - **Stage 0 on the 2008–2023 table:** held-out R² 0.899, within-year 0.718, conformal margin 0.312 (shipped 2008–2018: 0.913 / 0.750 / 0.289; different test sets, so not a like-for-like drop). Dropout 0.1 × 1000 epochs chosen again.
  - **Harmonics, no 2022–2023 break.** Every year's mean is within ±2 SD of 2008–2021 for all 7 coefficients. `c` sits higher in 2021–2023 (z 1.2–1.6), in line with the yield trend (2016 is 3.52). The per-year SDs are in range. Within-year corr(c, NASS yield) is 0.69 / 0.74 / 0.78 / 0.69 / 0.62 for 2019–2023, against 0.56–0.86 before. The L7/OLI GCVI offset (#30) is still unmeasured: the gate series don't keep the sensor per date.
  - **Gate, 10 core counties, floor 15, heads now seeing 2019/2021.** RMSE t/ha (bias):

    | year | old heads (year unseen) | raw | raw_fill | county features | district | state |
    |---|---|---|---|---|---|---|
    | 2018 | – | 0.71 (−0.36) | **0.51** | 0.57 | 1.24 | 1.17 |
    | 2019 | 1.49 (−1.36) | 0.83 (−0.43) | 0.71 (−0.30) | 0.63 | **0.62** | 0.62 |
    | 2021 | 0.85 (−0.66) | 0.63 (−0.41) | 0.63 | **0.56** | 0.57 | 0.64 |

    Level removed (demeaned RMSE; flat = NASS SD): 2018 flat 1.12, raw_fill **0.45**; 2019 flat **0.57**, raw_fill 0.64, county features 0.61; 2021 flat 0.51, raw_fill **0.48**, county features 0.55.
  - **Reading (core counties; superseded below).** Seeing the year fixes most of the level (2019 bias −1.36 → −0.30). It doesn't fix the pattern: in 2019 and 2021 the layer is no better than a flat map and doesn't beat the district fallback. Caveat: 10 central counties with a NASS SD of about 0.5, against 1.1 in 2018. Statewide at county scale `c` still tracks yield in 2019 (r 0.69), so the small sample is a likely cause. To be settled by the wider run below.
  - **`OTHER COUNTIES` from 2020 is statewide (asd 99), confirmed and fixed.** Combined rows are per district through 2019 and one statewide `19-99` row from 2020 (101 / 335 / 14 / 269 M bu, 2020–2023). `export.spread` now falls back to the state row when a withheld county's district has none (#31; `tests/test_export.py`).
  - **Widened gate (overnight 2026-11-27, done, no failures).** `data/gate/overnight_ext.sh` read the 15 statewide `wide` counties for 2019/2021 and trained their heads on the 2008–2023 table. `gate_f{15,20}_2008_2023_l7_2021.json` now cover 25 counties; the 10-county results are in `*_core.json`. Floor 15, RMSE t/ha (bias); seeds are the 3 single-seed heads, ens = their mean:

    | year | n | raw_fill (ens) | raw, seeds 0/1/2 | county features | district | state |
    |---|---|---|---|---|---|---|
    | 2018 | 25 | **0.43** (−0.06) | 0.65 / 0.53 / 0.50 | 0.51 | 0.95 | 1.01 |
    | 2019 | 24 | 0.65 (−0.07) | 0.87 / 0.69 / 0.73 | 0.59 | 0.72 | 1.00 |
    | 2021 | 22 | 0.58 (−0.32) | 0.60 / 0.58 / 0.59 | 0.53 | 0.68 | 0.99 |

    Paired county bootstrap, raw_fill − district RMSE, 95% CI: 2018 [−0.73, −0.30]; 2019 [−0.24, +0.11]; 2021 [−0.32, +0.13]. Level removed: 2019 0.65 against flat 0.95 and district 0.68; 2021 0.49 against 0.97 and 0.68. Core and wide counties disagree: 2019 core 0.71 against district 0.62, wide 0.61 against 0.78.
  - **Independent review (scientific-reviewer, 2026-11-27), findings I checked:**
    - **The gate scores a 3-seed mean; the model saved by `tune` is one seed.** Seed 0 alone, 2019 raw: 0.87 against district 0.72. In 2019 the seed spread (0.69–0.87) is wider than the QDANN-vs-district gap, so 2019 is a tie at best. 2021 seeds agree (0.58–0.60). Either ship a seed ensemble or score seed 0 alone.
    - **From 2020 jdLUC's fallback is the state, not the district.** NASS dropped district estimates after 2019 (`jdluc/datasets/usda_nass_quickstats.py:420`). Against the state, QDANN wins clearly in every scored year (0.43–0.65 against 0.99–1.01).
    - **jdLUC's tier rule fixes one tier per county:** COUNTY if any year of 2014–2023 publishes. All 99 Iowa counties publish at least once in that window, so in Iowa the QDANN tier would serve no maize county. Iowa is a proxy for the states where it would (KS, MO, SD; `notes/next_steps.md`).
    - **The scored counties are the published kind.** `baselines()` drops county-years without a NASS row, so withheld counties never enter the gate, and none of the 25 is in low-yield south-central 19-80, which holds 7 of the 32 counties withheld at least once in 2019–2023.
    - Also noted: the gate's `raw_fill` uses the source-table row (EE gridMET), not `predict.county_inputs`; the 2008–2023 tune grid saw the gate counties (near-tied cells, judged too small to move the result); 2019/2021 gate reads and table share one reader; the 45 wide heads are `git_dirty` at b4f776f, but only export/nass/tests were dirty.
  - **Withheld counties against NASS's pooled rows** (`data/gate/withheld.py`, `withheld.json`; the reviewer's suggested test). Withheld county-years have no label, so the 2008–2023 head (seed 0) never saw them. County-mean MPC features (the table's reader) for all 99 counties × 2019–2023 are in `data/mpc_ext_l7_2021/19/gcvi_mpc_maize.parquet`. Each pool's NASS yield is compared with the members' mean prediction, weighted by each county's mean published area:

    | year | pool | counties | NASS pool | QDANN | district | state |
    |---|---|---|---|---|---|---|
    | 2019 | 19-10 | 2 | 12.00 | 12.26 | 12.26 | 12.43 |
    | 2019 | 19-40 | 2 | 13.18 | **13.14** | 13.38 | 12.43 |
    | 2019 | 19-70 | 2 | 11.90 | 12.16 | 12.19 | 12.43 |
    | 2019 | 19-80 | 5 | 9.56 | 10.53 | **10.11** | 12.43 |
    | 2020 | 19-99 | 4 | 11.01 | 10.90 | – | 11.11 |
    | 2021 | 19-99 | 15 | 12.80 | 12.75 | – | 12.80 |
    | 2022 | 19-99 | 2 | 9.43 | **9.87** | – | 12.55 |
    | 2023 | 19-99 | 12 | 12.48 | 12.76 | – | 12.62 |

    QDANN tracks each pool's level in every year, including 2020 (derecho), 2022 and 2023, which the gate never scored. It finds the two low-yield pools that the state misses by about 3 t/ha (19-80 in 2019, the 2022 pool), but it reads them high by 0.4–1.0 t/ha, and it is no better than the district in 2019. On the large statewide pools (2021, 2023) the state is as close or closer. That is expected: a pool of 12–15 counties averages towards the state. A pool mean says nothing about placement *within* the pool; NASS publishes no truth for that.
  - **Reading (2026-11-27, replaces the core-county reading above).**
    - **Against jdLUC's real fallback (state from 2020), QDANN wins** wherever it was scored. The gain is biggest for low-yield withheld counties, which are the ones the tier exists for.
    - **Against the district (2019 only), it's a tie** once the single-seed model is used.
    - **Not shown:** pixel-scale 2020/2022/2023 (Sherlock job below), within-pool placement, Ma's 30 m map for 2019+, the Landsat 7 / OLI offset, KS/MO/SD.
    - **Before shipping, Ale's calls:** (1) ship a 3-seed ensemble rather than seed 0, since the gate only supports the ensemble; (2) whether to ship `qdann_maize_2008_2023_l7_2021.pt` (or its ensemble) at all. **Decided (Ale, 2026-11-27): 3-seed ensemble (#32).** Coverage recheck required before the lab handoff (Stage 3, Lab).
  - **Sherlock job prepared: `sherlock_gate.sbatch`** (not run). 25 gate counties × 2020/2022/2023, Landsat 7 out after 2021 (`read.py --landsat7-last`, new), features only back to the laptop. `gate.py score` now scores 2016–2023 when features exist. Setup is in the sbatch header.
  - **Ran 2026-11-27; scored on the laptop** (`gate_f{15,20}_2008_2023_l7_2021.json`; the 2018/2019/2021-only results are kept as `*_2018_2019_2021.json` and reproduce exactly). The heads are leave-one-county-out on the 2008–2023 table, so each row tests **a new county in a year the model saw**, not a new year. RMSE in t/ha against NASS, floor 15, 3-seed mean (`raw_fill`; the per-seed range is for `raw`):

    | year | n | QDANN | seed range | district | state | misplaced: QDANN / district / state |
    |---|---|---|---|---|---|---|
    | 2020 | 23 | 0.68 (bias +0.43) | 0.58–0.82 | 0.78 | 1.09 | 2.2 / 2.9 / 4.3% |
    | 2022 | 25 | 0.39 | 0.39–0.46 | 0.58 | 0.85 | 1.0 / 1.6 / 2.4% |
    | 2023 | 24 | 0.40 (bias −0.31) | 0.35–0.49 | 0.41 | 0.64 | 0.7 / 1.1 / 1.6% |
    | all 2018–2023 | 143 | 0.53 | | 0.71 | 0.94 | 1.4 / 2.2 / 2.8% |

    - QDANN beats the state (jdLUC's fallback from 2020) clearly in all three years. It beats the district in 2022, ties in 2023, and the 2020 gain is within the seed range. Floor 20 gives the same picture.
    - 2020 reads high by 0.43 at pixel scale; the same heads on county features are +0.10. The derecho is the likely cause, but this hasn't been checked.
    - Not tested: unseen years (the 2008–2018 head's 2019–2023 RMSE is 0.55–1.85), within-county placement (Ma's map), and KS/MO/SD.
