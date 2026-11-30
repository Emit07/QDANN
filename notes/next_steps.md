# Next steps: fixing the model, and a county yield dataset for jdluc

Written 2026-11-23 from a full run of every model (seeds 0-4) plus two diagnostics.
Nothing below is implemented yet.

## What the runs found

Held-out-county R2, Iowa maize, mean over seeds 0-4 unless noted.
Every number here predates the 2026-11-24 speedup. It changed dropout's random draws, and the
thread count alone moved one seed by 0.11, so re-baseline on the current code before any
comparison: a shift under ~0.05 in a 5-seed mean is noise.

| model | R2 |
|---|---|
| random forest | 0.881 |
| ridge | 0.846 |
| QDANN head, source only | 0.640 (matches `county_holdout_scores.md`) |
| same, after the 2026-11-24 speedup (mask dropout, 1 thread) | 0.592 (seeds 0.632 0.642 0.614 0.500 0.575) |
| plain DNN | 0.558 |
| per-year mean | 0.468 |
| `--target`: source only / QDANN | 0.686 / 0.558 |
| ablation: full model / no VAE / no adversarial / no quantile | -0.157 / 0.558 / 0.003 / -0.258 |
| synth: source only / QDANN | -0.578 / 0.691 (matches notes) |

**The neural head underfits.** Train R2 is roughly equal to held-out R2 (0.55-0.75), so it never fits its own
training rows. Seeds 0-2, one change at a time:

| change | train R2 | held-out R2 |
|---|---|---|
| none (dropout 0.5, 1000 epochs) | 0.66 | 0.64 |
| 5000 epochs | 0.91 | 0.86 |
| lr 1e-2 | 0.91 | 0.86 |
| dropout 0.1 | 0.98 | 0.89 |
| dropout 0 | 1.00 | 0.89 |
| MSE DNN, dropout 0 | 1.00 | 0.89 |
| random forest, same seeds | - | 0.88 |

Two causes. Dropout 0.5 across 8 hidden layers (paper_specified, but the paper had ~6000 county rows
vs our ~860). And only ~4000 steps: 4 batches per epoch x 1000. The settings were picked on the
scoring folds, so choose the final one on an inner validation split.

**The VAE filter breaks the full model because of a protocol mismatch, not a bug in `vae.py`.**
The target table is the 89-pixel, 3-county, 2018-only check. The VAE learns 2018 and, on every seed,
keeps ~470 of 860 rows. It drops all of 2011-2013 (the 2012 drought included) and skews the kept
yields high (11.5 vs 10.9 t/ha). The 1/L_i weights then leave an effective n of 100-146: the top
10 rows carry ~20% of the weight. `train.evaluate` then scores on all years. The paper avoids this
by fitting one model per mapping year, with the VAE on that year's pixels.

**Paper comparison.** Not like-for-like. The paper scores against ~1M yield-monitor field-years,
across 9 states, with R2 taken within each year. Maize QDANN: 0.39 at field level, 0.78 aggregated
to counties. Its baselines: RF ~ DNN 0.34, ridge 0.29. Its ablation: removing the quantile loss
costs -0.09, UDA -0.04, the VAE -0.05. Our pooled-year R2 is inflated by between-year variance;
the margin over the per-year mean is the fairer number.

## What jdluc needs

From `~/Documents/jdluc` (`jdluc/trace.py`, `docs/further_research.md`):

- **Schema:** `train.jdluc_yields`, already accepted by `data/jdluc_handoff.py` for 3 counties.
- **Window:** `usda_nass_quickstats.YIELD_YEARS` = 2014-2023. We have 2008-2018.
- **One tier per (county, crop) across the window:** `derive_jurisdictional_production_kg` asserts
  this. A county cannot mix NASS years and QDANN years.
- **Purpose:** fill the counties NASS withholds into `OTHER (COMBINED) COUNTIES`, 10-14% of
  national production. Iowa keeps >92% of its corn area on own-county yields, so an Iowa-only set
  adds little. The value is in KS corn (29.8% withheld), MO corn (25.4%) and SD wheat (28.8%).

## Steps

1. **Fix the head.** Lower the dropout (0.1) or train longer, chosen on an inner validation split.
   Record the decision as a departure in AMBIGUITIES.md, since dropout 0.5 is paper_specified.
   Re-run the baselines, `county_holdout_scores.md` and the DNN baseline with it.
2. **Build the full Iowa target.** The reads are already on disk (`data/mpc/19/<fips>`, 99 counties x
   2008-2018, source and target). Run `python -m qdann.mpc --crop maize --fit data/mpc/19`, then
   `target --join`. This replaces the 89-row `data/target_maize.parquet` with ~54k pixel-years.
   Also train on the MPC source table rather than the GEE one (AMBIGUITIES #20).
3. **One model per year.** For each year Y, use year Y's pixels as the target and fit the VAE on
   them, as in the paper. Re-run `--target` and the Fig. 16 ablation under this protocol.
4. **Gate against jdluc's fallback.** On held-out counties, compare the RMSE of the QDANN pixel
   mean vs NASS with the RMSE of what jdluc uses today for a withheld county: the ag-district
   yield, or the state yield after 2019. Ship only if QDANN beats it.
5. **Extend coverage.** Add 2019-2023, and the withholding-heavy states (KS, MO, SD; soybean and
   wheat later). The pixel read is a Sherlock job (`sherlock.sbatch --years`). Target points
   currently come from Earth Engine sampling (`gridmet_target_maize.parquet`), so new years and
   states need that sampling or a non-EE replacement. They also need gridMET and NASS labels.
6. **Production output.** `train --jdluc` writes only held-out counties. For production, train on
   every labelled county and write predictions for the withheld ones, one tier for the whole window.
7. **jdluc side** (in jdluc's public repo, reviewed separately): add a QDANN tier to
   `usda_nass_quickstats.iter_county_yields`, between COUNTY and AGRICULTURAL DISTRICT.

## Uncertainty: planned, not available

The lab explorer (`docs/yield_layer_plan.md` in gridded-land-sector-emissions) asks for per-cell
uncertainty so low-confidence cells can fall back to SPAM. **QDANN has no intervals today.** The
yield head has one output (`model.py:86`). Eq. 7's three pinball losses are the paper's
bias-correction device (Eqs. 8-11 reweight q0.1/q0.9 on one output), not separate q10/q90 outputs.
When answering the lab, say uncertainty is **planned, not available**.

The plan (Stage 0 of `~/.claude/plans/fuzzy-honking-clover.md`):
- add two auxiliary q10/q90 outputs, with output 0 keeping Eq. 7;
- calibrate them with conformalized quantile regression on held-out counties.

The resulting intervals are calibrated for county-scale error only. Pixel-level coverage cannot be
checked.
