# Data, outputs and v1

This file tells which data go into the model, and how. It also gives the outputs, the v1
results, the limits of v1 and the next steps. A number such as "#28" is an entry in
`.claude/AMBIGUITIES.md`.

## The inputs

| Data | Source | Contents | Use |
|---|---|---|---|
| NASS county statistics | NASS Quick Stats | AREA HARVESTED and PRODUCTION of grain maize for each county and year | The labels: yield = production ÷ area, in t/ha. Also the totals for the anchored outputs. |
| Landsat Collection 2 Level 2 | Microsoft Planetary Computer (MPC) | Green and NIR reflectance and the `QA_PIXEL` cloud mask of Landsat 5, 7, 8 and 9 | The 7 GCVI harmonics |
| Cropland Data Layer (CDL) | MPC to 2021, CropScape from 2022 (#29) | The 30 m maize class (code 1) | The crop mask |
| gridMET | Earth Engine for county means. The Climatology Lab netCDF files for pixels (#25). | `pr`, `srad`, `tmmn`, `tmmx` and `vpd` | The 20 weather features |
| TIGER 2018 | US Census Bureau | County outlines | The grid of each county |
| Ma et al. 30 m map | Earth Engine (`projects/sat-io/open-datasets/lobell-lab/VAE_QDANN_YIELD_MAP`) | Band `b1`, maize yield in kg/ha | Evaluation only |

The training data are all US public domain data. The terms of gridMET need a check. The map of
Ma et al. has the licence CC-BY-NC-SA. We use it only for comparison, so the outputs do not
get its licence. SCYM is a second comparison. It has a lower priority than Ma's map.

## How the data go through the pipeline

```
NASS ───────────────────────────── labels ─────────────────────┐
Landsat + CDL → county mean series → Eq. 2 → 7 harmonics ──────┼→ source table → tune → model
gridMET (Earth Engine) → county monthly means → 20 weather ────┘   1,526 rows
                                                                          │
Landsat + CDL → series of each maize pixel → Eq. 2 ──┐                    ▼
gridMET netCDF → cell that holds the pixel ──────────┴→ 27 features → predict → 30 m maps
                                                                          │
                                               NASS totals → 5′ frames and anchored maps
```

1. **County series** (`mpc`). For each county and Landsat date, the code takes the mean green
   and the mean NIR of the clear CDL maize pixels. It drops a date if less than 5% of the
   crop pixels are clear (#20).
2. **Harmonics** (`harmonics`). The code calculates GCVI for each date. A harmonic fit of
   order 3 over the calendar year gives 7 coefficients (Eq. 2).
3. **Source table** (`weather.join`). The table has one row for each county-year that has a
   NASS label. NASS suppresses 58 of the 1,584 Iowa county-years, so the table has 1,526 rows.
4. **Training** (`tune`). This step chooses dropout and epochs, scores the model and saves it.
5. **Prediction** (`predict`). The same Eq. 2 fit runs on the series of each maize pixel. A
   pixel takes the weather of the gridMET cell that holds its centre.
6. **Aggregation** (`predict`, `export`). The pixels go into the 5′ cells of the lab's frame.
   The anchored variant scales the yield so that each county total equals the NASS total.

**Rule for the scores.** Held-out counties and years never go into the training, the
scalers or the choice of settings. `tune` chooses the settings on an inner split of the
training counties. It gives the scores on the outer held-out counties: 5 folds, with 20% of
the counties in each.

## The outputs

The per-year files are on the lab's global 5′ frame (2160 × 4320, EPSG:4326, float32). Use
`griddedlm.io.read_grid` to read them. All cells outside Iowa are zero.

| File | Units | Contents |
|---|---|---|
| `qdann-anchored_<year>_P_MAIZ.tif` | t | **Use this file.** The NASS production of each county, put on its pixels in proportion to the predicted yield. It sums to NASS for each county, and for each NASS pool of withheld counties (#31). |
| `qdann-raw_<year>_P_MAIZ.tif` | t | Harvested area × predicted yield, with no anchor to NASS. Use it only for comparison. |
| `qdann_<year>_H_MAIZ.tif` | ha | The NASS harvested area of each county, put on the CDL maize pixels of that year |
| `qdann_<year>_cov_MAIZ.tif` | 0 to 1 | The fraction of the CDL maize pixels in the cell that have NASS statistics. It is 1 in all Iowa cells. It does not show the quality of the prediction. |
| `qdann_<year>_Ylo_MAIZ.tif`, `qdann_<year>_Yhi_MAIZ.tif` | t/ha | The mean low and high yield of the pixels in the cell, on the level of the raw model |

There are also outputs for each county-year, in the folder `<fips>/`:

| File | Contents |
|---|---|
| `qdann_maize_<year>.tif` | 30 m, bands q50, lo and hi, in t/ha. NaN for a pixel under the 15-date floor. |
| `qdann-anchored_maize_<year>.tif` | 30 m. Band 1 is the yield times one factor for each NASS unit, so the mean of the unit equals NASS (#34). Band 2 is 1 for an own prediction and 0 for the county fill. No low and high bands. |
| `predict_maize_<year>.json` | The mean prediction against NASS, the predicted share, the model sha256 and the run statistics |
| `features_maize_<year>.npz` | The 27 features of each pixel, so that other weights can run without a new read |

The county table `qdann_yields_maize_v1.parquet` has 99 counties × 16 years in the format of
jdLUC (`yield_kg_per_ha`, `yield_tier`). Each value is the mean predicted yield over the maize
pixels of the county. **jdLUC must use NASS where NASS gives a value.** Use QDANN only for the
county-years that NASS withholds.

## v1: Iowa maize, 2008 to 2023

v1 has all 99 Iowa counties for each year from 2008 to 2023: 1,584 county-years. The run was
on Sherlock and finished on 2026-11-29. There were no failures. The 5′ frames, the jsons and the
NASS totals are in `data/predict_v1/`. The 30 m maps (11 GB) are on `$SCRATCH` only.

| Check | Result | Meaning |
|---|---|---|
| Anchored P and H against NASS | Equal in each year, pools included | The county level is the NASS level. |
| Raw yield against the NASS state yield | −0.19 to +0.35 t/ha, in sample | The raw model has a small bias in some years. |
| Held-out counties, county inputs (5 folds) | R² 0.91, within-year R² 0.74, RMSE 0.54 t/ha | The per-year mean gets R² 0.48. A random forest gets R² 0.88 and RMSE 0.63 t/ha. |
| Held-out counties, pixel inputs (25 counties, 2018 to 2023) | RMSE 0.53 t/ha over 143 county-years | The district average gets 0.71 and the state average gets 0.94. This was the gate for v1. |
| Held-out years, one head (leave one year out) | Within-year R² 0.08 | **The model does not predict well the county pattern of a year that it did not see.** |
| Within-county pattern against Ma et al. | r = 0.82 at 30 m (2016: 0.80, 2018: 0.85). r = 0.93 on 300 m blocks. SD ratio 0.88. 10 counties, 10.8 M pixels. | This is agreement between two similar models. It is not accuracy, because Iowa has no pixel truth. |
| Interval coverage, county yields | 83% for a nominal 80% (folds 80% to 89%) | This applies to county means only. |
| Pixels with an own prediction | 81% of all pixels. 2012: 29%. 2019: 64%. 2023: 99%. | The other pixels get the county fill. |

Each held-out county test uses a year that the model saw. Thus the scores show the transfer
to a new county, not to a new year.

### Limits of v1

- **Uncertainty.** Ylo and Yhi use the county margin of 0.28 t/ha. At the scale of a cell they
  are a lower bound on the uncertainty, not a calibrated 80% interval. They are on the level
  of the raw model, so their centre is not the anchored yield. The 30 m anchored maps have no
  bounds, because the uncertainty in the county is not measured.
- **Few clear dates.** A pixel with fewer than 15 clear dates gets the county prediction. In a
  county with a low predicted share, the map shows flat blocks of county size. The share for
  each county-year is `predicted_share` in its json.
- **2012.** Only Landsat 7 was available, and its scan-line gaps keep most pixels under the
  floor. Use 2012 at the county level only.
- **Comparisons across years.** Do not compare one cell across years. A change can come from
  the predicted share or from the sensors (Landsat 7 in or out, #30), not from the yield.
- **The raw level.** The raw model reads 0.1 to 0.35 t/ha above NASS in 2008 to 2013 and in
  2020. The anchored variant removes this error.
- **Area at 30 m.** A pixel is 0.09 ha of CDL maize, but the NASS area is 0.94 to 1.07 times
  the CDL area. Thus pixel yield × 0.09 ha does not sum to the NASS production. Take totals
  from NASS or from the 5′ grids.
- **Scope.** Iowa only, maize only.

## Next steps

Ale set this order on 2026-11-28.

1. **Close v1.** Ale must choose the licence, the citation and the timeline. Ale must also
   decide if v1 ships a grid of the predicted share, because `cov` is 1 in all Iowa cells.
2. **Make the read faster.** MPC reads are slow because each read needs many round trips: 170
   to 790 s for a county-year. Earth Engine did the same pixel fit in 12 s. A move to Earth
   Engine changes the reader, so the source, target and pixel features must all move (#27),
   and the result needs a new check against Ma's map. Ale must make this decision.
3. **Brazil soy.** Landsat alone gives too few clear dates (a median of 7 to 8). Landsat with
   Sentinel-2 gives a median of 17 to 18. Thus Brazil needs a new reader that uses the two
   sensors, and it starts with the 2017–18 season. It also needs IBGE PAM labels (SIDRA 1612)
   and a soy mask.
4. **US soy and winter wheat.** For wheat, do a check of the double-crop CDL codes first (#15).
5. **Maize in Kansas, Missouri and South Dakota.** The source table exists. NASS withholds
   25% to 30% of the maize production in Kansas and Missouri, so jdLUC gets the most value
   here. Irrigation is not in the features, and in western Kansas this can be a large error
   (#33). jdLUC also needs a QDANN tier between COUNTY and AGRICULTURAL DISTRICT.
6. **Research.** Do a test of the domain adaptation again, with the aggregation view in
   `.claude/FUTURE.md`. Measure the GCVI offset between Landsat 7 and Landsat 8 and 9 (#30).
