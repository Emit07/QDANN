# The model and the data

This file tells how the model works, which data it uses, and what it gives. It ends with the
next steps. `docs/departures.md` gives each departure from Ma et al. (2024) and each assumption.
A number such as "#24" is an entry in `.claude/AMBIGUITIES.md`, which gives the full reason and
the measurements.

## The idea

NASS gives one maize yield for each county and year. We want a yield for each 30 m crop
pixel. In Iowa, no pixel yields are available for training.

Ma et al. use a "scale transfer". A network learns the relation between features and yield
from county means. Then the same network takes the features of one pixel and gives the yield
of that pixel. The features of a county are the means of the features of its crop pixels. Thus
the county inputs and the pixel inputs are the same data at two scales.

## The data

| Data | Source | Contents | Use |
|---|---|---|---|
| NASS county statistics | NASS Quick Stats | AREA HARVESTED and PRODUCTION of grain maize for each county and year | The labels: yield = production ÷ area, in t/ha. Also the totals for the anchored outputs. |
| Landsat Collection 2 Level 2 | Microsoft Planetary Computer (MPC) | Green and NIR reflectance and the `QA_PIXEL` cloud mask of Landsat 5, 7, 8 and 9 | The 7 GCVI harmonics |
| Cropland Data Layer (CDL) | MPC to 2021, CropScape from 2022 | The 30 m maize class (code 1) | The crop mask |
| gridMET | Earth Engine for county means. The Climatology Lab netCDF files for pixels. | `pr`, `srad`, `tmmn`, `tmmx` and `vpd` | The 20 weather features |
| TIGER 2018 | US Census Bureau | County outlines | The grid of each county |
| Ma et al. 30 m map | Earth Engine (`projects/sat-io/open-datasets/lobell-lab/VAE_QDANN_YIELD_MAP`) | Band `b1`, maize yield in kg/ha | Evaluation only |

The training data are all US public domain data. The terms of gridMET need a check. The map of
Ma et al. has the licence CC-BY-NC-SA. We use it only for comparison, so the outputs do not
get its licence. SCYM is a second comparison, with a lower priority than Ma's map.

The Iowa source table has one row for each county-year with a NASS label: 1,526 rows for 99
counties from 2008 to 2023. NASS suppresses the other 58 county-years.

## The pipeline

```
NASS ───────────────────────────── labels ─────────────────────┐
Landsat + CDL → county mean series → Eq. 2 → 7 harmonics ──────┼→ source table → tune → model
gridMET (Earth Engine) → county monthly means → 20 weather ────┘
                                                                          │
Landsat + CDL → series of each maize pixel → Eq. 2 ──┐                    ▼
gridMET netCDF → cell that holds the pixel ──────────┴→ 27 features → predict → 30 m maps
                                                                          │
                                               NASS totals → 5′ frames and anchored maps
```

| Step | Module | What it does |
|---|---|---|
| County series | `mpc` | For each county and Landsat date, it takes the mean green and the mean NIR of the clear CDL maize pixels. |
| Harmonics | `harmonics` | It fits Eq. 2 to the GCVI series of each county-year. |
| Source table | `weather.join` | It joins the labels, the harmonics and the weather. |
| Training | `tune` | It chooses the settings, scores the model and saves it. |
| Prediction | `predict` | It reads each maize pixel, makes its 27 features and applies the model. |
| Aggregation | `predict`, `export` | It puts the pixels on the lab's 5′ frame and anchors them to NASS. |

## The features

Each sample has 27 features.

| Group | Count | Contents |
|---|---|---|
| Harmonics | 7 | The coefficients `c`, `a1`, `b1`, `a2`, `b2`, `a3`, `b3` of Eq. 2 |
| Weather | 20 | The monthly means of `pr`, `srad`, `tmmn`, `tmmx` and `vpd` for May, June, July and August |

GCVI is the green chlorophyll vegetation index: NIR ÷ green − 1 (Eq. 1). It increases with
the green leaf area of the crop. Eq. 2 is a harmonic regression of order 3 over the calendar
year:

```
GCVI(t) = c + Σ (k = 1 to 3) [ ak·cos(2π·w·k·t) + bk·sin(2π·w·k·t) ],   w = 1.5
```

Here t is the fraction of the year, from 0 to 1. The value w = 1.5 comes from Deines et al.
(2021), as in the paper. `c` is the mean greenness. The other six coefficients give
the shape of the season: the time and the height of the peak, and the speed of the green-up and
the senescence. The fit makes 7 fixed numbers from a series of clear dates that is different
for each pixel. The weather gives the heat, the water and the light in the season.

For a county, the code takes the means of green and NIR first, and it calculates GCVI after.
For a pixel, it uses the values of the pixel. The two use the same Landsat reader and the same
cloud mask, so the two scales stay comparable (#27).

## The network

The model is a feed-forward network with two parts:

```
27 standardized features
        │
G_f: feature extractor     Linear 27→64, then 4 hidden layers of 64, then Linear 64→32, ReLU
        │ 32 features
G_y: yield head            Linear 32→64, 2 hidden layers of 64, then Linear 64→3
        │
   q50   q10   q90         (standardized yield, then converted back to t/ha)
```

- **G_f** changes the 27 inputs into 32 learned features.
- **G_y** changes the 32 features into three outputs. q50 is the yield estimate. q10 and q90
  are the low and the high estimate.
- **Between the hidden layers** there is BatchNorm, then ReLU, then dropout of 0.1.
- **Size.** The network has about 50,000 parameters. It runs on a CPU.

The paper has two more parts for domain adaptation: a domain discriminator G_d and a VAE
filter. They are in the code, but they are off. "The parts of the paper that are off" tells
why.

## The loss

The yield loss uses the pinball loss. For a quantile q, the pinball loss of an error is:

- q × error if the model gives a value that is too low;
- (1 − q) × error if the model gives a value that is too high.

At q = 0.5 the two costs are equal. At q = 0.1 a high value costs 9 times more than a low
value, so the output moves down.

**q50 (Eq. 7).** The q50 output trains on a weighted sum of three pinball losses:
w0.1 × L(q = 0.1) + w0.5 × L(q = 0.5) + w0.9 × L(q = 0.9). All the weights start at 1.

**The weight update (Eqs. 8 to 11).** At epoch 500 the code finds the fraction of training
rows where the model is too high (r_o) and too low (r_u). It then sets:

```
w0.1 = 2·exp(r_o²) / (exp(r_o²) + exp(r_u²))      w0.5 = 1      w0.9 = 2·exp(r_u²) / (exp(r_o²) + exp(r_u²))
```

If the model is too high on more rows, w0.1 increases, and the loss pushes q50 down. Thus the
update corrects a bias of the model. It does not give an interval.

**q10 and q90.** These two outputs train on one pinball loss each, at q = 0.1 and q = 0.9.
Their losses are added to the q50 loss.

## Training

1. The features are standardized on the mean and the standard deviation of the training
   counties.
2. The yield is also standardized. The outputs are converted back to t/ha after the model.
3. The optimizer is Adam, with a learning rate of 1e-3 and batches of 256 county-years.
4. The training runs for 1,000 epochs. The weight update occurs at epoch 500.

`tune` chooses the dropout and the epochs on an inner split of the training counties. It
then scores the model on 5 outer folds. Each fold holds out 20% of the counties, with all their
years. Held-out counties never go into the training, the scalers or the choice of settings.

The shipped model trains on all 1,526 rows three times, with the seeds 0, 1 and 2. At
prediction, it averages the three heads for each output. The file is
`data/models/qdann_maize.pt`. It is not in git. Download it from the
[v1.0.0 release](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.0.0).

## The interval

The raw q10 and q90 cover the true county yield in only about 56% of the held-out cases, not
80%. A conformal step corrects this. On half of the held-out counties, the code finds the
margin that makes the interval cover 80% of the county yields. It then does a check of the
coverage on the other half. The shipped margin is 0.28 t/ha on each side, and the coverage is
83%.

The interval of a pixel is [min(q10, q50) − margin, max(q90, q50) + margin]. The margin is
calibrated on county means. A pixel has a larger error than a county mean, so at a pixel the
interval is a lower bound on the uncertainty, not an 80% interval.

## Prediction

1. The code reads the Landsat series of each CDL maize pixel in the county.
2. It fits Eq. 2 to each pixel that has 15 or more clear dates.
3. Each pixel takes the weather of the gridMET cell that holds its centre.
4. The model gives q50, q10 and q90 for each pixel.
5. A pixel with fewer than 15 clear dates gets the "county fill". The fill is the prediction
   for the mean series of the county.

The raw map is these predictions. The anchored map multiplies each pixel by one factor for each
NASS unit. The factor makes the mean pixel yield of the unit equal to the NASS yield. Thus the
county levels come from NASS, and the model gives only the pattern in each county. Where NASS
withholds some counties and gives one total for the group, the group shares one factor.

## The parts of the paper that are off

The paper uses two more parts to help the transfer from counties to pixels.

- **G_d, the domain discriminator.** It takes the 32 features of G_f and tries to find which
  rows are county rows and which rows are pixel rows. A gradient reversal layer pushes G_f to
  remove the information that G_d uses. The goal is features that are the same at the two
  scales.
- **The VAE filter.** A variational autoencoder learns the distribution of the pixel features.
  It removes the county rows that it cannot reconstruct. Each row that stays gets the weight
  1 ÷ reconstruction error in the yield loss.

These parts did not help in our tests. Against the map of Ma et al., the full model had a
within-county r of 0.77, and the model without them had 0.80 (#27). The full model also lost
accuracy on years that it did not see. Ma et al. found that each part adds accuracy (their
Fig. 16), but we did not reproduce that result. `.claude/FUTURE.md` gives a possible reason:
the change from county to pixel is an aggregation, not the covariate shift that DANN assumes.

## The outputs

The per-year files are on the lab's global 5′ frame (2160 × 4320, EPSG:4326, float32). Use
`griddedlm.io.read_grid` to read them. All cells outside Iowa are zero.

| File | Units | Contents |
|---|---|---|
| `qdann-anchored_<year>_P_MAIZ.tif` | t | **Use this file.** The NASS production of each county, put on its pixels in proportion to the predicted yield. It sums to NASS for each county and for each NASS group of withheld counties. |
| `qdann-raw_<year>_P_MAIZ.tif` | t | Harvested area × predicted yield, with no anchor to NASS. Use it only for comparison. |
| `qdann_<year>_H_MAIZ.tif` | ha | The NASS harvested area of each county, put on the CDL maize pixels of that year |
| `qdann_<year>_cov_MAIZ.tif` | 0 to 1 | The fraction of the CDL maize pixels in the cell that have NASS statistics. It does not show the quality of the prediction. |
| `qdann_<year>_Ylo_MAIZ.tif`, `qdann_<year>_Yhi_MAIZ.tif` | t/ha | The mean low and high yield of the pixels in the cell, on the level of the raw model. A lower bound on the uncertainty. |

There are also outputs for each county-year, in the folder `<fips>/`:

| File | Contents |
|---|---|
| `qdann_maize_<year>.tif` | 30 m, bands q50, lo and hi, in t/ha. NaN for a pixel under the 15-date floor. |
| `qdann-anchored_maize_<year>.tif` | 30 m. Band 1 is the anchored yield in t/ha. Band 2 is 1 for an own prediction and 0 for the county fill. No low and high bands. |
| `predict_maize_<year>.json` | The mean prediction against NASS, the predicted share, the model sha256 and the run statistics |
| `features_maize_<year>.npz` | The 27 features of each pixel, so that other weights can run without a new read |

The county table `qdann_yields_maize_v1.parquet` has 99 counties × 16 years in the format of
jdLUC (`yield_kg_per_ha`, `yield_tier`). Each value is the mean predicted yield over the maize
pixels of the county. **jdLUC must use NASS where NASS gives a value.** Use QDANN only for the
county-years that NASS withholds.

## Next steps

Ale set this order on 2026-11-28.

1. **Close v1.** The licence is provisional (2026-12-01): MIT for the code, CC BY 4.0 for the
   data products. The PI must confirm it. Ale must choose the citation and the timeline. Ale must also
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
