# The model

This file tells how the model works. It also gives each departure from Ma et al. (2024).
A number such as "#24" is an entry in `.claude/AMBIGUITIES.md`. Each entry gives the full
reason for a choice and its measurements. `.claude/SPEC.md` gives the equations of the paper.

## The problem

NASS gives one maize yield for each county and year. We want a yield for each 30 m crop
pixel. In Iowa, no pixel yields are available for training.

Ma et al. use a "scale transfer". A network learns the relation between features and yield
from county means. Then the same network takes the features of one pixel and gives the yield
of that pixel. The features of a county are the means of the features of its crop pixels. Thus
the county inputs and the pixel inputs are the same data at two scales.

## The features

Each sample has 27 features.

| Group | Count | Contents |
|---|---|---|
| Harmonics | 7 | The coefficients `c`, `a1`, `b1`, `a2`, `b2`, `a3`, `b3` of a harmonic fit of order 3 (Eq. 2) to the GCVI series of the calendar year |
| Weather | 20 | The gridMET monthly means of `pr`, `srad`, `tmmn`, `tmmx` and `vpd` for May, June, July and August |

GCVI is the green chlorophyll vegetation index: NIR ÷ green − 1 (Eq. 1). The harmonics give
the shape of the green-up and the senescence of the crop. The weather gives the stress in the
season.

## The network

The QDANN of the paper has three networks and one data filter.

```
                 27 features
                      │
        G_f: feature extractor     6 Linear layers: 27→64→64→64→64→64→32
                      │ 32 features
          ┌───────────┴────────────┐
   G_y: yield head            GRL → G_d: domain discriminator     (off in v1)
   32→64→64→64→3              32→64→64→64→1
          │
   q50, q10, q90

   VAE trained on the pixel features → removes and weights county rows   (off in v1)
```

- **Hidden layers.** BatchNorm, ReLU and dropout come between the hidden layers.
- **G_y** gives the yield. Its loss is Eq. 7: a weighted sum of three pinball losses at
  q = 0.1, 0.5 and 0.9 on one output. At epoch M, Eqs. 8 to 11 change the three weights to
  correct the bias of the model on its training rows. This loss does not give an interval.
- **G_d** tries to find which rows are county rows and which rows are pixel rows. A gradient
  reversal layer (GRL) pushes G_f to remove the information that G_d uses. This is the
  domain-adversarial part (DANN).
- **The VAE** learns the distribution of the pixel features. It removes the county rows that
  it cannot reconstruct. Each row that stays gets the weight 1 ÷ reconstruction error (Eq. 16).

## The v1 model

The v1 model is G_f and G_y only. G_d and the VAE are off. They stay in the code behind
switches in `train.fit`.

We turned them off because they did not help in our tests. Against the 30 m map of Ma et al.,
the full QDANN had a within-county r of 0.77, and G_f with G_y alone had 0.80 (#27). Domain
adaptation also lost accuracy on years that the model did not see. Ma et al. found that each
part adds accuracy (their Fig. 16). We did not reproduce that result. `.claude/FUTURE.md` gives
a possible reason: the change from county to pixel is an aggregation, not the covariate shift
that DANN assumes.

The shipped model has these properties:

- It trains on 1,526 county-years: 99 Iowa counties, 2008 to 2023.
- It has three outputs. q50 is the yield. q10 and q90 give the interval (#23).
- It is an ensemble of three seeds, and it averages each output (#32).
- It is the file `data/models/qdann_maize.pt`. The weights are not in git. Ask Ale for the file.

## Departures from the paper

### Errors in the paper that the code corrects

| # | The paper | The code |
|---|---|---|
| 1 | Eq. 6 has its two branches in the wrong order. | The standard pinball loss. It agrees with the text and Fig. 6 of the paper. A test guards it. |
| 10 | Eq. 3 is `L_y − λ·L_d`. | `L_y + L_d`. The GRL changes the sign for G_f only, so G_d continues to learn. |
| 11 | Eq. 16 is a sum with no 1/N. | A weighted mean, so λ = 1 keeps the two losses in balance. |
| 8 | Section 2.2 names a QA band of Collection 1, but it also says Collection 2. | Collection 2 Level 2, with its scale factor and its QA bits. |

### Departures in the v1 model and maps

| # | The paper | The code | Reason |
|---|---|---|---|
| none | G_d and the VAE are on. | G_d and the VAE are off. | See "The v1 model". |
| 24 | Dropout 0.5, 400 epochs, M = 200. | Dropout 0.1, 1000 epochs, M = 500. | Iowa has about 1,500 county rows. The paper had about 6,000. At dropout 0.5 the head underfit: inner R² 0.55 against 0.88. An inner split of the training counties chose the values. |
| 17 | The label is not scaled. | The yield is standardized on the training counties before the loss. | Without this step, the pinball loss trains too slowly. The fitted function does not change. |
| 23 | One output and no interval. | Two more outputs, q10 and q90, and a conformal margin of 0.28 t/ha on each side. | The lab wants a low value and a high value. The margin is calibrated on county yields only (#26). |
| 32 | One network. | The mean of three seeds. | The noise from the seed is large. The ensemble has a lower RMSE than each seed in each fold. |
| 27 | One Earth Engine recipe for all the features. | Microsoft Planetary Computer (MPC) for the county, target and pixel harmonics. | The county table from Earth Engine and the pixels from MPC did not agree (r 0.67 to 0.93). A model trained on one and applied to the other gave a map that was too flat. |
| 28 | No rule for a pixel with few clear dates. | A pixel needs 15 clear Landsat dates. A pixel with fewer dates gets the prediction for the mean series of its county. | Under 15 dates the pattern against Ma's map becomes bad quickly (r = 0.27 at 7 to 10 dates). |
| 30 | Landsat 5, 7 and 8, all scenes. | No Landsat 7 after 2021. | The orbit of Landsat 7 drifted, so its scenes moved to the early morning. Ale made this decision. |
| 29 | CDL from Earth Engine. | CDL from MPC to 2021, then from CropScape. | MPC has no CDL after 2021. The two sources agree in 2021. |
| 25 | Pixel weather from Earth Engine. | Pixel weather from the gridMET netCDF files. | This removes the Earth Engine quota from the pixel step. County means from the two sources agree at r ≥ 0.9993. |
| 34 | Raw pixel predictions only. | Also an anchored variant: the mean pixel yield of each county equals the NASS yield. | jdLUC and the lab need NASS totals. The model gives only the pattern in the county. |
| 7 | The target samples are Corteva field yields. | The target samples are CDL maize pixels. | The Corteva data are not public. This applies only when G_d is on. |
| 22 | SCYM is a baseline. | No SCYM baseline. | SCYM is a raster product, not a model that we can train. |

### Choices where the paper gives no data

| # | Choice |
|---|---|
| 2 | Adam, learning rate 1e-3, batch size 256, the PyTorch default initialization. |
| 3 | λ = 1 for all epochs, as in the paper. No ramp. |
| 4 | The features are standardized on the training counties only. |
| 6 | One BatchNorm for a mixed batch of county rows and pixel rows. |
| 9, 12 | "A depth of ten" counts Linear layers. A ReLU follows the 32-wide output of G_f. |
| 13 | A county-year with a suppressed NASS value is dropped. Yield = production ÷ harvested area. |
| 14 | The mean green and the mean NIR of a county and date come first. GCVI comes after them. This is the order of the paper. |
| 15 | CDL single-crop codes only (maize = 1). |
| 16 | Precipitation is the monthly mean of the daily totals, as the paper writes. |
| 20 | A county-date is dropped if less than 5% of its crop pixels are clear. |
| 5, 18, 19, 21 | VAE and target settings. They apply only when the VAE or G_d is on. |
| 33 | No irrigation feature. This is not important in Iowa. It is an open question for Kansas. |
