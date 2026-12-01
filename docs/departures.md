# Departures and assumptions

This file gives each place where the code is different from Ma et al. (2024), and each
assumption where the paper gives no data. `docs/model.md` tells how the model works. A number
such as "#24" is an entry in `.claude/AMBIGUITIES.md`, which gives the full reason and the
measurements.

## Errors in the paper that the code corrects

| # | The paper | The code |
|---|---|---|
| 1 | Eq. 6 has its two branches in the wrong order. | The standard pinball loss. It agrees with the text and Fig. 6 of the paper. A test guards it. |
| 10 | Eq. 3 is `L_y − λ·L_d`. | `L_y + L_d`. The gradient reversal layer changes the sign for G_f only, so G_d continues to learn. |
| 11 | Eq. 16 is a sum with no 1/N. | A weighted mean, so λ = 1 keeps the two losses in balance. |
| 8 | Section 2.2 names a QA band of Collection 1, but it also says Collection 2. | Collection 2 Level 2, with its scale factor and its QA bits. |

## Departures

| # | The paper | The code | Reason |
|---|---|---|---|
| none | G_d and the VAE are on. | G_d and the VAE are off. | They did not help in our tests. See "The parts of the paper that are off" in `docs/model.md`. |
| 24 | Dropout 0.5, 400 epochs, weight update at epoch 200. | Dropout 0.1, 1000 epochs, weight update at epoch 500. | Iowa has about 1,500 county rows. The paper had about 6,000. At dropout 0.5 the head underfit: inner R² 0.55 against 0.88. An inner split of the training counties chose the values. |
| 17 | The label is not scaled. | The yield is standardized on the training counties before the loss. | Without this step, the pinball loss trains too slowly. The fitted function does not change. |
| 23 | One output and no interval. | Two more outputs, q10 and q90, and a conformal margin of 0.28 t/ha on each side. | The lab wants a low value and a high value. The margin is calibrated on county yields only (#26). |
| 32 | One network. | The mean of three seeds. | The noise from the seed is large. The ensemble has a lower RMSE than each seed in each fold. |
| 27 | One Earth Engine recipe for all the features. | MPC for the county, target and pixel harmonics. | The county table from Earth Engine and the pixels from MPC did not agree (r 0.67 to 0.93). A model trained on one and applied to the other gave a map that was too flat. |
| 28 | No rule for a pixel with few clear dates. | A pixel needs 15 clear Landsat dates. A pixel with fewer dates gets the prediction for the mean series of its county. | Under 15 dates the pattern against Ma's map becomes bad quickly (r = 0.27 at 7 to 10 dates). |
| 30 | Landsat 5, 7 and 8, all scenes. | No Landsat 7 after 2021. | The orbit of Landsat 7 drifted, so its scenes moved to the early morning. Ale made this decision. |
| 29 | CDL from Earth Engine. | CDL from MPC to 2021, then from CropScape. | MPC has no CDL after 2021. The two sources agree in 2021. |
| 25 | Pixel weather from Earth Engine. | Pixel weather from the gridMET netCDF files. | This removes the Earth Engine quota from the pixel step. County means from the two sources agree at r ≥ 0.9993. |
| 34 | Raw pixel predictions only. | Also an anchored variant: the mean pixel yield of each NASS unit equals the NASS yield. | jdLUC and the lab need NASS totals. The model gives only the pattern in the county. |
| 31 | Not in the paper. | From 2020, a withheld county joins the statewide NASS group if its district has no group. | From 2020, NASS gives one statewide total for the withheld counties of Iowa, not one for each district. |
| 7 | The target samples are Corteva field yields. | The target samples are CDL maize pixels. | The Corteva data are not public. This applies only when G_d is on. |
| 22 | SCYM is a baseline. | No SCYM baseline. | SCYM is a raster product, not a model that we can train. |

## Assumptions where the paper gives no data

| # | Assumption |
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
