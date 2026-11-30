# Building the source-domain feature table

Working plan, written 2026-08-25, for the session after the model landed.

## Context

The model exists and has no data. `model.py`, `losses.py` and `tests/` are green, and `synth.py`
shows the adversarial branch recovering R² −1.005 → 0.683 on a synthetic shift we control. Six
commits, nothing on disk that a real yield touches.

Everything remaining is blocked on the same thing: **there are no features.** `train.py` can't
exist without them, the VAE filter can't be evaluated without them, and the target domain is
built by the same code path as the source. So the next thing to build is the feature table —
specifically the **source** half, because it is the half that carries labels and therefore the
only half that can be validated on its own.

**Not the VAE filter yet.** ~30 minutes of code that cannot be judged until real features exist,
and the paper's own ablation has `DANN+VAE` *underperforming* plain `DANN` for soybean and
winter wheat. Building it now means building an unfalsifiable component.

**Six phases, six commits.** Each ends with something that runs and a stated check, so a bad
phase never contaminates the one before it. Ambiguity entries land in the same commit as the
code that motivates them rather than trailing behind in a lump.

### One number that should set expectations

The paper's headline result (§4): QDANN explains **48% / 32% / 39%** of subfield yield variation
for maize / soybean / winter wheat, and beats RF and DNN by **0.01–0.08 R²**. That margin is
what's being reproduced. It is small enough that feature-pipeline quality dominates the model
entirely — which is the argument for spending a whole session on features and validating them
against labels before the target domain exists.

---

## Study area and window

§2.1 leaves these out of `SPEC.md` and they size every export downstream:

| | States | Years | Landsat window |
|---|---|---|---|
| Maize, soybean | 8 Corn Belt: IA, IL, IN, OH, MN, MO, SD, WI | 2008–2018 | Jan 1 – Dec 31 of the study year |
| Winter wheat | 13: CO, KS, NE, ND, OK, TX, MI, MO, IN, IL, OH, SD, WI | 2008–2022 | Sep 1 (prior year) – Aug 31 |

Nebraska is absent from the maize/soybean list; that is what §2.1 says. The `t ∈ [0,1]`
normalization of Eq. 2 spans the crop-specific window, not the calendar year. For winter wheat
the window straddles two calendar years but the **CDL year is the harvest year** — CDL for year
Y labels wheat planted in Y−1.

The 2008 start is not arbitrary: CDL only reaches national coverage in 2008, so earlier yields
cannot be paired with a crop mask.

**This session builds maize, Iowa, 2008–2018** — ~1000 county-year samples. Thin against the
paper's 6154, but ample to answer the only question Phase 5 asks. The other seven states are the
same call with a longer list, run once the Iowa table is validated.

---

## Four details from §2.2 that are easy to get backwards

**1. Mean reflectance first, GCVI second.** §2.2: the CDL mask is applied, "the remaining data
were then aggregated to the county level by calculating the mean reflectance value for each
band. After that... GCVI" was computed. GCVI is a ratio, so `mean(NIR)/mean(Green) − 1` is
**not** `mean(NIR/Green − 1)`. Reduce two bands per scene and divide afterwards.

**2. Source and target run the identical operation.** Both are: per-scene reflectance → GCVI
series → harmonic fit. They differ only in spatial support — a county for the source, one 30 m
pixel for the target. This settles where the fit happens: **client-side, on an extracted series,
for both.** Fitting harmonics server-side per-pixel and averaging coefficients to a county would
be cheaper but is a *different* estimator, because each pixel carries its own cloud mask and
therefore its own design matrix. A processing difference between source and target would
manufacture exactly the marginal shift this model exists to remove.

**3. The QA mask.** Collection 2 `QA_PIXEL` bits: 0 fill, 1 dilated cloud, 2 cirrus (Landsat 8/9
only, unused on 5/7), 3 cloud, 4 cloud shadow, 5 snow, 6 **clear**, 7 water. §2.2 asks for water,
cloud, cloud shadow and snow, so the mask is `bitwiseAnd(0b10111111).eq(0)` — bits 0–5 and 7,
deliberately skipping bit 6, which is 1 when the pixel is *good*. Earth Engine's own tutorial
snippet uses `0b11111`, which omits snow and water; don't copy it unmodified. Add
`QA_RADSAT.eq(0)` too, it's free.

**4. The paper contradicts itself on the collection.** §2.2 says "The Collection 2 data was
used" and, two sentences earlier, names the `pixel_qa` band — the Collection 1 name.

Scale factor applies regardless: `SR = DN * 0.0000275 - 0.2`. Band numbers move between sensors:
green/NIR are `SR_B2`/`SR_B4` on Landsat 5 and 7, `SR_B3`/`SR_B5` on Landsat 8. Select and rename
to `green`/`nir` per collection before merging, or half the record silently fits the wrong bands.

---

# Phase 0 — dependencies and repo hygiene (~15 min)

Isolated from every code phase so a dependency problem never contaminates a code commit.

**`.gitignore` does not contain `.env`.** It covers `.venv`, `data/`, `*.parquet`, `*.csv`,
`*.pdf` — but not `.env`, and Phase 1 puts a Quick Stats API key there in a repo intended to go
public. Add that line first.

```bash
uv add earthengine-api pandas pyarrow
```
All three publish cp314 wheels, so this resolves without a source build. `pyarrow` has to be
named explicitly: pandas 3.0 does *not* pull it in, and `to_parquet` needs it.

Manual: copy the Quick Stats key from the jdluc `.env` into `qdann/.env`, and confirm the Earth
Engine project:
```bash
uv run python -c "import ee; ee.Initialize(project='qdann-506621'); print(ee.Number(1).getInfo())"
```
Prints `1` if the project is right. If it errors, the project name is whatever
code.earthengine.google.com loads with.

`.gitignore` and `.python-version` are still untracked — include them here. `.gitignore` being
untracked is why the `.env` line has to be both added and *staged* in this commit: an ignore rule
that exists only in the working tree protects this checkout and nothing else.

**Check before committing:** `uv run pytest` still green (9 passed — 7 test functions, one
parametrized over three quantiles), and `git check-ignore -v .env` names the new rule.

> **Commit**: `add earth engine and dataframe dependencies`

---

# Phase 1 — `src/qdann/nass.py`: the labels (~1 h)

County-year yields, the `y` of the source domain. The only piece with no external blocker.

```python
def fetch(crop: str, years: range, state_fips: tuple[str, ...]) -> pandas.DataFrame
    # -> columns: fips, year, yield_t_ha
```

**Do not query `statisticcat_desc=YIELD`.** Reconstruct yield as `PRODUCTION / AREA HARVESTED`,
which is what jdluc's `datasets/usda_nass_quickstats.py` does, for the reason its docstring
gives: below the state level wheat is published only per class, the `ALL CLASSES` yield does not
exist, and production-over-area "covers more counties than the YIELD statistic does." More
counties is more source samples, and the paper's county set is only 6154 maize / 3572 winter
wheat rows to begin with. Two requests per year, `statisticcat_desc` in
`("AREA HARVESTED", "PRODUCTION")`.

**`commodity_desc` is `CORN`, not `MAIZE`.** jdluc's `COMMODITY_DESCS = ("CORN", "SOYBEANS",
"WHEAT")` are the only accepted spellings. The CLI takes `--crop maize` to match the paper's
vocabulary and `SPEC.md`, so `nass.py` needs an explicit `{"maize": "CORN", "soybean":
"SOYBEANS", "winter_wheat": "WHEAT"}` map. Passing the paper's word straight through returns the
empty-query 400 described below, which is easy to misread as "no data for those years".

**`class_desc` is crop-dependent.** At county level corn and soybeans are published as
`ALL CLASSES`; only wheat splits into `WINTER` / `SPRING` / `DURUM`. So it is
`class_desc == "WINTER"` for wheat and `ALL CLASSES` for the other two — one filter for all three
drops every corn and soybean row. Wheat is still easier here than for jdluc, which has to sum the
classes to rebuild an all-classes yield.

Query parameters that all have to be there:
```
key, source_desc=SURVEY, sector_desc=CROPS, statisticcat_desc=<...>,
agg_level_desc=COUNTY, freq_desc=ANNUAL, reference_period_desc=YEAR,
prodn_practice_desc=ALL PRODUCTION PRACTICES, commodity_desc=<...>, year=<...>, format=CSV
```
`prodn_practice_desc` is not optional — without it, irrigated and non-irrigated come back as
separate rows and every Great Plains wheat county triplicates. `reference_period_desc=YEAR` keeps
in-season forecasts out.

Read jdluc's `usda_nass_quickstats.py` for the traps; **do not import it.** Five that matter:

- Suppressed cells arrive as `(D)`, `(Z)`, `(S)`, `(NA)`, not as nulls.
- `OTHER (COMBINED) COUNTIES` pools the counties withheld for confidentiality within a district
  and carries **no ANSI code**, so it can't be placed on a map. Drop it.
- Corn is published for `GRAIN` and for silage, which is whole-plant in TONS. Keep
  `util_practice_desc in {"GRAIN", "ALL UTILIZATION PRACTICES"}`.
- bu/ac → t/ha via 7 CFR 810 bushel weights (corn 56 lb, soybeans 60, wheat 60),
  `KG_PER_LB = 0.45359237`, `HA_PER_ACRE = 0.40468564`.
- A query matching nothing returns **HTTP 400** with body
  `{"error":["bad request - invalid query"]}`, so an empty result is indistinguishable from a bad
  parameter unless you check the body. Separately the 50,000-record cap **errors** with
  `exceeds limit = 50000` rather than truncating — hence one request per year.
  **The API key travels in the query string**, so whatever handles that 400 must log the
  parameters without `key`. The obvious "log the failing URL" writes the key to the terminal, to
  shell history if redirected, and into any traceback that gets pasted somewhere. Build the params
  as a dict, hand it to the HTTP client, and log the dict minus `key`.

**Building the FIPS key.** The field is **`state_fips_code`**, not `state_ansi` — that is what
jdluc's working code reads (`f"{int(d['state_fips_code']):02d}{int(county_ansi):03d}"`), and it
pairs with `county_ansi`. Zero-pad both and keep the column a string: under pandas 3.0 an integer
round-trip drops the leading zero and every such county silently fails to join in Phase 4.

That same expression is the `OTHER (COMBINED) COUNTIES` filter too — those rows come back with
`county_ansi` **empty**, so `if not county_ansi.strip(): drop` catches them without matching on
the display name, which is the fragile way to do it.

**Ambiguity #13, same commit.** jdluc falls back county → agricultural district → state when a
county yield is missing, and averages over a fixed ten-year window. QDANN does neither: the label
must be that county's own yield in that specific year, because a district- or state-tier fallback
injects precisely the aggregation the model is trained to undo. Counties with no published figure
are dropped, which biases the source set toward counties large enough to escape Title 7
suppression. Record the production-over-area choice in the same entry.

Cache to `data/nass_maize.parquet`.

**Check before committing:** `uv run python -m qdann.nass --crop maize --years 2008-2018
--state 19` returns ~1000 rows with yields in **4–14 t/ha**. Not 8–13: 2012 was a severe drought
year in Iowa and southern counties came in near 70–100 bu/ac, which is 4.4–6.3 t/ha. A band that
excludes them fails a correct pipeline on its most informative rows. Tests: 180 bu/ac corn =
11.30 t/ha, and a frame containing `(D)` and an empty `county_ansi` loses both rows.

> **Commit**: `fetch county-year yields from quick stats as source-domain labels`

---

# Phase 2 — `src/qdann/harmonics.py`: Eq. 2 (~30 min)

Pure numpy, no network, and the piece most worth testing because every downstream number depends
on it. No Earth Engine yet — deliberately, so the fit is proven before anything remote can be
blamed.

```python
def design(t: numpy.ndarray, n: int = 3, w: float = 1.5) -> numpy.ndarray
    # (len(t), 7): [1, cos(2*pi*w*1*t), sin(...), ..., k=3]

def fit(t: numpy.ndarray, y: numpy.ndarray) -> numpy.ndarray
    # 7 coefficients [c, a1, b1, a2, b2, a3, b3] via numpy.linalg.lstsq
```

`t` normalized to [0,1] over the crop's window. Return NaNs rather than a rank-deficient fit
below 7 usable observations — §2.2 reports ~20 cloud-free scenes per cropping year, dropping to
15 in 2012 when only Landsat 7 flew, so this fires rarely but must fire cleanly.

7 is the *rank* floor, not a quality floor: at exactly 7 distinct dates the 7×7 design matrix
interpolates with zero residual, which is an overfit dressed as a perfect fit. Make the minimum a
parameter defaulting to 7 and report the distribution of observation counts, so it's visible
whether real county-years sit near the floor.

Also fold the study-area table above into `SPEC.md` §1 in this commit.

**Check before committing:** synthesize a 3-harmonic signal with known coefficients and recover
them to ~1e-10; a constant series gives `c = mean` and zeros elsewhere; 6 observations returns
NaN.

> **Commit**: `fit eq. 2 harmonic coefficients to a gcvi time series`

---

# Phase 3 — `src/qdann/gee.py`: the satellite leg (~2–3 h)

The long pole, and the phase most likely to burn the session. Two passes, and **commit only after
pass B validates** — the interactive pass is where every band-name and scale-factor bug surfaces.
(Two *passes* over the same reduction, distinct from the five numbered *steps* it is built from.)

**Pass A, interactive, one county-year.** Story County, Iowa (`GEOID == "19169"`), maize, 2018,
via `getInfo()`. Small enough to print and plot.

**Pass B, batch, Iowa 2008–2018.** `ee.batch.Export.table.toDrive`. Do **not** scale up
`getInfo()`: a per-date × per-county reduction at `scale=30` reads ~1.6M pixels per county-date,
and this will hit the interactive five-minute timeout or the user-memory limit. Batch has
neither. Write the reduction as one function so only retrieval swaps between the two passes.
`tileScale=4` (or 16) is the standard remedy if a batch task still reports "User memory limit
exceeded."

Size it from post-mosaic dates, not from images. Filtered to Iowa's bounds, a year of L5/L7/L8 is
several hundred images across ~10 path/rows; after the step-3 mosaic it collapses to ~40–50
distinct dates, of which ~20 are cloud-free at any given county. Counting raw images is how this
phase turns into an overnight export.

`Export.table.toDrive` writes to the Google Drive of the Earth Engine account, not to this
machine — an outward-facing write, worth running deliberately once pass A looks right.

The reduction, per year:

1. `USDA/NASS/CDL` for the year, band `cropland`, `== 1` maize / `5` soybeans / `24` winter wheat
   → mask. Apply it with `updateMask` to the **date mosaic** of step 3, not to each raw scene:
   one masking per date instead of one per path/row, and it keeps the mask out of the sensor
   merge. The CDL year is the image year; for winter wheat that means the *harvest* year, so the
   Sep–Dec half of the window is masked by the following year's CDL. That is the intended
   pairing, not an off-by-one.

   CDL and Landsat sit on different grids — CDL in a CONUS Albers-family projection, Landsat in
   UTM — so the mask is resampled into whatever CRS the reduction runs in. For a categorical
   layer that resampling must stay **nearest neighbour**, which is Earth Engine's default for an
   integer band. Never call `resample()` on the CDL image: averaging crop codes produces
   interpolated integers that are not crop codes.
2. Merge `LANDSAT/LC08/C02/T1_L2`, `LE07`, `LT05` — plus `LC09` once the window reaches 2022,
   which the winter-wheat window does; without it roughly half the 2022 wheat record is silently
   absent. Each selected and renamed to `green`/`nir` per the band table above, scaled
   `0.0000275, -0.2`, masked on `QA_PIXEL` and `QA_RADSAT`.
   `.filterBounds(state).filterDate(window)`. **Tier 1 only** — `T1_L2` for all four sensors.
   Tier 2 holds the scenes that failed geometric qualification, whose county footprint is
   misregistered.
3. **Mosaic by acquisition date before reducing.** A county is not one WRS-2 scene: Iowa spans
   paths 25–31 and rows 30–32, and a county on a row seam is covered by two images acquired the
   same day. Reducing per image gives that county two partial means for one date — neither is the
   county mean §2.2 asks for, and both then enter the harmonic fit as separate observations, so
   the design matrix carries duplicate `t` values and a higher apparent observation count than
   the number of distinct dates. Group by `date().format('yyyy-MM-dd')` with `ee.Join.saveAll`
   and `.mosaic()` each group, which is Earth Engine's own documented same-day-composite pattern.
   **`mosaic()` returns an image with no properties** — no `system:time_start`, no date — so
   `.set('date', date)` on the result, or step 5 has nothing to build `t` from.
4. `TIGER/2018/Counties` filtered on `STATEFP`; mapped `reduceRegion` per county over the
   collection at `scale=30`, `maxPixels=1e13`, carrying `date` and `GEOID`. Earth Engine's own
   best-practices guide recommends mapped `reduceRegion` over `reduceRegions` at scale — take
   that route from the start rather than porting later.
5. `.flatten()` → long table of `(fips, date, green, nir)` → GCVI per row → `harmonics.fit` per
   (fips, year) → 7 columns. Assert `date` is unique within each (fips, year): the cheap check
   that step 3's mosaic actually happened.

**Guard the ratio before dividing.** `GCVI = NIR/Green − 1` is unstable as Green approaches zero,
and C2 surface reflectance is offset-corrected, so it can legitimately come back slightly
negative over dark targets — the valid DN range 7273–43636 maps to roughly 0–1 after scaling, and
nothing enforces that. A near-zero county-mean Green produces a GCVI in the hundreds, and one bad
date drags a whole harmonic fit toward it. Mask reflectance outside [0, 1] before the county
reduction, and drop any row whose Green mean is not comfortably positive.

**Never pass `bestEffort=True`.** It makes `reduceRegion` silently coarsen the scale instead of
erroring, resampling the CDL mask and quietly corrupting the crop footprint. Raise `maxPixels`
instead — the default 1e7 clears an Iowa county's ~1.6M pixels but not a large Texas county's
~16M, so the default breaks on the wheat states without warning.

**A county-scene with no unmasked pixels returns a feature with `nir`/`green` absent** — not an
error, not a NaN. Drop those rows explicitly or the harmonic fit sees a shorter series than it
thinks.

**Landsat 7 is SLC-off across this whole window** (since 2003), losing ~22% of each scene in
stripes. Over a county mean that costs sample count, not accuracy — noted so it isn't
rediscovered as a bug.

`ee.Initialize()` belongs in `main()`, not at module import — otherwise `pytest` fails on any
machine without Earth Engine credentials.

**Ambiguities in this commit:** **#14** mean reflectance then GCVI, not mean GCVI (§2.2 is
explicit; the two differ because GCVI is a ratio, and it is what forces the client-side fit).
**#15** which CDL codes count as the crop — §2.2 says only that CDL masked "irrelevant land
covers"; single-crop codes (1 / 5 / 24) exclude double-crop classes 26, 225, 236, 238, negligible
for Corn Belt maize but common for Kansas and Oklahoma wheat. Also **revise #8**, which currently
says the paper is silent on the collection: it isn't, it names Collection 2 *and* `pixel_qa`, and
a contradiction inside one paragraph is stronger evidence than silence.

**Check before committing:** GCVI sits roughly in 0–8 over growing cropland and peaks in
mid-summer. Near-zero or negative in July means the scale factor didn't apply — the failure mode
`AMBIGUITIES.md` #8 predicts, and one that produces perfectly plausible harmonic coefficients
anyway. Do not commit before this passes.

> **Commit**: `build county-year gcvi harmonics from landsat collection 2`

---

# Phase 4 — the weather leg and the joined table (~45 min)

Small and low-risk, which is exactly why it's separate: Phase 3's hard-won satellite table is
already banked.

`IDAHO_EPSCOR/GRIDMET` (1979–present), monthly means per county — May–Aug for maize/soy, Mar–Jun
for winter wheat → 20 columns. Filter to the month, `.mean()` the collection, then reduce
spatially at gridMET's **native** scale (`image.projection().nominalScale()`, ~4638 m) rather
than a round 4000, which would resample every value for no reason.

`SPEC.md` §1 says gridMET is "resampled to 30 m", which is what the paper does for the *subfield*
samples — each pixel takes its 4 km cell's value. It is not what the county leg should do, where
a native-scale county mean is the same quantity without the upsampling. Add a clause to §1 saying
so, or the two documents read as contradicting each other next session.

The paper writes `ppt`; the gridMET band is `pr`. Confirm the other four with
`ee.ImageCollection('IDAHO_EPSCOR/GRIDMET').first().bandNames().getInfo()` rather than trusting a
list — `srad`, `tmmx`, `tmmn`, `vpd` are expected, but this costs one call.

Join both legs to Phase 1's labels on `(fips, year)` → `data/source_maize.parquet`: 27 feature
columns plus `fips`, `year`, `yield_t_ha`.

**Assert the join rate.** NASS uses each year's contemporary county codes while `TIGER/2018` is
one vintage, so codes that changed mid-window silently drop rows — Shannon County, SD (46113)
became Oglala Lakota County (46102) in 2015, inside both the window and the study area. Rather
than enumerating renames, fail loudly if fewer than ~95% of label rows find features. That one
assertion catches the FIPS drift and every other join bug at once. Direction matters: labels are
the sparse side (suppression drops county-years) while features are computed for all 99 TIGER
counties, so it is label rows over matched rows and not the reverse.

Be honest about what it proves today: **no Iowa county was renamed in this window**, so on this
session's data it passes trivially and demonstrates nothing. It earns its keep when South Dakota
lands. A green run here is not evidence that the FIPS handling works.

**Ambiguity #16, same commit.** gridMET `pr` is a daily precipitation *total*; §2.3 says "monthly
mean" for all five variables. Each month is its own feature column and the day count is constant
within a column, so the mean is the monthly sum times a fixed constant — monotone in rainfall and
harmless once features are standardized. Recorded so nobody "fixes" it to a sum and shifts the
scaling.

**Check before committing:** the parquet has exactly 27 feature columns, ~1000 rows, and the join
assertion passes.

> **Commit**: `add gridmet monthly weather features and join the source table`

---

# Phase 5 — `src/qdann/train.py` and the county-level gate (~45 min)

Now a training loop has data to justify it.

`synth.py` already contains the loop — `fit()` takes tensors, an `adversarial` flag, `epochs` and
`weight_update_at`, and `r_squared()` is Eq. 17. **Move both into `train.py` verbatim and have
`synth.py` import them**, rather than writing a second loop. Verbatim matters: `fit()` seeds
inside itself, so an untouched move keeps the −1.005 → 0.683 result reproducible.
`tests/test_model.py` imports only `losses` and `model`, so nothing breaks. This also makes
`synth.py` what it should be — a test of the training loop rather than a parallel copy.

Run with `adversarial=False` (λ = 0); there is no target domain yet. Add `--epochs` while you're
in the file; `synth.py` ran 3m08s with no way to shorten it.

**`fit()` has no λ = 0 path today, and this is the one real hole in moving it verbatim.** Its
signature makes `target_x` required, and the loop unconditionally does
`target_x[torch.randint(len(target_x), (len(batch),))]` and concatenates. With no target domain
there is nothing to pass: an empty tensor makes `torch.randint(0, ...)` raise, and passing
`source_x` doubles every forward pass to no purpose. Give it
`target_x: torch.Tensor | None = None` and skip the concat when it is `None`. That keeps the
verbatim guarantee where it matters — `synth.py` always passes a real `target_x`, so it takes the
identical branch, calls `torch.randint` in the same order, and reproduces −1.005 → 0.683 exactly.

Watch the batch tail too: `torch.randperm(n).split(256)` on `n = 769` yields a final batch of
**1**, and `BatchNorm1d` raises "Expected more than 1 value per channel when training". With ~800
training rows after a county holdout that is a live possibility — drop a trailing batch of one.

There are then two `fit` functions in the package, `harmonics.fit` and `train.fit`. Import the
modules, not the names.

Two things that silently inflate the score if skipped:

- **Split by county, not by row.** Hold out whole FIPS codes. The same county in adjacent years
  is very nearly the same sample.
- **Standardize on the training counties only.** `synth.make_domains` standardizes over the whole
  source set, which is correct there and leaks here.

**Standardize the label too, and invert before scoring.** Eq. 7 sums three pinball losses,
whose gradient magnitude is constant, and Adam normalizes it — the head moves about one learning
rate per step however wrong it is, so walking to an 11 t/ha intercept from a near-zero init takes
~10k steps on a table that supplies four steps per epoch. The pinball loss is positively
homogeneous, so standardizing `yield_t_ha` on the training counties changes nothing but that
walk; multiply back by the training mean and standard deviation before R² and RMSE, which stay
in t/ha. Ambiguity #17. Skip it and the gate returns a large negative R² that reads exactly like
a Phase 3 or 4 bug.

**The gate.** Don't compare against a number from the paper — it reports no county-level
supervised R², and the subfield figures (0.48 / 0.32 / 0.39) measure something else. Compare
against two baselines computed here:

1. the held-out set's own mean (R² = 0 by definition), and
2. the **per-year mean** — the strong one. Weather features carry the year signal, so a model can
   score well while knowing nothing county-to-county. Beating the per-year mean is the actual
   evidence that the harmonic coefficients carry spatial signal.

Calibrate that for a single state: county yields within Iowa in a given year are far more alike
than across the whole Corn Belt, so the per-year mean is a *strong* baseline here and the margin
will look small. Consistently positive is the signal; a large margin isn't expected until the
other seven states land.

Clear it and the target domain is worth building. Fail to clear it and the bug is in Phase 3 or 4
— check GCVI range and the CDL mask before touching the model.

**Check before committing:** R², RMSE, and the Eq. 8–11 weights printed before and after the
epoch-M update; `uv run pytest` still green. Give it epochs — for the reason above a run that is
merely too short looks identical to a model that cannot beat the per-year mean.

> **Commit**: `train the yield head on county features and report held-out r2`

---

## Not in this plan

**The target domain.** Subfield pixels are Phase 3's code path with the county reducer replaced
by a sampling grid, but they are unlabeled, so nothing about them is verifiable until the source
leg passes its gate. Next session — and it is what finally makes the adversarial branch do real
work.

**The other seven states.** Same call, longer state list, once Iowa validates.

**The VAE filter**, still queued, still the weakest component.

**Baselines** (Ridge, RF, SCYM). Cheap once the feature table exists; pointless before.

---

## Verification

```bash
uv run pytest -v                                                        # 38 passed
uv run python -m qdann.nass  --crop maize --years 2008-2018 --state 19  # ~1000 rows, 4-14 t/ha
uv run python -m qdann.gee   --crop maize --year 2018 --county 19169    # GCVI 0-8, peaks in July
uv run python -m qdann.gee   --crop maize --years 2008-2018 --state 19 --export
uv run python -m qdann.train --crop maize --epochs 2000                 # R2 vs per-year mean
```
