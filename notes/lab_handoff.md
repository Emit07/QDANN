# QDANN yield layer: notes for the gridded-land-sector-emissions team

Answers to "Questions for Ale" in `docs/yield_layer_plan.md` (2026-10-19), as of 2026-11-24.
Items marked **[Ale]** are still Ale's to decide before this is sent.

## What exists today

| Layer | Status | Coverage |
|---|---|---|
| **NASS baseline** (`--source nass`) | Runs now | Maize, Iowa 2018 checked; any state and any year 2008–2023 on request |
| **QDANN model layer** | Not yet producing maps | Maize, Iowa, trained on 2008–2018 county yields; the model is still being fixed |

The baseline is statistics only. It places each county's NASS harvested area and production
on that year's CDL crop pixels. Yield is therefore uniform within a county. It is the
yardstick the QDANN layer has to beat, on your Phase 0 metric (share of production placed
differently). It already removes the uniform-national-yield gap in the CDL mask path
(`pipeline/export_explorer_cells.py:611`) at county resolution.

## Files

On your 5′ frame (2160 × 4320, −180..180 / −90..90, EPSG:4326, float32), readable with
`griddedlm.io.read_grid`. Zero outside the covered area:

| File | Units | Contents |
|---|---|---|
| `qdann_nass_<year>_P_<SPAM>.tif` | t | Production |
| `qdann_nass_<year>_H_<SPAM>.tif` | ha | Harvested area |
| `qdann_nass_<year>_cov_<SPAM>.tif` | 0–1 | Share of the cell's CDL crop pixels that carry NASS statistics. Use it to mosaic over SPAM. |

SPAM codes are MAIZ, SOYB and WHEA. The CDL classes are maize 1, soy 5 and winter wheat 24.
Double-crop classes are not included yet, and the same is true of `build_cdl_5min.py`.

## The five questions

**1. Crops, years, resolution; method and inputs.**
- Maize now; soy and winter wheat next. US first; Brazil is planned as the first country outside the US.
- **Years:** 2008–2023 (the CDL era).
- **Resolution:** delivered at 5′; QDANN predicts at 30 m internally.
- **QDANN** is a reimplementation of Ma et al. 2024 (RSE 315, 114427). It uses Landsat GCVI harmonics and gridMET weather, is trained on NASS county yields, and is transferred to 30 m CDL pixels by domain-adversarial training.
- **The baseline** uses NASS county statistics, CDL and TIGER only.

**2. Area basis.**
- Yield is per **harvested hectare of grain**, on that year's CDL crop mask.
- Each county's CDL area is scaled to NASS harvested-for-grain area, so `P` and `H` share one mask and one area basis.
- Silage corn is excluded.
- **Iowa 2018:** NASS harvested area is 0.980 × CDL maize area.

**3. Matched to FAOSTAT?**
- Not by construction. The layer matches **NASS** exactly: Iowa 2018 places 63.48 Mt, equal to the NASS state total of 2,499,000,000 bu.
- In the US, FAOSTAT is built from NASS, so the layer is not an independent check of FAOSTAT there.
- Your national calibration factor should be close to 1, apart from definitional differences.

**4. Per-cell uncertainty.**
- **QDANN layer: low/high grids (`Ylo`/`Yhi`, `P_q10`/`P_q90`) exist from 2026-11-27.** The Stage A baseline has none; its only quality flag is `cov`.
- **The 80% applies to county averages only.** Each low/high pair is meant to contain the true yield 80% of the time. That was tested against NASS county yields on held-out counties: the shipped 3-seed ensemble covers 83% (folds 80–89%). See AMBIGUITIES #32.
- **Per-cell ranges are untested.** Every 30 m pixel and 5′ cell gets the same county-sized margin (0.28 t/ha per side). One cell varies much more than a county average, so its true range is probably wider. Iowa has no pixel-level truth to test this.
- **The README must say so:** "80% interval for county-average yield; at cell scale a lower bound on the uncertainty, not a calibrated 80% interval."

**5. Timeline, licence, credit.**
- **Inputs:** the baseline's inputs (NASS, CDL, TIGER) are US federal data.
- **Licence:** **[Ale]** to choose, e.g. CC-BY 4.0.
- **Timeline:** **[Ale]**.
- **Citation and credit:** **[Ale]**.
- Map-only use until the paper is out, as for peat (D16), matches your plan.

## What to expect

- **Admin-1 factors:** NASS state totals are exact, so any change in US admin-1 factors is SPAM's error against NASS. The QDANN model adds nothing at that level.
- **Where the value is:**
  - inside counties (5′ cells);
  - in counties NASS withholds (QDANN layer only);
  - over time: annual `P` and `H` from one mask, which is the coherent area basis your PALE V3 needs.
