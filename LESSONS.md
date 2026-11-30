# Lessons

Mistakes that cost compute, gave wrong numbers or caused rework. Keep each entry to four lines.
Add one only after a real failure.

## Two readers: GEE county source, MPC pixels (2026-11-25, AMBIGUITIES #27)
- **What:** the county table came from Earth Engine; target and inference pixels came from MPC. The harmonics correlated only 0.67–0.93. Maps came out flat, the DA arm came out weak, and a day of Step 5 comparisons was read wrongly.
- **Why missed:** both tables were finite and plausible. Checkpoints recorded no source, and `arms.py` hard-coded the GEE table.
- **Root cause:** artifacts were identified only by filename.
- **Guard:** `weather.read` stamps sha256 into `attrs`; `tune.save` writes provenance; `predict.load` refuses a non-MPC source (`check=False` to compare on purpose); `tune --source` is required. Checkpoints saved before 2026-11-26 have no provenance and only warn.

## Target year mix: 2012 was 0.4% of target pixels (2026-11-25)
- **What:** the discriminator could pick out source rows by their drought weather alone.
- **Why missed:** nobody compared per-year shares between source and target before training DA.
- **Root cause:** the 20-date floor drops Landsat-7-only years.
- **Guard:** the data-auditor checks year shares; `train.same_year` pairs years.

## VAE filter on a one-year target, scored on all years (2026-11-23)
- **What:** the VAE learned 2018, dropped all of 2011–2013, and skewed yields high. The "full model" looked broken.
- **Why missed:** the filter's population (2018 pixels) differed from the scoring population (all years), and nothing checked that.
- **Root cause:** a protocol mismatch, not a code bug.
- **Guard:** filter, train and score on the same years (scientific-reviewer checklist).

## Overclaiming, and the wrong yardstick (2026-11-25)
- **What:** reported "DA doesn't help" with no pixel truth; treated SCYM as the referee when the target is Ma et al.'s map.
- **Why missed:** no step asked what the evidence could and could not answer.
- **Root cause:** conclusions were written before the limits were.
- **Guard:** skill §4. Ma for within-county pattern, NASS for level, SCYM second.

## Grundy "bad fetch" was Landsat path coverage (2026-11-25)
- **What:** a county with 34 dates against 66–81 for its neighbours was assumed to be a broken read.
- **Why missed:** the diagnosis came before the scene count was checked.
- **Root cause:** guessing at a data symptom.
- **Guard:** count scenes per county-year before calling a read bad.

## Out of memory killed the gate scoring (2026-11-25 22:25)
- **What:** scoring ran while the read queue and training were still running; the floor-10 run was lost.
- **Why missed:** nothing checked memory before launching.
- **Root cause:** parallel jobs on a laptop with no memory budget.
- **Guard:** skill §2.4: estimate memory and check `free -g` first.

## Latent, now guarded (not yet costly)
- `tune.main` would have overwritten the shipped MPC model with a GEE-trained one, and its resume cache ignored which table it ran on. `save` now refuses to overwrite and the cache key includes the table's sha256.
- `mpc.cdl_tiles` returned `[]` for 2022–2023, which meant empty crop masks. It now raises.
- A verification that couldn't fail: pandas `attrs` were "checked" to survive merge by merging two frames with the *same* attrs. They don't survive a merge with an unstamped frame. The code-reviewer caught it before it cost anything. Build checks so the failing case is possible.
- MPC serves truncated Landsat assets (11 in 2022 over Iowa, ~14 kB). One killed a county-year read after its 5 retries in the smoke test, which would have failed tasks across central Iowa on Sherlock. `county_means` now drops an unreadable scene with a warning.
- Landsat 7's overpass drifts about 2 h earlier by 2023 and shares dates with OLI, so it can only be excluded before the read (#30). The data-auditor caught it from scene timestamps before any read.
- `tune.save` read git state after training, so editing tracked docs during the 4-min save marked the shipped ensemble `git_dirty` (2026-11-27). It now records provenance before training.
- `predict` filtered NASS totals with `fips.isin(counties)`, which drops the pooled rows (fips None: district "combined counties", the statewide 99 row from 2020). Every withheld county would have got H = P = 0 in the full-state v1 frames. Harmless at 2 counties, so nothing showed it; the code-reviewer caught it before the run (2026-11-28). `test_frames_from_disk_keep_pooled_counties…` now has a pooled county.
