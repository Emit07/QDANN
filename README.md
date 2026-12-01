# QDANN (reimplementation)

A clean-room reimplementation of the Quantile-loss Domain Adversarial Neural Network from:

> Ma, Y., Liang, S.-Z., Myers, D.B., Swatantran, A., Lobell, D.B. (2024).
> Subfield-level crop yield mapping without ground truth data: A scale transfer framework.
> *Remote Sensing of Environment* **315**, 114427. https://doi.org/10.1016/j.rse.2024.114427

**Not affiliated with or endorsed by the authors.** The published model code was never released;
this is written from the paper alone. The authors' yield maps are distributed separately under
CC-BY-NC-SA 4.0 and are **not** used as an input here, this implementation trains only on
public-domain data (USDA NASS Quick Stats, Landsat, gridMET, USDA CDL), so its outputs carry no
non-commercial restriction.

## Status

Iowa maize v1 is built: annual production and harvested area, 2008–2023, on the lab's 5′ frame,
predicted at every 30 m CDL maize pixel.

- **Model**: a 3-seed ensemble of the yield head trained on 99 Iowa counties, 2008–2023
  (MPC Landsat harmonics + gridMET), domain adaptation off. Weights are not in the repo.
- **Within-county pattern**: r = 0.82 against Ma et al.'s published 30 m map (10 counties,
  2016 and 2018, county means removed). Agreement between two similar models, not accuracy:
  Iowa has no pixel-level truth.
- **County level**: the anchored layer sums to NASS production per county exactly.
- **Not yet**: states outside Iowa, crops other than maize.

## Layout

| Path | Contents |
|---|---|
| `src/qdann/` | The package: labels (`nass`), features (`mpc`, `gee`, `harmonics`, `weather`, `target`), model and training (`model`, `losses`, `vae`, `train`, `tune`, `baselines`, `ablation`, `synth`), outputs (`predict`, `export`) |
| `tests/` | Shapes, gradient signs, loss asymmetry, holdout leakage, and pipeline wiring |
| `sherlock/` | SLURM jobs for Stanford's Sherlock cluster; submit from the repo root (`sbatch sherlock/<job>.sbatch`). The gate, extend-fit and state jobs call driver scripts under `data/`, which is kept out of the repo |
| `config.toml` | Hyperparameters, each tagged `paper_specified` / `reasonable_assumption` / `implementation_choice` |

Credentials go in `.env` (copy `.env.example`): a NASS Quick Stats key and an Earth Engine project.

## Development

```bash
uv sync
uv run pytest -q
```

Torch is pinned to the CPU build (`torch==2.9.1+cpu`) via an explicit index — the model is ~50k
parameters and never needs a GPU.
