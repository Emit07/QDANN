# Subfield crop yield maps from county statistics

Crop yield at every 30 m crop pixel, learned from county-level yields only. A model is trained
on USDA NASS county-year yields with Landsat and gridMET features, then applied to individual
CDL crop pixels. The results are aggregated onto the lab's 5′ grid as production and harvested area.

The method builds on QDANN (Quantile-loss Domain Adversarial Neural Network) from:

> Ma, Y., Liang, S.-Z., Myers, D.B., Swatantran, A., Lobell, D.B. (2024).
> Subfield-level crop yield mapping without ground truth data: A scale transfer framework.
> *Remote Sensing of Environment* **315**, 114427. https://doi.org/10.1016/j.rse.2024.114427

The authors never released their code, so this is reimplemented from the paper alone and is
not affiliated with or endorsed by them. The full QDANN is implemented here (the `qdann`
package, including the domain-adversarial branch and the VAE filter). The shipped model departs
from the paper where our own tests favored it (see Status).

Training uses only public-domain data (USDA NASS Quick Stats, Landsat, gridMET, USDA CDL).
Ma et al.'s published maps (CC-BY-NC-SA 4.0) are used to evaluate the outputs, never as an
input, the outputs carry no non-commercial restriction.

## Status

Iowa maize v1 is built: annual production and harvested area, 2008–2023, on the lab's 5′ frame,
predicted at every 30 m CDL maize pixel.

- **Domain adaptation is off in Iowa v1.** The shipped model is QDANN's quantile yield predictor
  alone, without the domain-adversarial branch or the VAE filter. In our tests, our
  implementation of domain adaptation did not improve the within-county pattern and lost
  accuracy on unseen years. It stays in the code, behind switches, for later tests.
- **Model**: a 3-seed ensemble trained on 99 Iowa counties, 2008–2023 (Landsat harmonics via
  Microsoft Planetary Computer, plus gridMET weather). Weights are not in the repo.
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
