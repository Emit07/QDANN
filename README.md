# Subfield crop yield mapping using Quantile-Loss Domain Adversarial Neural Networks

Crop yield at every 30 m crop pixel, learned from county-level yields only. A model is trained
on USDA NASS county-year yields with Landsat and gridMET features, then applied to individual
CDL crop pixels. The results are aggregated onto the lab's 5′ grid as production and harvested area.

The method builds on QDANN (Quantile-loss Domain Adversarial Neural Network) from:

> Ma, Y., Liang, S.-Z., Myers, D.B., Swatantran, A., Lobell, D.B. (2024).
> Subfield-level crop yield mapping without ground truth data: A scale transfer framework.
> *Remote Sensing of Environment* **315**, 114427. https://doi.org/10.1016/j.rse.2024.114427

Reimplemented from the paper alone (no code was released); not affiliated with the authors.
The `qdann` package implements the full model, but the shipped model departs from it (see Status).

Training uses only public-domain data (NASS, Landsat, gridMET, CDL). Ma et al.'s maps
(CC-BY-NC-SA 4.0) are used only for evaluation, so the outputs carry no non-commercial restriction.

<p align="center">
  <img src="docs/story_county_2018.png" width="560" alt="Predicted 30 m maize yield for Story County, Iowa, 2018">
</p>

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

## Documentation

- [`docs/model.md`](docs/model.md): the data, the pipeline, how the model works, the outputs, and the next steps.
- [`docs/departures.md`](docs/departures.md): each departure from the paper, and each assumption.
- [`docs/reproduce.md`](docs/reproduce.md): how to run the pipeline on your own computer.

## Layout

| Path | Contents |
|---|---|
| `src/qdann/` | The package: labels (`nass`), features (`mpc`, `gee`, `harmonics`, `weather`, `target`), model and training (`model`, `losses`, `vae`, `train`, `tune`, `baselines`, `ablation`, `synth`), outputs (`predict`, `export`) |
| `tests/` | Shapes, gradient signs, loss asymmetry, holdout leakage, and pipeline wiring |
| `sherlock/` | SLURM jobs for Stanford's Sherlock cluster: `read.sbatch` (county-mean Landsat reads) and `predict.sbatch` (30 m maps and 5′ frames). See below |
| `config.toml` | Hyperparameters, each tagged `paper_specified` / `reasonable_assumption` / `implementation_choice` |

Credentials go in `.env` (copy `.env.example`): a NASS Quick Stats key and an Earth Engine project.

## Development

```bash
uv sync
uv run pytest -q
```

Torch is pinned to the CPU build (`torch==2.9.1+cpu`) via an explicit index — the model is ~50k
parameters and never needs a GPU.

## Running on Sherlock

Sherlock's glibc (2.17) is older than the torch/pyproj/rasterio wheels need, so the venv is
built and run inside a container. Once, on a login node, from the repo root:

```bash
apptainer pull py.sif docker://ghcr.io/astral-sh/uv:python3.14-bookworm
apptainer exec py.sif uv sync --frozen
apptainer exec py.sif uv run --no-sync python -c "from qdann import mpc; mpc.state_counties('19')"  # caches county shapes
```

Then submit jobs from the repo root (`sbatch sherlock/<job>.sbatch`). Each job's header lists its
inputs and setup. Outputs go to `$SCRATCH`, which is purged after 90 days: copy results
somewhere durable. `read.sbatch` takes its county-year list from `data/stage2/reads.txt`, which
is not in the repo.

## License

Code: [MIT](LICENSE). Data products (30 m maps, 5′ frames, the jdLUC table):
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both are provisional until the PI
confirms. Ma et al.'s map (CC BY-NC-SA) is used only for evaluation and is not redistributed.
