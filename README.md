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
  Microsoft Planetary Computer, plus gridMET weather). The weights are on the
  [v1.0.0 release](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.0.0).
- **Within-county pattern**: r = 0.82 against Ma et al.'s published 30 m map (10 counties,
  2016 and 2018, county means removed). Agreement between two similar models, not accuracy:
  Iowa has no pixel-level truth.
- **County level**: the anchored layer sums to NASS production per county exactly.
- **Not yet**: states outside Iowa, crops other than maize.

## Data

The model and the data files are attached to the
[v1.0.0 release](https://github.com/Sustainable-Solutions-Lab/crop-yield/releases/tag/v1.0.0), not kept in git:

| File | Contents |
|---|---|
| `qdann_maize.pt` | The shipped model. Put it at `data/models/qdann_maize.pt`. |
| `qdann_maize.json` | The model's provenance: training commit, seeds, settings, input sha256. |
| `source_mpc_maize_2008_2023_l7_2021.parquet` | The training table: NASS county yields and features, 1,526 county-years. |
| `qdann_yields_maize_v1.parquet` | County yields in jdLUC format. Use NASS where NASS has a value. |
| `SHA256SUMS` | Checksums. Check with `sha256sum -c SHA256SUMS`. |

[`docs/reproduce.md`](docs/reproduce.md) shows how to download the model and make a map.

## Documentation

- [`docs/model.md`](docs/model.md): the data, the pipeline, how the model works, the outputs, and the next steps.
- [`docs/departures.md`](docs/departures.md): each departure from the paper, and each assumption.
- [`docs/reproduce.md`](docs/reproduce.md): how to install, run the tests, and run the pipeline on your own computer or on Sherlock.

## Layout

| Path | Contents |
|---|---|
| `src/qdann/` | The package: labels (`nass`), features (`mpc`, `gee`, `harmonics`, `weather`, `target`), model and training (`model`, `losses`, `vae`, `train`, `tune`, `baselines`, `ablation`, `synth`), outputs (`predict`, `export`) |
| `tests/` | Shapes, gradient signs, loss asymmetry, holdout leakage, and pipeline wiring |
| `sherlock/` | SLURM jobs for Stanford's Sherlock cluster: `read.sbatch` (county-mean Landsat reads) and `predict.sbatch` (30 m maps and 5′ frames). See [`docs/reproduce.md`](docs/reproduce.md#part-3a-build-the-training-table) |
| `config.toml` | Hyperparameters, each tagged `paper_specified` / `reasonable_assumption` / `implementation_choice` |

Credentials go in `.env` (copy `.env.example`): a NASS Quick Stats key and an Earth Engine project.

## License

Code: [MIT](LICENSE). Data products (30 m maps, 5′ frames, the jdLUC table):
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Both are provisional until the PI
confirms. Ma et al.'s map (CC BY-NC-SA) is used only for evaluation and is not redistributed.
