"""Interval coverage of the 3-seed ensemble, then the shipped checkpoint (AMBIGUITIES #32).

  uv run python data/ship/ensemble.py            # 5 folds x 3 heads -> ensemble.json
  uv run python data/ship/ensemble.py --save     # qdann_maize.pt from ensemble.json

The folds, dropout and epochs are tune's (tune_maize_2008_2023_l7_2021.json). Each fold's
three heads are averaged as predict.Ensemble does, calibrated on half the held-out
counties and scored on the other half; each head alone is scored on the same halves.
"""

import argparse
import concurrent.futures
import functools
import json
import pathlib
import statistics

from qdann import train, tune, weather

SOURCE = weather.DATA_DIR / "source_mpc_maize_2008_2023_l7_2021.parquet"
TUNED = weather.DATA_DIR / "tune_maize_2008_2023_l7_2021.json"
OUT = pathlib.Path(__file__).with_name("ensemble.json")
SEEDS = (0, 1, 2)
METRICS = ("r2", "within_year_r2", "rmse", "raw_coverage", "coverage",
           "conformal_margin", "interval_width")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--scale", type=float, default=1.0, help="epochs multiplier (smoke)")
    args = parser.parse_args()
    table = weather.read(SOURCE)
    chosen = json.loads(TUNED.read_text())["chosen"]
    if args.save:
        result = json.loads(OUT.read_text())
        assert result["source_sha256"] == table.attrs["source"]["sha256"], "table changed"
        assert result["epochs"] == chosen["epochs"], "ensemble.json is a smoke run"
        path = tune.save(table, "maize", chosen["dropout"], chosen["epochs"],
                         result["ensemble"]["conformal_margin"], seed=SEEDS)
        print(f"-> {path}")
        return 0
    epochs = max(2, round(chosen["epochs"] * args.scale))
    run = functools.partial(train.evaluate, table, epochs, dropout=chosen["dropout"],
                            interval_weight=1.0, ensemble=SEEDS)
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        folds = list(pool.map(run, tune.SEEDS))  # tune.SEEDS are the fold seeds
    mean = lambda rows: {m: statistics.mean(r[m] for r in rows) for m in METRICS}  # noqa: E731
    members = [m for f in folds for m in f["members"]]
    result = {
        "source_sha256": table.attrs["source"]["sha256"],
        "epochs": epochs,
        "dropout": chosen["dropout"],
        "seeds": list(SEEDS),
        "folds": list(tune.SEEDS),
        "ensemble": mean(folds),
        "single_head": mean(members),
        "single_head_spread": {
            m: [min(r[m] for r in members), max(r[m] for r in members)] for m in METRICS
        },
        "per_fold": [{m: f[m] for m in METRICS} for f in folds],
        "per_fold_members": [[{m: h[m] for m in METRICS} for h in f["members"]] for f in folds],
        "provenance": tune.provenance(table),
    }
    OUT.write_text(json.dumps(result, indent=2))
    for name in ("ensemble", "single_head"):
        print(name, {m: round(v, 3) for m, v in result[name].items()})
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
