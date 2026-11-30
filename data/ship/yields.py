"""jdluc's county table from the shipped ensemble (replaces Step 6's 18 held-out rows).

  uv run python data/ship/yields.py     # -> data/qdann_yields_maize.parquet

Every county-year with cached pixel features (data/gate/features: 25 counties, 2018-2023).
County yield = what the raw 5' P sums to over the county: the mean over crop pixels of q50
at predict's floor, unpredicted pixels taking the county-feature prediction (#28) where the
source table has the county-year. Published county-years are in the training table, so
those rows are in-sample; jdluc uses NASS there and QDANN only where NASS is missing.
"""

import json
import pathlib
import sys

import numpy
import pandas
import pyogrio

from qdann import mpc, predict, train, tune, weather

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "gate"))
import gate  # noqa: E402

D = weather.DATA_DIR
MODEL = D / "models" / "qdann_maize.pt"
SOURCE = D / "source_mpc_maize_2008_2023_l7_2021.parquet"
OUT = D / "qdann_yields_maize.parquet"


def main() -> int:
    model, saved = predict.load("maize", MODEL)
    table = weather.read(SOURCE)
    assert saved["provenance"]["inputs"][0]["sha256"] == table.attrs["source"]["sha256"]
    county = table.set_index(["fips", "year"])
    rows = []
    for path in sorted((gate.HERE / "features").glob("*_*.parquet")):
        fips, year = path.stem.split("_")
        f = gate.features(fips, int(year), floor=predict.MIN_OBSERVATIONS)
        q50 = predict.apply(model, saved, f)[0]
        share = float(numpy.isfinite(q50).mean())
        raw = float(numpy.nanmean(q50)) if share else numpy.nan
        if (fips, int(year)) in county.index:
            one = county.loc[[(fips, int(year))]].reset_index()
            fill = float(predict.apply(model, saved, one)[0][0])
            raw = fill if not share else share * raw + (1 - share) * fill
        rows.append({"fips": fips, "year": int(year), "predicted": raw, "predicted_share": share})
    counties = pandas.DataFrame(rows).dropna(subset=["predicted"])
    fips, names = pyogrio.raw.read(mpc.TIGER_PATH, columns=["GEOID", "NAME"], read_geometry=False)[3]
    out = train.jdluc_yields(counties, crop="maize", county_names=dict(zip(fips, names, strict=True)))
    out.attrs["provenance"] = json.dumps(tune.provenance(table) | {"model": saved["provenance"]})
    out.to_parquet(OUT)
    print(counties.describe().round(3).to_string())
    print(f"{len(out):d} county-years -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
