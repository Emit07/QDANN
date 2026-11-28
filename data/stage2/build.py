"""Stage 2's first source table: maize in KS/MO/SD, 2008-2023 (sherlock_state.sbatch).

  uv run python data/stage2/build.py          # laptop, before Sherlock: labels, weather, CDL, reads.txt
  uv run python data/stage2/build.py --join   # after the reads are in data/mpc_l7_2021/<state>

Labels and weather are the two legs data/extend/fetch.py used for Iowa (nass.fetch, Earth
Engine gridMET), over 2008-2023. Only county-years with a NASS label are read
(sherlock_state.sbatch reads reads.txt): the rest could never join to a source row, and
they were a third of the 4,576. --join fits Eq. 2 to the Sherlock reads (mpc --fit's
rule), requires every labelled county-year on disk first, and joins with weather.join. Writes new
files only: a fetched file that exists is reused, an existing table is an error.
"""

import argparse
import pathlib

import ee
import pandas

from qdann import env, gee, mpc, nass, weather

CROP = "maize"
STATES = ("20", "29", "46")
YEARS = range(2008, 2024)
HERE = pathlib.Path(__file__).parent
LABELS = HERE / "nass_maize_2008_2023.parquet"
GRID = HERE / "gridmet_maize_2008_2023.parquet"
# one line per labelled county, "fips first-last first-last ...": mpc --years ranges
LIST = HERE / "reads.txt"
READS = weather.DATA_DIR / "mpc_l7_2021"
OUT = weather.DATA_DIR / "source_mpc_maize_ksmosd_2008_2023_l7_2021.parquet"


def per_state_year(table: pandas.DataFrame) -> pandas.DataFrame:
    return table.groupby([table["fips"].str[:2], "year"]).size().unstack(0)


def ranges(years: list[int]) -> list[str]:
    """Sorted years as runs, gee.year_range's format: [2008, 2009, 2011] -> 2008-2009 2011-2011."""
    runs = []
    for year in years:
        if runs and year == runs[-1][1] + 1:
            runs[-1][1] = year
        else:
            runs.append([year, year])
    return [f"{a}-{b}" for a, b in runs]


def labelled() -> dict[str, list[int]]:
    labels = weather.read(LABELS)
    counties = {f for s in STATES for f in mpc.state_counties(s)}
    stray = set(labels["fips"]) - counties
    assert not stray, f"labels outside TIGER's counties: {sorted(stray)}"
    return {
        fips: sorted(int(y) for y in group["year"])
        for fips, group in labels.groupby("fips")
    }


def fetch() -> None:
    if not LABELS.exists():
        nass.fetch(crop=CROP, years=YEARS, state_fips=STATES).to_parquet(LABELS, index=False)
    if not GRID.exists():
        ee.Initialize(project=env.get("EE_PROJECT"))
        grid = [weather.fetch(crop=CROP, years=YEARS, state_fips=s) for s in STATES]
        pandas.concat(grid, ignore_index=True).to_parquet(GRID, index=False)
    for path in (LABELS, GRID):
        t = weather.read(path)
        print(f"{path.name} {t.shape}, NaN cells {int(t.isna().sum().sum())}")
        print(per_state_year(t).to_string())
    for year in range(mpc.MPC_CDL_LAST + 1, YEARS[-1] + 1):
        for s in STATES:
            print(mpc.cropscape(year, s))
    reads = labelled()
    LIST.write_text("".join(f"{f} {' '.join(ranges(y))}\n" for f, y in sorted(reads.items())))
    # read back the way mpc --years will, so a bad run can't silently skip a label
    back = {
        fips: [y for r in runs for y in gee.year_range(r)]
        for fips, *runs in (line.split() for line in LIST.read_text().splitlines())
    }
    assert back == reads, "reads.txt does not expand back to the labelled county-years"
    print(f"{LIST}: {len(reads)} counties, {sum(map(len, reads.values()))} county-years")


def join() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; delete it first to rebuild")
    # mpc.fit fits whatever is on disk, so a county whose task failed would drop out silently
    missing = [
        f"{fips}/{year}"
        for fips, years in sorted(labelled().items())
        for year in years
        if not mpc.year_path(READS / fips[:2] / fips, CROP, year).exists()
    ]
    if missing:
        raise SystemExit(f"{len(missing)} county-years missing under {READS}: {missing[:20]}")
    gcvi = pandas.concat([mpc.fit(out=READS / s, crop=CROP) for s in STATES], ignore_index=True)
    gcvi.to_parquet(READS / f"gcvi_mpc_{CROP}_ksmosd.parquet", index=False)
    unfit = gcvi[gcvi[list(weather.HARMONIC_COLUMNS)].isna().any(axis=1)]
    print(f"{len(unfit)} county-years under Eq. 2's rank floor (dropped):")
    print(unfit[["fips", "year", "n_observations"]].to_string(index=False))
    table = weather.join(
        labels=weather.read(LABELS),
        gcvi=gcvi.drop(unfit.index),
        weather=weather.read(GRID),
        crop=CROP,
    ).sort_values(["year", "fips"], ignore_index=True)
    assert not table.duplicated(["fips", "year"]).any()
    # weather.join only counts these (and tolerates 5%): list every label left without a row
    labels = weather.read(LABELS)
    lost = labels.merge(table[["fips", "year"]], how="left", indicator=True)
    lost = lost[lost["_merge"] == "left_only"]
    print(f"{len(lost)} of {len(labels)} labels have no row:")
    print(lost[["fips", "year", weather.LABEL_COLUMN]].to_string(index=False))
    assert table.notna().all().all(), table.columns[table.isna().any()].tolist()
    table.to_parquet(OUT, index=False)
    print(per_state_year(table).to_string())
    print(f"\n{len(table):d} samples -> {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--join", action="store_true")
    join() if parser.parse_args().join else fetch()
