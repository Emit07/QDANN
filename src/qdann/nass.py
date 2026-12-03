"""County-year yields from USDA NASS Quick Stats: the labels of the source domain.

Yield is rebuilt as PRODUCTION / AREA HARVESTED rather than read from the YIELD statistic.
Below the state level wheat is published only per class (WINTER, SPRING, DURUM) and the
ALL CLASSES yield used at state level does not exist, so a county wheat yield has to be
reconstructed; doing the same for corn and soybeans keeps one code path and covers more
counties than the YIELD statistic does.

  uv run python -m qdann.nass --crop maize --years 2008-2018 --state 19
"""

import argparse
import collections
import csv
import http.client
import io
import logging
import pathlib
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas

from qdann import env

logger = logging.getLogger(__name__)


API_URL = "https://quickstats.nass.usda.gov/api/api_GET/"
# the API errors with "exceeds limit = 50000" rather than truncating
RECORD_LIMIT = 50000
RETRIES = 5
# a large query takes about a minute; a stalled socket must not hang a job for hours
TIMEOUT_S = 300
# a query matching no record is answered with HTTP 400 and this body rather than an empty
# CSV, so an unrecognised parameter value cannot be told apart from an empty result
EMPTY_RESULT_BODY = '{"error":["bad request - invalid query"]}'

HA_PER_ACRE = 0.40468564
KG_PER_LB = 0.45359237
KG_PER_TONNE = 1000
# 7 CFR 810 (US Grain Standards Act)
COMMODITY_TO_LB_PER_BUSHEL = {"CORN": 56, "SOYBEANS": 60, "WHEAT": 60}

# the paper's vocabulary on the left, the only spellings Quick Stats accepts on the right
CROP_TO_COMMODITY_DESC = {
    "maize": "CORN",
    "soybean": "SOYBEANS",
    "winter_wheat": "WHEAT",
}
# at county level corn and soybeans are published as ALL CLASSES; only wheat splits by class
CROP_TO_CLASS_DESC = {
    "maize": "ALL CLASSES",
    "soybean": "ALL CLASSES",
    "winter_wheat": "WINTER",
}
# corn is published for grain and for silage, which is harvested whole-plant and reported in
# TONS, so it carries no bushel weight
KEPT_UTIL_PRACTICE_DESCS = frozenset({"GRAIN", "ALL UTILIZATION PRACTICES"})
SUPPRESSED_VALUES = frozenset({"(D)", "(Z)", "(S)", "(NA)"})

DATA_DIR = pathlib.Path(__file__).parents[2] / "data"


def get_rows(params: tuple[tuple[str, str], ...]) -> list[dict[str, str]]:
    """GET one Quick Stats query, returning [] for the 400 that means "no records".
    A server error is retried with backoff: the gateway times out now and then (504)."""
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(
                f"{API_URL}?{urllib.parse.urlencode(params)}", timeout=TIMEOUT_S
            ) as response:
                body = response.read().decode()
            break
        except urllib.error.HTTPError as exc:
            body = exc.read().decode()
            if exc.code == 400 and body.strip() == EMPTY_RESULT_BODY:
                return []
            if exc.code >= 500 and attempt < RETRIES - 1:
                logger.warning("Quick Stats %d; retrying in %d s", exc.code, 10 * 2**attempt)
                time.sleep(10 * 2**attempt)
                continue
            # the key rides in the query string, so report the parameters without it
            redacted = [(name, value) for name, value in params if name != "key"]
            raise RuntimeError(
                f"Quick Stats {exc.code:d} on {redacted}: {body[:200]}"
            ) from None
        # a dropped or stalled connection (URLError wraps socket timeouts on connect)
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as exc:
            if attempt == RETRIES - 1:
                raise
            logger.warning("Quick Stats %s; retrying in %d s", exc, 10 * 2**attempt)
            time.sleep(10 * 2**attempt)
    rows = list(csv.DictReader(io.StringIO(body)))
    assert len(rows) < RECORD_LIMIT, (
        f"{len(rows):d} records hit the cap; split the query"
    )
    return rows


def get_fips(row: dict[str, str]) -> str | None:
    """Zero-padded five-digit county FIPS, or None for a row that names no county.

    `OTHER (COMBINED) COUNTIES` pools the counties withheld for confidentiality within an
    agricultural district and carries no ANSI code, so it cannot be placed on the map.
    """
    county_ansi = row["county_ansi"].strip()
    if not county_ansi:
        return None
    return f"{int(row['state_fips_code']):02d}{int(county_ansi):03d}"


def get_asd(row: dict[str, str]) -> str | None:
    """The record's agricultural district as "<state>-<asd_code>", or None without one."""
    asd_code = row.get("asd_code", "").strip()
    if not asd_code:
        return None
    return f"{int(row['state_fips_code']):02d}-{int(asd_code):02d}"


def kept(row: dict[str, str], unit_desc: str, crop: str) -> bool:
    """A published record of the crop's class and use, in `unit_desc`."""
    return (
        row["unit_desc"] == unit_desc
        and row["class_desc"] == CROP_TO_CLASS_DESC[crop]
        and row["util_practice_desc"] in KEPT_UTIL_PRACTICE_DESCS
        and row["Value"] not in SUPPRESSED_VALUES
    )


def state_totals(
    area_rows: list[dict[str, str]],
    production_rows: list[dict[str, str]],
    crop: str,
) -> pandas.DataFrame:
    """Harvested hectares and tonnes per state-year from STATE-level records (`fetch_rows`
    with agg_level "STATE"), by the same record filter as `totals`: the anchor for counties
    in no published county or pooled unit."""
    sums: dict[tuple[str, int], list[float]] = collections.defaultdict(lambda: [0.0, 0.0])
    seen: set[tuple[int, str, int]] = set()
    for index, rows, unit_desc in ((0, area_rows, "ACRES"), (1, production_rows, "BU")):
        for row in rows:
            if not kept(row, unit_desc, crop):
                continue
            key = (f"{int(row['state_fips_code']):02d}", int(row["year"]))
            # one record per state-year and statistic: a second (GRAIN beside ALL
            # UTILIZATION PRACTICES) would double the total
            assert (index, *key) not in seen, f"two {unit_desc} records for {key}"
            seen.add((index, *key))
            sums[key][index] += float(row["Value"].replace(",", ""))
    t_per_bushel = (
        COMMODITY_TO_LB_PER_BUSHEL[CROP_TO_COMMODITY_DESC[crop]] * KG_PER_LB / KG_PER_TONNE
    )
    return pandas.DataFrame.from_records(
        [
            {"state": state, "year": year, "area_ha": acres * HA_PER_ACRE,
             "production_t": bushels * t_per_bushel}
            for (state, year), (acres, bushels) in sorted(sums.items())
            if acres > 0 and bushels > 0
        ],
        columns=["state", "year", "area_ha", "production_t"],
    )


def totals(
    area_rows: list[dict[str, str]],
    production_rows: list[dict[str, str]],
    crop: str,
) -> pandas.DataFrame:
    """Harvested hectares and tonnes per published unit-year, plus each county's district.

    A unit is a county (`fips`), or, for an OTHER (COMBINED) COUNTIES row, the agricultural
    district whose withheld counties it pools (`fips` None). `asd` is "<state>-<asd_code>".
    Only a unit-year with both halves published keeps a row. `districts` maps every county
    any record names, including a suppressed one, to its district, so a withheld county can
    still be pooled with its district's combined row (from 2020, the statewide asd 99 row; #31).
    """
    sums: dict[tuple[str | None, str, int], list[float]] = collections.defaultdict(
        lambda: [0.0, 0.0]
    )
    districts: dict[str, str] = {}
    for index, rows, unit_desc in ((0, area_rows, "ACRES"), (1, production_rows, "BU")):
        for row in rows:
            fips = get_fips(row)
            asd = get_asd(row)
            if fips is not None and asd is not None:
                districts[fips] = asd
            if (fips is None and asd is None) or not kept(row, unit_desc, crop):
                continue
            # published values carry thousands separators
            sums[(fips, asd or "", int(row["year"]))][index] += float(
                row["Value"].replace(",", "")
            )

    t_per_bushel = (
        COMMODITY_TO_LB_PER_BUSHEL[CROP_TO_COMMODITY_DESC[crop]] * KG_PER_LB / KG_PER_TONNE
    )
    # bare area whose production is withheld would otherwise read as a yield of zero
    ret = pandas.DataFrame.from_records(
        [
            {
                "fips": fips,
                "asd": asd or None,
                "year": year,
                "area_ha": acres * HA_PER_ACRE,
                "production_t": bushels * t_per_bushel,
            }
            for (fips, asd, year), (acres, bushels) in sorted(
                sums.items(), key=lambda kv: (kv[0][0] or "", kv[0][1], kv[0][2])
            )
            if acres > 0 and bushels > 0
        ],
        columns=["fips", "asd", "year", "area_ha", "production_t"],
    )
    ret.attrs["districts"] = districts
    return ret


def to_yield_t_ha(
    area_rows: list[dict[str, str]],
    production_rows: list[dict[str, str]],
    crop: str,
) -> pandas.DataFrame:
    """Reduce raw AREA HARVESTED and PRODUCTION records to one yield per (county, year)."""
    df = totals(area_rows=area_rows, production_rows=production_rows, crop=crop)
    df = df[df["fips"].notna()]
    return pandas.DataFrame(
        {
            "fips": df["fips"],
            "year": df["year"],
            "yield_t_ha": df["production_t"] / df["area_ha"],
        }
    ).reset_index(drop=True)


def fetch_rows(
    crop: str, years: range, state_fips: tuple[str, ...], agg_level: str = "COUNTY"
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """The raw AREA HARVESTED and PRODUCTION records for one crop, county-level by default
    ("STATE" for `state_totals`)."""
    common = (
        ("key", env.get("USDA_NASS_API_KEY")),
        ("source_desc", "SURVEY"),
        ("sector_desc", "CROPS"),
        ("agg_level_desc", agg_level),
        ("freq_desc", "ANNUAL"),
        # keeps in-season forecasts out
        ("reference_period_desc", "YEAR"),
        # without this, irrigated and non-irrigated come back as separate rows and every
        # Great Plains wheat county triplicates
        ("prodn_practice_desc", "ALL PRODUCTION PRACTICES"),
        ("commodity_desc", CROP_TO_COMMODITY_DESC[crop]),
        *[("year", f"{year:d}") for year in years],
        *[("state_fips_code", fips) for fips in state_fips],
        ("format", "CSV"),
    )
    area_rows, production_rows = (
        get_rows(common + (("statisticcat_desc", statisticcat_desc),))
        for statisticcat_desc in ("AREA HARVESTED", "PRODUCTION")
    )
    logger.info(
        f"{len(area_rows):d} area and {len(production_rows):d} production records"
    )
    return area_rows, production_rows


def fetch(crop: str, years: range, state_fips: tuple[str, ...]) -> pandas.DataFrame:
    """County-year yields for one crop, as columns fips / year / yield_t_ha."""
    area_rows, production_rows = fetch_rows(crop=crop, years=years, state_fips=state_fips)
    return to_yield_t_ha(
        area_rows=area_rows, production_rows=production_rows, crop=crop
    )


def year_range(text: str) -> range:
    start, _, end = text.partition("-")
    return range(int(start), int(end or start) + 1)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--crop", choices=sorted(CROP_TO_COMMODITY_DESC), default="maize"
    )
    parser.add_argument("--years", type=year_range, default=year_range("2008-2018"))
    parser.add_argument("--state", nargs=argparse.ONE_OR_MORE, required=True)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()

    df = fetch(crop=args.crop, years=args.years, state_fips=tuple(args.state))
    out = args.out or DATA_DIR / f"nass_{args.crop}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(df.to_string())
    print(f"\n{len(df):d} rows -> {out}")
    print(df["yield_t_ha"].describe().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
