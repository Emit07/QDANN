"""Stage 1 of .claude/notes/yield_layer_plan.md: yield at every crop pixel of a county-year.

  uv run python -m qdann.predict --crop maize --year 2018 --county 19169 19015
  uv run python -m qdann.predict --crop maize --year 2018 --county 19169 --no-frames  # Sherlock task
  uv run python -m qdann.predict --crop maize --year 2018   # 5' products from what --out holds
  uv run python -m qdann.predict --crop maize --year 2018 --anchored-30m   # 30 m anchored maps

One MPC pass reads every crop pixel's Landsat series (`mpc.county_means(full=True)`); Eq. 2
is fit per pixel above `MIN_OBSERVATIONS` clear dates (15, AMBIGUITIES #28); each pixel takes its gridMET cell's
twenty weather features (`weather.cell_means`); the saved Stage 0 model
(data/models/qdann_<crop>.pt) gives q50 and the q10/q90 interval. Writes under --out:

  <fips>/qdann_<crop>_<year>.tif   30 m, bands q50, lo, hi in t/ha; NaN off the crop
                                   and where the fit is under the floor
  qdann-raw_<year>_P_<SPAM>.tif    5' frame: H x the cell's mean predicted yield
  qdann-anchored_<year>_P_<SPAM>.tif  each county's NASS production placed in proportion
                                   to predicted yield, so it sums to NASS per county
  qdann_<year>_{H,cov,Ylo,Yhi}_<SPAM>.tif  area and coverage as `export`; the cell's mean
                                   pixel interval, t/ha
  <fips>/qdann-anchored_<crop>_<year>.tif  (--anchored-30m) 30 m, band 1 q50 (fill included)
                                   times one factor per NASS unit, so the unit's mean is
                                   NASS's yield (#34); band 2 1 = own prediction, 0 = county
                                   fill. No low/high: within-county uncertainty is unmeasured
  <fips>/predict_<crop>_<year>.json  mean q50 vs NASS, coverage, the county fill, the model's
                                   sha256, and the run's time, memory and bytes. Written last:
                                   a county-year with one is done and is skipped on a rerun
  <fips>/features_<crop>_<year>.npz  the 27 features per crop pixel and the grid
                                   (`save_features`), so other weights apply offline

A county-year is redone if its json names another model. The 5' products need every
county of the state predicted by the loaded model (--allow-partial for a test subset).
--no-frames leaves them out, for array tasks that run side by side.

lo/hi carry the county-scale conformal margin from `tune`; at a pixel they are wider in
truth, so Ylo/Yhi are a floor on the uncertainty, not a calibrated interval. A pixel with
no prediction stays NaN in the COG and takes the county-feature prediction in the 5'
products: the same model on the county's mean series, as the source table is built
(`county_inputs`).
"""

import argparse
import hashlib
import json
import logging
import pathlib
import re
import resource
import time

import numpy
import pandas
import pyproj
import rasterio
import shapely
import torch
from rasterio.transform import Affine

from qdann import export, gee, harmonics, mpc, nass, tune, weather
from qdann.model import QDANN

logger = logging.getLogger(__name__)

# pixels per Eq. 2 solve: bounds the (pixels, dates) float64 GCVI copy and the 7x7 stacks
CHUNK = 100_000
# a pixel's clear-date floor, lowered from the target's 20 on 2026-11-26 (AMBIGUITIES #28):
# 15-20 dates agree with Ma et al. nearly as well as 20+, below 12 the fit degrades fast
MIN_OBSERVATIONS = 15


def load(
    crop: str, path: pathlib.Path | None = None, check: bool = True
) -> tuple[QDANN, dict]:
    """The shipped data/models/qdann_<crop>.pt, or another `tune.save` file at `path`.
    A file holding several seeds' weights loads as their `Ensemble`.

    `check` refuses a model trained on a non-MPC table (`check_reader`); pass False only
    to load a GEE-trained arm on purpose, for comparison."""
    path = weather.DATA_DIR / "models" / f"qdann_{crop}.pt" if path is None else path
    saved = torch.load(path, weights_only=False)
    saved["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    members = []
    for state_dict in saved.get("state_dicts") or [saved["state_dict"]]:
        members.append(QDANN(len(saved["features"]), dropout=saved["dropout"], intervals=True))
        members[-1].load_state_dict(state_dict)
    model = members[0] if len(members) == 1 else Ensemble(members)
    logger.info("%s: %s", path.name, saved.get("provenance", "no provenance recorded"))
    if check:
        check_reader(saved)
    return model.eval(), saved


class Ensemble(torch.nn.Module):
    """Several seeds' heads, outputs averaged (AMBIGUITIES #32): q50, and q10/q90 each
    averaged across seeds."""

    def __init__(self, members: list[QDANN]) -> None:
        super().__init__()
        self.members = torch.nn.ModuleList(members)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(torch.stack(o).mean(0) for o in zip(*(m(x) for m in self.members)))


def check_reader(saved: dict) -> None:
    """The pixels here come from MPC, so the model's county table must too: a GEE-trained
    head on MPC pixels is silently flat (AMBIGUITIES #27). Checkpoints saved before
    `tune.save` recorded provenance pass with a warning."""
    inputs = saved.get("provenance", {}).get("inputs") or [None]
    if not isinstance(inputs[0], dict):
        logger.warning("checkpoint records no source table; cannot confirm it is MPC")
        return
    # ponytail: a filename tripwire, not identity; compare sha256 against the MPC table
    # if renamed copies ever appear
    name = pathlib.Path(inputs[0]["path"]).name
    if "mpc" not in name:
        raise SystemExit(f"model was trained on {name}, not an MPC source table (AMBIGUITIES #27)")


def landsat7_last(saved: dict) -> int | None:
    """The last year the model's source table kept Landsat 7 (#30), from the `_l7_<year>`
    in its name: pixels must be read with the same scenes (#27). None keeps every year."""
    inputs = saved.get("provenance", {}).get("inputs") or [None]
    if not isinstance(inputs[0], dict):
        return None
    # ponytail: the table name is the only record of the cutoff; store it in provenance
    # once a new checkpoint is saved
    match = re.search(r"_l7_(\d{4})", pathlib.Path(inputs[0]["path"]).name)
    return int(match.group(1)) if match else None


def pixel_harmonics(pixels: mpc.Pixels, crop: str, year: int) -> numpy.ndarray:
    """(crop pixels, 7) Eq. 2 coefficients, `gee.clean`'s masking applied per pixel."""
    t = gee.normalized_time(pandas.Series(pixels.dates), crop=crop, year=year).to_numpy()
    ret = numpy.empty((len(pixels.green), len(weather.HARMONIC_COLUMNS)))
    for i in range(0, len(ret), CHUNK):
        green = pixels.green[i : i + CHUNK].astype(float)
        nir = pixels.nir[i : i + CHUNK].astype(float)
        with numpy.errstate(invalid="ignore", divide="ignore"):
            # Eq. 1, NaN where gee.clean would drop the date
            gcvi = numpy.where(green > gee.MIN_GREEN_REFLECTANCE, nir / green - 1, numpy.nan)
        ret[i : i + CHUNK] = harmonics.fit_many(
            t=t, y=gcvi, min_observations=MIN_OBSERVATIONS
        )
    return ret


def lonlat(pixels: mpc.Pixels) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Crop-pixel centres in degrees, in the order of `pixels.green`'s rows."""
    rows, cols = numpy.nonzero(pixels.crop)
    xs, ys = pixels.on.transform @ (cols + 0.5, rows + 0.5)
    return pyproj.Transformer.from_crs(
        pixels.on.crs, "EPSG:4326", always_xy=True
    ).transform(xs, ys)


def apply(
    model: QDANN, saved: dict, features: pandas.DataFrame
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """q50, lo, hi in t/ha per row; NaN where any feature is missing."""
    x = features[saved["features"]].to_numpy()
    ok = numpy.isfinite(x).all(axis=1)
    x = torch.tensor(
        (x[ok] - saved["feature_mean"]) / saved["feature_std"], dtype=torch.float32
    )
    with torch.no_grad():
        yhat, _, bounds = model(x)
    scale = lambda v: (v * saved["label_std"] + saved["label_mean"]).numpy()  # noqa: E731
    q50, q10, q90 = scale(yhat), scale(bounds[:, 0]), scale(bounds[:, 1])
    margin = saved["conformal_margin"]
    out = numpy.full((3, len(features)), numpy.nan)
    out[0, ok] = q50
    out[1, ok] = numpy.minimum(q10, q50) - margin
    out[2, ok] = numpy.maximum(q90, q50) + margin
    return out[0], out[1], out[2]


def county_inputs(long: pandas.DataFrame, crop: str) -> pandas.DataFrame:
    """Eq. 2 on each county's mean series, by fips, as `mpc.fit` builds the source table
    (sliver dates dropped, the rank floor)."""
    long = long[long["n_clear"] >= mpc.SLIVER * long["n_crop"]]
    fitted = gee.fit_table(long=gee.clean(long), crop=crop)
    return fitted.set_index("fips")[list(weather.HARMONIC_COLUMNS)]


def save_features(
    features: pandas.DataFrame, pixels: mpc.Pixels, path: pathlib.Path
) -> None:
    """~80 MB per county-year: float32 features in the order of `pixels.crop`'s True
    cells, the mask, and the grid it lies on."""
    path.parent.mkdir(parents=True, exist_ok=True)
    numpy.savez(
        path,
        features=features.to_numpy(numpy.float32),
        columns=numpy.array(features.columns, dtype=str),
        crop=pixels.crop,
        transform=numpy.array(tuple(pixels.on.transform)[:6]),
        crs=pixels.on.crs.to_wkt(),
    )


def load_grid(path: pathlib.Path) -> tuple[numpy.ndarray, mpc.Grid]:
    """`save_features`'s crop mask and grid, without reading the features."""
    with numpy.load(path) as f:
        crop = f["crop"]
        return crop, mpc.Grid(
            crs=pyproj.CRS.from_wkt(str(f["crs"])),
            transform=Affine(*f["transform"]),
            width=crop.shape[1],
            height=crop.shape[0],
        )


def load_features(path: pathlib.Path) -> tuple[pandas.DataFrame, numpy.ndarray, mpc.Grid]:
    """`save_features`'s features, crop mask and grid."""
    with numpy.load(path) as f:
        features = pandas.DataFrame(f["features"], columns=f["columns"].tolist())
    return features, *load_grid(path)


def sample_pixels(
    path: pathlib.Path, m: int, seed: int
) -> tuple[pandas.DataFrame, int, int]:
    """m of `save_features`'s pixels with every feature present (under-floor pixels are
    NaN), drawn with replacement so a bag smaller than m keeps an unbiased mean; and the
    crop and valid pixel counts. No valid pixel gives an empty frame."""
    features, crop, _ = load_features(path)
    valid = features[numpy.isfinite(features.to_numpy()).all(axis=1)]
    if valid.empty:
        return valid, int(crop.sum()), 0
    pick = numpy.random.default_rng(seed).integers(len(valid), size=m)
    return valid.iloc[pick].reset_index(drop=True), int(crop.sum()), len(valid)


def write_cog(
    bands: numpy.ndarray, pixels: mpc.Pixels, path: pathlib.Path,
    names: tuple[str, ...] = ("q50", "lo", "hi"),
) -> None:
    grid = numpy.full((len(bands), pixels.on.height, pixels.on.width), numpy.nan, "float32")
    grid[:, pixels.crop] = bands
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="COG",
        width=pixels.on.width,
        height=pixels.on.height,
        count=len(bands),
        dtype="float32",
        crs=pixels.on.crs,
        transform=pixels.on.transform,
        nodata=numpy.nan,
        compress="deflate",
    ) as dst:
        dst.write(grid)
        dst.descriptions = names


def cell_sums(
    pixels: mpc.Pixels, *weights: numpy.ndarray
) -> tuple[numpy.ndarray, list[numpy.ndarray]]:
    """`export.cell_counts`'s cells, with each weight summed per cell."""
    cells, inverse = numpy.unique(export.cell_index(pixels.crop, pixels.on), return_inverse=True)
    return cells, [numpy.bincount(inverse, w, minlength=len(cells)) for w in weights]


def frames(
    county: dict[str, tuple[mpc.Pixels, numpy.ndarray, numpy.ndarray, numpy.ndarray]],
    stats: pandas.DataFrame,
    districts: dict[str, str],
) -> dict[str, numpy.ndarray]:
    """The 5' grids for one crop-year from each county's pixels and (q50, lo, hi)."""
    counts, yields, lo, hi = {}, {}, {}, {}
    for fips, (pixels, q50, low, high) in county.items():
        fill = lambda v: numpy.where(numpy.isfinite(v), v, numpy.nanmean(v))  # noqa: E731
        ones = numpy.ones(len(q50))
        cells, (n, y, l, h) = cell_sums(pixels, ones, fill(q50), fill(low), fill(high))
        counts[fips], yields[fips] = (cells, n), (cells, y)
        lo[fips], hi[fips] = (cells, l), (cells, h)
    base = export.spread(counts, stats, districts)
    anchored = export.spread(yields, stats, districts)
    size = export.FRAME[0] * export.FRAME[1]
    n, y, l, h = (numpy.zeros(size) for _ in range(4))
    for fips in counts:
        numpy.add.at(n, counts[fips][0], counts[fips][1])
        numpy.add.at(y, yields[fips][0], yields[fips][1])
        numpy.add.at(l, lo[fips][0], lo[fips][1])
        numpy.add.at(h, hi[fips][0], hi[fips][1])
    with numpy.errstate(invalid="ignore", divide="ignore"):
        mean = lambda v: numpy.where(n > 0, v / n, 0.0).reshape(export.FRAME)  # noqa: E731
        return {
            "raw_P": base["H"] * mean(y),
            "anchored_P": anchored["P"],
            "H": base["H"],
            "cov": base["cov"],
            "Ylo": mean(l),
            "Yhi": mean(h),
        }


def bytes_read() -> int:
    """Bytes received by the machine's network interfaces: /proc/self/io misses libcurl's
    socket reads, so this counts everything, and is only a measure on an otherwise idle
    connection."""
    lines = pathlib.Path("/proc/net/dev").read_text().splitlines()[2:]
    return sum(
        int(rest.split()[0]) for name, rest in (line.split(":", 1) for line in lines)
        if name.strip() != "lo"
    )


def county_json(out: pathlib.Path, fips: str, crop: str, year: int) -> pathlib.Path:
    return out / fips / f"predict_{crop}_{year}.json"


def done_by(out: pathlib.Path, fips: str, crop: str, year: int, model_sha256: str) -> bool:
    """Whether the county-year's outputs are on disk from this model; another model's are
    redone in place."""
    path = county_json(out, fips, crop, year)
    return path.exists() and json.loads(path.read_text())["model_sha256"] == model_sha256


def write_json(out: pathlib.Path, fips: str, crop: str, year: int, report: dict) -> None:
    path = county_json(out, fips, crop, year)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".part").write_text(json.dumps(report, indent=2))
    path.with_suffix(".part").rename(path)


def predict_counties(
    model: QDANN, saved: dict, crop: str, year: int, fips: list[str], out: pathlib.Path,
    workers: int = 1, labels_path: pathlib.Path | None = None,
) -> None:
    """One MPC read of `fips` (one state); per county the COG, the features and, last,
    the json. A county with no crop pixels that year gets only a json (`crop_pixels` 0).
    `labels_path` (default data/nass_<crop>.parquet) only fills the json's `nass_yield`."""
    counties = mpc.state_counties(fips[0][:2], tuple(fips))
    l7 = landsat7_last(saved)
    started, read_before = time.monotonic(), bytes_read()
    with rasterio.Env(**mpc.GDAL_ENV):
        long, ids, _, series = mpc.county_means(
            crop=crop, year=year, counties=counties, full=True, landsat7_last=l7,
            workers=workers,
        )
    if missing := sorted(set(fips) - set(series)):
        raise SystemExit(f"{year}: no pixel series for {' '.join(missing)}")
    read_s, read_bytes = time.monotonic() - started, bytes_read() - read_before
    logger.info("read %d dates in %.0f s, %.2f GB", long["date"].nunique(), read_s, read_bytes / 1e9)

    run = {
        # for the whole run, shared by its counties
        "dates": int(long["date"].nunique()),
        # a scene dropped as unreadable shows here, not only in the log
        "scenes": len(ids),
        "landsat7_last": l7,
        "code": tune.provenance(),
        "read_s": read_s,
        # machine-wide, see bytes_read
        "received_gb": read_bytes / 1e9,
        "counties_in_run": len(series),
        "workers": workers,
    }
    # done, with nothing to place: load_year counts it and skips it
    for fips_ in sorted(f for f, p in series.items() if not p.crop.any()):
        write_json(out, fips_, crop, year, {"model_sha256": saved["sha256"], "crop_pixels": 0} | run)
    series = {f: p for f, p in series.items() if p.crop.any()}
    if not series:
        return
    region = shapely.union_all([counties[f] for f in series])
    cells = weather.cell_means(crop=crop, year=year, bounds=region.bounds)
    labels = weather.read(labels_path or weather.DATA_DIR / f"nass_{crop}.parquet")
    labels = labels[labels["year"] == year].set_index("fips")[weather.LABEL_COLUMN]
    county_harmonics = county_inputs(long, crop=crop)
    for fips_, pixels in series.items():
        # the json marks a county-year done, so it goes first and comes back last
        county_json(out, fips_, crop, year).unlink(missing_ok=True)
        t0 = time.monotonic()
        features = pandas.DataFrame(
            pixel_harmonics(pixels, crop=crop, year=year),
            columns=list(weather.HARMONIC_COLUMNS),
        ).join(cells.at(*lonlat(pixels)))
        save_features(
            features[saved["features"]], pixels, out / fips_ / f"features_{crop}_{year}.npz"
        )
        q50, lo, hi = apply(model, saved, features)
        write_cog(numpy.stack([q50, lo, hi]), pixels, out / fips_ / f"qdann_{crop}_{year}.tif")
        # the county row's weather is the mean over its crop pixels, against the source
        # table's mean over gridMET cells (weather.county_means): near equal in crop counties
        # reindex: a county whose every date was dropped has no fit, so NaN and the pixel mean
        row = county_harmonics.reindex([fips_]).reset_index(drop=True).join(
            features[list(weather.weather_columns(crop))].mean().to_frame().T
        )
        fill = [v[0] for v in apply(model, saved, row)]
        if numpy.isnan(fill[0]):
            fill = [numpy.nanmean(v) for v in (q50, lo, hi)]
        report = {
            "model_sha256": saved["sha256"],
            "fill": [float(v) for v in fill],
            "crop_pixels": len(q50),
            "predicted_share": float(numpy.isfinite(q50).mean()),
            "mean_q50": float(numpy.nanmean(q50)),
            "county_q50": float(fill[0]),
            "filled_mean_q50": float(numpy.where(numpy.isfinite(q50), q50, fill[0]).mean()),
            "nass_yield": float(labels.get(fips_, numpy.nan)),
            "pixel_sd_q50": float(numpy.nanstd(q50)),
            "mean_interval_width": float(numpy.nanmean(hi - lo)),
            "fit_and_predict_s": time.monotonic() - t0,
            # kilobytes on Linux
            "max_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        } | run
        logger.info("%s: %s", fips_, report)
        write_json(out, fips_, crop, year, report)


def load_county(
    out: pathlib.Path, fips: str, crop: str, year: int
) -> tuple[str, tuple[mpc.Pixels, numpy.ndarray, numpy.ndarray, numpy.ndarray]]:
    """The model's sha256, and one county-year as `frames` takes it: unpredicted pixels
    carry the county fill."""
    report = json.loads(county_json(out, fips, crop, year).read_text())
    crop_mask, grid = load_grid(out / fips / f"features_{crop}_{year}.npz")
    with rasterio.open(out / fips / f"qdann_{crop}_{year}.tif") as src:
        bands = src.read()[:, crop_mask].astype(float)
    filled = (numpy.where(numpy.isfinite(v), v, f) for v, f in zip(bands, report["fill"]))
    # frames reads only the mask and grid, so the series are left out
    return report["model_sha256"], (mpc.Pixels(grid, crop_mask, None, None, None), *filled)


def nass_totals(out: pathlib.Path, crop: str, state: str) -> pandas.DataFrame:
    """`nass.totals` for the state over the CDL era, district map in `attrs`, fetched once
    into `out` and reused by every year's products, so they all rest on one NASS pull
    (and a cluster job needs neither the API key nor the API: copy the file in)."""
    path = out / f"nass_totals_{crop}_{state}.parquet"
    if not path.exists():
        area_rows, production_rows = nass.fetch_rows(
            crop=crop, years=export.DISTRICT_YEARS, state_fips=(state,)
        )
        stats = nass.totals(area_rows=area_rows, production_rows=production_rows, crop=crop)
        stats.to_parquet(path.with_suffix(".part"))
        path.with_suffix(".part").rename(path)
    stats = pandas.read_parquet(path)
    assert "districts" in stats.attrs, f"{path} lost its district map"
    return stats


def nass_state_totals(out: pathlib.Path, crop: str, state: str) -> pandas.DataFrame:
    """`nass.state_totals` over the CDL era, cached in `out` as `nass_totals` is."""
    path = out / f"nass_state_totals_{crop}_{state}.parquet"
    if not path.exists():
        area_rows, production_rows = nass.fetch_rows(
            crop=crop, years=export.DISTRICT_YEARS, state_fips=(state,), agg_level="STATE"
        )
        stats = nass.state_totals(area_rows=area_rows, production_rows=production_rows, crop=crop)
        stats.to_parquet(path.with_suffix(".part"))
        path.with_suffix(".part").rename(path)
    return pandas.read_parquet(path)


def load_year(
    out: pathlib.Path, crop: str, year: int, model_sha256: str, allow_partial: bool = False
) -> tuple[dict, pandas.DataFrame, dict[str, str]]:
    """Every county-year under `out` that has its json (`load_county`), with that year's
    NASS totals and district map: all from the model `model_sha256`, and every county of
    the state unless `allow_partial`."""
    done = sorted(p.parent.name for p in out.glob(f"*/predict_{crop}_{year}.json"))
    if not done:
        raise SystemExit(f"no predict_{crop}_{year}.json under {out}")
    states = {fips[:2] for fips in done}
    assert len(states) == 1, f"one state per frame set, got {sorted(states)}"
    if (missing := sorted(set(mpc.state_counties(*states)) - set(done))) and not allow_partial:
        raise SystemExit(f"{year}: {len(missing)} counties not predicted: {' '.join(missing)}")
    reports = {f: json.loads(county_json(out, f, crop, year).read_text()) for f in done}
    if stale := sorted(f for f, r in reports.items() if r["model_sha256"] != model_sha256):
        raise SystemExit(f"{year}: {' '.join(stale)} predicted by another model; rerun them")
    # a county without the crop that year is done, with nothing to place
    county = {f: load_county(out, f, crop, year)[1] for f, r in reports.items() if r["crop_pixels"]}
    stats = nass_totals(out, crop, *states)
    districts = stats.attrs["districts"]
    # the whole year: pooled rows (district "combined counties", the statewide 99 row from
    # 2020, #31) have no fips, and carry the counties NASS withholds
    return county, stats[stats["year"] == year], districts


def write_frames(
    out: pathlib.Path, crop: str, year: int, model_sha256: str, allow_partial: bool = False
) -> None:
    """The 5' products from `load_year`."""
    county, stats, districts = load_year(out, crop, year, model_sha256, allow_partial)
    spam = export.CROP_TO_SPAM[crop]
    for name, grid in frames(county, stats, districts).items():
        prefix = {"raw_P": "qdann-raw", "anchored_P": "qdann-anchored"}.get(name, "qdann")
        export.write(grid, out / f"{prefix}_{year}_{name.split('_')[-1]}_{spam}.tif")
    logger.info("%d 5' products from %d counties: %s", year, len(county), " ".join(county))


def anchor(
    county: dict[str, tuple[mpc.Pixels, numpy.ndarray, numpy.ndarray, numpy.ndarray]],
    stats: pandas.DataFrame,
    districts: dict[str, str],
    state: pandas.Series | None = None,
) -> tuple[dict[str, numpy.ndarray], dict[str, str]]:
    """Each county's pixel q50 (fill included) times one factor per NASS unit, so the unit's
    mean pixel yield is NASS's yield (#34): the 30 m form of `frames`' anchored_P, which
    places production in proportion to q50 and area evenly over the unit's pixels. A pooled
    unit's counties share a factor, so the model's differences between them survive.

    A county in no published unit takes the state's factor, NASS's state yield (`state`, a
    `nass.state_totals` row) over the mean q50 of all the state's pixels (`county` is one
    state), so it keeps the model's level against the rest of the state (#35). Without a
    state row it is left out. Also returns each county's tier: county, pool or state."""
    out, tiers = {}, {}
    for unit, (row, members) in export.pools(list(county), stats, districts).items():
        q50 = numpy.concatenate([county[f][1] for f in members])
        # a county whose fill is NaN (no fit, no pixel) must not blank its whole pool
        if numpy.isnan(q50).all():
            logger.warning("%s: no prediction in %s, no anchored map", row.name, " ".join(members))
            continue
        factor = row["production_t"] / row["area_ha"] / numpy.nanmean(q50)
        out |= {f: county[f][1] * factor for f in members}
        tiers |= {f: "county" if unit == f else "pool" for f in members}
    left = [f for f in county if f not in out]
    if left and state is not None:
        q50 = numpy.concatenate([c[1] for c in county.values()])
        if numpy.isfinite(q50).any():
            factor = state["production_t"] / state["area_ha"] / numpy.nanmean(q50)
            out |= {f: county[f][1] * factor for f in left}
            tiers |= {f: "state" for f in left}
    return out, tiers


def write_anchored_30m(
    out: pathlib.Path, crop: str, year: int, model_sha256: str, allow_partial: bool = False
) -> None:
    """Per county `<fips>/qdann-anchored_<crop>_<year>.tif`: band 1 the anchored yield
    (t/ha), band 2 1 where the pixel has its own prediction and 0 where it took the county
    fill. No low/high bands: anchoring removes the county-level error the margin was
    calibrated for, and what is left within the county is unmeasured (#34)."""
    county, stats, districts = load_year(out, crop, year, model_sha256, allow_partial)
    states = nass_state_totals(out, crop, next(iter(county))[:2]) if county else None
    rows = states[states["year"] == year] if states is not None else []
    maps, tiers = anchor(county, stats, districts, rows.iloc[0] if len(rows) else None)
    # which NASS level set each county's level: jdLUC should know a state-tier county
    tiers |= {f: "none" for f in county if f not in tiers}
    (out / f"anchor_{crop}_{year}.json").write_text(json.dumps(dict(sorted(tiers.items())), indent=1))
    for fips, anchored in maps.items():
        pixels = county[fips][0]
        with rasterio.open(out / fips / f"qdann_{crop}_{year}.tif") as src:
            predicted = numpy.isfinite(src.read(1)[pixels.crop]).astype(float)
        write_cog(numpy.stack([anchored, predicted]), pixels,
                  out / fips / f"qdann-anchored_{crop}_{year}.tif", ("yield_anchored", "predicted"))
    if left := sorted(set(county) - set(maps)):
        logger.warning("%d: no NASS unit for %s, no anchored map", year, " ".join(left))
    logger.info("%d 30 m anchored maps from %d counties", year, len(county))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", choices=sorted(export.CROP_TO_SPAM), default="maize")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument(
        "--county", nargs="+", default=[],
        help="five-digit FIPS to read; without it only the 5' products are rebuilt",
    )
    parser.add_argument("--out", type=pathlib.Path, default=gee.DATA_DIR / "predict")
    parser.add_argument(
        "--no-frames", action="store_true", help="per-county outputs only (array tasks)"
    )
    parser.add_argument(
        "--allow-partial", action="store_true", help="5' products from a subset of counties"
    )
    parser.add_argument(
        "--anchored-30m", action="store_true",
        help="write the per-county 30 m anchored maps instead of the 5' products",
    )
    parser.add_argument("--workers", type=mpc.workers, default=1, help="dates read at once")
    parser.add_argument(
        "--model", type=pathlib.Path, help="a `tune.save` file; default data/models/qdann_<crop>.pt"
    )
    parser.add_argument(
        "--labels", type=pathlib.Path,
        help="NASS labels for the json's nass_yield; default data/nass_<crop>.parquet",
    )
    args = parser.parse_args()

    model, saved = load(args.crop, args.model)
    assert len({f[:2] for f in args.county}) <= 1, "one state per run"
    todo = [f for f in args.county if not done_by(args.out, f, args.crop, args.year, saved["sha256"])]
    if skipped := sorted(set(args.county) - set(todo)):
        logger.info("%d: already done, skipping %s", args.year, " ".join(skipped))
    if todo:
        predict_counties(
            model, saved, args.crop, args.year, todo, args.out, args.workers, args.labels
        )
    if args.anchored_30m:
        write_anchored_30m(args.out, args.crop, args.year, saved["sha256"], args.allow_partial)
    elif not args.no_frames:
        write_frames(args.out, args.crop, args.year, saved["sha256"], args.allow_partial)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
