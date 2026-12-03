"""Synthetic domain shift with known target labels, to verify QDANN end to end.

Section 3.1 argues the scale transfer is a marginal shift with a stable posterior:
p_s(x) != p_t(x) while p_s(y|x) ~= p_t(y|x). This generator reproduces exactly that and
nothing else -- it is a diagnostic, not a simulation of maize.

Because the generator supplies target labels, this measures what the real pipeline cannot:
whether the adversarial branch recovers accuracy that a source-only model loses.

  uv run python -m qdann.synth
  uv run python -m qdann.synth --sweep data/synth/sweep.jsonl --workers 3

`--sweep` runs the second generator, `make_bags`: counties built by averaging pixels, the
aggregation shift of .claude/FUTURE.md, with every pixel's label known. It scores the plain
head, target mixing, DANN and the bag loss on held-out counties' pixels.
"""

import argparse
import concurrent.futures
import itertools
import json
import pathlib

import numpy
import torch

from qdann import train


N_FEATURES = 27
N_SIGNAL = 6


def make_domains(
    n: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Draw a source and a target domain sharing one y|x but differing in p(x).

    Yield depends only on the first N_SIGNAL features, identically in both domains. The
    remaining features are nuisance: in the source they track the yield, so a source-only
    model is rewarded for reading them, and in the target they are shifted and carry
    nothing. Discarding them is what domain-invariance buys.
    """
    generator = torch.Generator().manual_seed(seed)

    def sample(count: int, spurious: bool) -> tuple[torch.Tensor, torch.Tensor]:
        signal = torch.randn(count, N_SIGNAL, generator=generator)
        y = signal @ weights + 0.3 * signal[:, 0] ** 2
        nuisance = torch.randn(count, N_FEATURES - N_SIGNAL, generator=generator)
        nuisance += y.unsqueeze(1) if spurious else 2.0
        return torch.cat([signal, nuisance], dim=1), y

    weights = torch.randn(N_SIGNAL, generator=generator)
    source_x, source_y = sample(count=n, spurious=True)
    target_x, target_y = sample(count=n, spurious=False)
    # standardized on source alone, so the shift survives into the model (.claude/AMBIGUITIES.md #4)
    mean, std = source_x.mean(dim=0), source_x.std(dim=0)
    return (source_x - mean) / std, source_y, (target_x - mean) / std, target_y


def evaluate(n: int = 2000, seed: int = 0) -> dict[str, float]:
    source_x, source_y, target_x, target_y = make_domains(n=n, seed=seed)
    scores = {}
    for name, adversarial in (("source_only", False), ("qdann", True)):
        model = train.fit(
            source_x=source_x,
            source_y=source_y,
            target_x=target_x,
            adversarial=adversarial,
            seed=seed,
        )
        with torch.no_grad():
            scores[name] = train.r_squared(y=target_y, yhat=model(target_x)[0])
    return scores


TRUTHS = ("linear", "quadratic", "tanh")
# the floor study: per-pixel fit noise 0.59 t/ha against a within-county SD of ~1.5
NOISE = 0.4


def make_bags(
    n_counties: int, m: int, s: float, truth: str, noise: float, seed: int
) -> dict[str, torch.Tensor]:
    """Counties as means of their pixels: x = mu_c + s * eps, y = x.w + g(x_0).

    g is 0 ("linear"), 0.5 x_0^2 ("quadratic": a county-mean head is off by a constant
    only) or 2 tanh(x_0) ("tanh": saturating, so it is off in pattern too). The model sees
    pixels with fit noise, noise * s per feature, which is about `noise` of the
    within-county yield SD; labels and county means are clean, as a county row's fit to
    the county-mean series nearly is. Returns pixels x (C, m, F), their clean y (C, m),
    and the county means xbar (C, F), ybar (C,).
    """
    generator = torch.Generator().manual_seed(seed)
    w = torch.randn(N_SIGNAL, generator=generator)
    mu = torch.randn(n_counties, 1, N_SIGNAL, generator=generator)
    clean = mu + s * torch.randn(n_counties, m, N_SIGNAL, generator=generator)
    curve = {
        "linear": torch.zeros_like(clean[..., 0]),
        "quadratic": 0.5 * clean[..., 0] ** 2,
        "tanh": 2 * torch.tanh(clean[..., 0]),
    }[truth]
    y = clean @ w + curve
    x = clean + noise * s * torch.randn(clean.shape, generator=generator)
    return {"x": x, "y": y, "xbar": clean.mean(dim=1), "ybar": y.mean(dim=1)}


def score_pixels(model, x: torch.Tensor, y: torch.Tensor, xbar_train: torch.Tensor) -> dict:
    """Within-county pattern (`train.demeaned`) on held-out pixels, and the pattern error
    (each county's mean removed from prediction and truth) binned by how far a pixel lies
    outside the training counties' x-bar range."""
    n, m, f = x.shape
    with torch.no_grad():
        yhat = model(x.reshape(-1, f))[0].numpy()
    truth = y.reshape(-1).numpy()
    ret = train.demeaned(numpy.repeat(numpy.arange(n), m), yhat, truth)
    lo, hi = xbar_train.min(dim=0).values, xbar_train.max(dim=0).values
    flat = x.reshape(-1, f)
    outside = torch.maximum(flat - hi, lo - flat).clamp(min=0).max(dim=1).values.numpy()
    centre = lambda v: (v.reshape(n, m) - v.reshape(n, m).mean(axis=1, keepdims=True)).reshape(-1)  # noqa: E731
    err = centre(yhat) - centre(truth)
    for name, mask in (("inside", outside == 0), ("out_0_1", (outside > 0) & (outside <= 1)),
                       ("out_1+", outside > 1)):
        ret[f"rmse_{name}"] = float(numpy.sqrt((err[mask] ** 2).mean())) if mask.any() else None
        ret[f"share_{name}"] = float(mask.mean())
    return ret


def run_cell(
    s: float, truth: str, noise: float, seed: int, steps: int = 6000,
    n_train: int = 300, n_test: int = 100, m: int = 200,
) -> list[dict]:
    """Every arm on one sweep cell and seed, each trained for `steps` optimizer steps."""
    data = make_bags(n_counties=n_train + n_test, m=m, s=s, truth=truth, noise=noise, seed=seed)
    tr, te = slice(0, n_train), slice(n_train, None)
    # one scaler for pixels and county means, from the training pixels; labels on the
    # training counties
    flat = data["x"][tr].reshape(-1, N_SIGNAL)
    mean, std = flat.mean(dim=0), flat.std(dim=0)
    ymean, ystd = data["ybar"][tr].mean(), data["ybar"][tr].std()
    x, xbar = (data["x"] - mean) / std, (data["xbar"] - mean) / std
    y, ybar = (data["y"] - ymean) / ystd, (data["ybar"] - ymean) / ystd
    pixels = x[tr].reshape(-1, N_SIGNAL)
    # `fit`'s steps an epoch at its batch of 256; it drops a trailing batch of one
    assert n_train % 256 != 1, "fit would drop a batch and take fewer steps than fit_bags"
    epochs = steps // ((n_train + 255) // 256)
    cell = {"s": s, "truth": truth, "noise": noise, "seed": seed, "steps": steps}
    rows = []
    for arm, kwargs in (
        ("plain", {}),
        ("mixed", {"target_x": pixels}),
        ("dann", {"target_x": pixels, "adversarial": True}),
    ):
        # dropout 0, as `fit_bags`: the arms differ only in what they train on
        model = train.fit(source_x=xbar[tr], source_y=ybar[tr], quantile=False,
                          epochs=epochs, seed=seed, dropout=0.0, **kwargs)
        rows.append(cell | {"arm": arm} | score_pixels(model, x[te], y[te], xbar[tr]))
    # the drift trace reads the first 50 training counties' own pixel truth, never the
    # test counties: it is a diagnostic, and `steps` is fixed in advance, not read off it
    seen = slice(0, 50)
    for arm, debias in (("bag", True), ("bag_nodebias", False)):
        trace = []
        model = train.fit_bags(
            bag_x=x[tr], bag_y=ybar[tr], steps=steps, seed=seed, debias=debias,
            on_step=lambda step, model: trace.append(
                (step, score_pixels(model, x[seen], y[seen], xbar[tr])["sd_ratio"])),
        )
        rows.append(cell | {"arm": arm, "sd_ratio_by_step": trace}
                    | score_pixels(model, x[te], y[te], xbar[tr]))
    return rows


def sweep_cells(seeds: int = 3) -> list[dict]:
    grid = [{"s": s, "truth": t, "noise": 0.0} for s, t in itertools.product((0.5, 1.0, 2.0), TRUTHS)]
    grid += [{"s": 1.0, "truth": t, "noise": NOISE} for t in ("quadratic", "tanh")]
    return [c | {"seed": seed} for c in grid for seed in range(seeds)]


def sweep(out: pathlib.Path, workers: int, steps: int, cell: int | None = None) -> None:
    """All cells (or only `sweep_cells()[cell]`, one Sherlock array task), one json line
    per arm, appended as each cell finishes; cells already in `out` are skipped, so a
    killed sweep resumes. The cache is valid only for unchanged code."""
    key = lambda c: (c["s"], c["truth"], c["noise"], c["seed"], c["steps"])  # noqa: E731
    done = {key(json.loads(line)) for line in out.read_text().splitlines()} if out.exists() else set()
    cells = sweep_cells() if cell is None else [sweep_cells()[cell]]
    todo = [c for c in cells if key(c | {"steps": steps}) not in done]
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = []
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(run_cell, steps=steps, **c): c for c in todo}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            # one failed cell is logged, and the others are still written
            try:
                rows = future.result()
            except Exception as error:  # noqa: BLE001
                failed.append(futures[future])
                print(f"cell {futures[future]} failed: {error!r}", flush=True)
                continue
            with out.open("a") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
            print(f"{i}/{len(todo)} cells", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} cells failed: {failed}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", type=pathlib.Path, help="jsonl to append the sweep to")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--cell", type=int, help="run only sweep_cells()[CELL]")
    parser.add_argument("--n-cells", action="store_true", help="print the cell count")
    args = parser.parse_args()
    if args.n_cells:
        print(len(sweep_cells()))
        return 0
    if args.sweep:
        sweep(args.sweep, workers=args.workers, steps=args.steps, cell=args.cell)
        return 0
    scores = evaluate()
    for name, score in scores.items():
        print(f"{name:>12s} target R2 = {score:6.3f}")
    print(f"{'recovered':>12s}          {scores['qdann'] - scores['source_only']:+6.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
