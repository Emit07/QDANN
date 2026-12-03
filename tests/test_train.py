import numpy
import pandas
import pytest
import torch

from qdann import synth, train, weather


def table(n_counties: int = 40, years: range = range(2008, 2019)) -> pandas.DataFrame:
    """A county-year frame shaped like the real one: a county effect and a year effect.

    The harmonic columns carry the county, the weather columns carry the year -- each
    redundantly, as the real ones are, so that dropout cannot delete the signal. A model
    reading only the weather reaches the per-year mean and no further.
    """
    generator = numpy.random.default_rng(0)
    rows = []
    county_effect = generator.normal(size=n_counties)
    year_effect = generator.normal(size=len(years))
    n_harmonic = len(weather.HARMONIC_COLUMNS)
    for i in range(n_counties):
        for j, year in enumerate(years):
            features = 0.3 * generator.normal(size=weather.N_FEATURES)
            features[:n_harmonic] += county_effect[i]
            features[n_harmonic:] += year_effect[j]
            rows.append(
                {
                    "fips": f"19{i:03d}",
                    "year": year,
                    "yield_t_ha": 10 + 2 * county_effect[i] + year_effect[j],
                    **dict(zip(columns(), features, strict=True)),
                }
            )
    return pandas.DataFrame(rows)


def columns() -> list[str]:
    return [*weather.HARMONIC_COLUMNS, *weather.weather_columns("maize")]


def test_nrmse_normalizes_rmse_by_the_mean_yield():
    y = torch.tensor([8.0, 10.0, 12.0])
    yhat = y + 1.0
    assert train.nrmse(y, yhat) == pytest.approx(0.1)


def test_whole_counties_are_held_out():
    trained, held = train.split(table())
    assert not set(trained["fips"]) & set(held["fips"])
    assert held["fips"].nunique() == 8
    assert len(trained) + len(held) == 440


def test_standardization_reads_the_training_counties_only():
    trained, held = train.split(table())
    held = held.copy()
    held[columns()] += 10.0
    train_x, test_x = train.standardize(trained, held, columns=columns())
    assert float(train_x.mean().abs()) < 1e-5
    # the holdout keeps its offset instead of being centred on its own mean
    assert float(test_x.mean()) > 5.0


def test_a_trailing_batch_of_one_does_not_break_batchnorm():
    x = torch.randn(257, weather.N_FEATURES)
    train.fit(source_x=x, source_y=torch.randn(257), epochs=1, weight_update_at=99)


def test_the_per_year_mean_falls_back_for_an_unseen_year():
    trained, held = train.split(table())
    held = held.copy()
    held.loc[held.index[0], "year"] = 1999
    baseline = train.per_year_mean(trained, held)
    assert float(baseline[0]) == pytest.approx(trained["yield_t_ha"].mean())
    assert not baseline.isnan().any()


def test_the_model_beats_the_per_year_mean_on_a_county_signal():
    """The Phase 5 gate, on data where the answer is known.

    Half the variance is county-to-county, so a model that reads the harmonic features
    must clear the per-year mean; if the wiring leaks the holdout or drops the features,
    it will not.
    """
    scores = train.evaluate(table(), epochs=800)
    assert scores["r2"] > scores["per_year_mean_r2"]
    assert scores["rmse"] < scores["per_year_mean_rmse"]


def test_the_vae_filter_drops_source_rows_and_still_scores():
    """Wiring only: the paper's own ablation has the filter helping some crops and not
    others, so there is no direction to assert on a synthetic generator."""
    source = table()
    target = source.copy()
    source.loc[source.index[:20], columns()] *= 100.0
    scores = train.evaluate(
        source, epochs=20, target=target, vae_filter=True, crop="maize"
    )
    assert set(scores) == {
        "r2",
        "rmse",
        "nrmse",
        "per_year_mean_r2",
        "per_year_mean_rmse",
        "per_year_mean_nrmse",
        "within_year_r2",
        "per_year_mean_within_year_r2",
        "n_test",
        "domain_accuracy",
        "pixel_county_rmse",
        "pixel_county_n",
    }


def test_an_unmixed_target_is_scored_but_leaves_training_alone():
    source = table()
    target = source.copy()
    alone = train.evaluate(source, epochs=20)
    unmixed = train.evaluate(source, epochs=20, target=target, mix_target=False)
    assert unmixed["r2"] == alone["r2"]
    assert "pixel_county_rmse" in unmixed


def test_sample_weights_reach_the_quantile_loss():
    """A row weighted to nothing must not move the fit; one weighted alone must."""
    x = torch.randn(64, weather.N_FEATURES)
    y = x[:, 0].clone()
    weights = torch.ones(64)
    weights[0] = 1e-6
    only_first = torch.full((64,), 1e-6)
    only_first[0] = 1.0
    kwargs = {"epochs": 30, "weight_update_at": 99, "batch_size": 64}
    models = [
        train.fit(source_x=x, source_y=y, sample_weights=w, **kwargs)
        for w in (weights, only_first)
    ]
    with torch.no_grad():
        a, b = (model(x)[0] for model in models)
    assert float((a - b).abs().mean()) > 1e-3


def test_evaluate_seeds_collects_one_run_per_seed():
    frame = table()
    seeds = range(3)
    runs = train.evaluate_seeds(frame, epochs=5, seeds=seeds)
    assert set(runs) == set(train.evaluate(frame, epochs=5))
    assert all(len(values) == len(seeds) for values in runs.values())
    # the seed picks the fold, so the runs are not repeats of each other
    assert len(set(runs["r2"])) == len(seeds)


class _SignDiscriminator:
    """A model whose discriminator reads feature 0's sign, so the metric has an answer."""

    def eval(self):
        return self

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x[:, 0], x[:, 0]


def test_domain_accuracy_reads_source_as_the_positive_class():
    """1.0 on separable domains, 0.5 on identical ones -- and 0.0 if the labels flip."""
    ones = torch.ones(8, weather.N_FEATURES)
    model = _SignDiscriminator()
    assert train.domain_accuracy(model, source_x=ones, target_x=-ones) == 1.0
    assert train.domain_accuracy(model, source_x=ones * 0, target_x=ones * 0) == 0.5


def test_the_target_is_standardized_on_the_training_counties():
    trained, held = train.split(table())
    target = held.copy()
    target[columns()] += 10.0
    train_x, test_x, target_x = train.standardize(
        trained, held, target, columns=columns()
    )
    assert float(train_x.mean().abs()) < 1e-5
    assert float((target_x - test_x).mean()) > 5.0


def test_pixels_become_held_out_county_yields_in_jdluc_schema():
    target = pandas.DataFrame(
        {
            "fips": ["19001", "19001", "19003", "19005"],
            "year": 2018,
            "pid": [0, 1, 0, 0],
        }
    )
    test = pandas.DataFrame(
        {"fips": ["19001", "19003"], "year": 2018, "yield_t_ha": [11.0, 12.0]}
    )
    counties = train.pixel_counties(numpy.array([10.0, 12.0, 13.0, 99.0]), target, test)
    # 19005 has pixels but no held-out label: it was trained on
    assert counties.to_dict("list") == {
        "fips": ["19001", "19003"],
        "year": [2018, 2018],
        "predicted": [11.0, 13.0],
        "n_pixels": [2, 1],
        "yield_t_ha": [11.0, 12.0],
    }
    yields = train.jdluc_yields(
        counties, crop="maize", county_names={"19001": "Adair", "19003": "Adams"}
    )
    # jdluc's usda_nass_quickstats.DATASET.idx_column_names
    assert yields.index.names == [
        "admin_level",
        "admin_id",
        "jurisdiction_name",
        "crop_name",
        "year",
    ]
    assert yields.index[0] == ("DISTRICT", "USA19001", "Iowa | Adair", "CORN", 2018)
    assert yields["yield_kg_per_ha"].tolist() == [11000.0, 13000.0]
    assert set(yields["yield_tier"]) == {"QDANN"}


def test_intervals_are_calibrated_and_the_inner_split_skips_the_holdout():
    scores = train.evaluate(table(), epochs=200, interval_weight=1.0, inner=True)
    assert 0.0 <= scores["coverage"] <= 1.0
    assert scores["interval_width"] > 0
    # inner validation scores a split of the 32 training counties, not the 8 held out
    assert scores["n_test"] == 6 * 11


def test_conformal_widens_an_interval_that_undercovers():
    y = torch.linspace(0, 1, 200)
    calibrate = numpy.arange(200) % 2 == 0
    out = train.conformal(y=y, lo=y - 0.01, hi=y + 0.01, calibrate=calibrate)
    assert out["conformal_margin"] < 0
    y_noisy = y + torch.randn(200, generator=torch.Generator().manual_seed(0))
    out = train.conformal(y=y_noisy, lo=y - 0.01, hi=y + 0.01, calibrate=calibrate)
    assert out["raw_coverage"] < 0.1 and abs(out["coverage"] - 0.8) < 0.1


def test_same_year_draws_only_that_years_target_rows():
    source_years = torch.tensor([2012, 2008, 2012, 2018, 2008])
    target_years = torch.tensor([2018, 2008, 2012, 2008, 2018, 2018])
    draw = train.same_year(source_years, target_years)
    batch = torch.arange(5).repeat(200)
    assert (target_years[draw(batch)] == source_years[batch]).all()
    # both 2008 target rows get drawn, not just the first
    assert set(draw(torch.tensor([1] * 200)).tolist()) == {1, 3}
    with pytest.raises(AssertionError):
        train.same_year(torch.tensor([2010]), target_years)


def test_an_ensemble_scores_the_mean_of_heads_on_one_fold():
    frame = table()
    single = train.evaluate(frame, epochs=20, seed=3, interval_weight=1.0)
    ens = train.evaluate(frame, epochs=20, seed=3, interval_weight=1.0, ensemble=(3, 4))
    # head 3 on fold 3 is the ordinary single-seed run, so the fold is the same
    assert ens["members"][0]["rmse"] == pytest.approx(single["rmse"])
    assert ens["members"][0]["coverage"] == pytest.approx(single["coverage"])
    assert ens["members"][0]["rmse"] != pytest.approx(ens["members"][1]["rmse"])
    assert ens["rmse"] != pytest.approx(single["rmse"])  # the mean, not head 0


def test_demeaned_scores_pattern_and_leaves_level_to_mean_diff():
    groups = numpy.repeat([0, 1], 50)
    ref = numpy.random.default_rng(0).normal(size=100)
    ours = 2 * ref + numpy.where(groups == 0, 5.0, -3.0) + 1.0
    got = train.demeaned(groups, ours, ref)
    assert got["r"] == pytest.approx(1.0)
    assert got["sd_ratio"] == pytest.approx(2.0)
    assert got["slope"] == pytest.approx(2.0)
    assert got["mean_diff"] == pytest.approx(ours.mean() - ref.mean())


def test_synthetic_counties_are_the_means_of_their_pixels():
    data = synth.make_bags(n_counties=5, m=40, s=2.0, truth="tanh", noise=0.0, seed=0)
    assert data["x"].shape == (5, 40, synth.N_SIGNAL) and data["y"].shape == (5, 40)
    torch.testing.assert_close(data["xbar"], data["x"].mean(dim=1))
    torch.testing.assert_close(data["ybar"], data["y"].mean(dim=1))
    noisy = synth.make_bags(n_counties=5, m=40, s=2.0, truth="tanh", noise=0.4, seed=0)
    # noise reaches the pixels the model sees, not the labels or the county rows
    torch.testing.assert_close(noisy["y"], data["y"])
    torch.testing.assert_close(noisy["xbar"], data["xbar"])
    assert not torch.allclose(noisy["x"], data["x"])


def test_bag_training_learns_the_pixel_pattern_and_debias_keeps_its_spread():
    # labels are county means; the score is against each held-out pixel's own yield. At
    # s = 2 the plain squared error of a 16-pixel mean flattens the map (SD ratio ~0.65 on
    # seeds 0-2); the debiased loss keeps it (~1.06-1.17)
    data = synth.make_bags(n_counties=150, m=50, s=2.0, truth="linear", noise=0.0, seed=1)
    got = {
        debias: synth.score_pixels(
            train.fit_bags(bag_x=data["x"][:100], bag_y=data["ybar"][:100], steps=300,
                           seed=0, debias=debias),
            data["x"][100:], data["y"][100:], data["xbar"][:100])
        for debias in (True, False)
    }
    assert got[True]["r"] > 0.85 and got[True]["sd_ratio"] > 0.9
    assert abs(got[True]["mean_diff"]) < 0.3
    assert got[False]["sd_ratio"] < 0.8


def test_variance_head_learns_the_curvature_term():
    # y = x.w + x0^2 / 2 with V's ddof 0: a county mean is exactly xbar.w + (xbar0^2 + V0) / 2.
    # Every feature's V scales with the county's one spread, so only the summed term h(x).V
    # is identified, not each coefficient (OLS on the true form recovers it exactly). h
    # converges slower than g (0.60 of the true term at 1,000 steps, 0.83 at 3,000), so
    # this checks the wiring at a cheap step count: the term is there, positive and tracks
    # the truth; if v were dropped or mis-signed it would fail
    d = synth.make_bags(n_counties=300, m=200, s=2.0, truth="quadratic", noise=0.0, seed=0,
                        spread=0.9)
    flat = d["x"].reshape(-1, synth.N_SIGNAL)
    mean, std = flat.mean(dim=0), flat.std(dim=0)
    x, xbar = (d["x"] - mean) / std, (d["xbar"] - mean) / std
    ybar = (d["ybar"] - d["ybar"].mean()) / d["ybar"].std()
    v = x.var(dim=1, unbiased=False)
    model = train.fit_var(x=xbar, v=v, y=ybar, steps=1000, seed=0)
    with torch.no_grad():
        term = (model.h(xbar) * v).sum(dim=1)
        true = 0.5 * std[0] ** 2 / d["ybar"].std() * v[:, 0]
        assert 0.4 < (term.mean() / true.mean()).item() < 1.3
        assert torch.corrcoef(torch.stack([term, true]))[0, 1] > 0.6
        # without v the head is g alone: what pixels are predicted with
        assert torch.equal(model(xbar)[0], model.g(xbar)[0])
