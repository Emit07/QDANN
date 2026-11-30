# Future work

Research directions beyond the reimplementation. The lead project tests the paper's central
assumption; the side projects are smaller and independent of it.

## Lead: scale transfer is an aggregation shift, not a covariate shift

Section 3.1 frames county-to-pixel transfer as covariate shift: p_s(x) != p_t(x) while
p_s(y|x) ~= p_t(y|x). `synth.py` reproduces exactly that. But the real structure is
aggregation: a county's features are the mean of its pixels' features, and its yield is the
mean of its pixels' yields. That breaks the assumption in two ways.

1. **The label marginals differ.** Averaging shrinks variance, so p_t(y) is much wider than
   p_s(y). Zhao et al. (ICML 2019, "On Learning Invariant Representations for Domain
   Adaptation") show that enforcing marginal invariance, which is what DANN does, provably
   increases error when label marginals differ. Prediction: QDANN compresses pixel predictions
   toward county-level variance, giving maps that are too smooth.
2. **The posterior differs.** For nonlinear f, mean(f(pixels)) != f(mean(pixels)) (Jensen).
   A model fit on county means is biased on individual pixels, by an amount that grows with
   the curvature of f and the within-county variance of x. `synth.py` already has a curved
   term (`0.3 * signal[:, 0] ** 2`).

### Plan

- **Theory.** Formalize aggregation shift as distinct from covariate shift. Derive the Jensen
  bias from the curvature term, and the invariance lower bound from the variance mismatch,
  both as functions of within-county variance.
- **Controlled experiments.** A second generator: draw pixels, then build counties by
  averaging them. Sweep within-county variance and nonlinearity, and map where QDANN beats
  source-only, ties, or loses. `train.fit` is reused unchanged; only the generator is new.
- **Fix.** Either an aggregation-consistency loss (the area-weighted mean of pixel predictions
  must match the county yield, as in learning from label proportions), or conditional
  alignment instead of marginal alignment (generalized label shift, Tachet des Combes et al.,
  NeurIPS 2020). Show it closes the gap in the regimes where DANN failed.

Either outcome is a result: if DANN holds up, explain why; if it fails, fix it.

## Side: does the VAE filter detect what it claims?

VAE likelihoods and reconstruction errors are unreliable out-of-distribution detectors
(Nalisnick et al., ICLR 2019, "Do Deep Generative Models Know What They Don't Know?"). Plant
known outliers in synthetic data, measure what `vae.filter_threshold` actually removes, and
compare against a density-ratio classifier (which the domain discriminator already
approximates).

## Side: quantile calibration after adaptation

Adversarial alignment can break what a quantile head means: the 90% quantile may no longer
cover 90% of cases. Measure coverage on the synthetic generator, where target labels are
known, and test weighted conformal prediction under covariate shift (Tibshirani et al.,
NeurIPS 2019) as a fix.
