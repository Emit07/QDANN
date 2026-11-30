# County-holdout scores, maize

Recorded 2026-08-28. Source table `data/source_maize.parquet` (1,075 county-year rows,
99 Iowa counties, 2008-2018, 27 features). Adversarial branch off: there is no target
domain yet, so this measures the yield head alone against the baseline in
`train.per_year_mean`.

```
for s in range(5):
    train.evaluate(table, epochs=1000, seed=s)
```

The seed drives both the county holdout (`train.split`, 20 percent of counties held
whole) and the weight init, so each row is a different split as well as a different run.

| seed | model R2 | model RMSE (t/ha) | per-year-mean R2 | per-year-mean RMSE (t/ha) |
|---|---|---|---|---|
| 0 | 0.562 | 1.417 | 0.429 | 1.618 |
| 1 | 0.656 | 1.017 | 0.471 | 1.261 |
| 2 | 0.671 | 1.062 | 0.484 | 1.330 |
| 3 | 0.592 | 1.157 | 0.467 | 1.321 |
| 4 | 0.719 | 0.953 | 0.487 | 1.287 |
| **mean** | **0.640** | **1.121** | **0.468** | **1.364** |

## Reading

Mean R2 0.640, margin +0.172 over the per-year mean.

**The mean R2 is the soft number.** Seeds span 0.562 to 0.719, a range of 0.157, on 99
counties split 79/20. One holdout draw is roughly 20 counties, so a single seed says
little; quote the mean and the range together, never one seed.

**The margin is the firm one.** It holds at +0.13 to +0.23 on every seed and never
inverts, so the features beat the year-mean on every split tried. That is the claim the
table actually supports: not that the model reaches any particular R2, but that it reads
something county-to-county the year alone does not carry.

The baseline is itself stable (0.429 to 0.487), which is expected. Within one state a
year's county yields are alike, so the year mean is a strong predictor and most of the
seed-to-seed movement above is the model's, not the baseline's.

## Synthetic domain shift

Same day, `synth.evaluate(n=2000, seed=s)` for five seeds. The generator draws a source and
a target sharing one `y|x`, with six signal features and 21 nuisance features that track the
yield in the source and are shifted and meaningless in the target. Target labels exist here,
so this measures the one thing the county table cannot: what the adversarial branch buys.

Both arms see identical mixed batches. The only difference is the domain loss and the
reversed gradient.

| seed | source-only target R2 | QDANN target R2 | recovered |
|---|---|---|---|
| 0 | -1.005 | 0.683 | +1.688 |
| 1 | -0.842 | 0.655 | +1.497 |
| 2 | -0.854 | 0.684 | +1.538 |
| 3 | -0.816 | 0.674 | +1.490 |
| 4 | +0.626 | 0.757 | +0.131 |
| **mean** | **-0.578** | **0.691** | **+1.269** |

### Reading

**QDANN is the stable arm.** 0.655 to 0.757, a range of 0.10 across seeds. Source-only spans
-1.005 to +0.626, a range of 1.63.

**Seed 4 is the entry that matters.** Four seeds show the source-only model doing worse than
predicting the mean, which is what reading the nuisance features is supposed to cost it. On
seed 4 it lands at 0.626 and the adversarial branch is worth only +0.13. So the source-only
failure is not guaranteed by the generator; sometimes the draw lets a source-only model
survive the shift on its own. Quoting seed 0's -1.005 as if it were typical overstates the
result.

The claim the table supports is not "the adversarial branch is worth +1.27 R2". It is that
QDANN lands in the same narrow band regardless of the draw while the source-only model does
not. Variance removed, not just mean improved.

**This is a diagnostic, not a result.** The generator is ours and it was built to reproduce
exactly the marginal shift the paper assumes (p_s(x) != p_t(x), p_s(y|x) ~= p_t(y|x)). It
shows the branch is wired correctly and that gradient reversal does what it should. It says
nothing about whether real 30 m pixels stand in that relation to real county statistics.

## Not yet measured

The adversarial branch on real data. It contributes nothing to the county-holdout table
above (`fit` runs with lambda = 0), and cannot until a target domain exists. Building it is
the same code path as the source table, so the gap is features, not model.
