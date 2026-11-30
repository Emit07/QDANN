---
name: scientific-ml
description: How to change, run and report on the QDANN pipeline without the mistakes this project has made. Use for any change to features, data tables, splits, training, domain adaptation, prediction or evaluation; before any run longer than about 10 minutes or on Sherlock; and before reporting a result or recommendation.
---

# Scientific ML work on QDANN

Read `LESSONS.md` first. Each entry there cost real time.

## 1. Scale the checking to the risk

| Change | Minimum before calling it done |
|---|---|
| Plot, log line, docs | Run it and look at the output |
| Bug fix | A test that fails without the fix |
| New or changed feature, table or reader | Unit test on synthetic data with a hand-computed answer, then the real table: shapes, NaN share, per-year counts, ranges |
| Split, holdout, scaling, tuning | An explicit leakage test (held-out counties/years never reach training or scalers) |
| Aggregation, pixel↔county, CRS | Pixel means against the county value for one real county-year |
| Model or DA change | Smoke run (`--scale 0.01`, 2 counties), seed spread over ≥3 seeds, baseline comparison |
| Run > 10 min, Sherlock, or overwriting a shipped artifact | §2 checklist, then Ale's approval |

Small things stay small. Do not convene reviewers for a typo.

## 2. Before an expensive run

1. Inputs: the tables it reads exist, and they come from the right reader (MPC for anything
   that meets pixels). Check the checkpoint's `provenance`.
2. Coverage: every year and county it needs has data (CDL on MPC stops at 2021; check
   scene counts and the clear-date floor).
3. Smoke test on 1–2 counties and a fraction of the epochs. Look at the numbers, not
   just the exit code.
4. Memory: estimate it (about 0.38 GB of series per county-year; `predict` runs 3 counties
   at a time on the laptop) and check `free -g` against everything already running.
5. Outputs: nothing existing is overwritten (`tune.save` refuses; scripts skip existing
   files, so delete stale outputs on purpose, not by accident). Reuse caches only if
   their inputs are unchanged.
6. Ask Ale, stating what runs, for how long, and what it writes.

## 3. The review council

Three read-only subagents in `.claude/agents/`: `scientific-reviewer`, `data-auditor`,
`code-reviewer`. Convene them in parallel (one message, several Agent calls) when:
- a result or recommendation is about to go to Ale or into `notes/`/`AMBIGUITIES.md`;
- a change touches the method, the data tables, the splits or the evaluation;
- before an expensive run (data-auditor + code-reviewer).

Pick the ones that fit: one is often enough. Give each the question, the files, the
commands and the artifacts, **not your conclusion**. Then:
- Verify every CONFIRMED or REFUTED finding yourself before acting on it. Reviewers can be wrong.
- Fix or answer each serious finding. Report the unresolved ones to Ale.
- Three reviewers agreeing is not proof. Only a check that could have failed counts.

## 4. Reporting

- Separate **verified** (you ran it and saw the number) from **assumed** or **not checked**.
- Give n (counties, years, seeds) and the spread with every comparison. A difference inside
  the seed spread is a tie.
- Say what the evidence cannot answer. Iowa has no pixel truth: Ma et al.'s map is the
  within-county yardstick, NASS is the level, and SCYM comes second.
- The decisions recorded as Ale's (shipping a model, overwriting `data/` tables,
  paper departures) stay Ale's. Recommend, then ask.

## 5. After a mistake

If a mistake cost a rerun, a wrong number, or real rework, add 4 lines to `LESSONS.md`: what
happened, why nothing caught it, the root cause, and the smallest guard. Then add that
guard, in code if possible. Don't add rules for problems that haven't happened.
