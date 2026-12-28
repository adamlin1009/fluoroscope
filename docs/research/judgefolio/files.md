# Reproduction and data dictionary

Use Python 3.12, `uv sync --locked` and the [study driver](../../../scripts/judgefolio.sh) from the root. [Protocol](protocol.md) · [Data attribution](README.md#provenance) · [Pinned blobs](release.json) · [Seeds](seeds.csv) · [Independent review](review.md).

## Commands

```sh
# Download only the public binary training data, then rehearse all stages
bash scripts/judgefolio.sh train

# Reproduce the external evaluation in a clean output directory
bash scripts/judgefolio.sh test

# Validate the public aggregate records without downloading votes
bash scripts/judgefolio.sh check

# Rebuild five PDF/PNG pairs and tables.md from the committed external records
bash scripts/judgefolio.sh figures
```

For an isolated regeneration use `bash scripts/judgefolio.sh figures docs/research/judgefolio/results artifacts/judgefolio-render`. For a fresh replication give `train` or `test` a new output path after the subcommand. The frozen checksum list covers the study protocol, numerical code, tests, dependency lock, driver and input manifests. Use the study revision if these files change later. The fetcher verifies every cached upstream file against its pinned Git blob ID and never silently replaces a mismatch. Air-gapped runs need both the locked environment and the appropriate public cache. No calls are sent to model APIs.

## Reading the records

Numerical tables store fractions for agreement, differences, interval endpoints and SDs. Multiply by 100 to obtain percent or percentage points. **Do not multiply the case counts, seeds or budget codes.** Budget −1 means the full pilot. A blank value means undefined at that budget or outside the designated diagnostic, not zero.

| File | Unit and content |
| --- | --- |
| `inventory.csv` | One row per task. Kept items, clusters, largest cluster, count concentration $(\sum n)^2/\sum n^2$, minority reference count, invalid ballots, incomplete rows, pilot and assessment minima, historical task names, exclusions, seeds, optimizer flags and redraws. |
| `split.csv.gz` | One record per task, split and budget. `s_id` and `h_id` are one-indexed anonymous judge numbers. `h_ties` counts maximizers. `v_rescue` and `v_loss` are average positive and negative changes in credit against the first H maximizer. |
| `task.csv`, `source.csv`, `macro.csv` | Split averages, then task averages, then equal-source averages. A column such as `h_ties` becomes a mean at each level. `h_pooled` maximizes after averaging each member over splits. `disjoint` uses the single chosen by the entire pilot, missing votes wrong. Neither replaces H. |
| `sensitivity.csv.gz` | One row per source, method of resampling, budget and metric. `ALL` is the macro result. `low` and `high` are percentile endpoints. `shift` is mean of draws minus observation. `h_fixed` keeps the original H winner fixed through resampling. `max_increment` is the gain from reselecting H on that same draw. |
| `fixed_draws.csv.gz`, `refit_draws.csv.gz` | One macro draw per row per budget. Recompute the primary lower endpoint from `v_h` in the refit file. No source resampling. `changes.csv` differences are paired by draw within the fixed-fit series. |
| `omissions.csv`, `calls.csv` | Leave each source out once. Calls distinguish shared screening, new references and nominal judgments per future case. Historical annotations are sunk inputs. |
| `screen.json`, `recount.csv` | All decision checks, errors after independently reconstructing point scores, maximum absolute weight differences, and any verdict differences using a second optimizer. |
| `provenance.json` | Stage times and Git revision, environment, input release and SHA-256 of each local raw analysis file. Times and floating-point details can vary by hardware. |
| `tables.md`, `figures/` | Derived publication outputs. Figure data are in the files above. |

`v_h`, `h_s` and `v_s` denote first-named score minus second-named score. `prior` is V minus no-prior JudgeFolio. `s_empirical` is the posterior single minus the empirical one. `reg` is unit-penalty minus scaled-penalty ridge. `random_` uses the upstream random audit at 100. `fair_` gives an unavailable decision half credit. `complete_` restricts assessment to items with all votes valid. The two latter controls reselect H on their changed denominators or scores.

## Raw path and independent checks

Under the chosen local run directory each `raw/<task>/` contains the observed split ledger and inventory, `prior.npz`, `calculations.npz`, `fixed.npz` and `refit.npz`. Arrays store integer row positions in the majority-labeled release order. `audit_i` and `ev_i` identify split `i`. The weights and credits use `equal, empirical, s, v, no_prior, ridge, ridge_scaled` in that order. Replicate count vectors follow sorted cluster IDs. Joint policy weights and selections use replicate, split and judge axes. The original anonymized ballots remain in the pinned cache.

The [second estimator](../../../src/fluoroscope/judgefolio/recount.py) uses a separate CSV parser, signed correctness, a variance-component calculation, a fourth-moment covariance formula and a Cholesky reduction to nonnegative least squares. If $C=LL^\top$, minimizing $\lVert L^\top x-L^{-1}\mu\rVert^2$ over nonnegative $x$ is equivalent to minimizing $x^\top Cx-2\mu^\top x$. Optimizing scale along each feasible ray yields the maximum positive mean-to-SD ratio. Normalize the optimum to sum one. This gives an independent numerical route to the published portfolio. Recount the published decisions directly whether or not this alternate optimizer agrees. A separate [aggregation audit](../../../src/fluoroscope/judgefolio/audit.py) reweights each split by inverse source and task frequencies and verifies the primary decision and quantiles.

## Verification of the external run

The [frozen revision](https://github.com/adamlin1009/review-or-resample/commit/0667f47b71a62ae750db765eb60f949435d24c1c) includes the independent recount. [All original decisions agreed](results/recount.csv), including V and the no-prior vote across 1,200 fits. On the 480,000 joint refits the largest absolute difference between saved scores and a **direct recount with the saved weights** was $1.25\times10^{-14}$ or less in agreement units.

We added two diagnostics **after the freeze**. They inspect retained arrays without changing the original optimizer, calls, fits, stopping rule or reported results.

- [Check the data and seeds](../../../scripts/judgefolio_integrity.py). The [audit](results/integrity.csv) matched 60,000 fixed and 24,000 joint count vectors and all 104 joint redraws. It verified split separation by cluster, the eligible history for each target and zero shared item IDs with those histories. Matching IDs cannot detect paraphrases or renamed records. `training_ids` counts unique released IDs across the eligible files and `history_references` sums the upstream majority-labeled counts.
- [Explain the optimizer differences](../../../scripts/judgefolio_solver_check.py). With the independent optimizer, 257 **resampled item scores** changed across 35 task/split/draw combinations. A changed item is counted once per combination where it had positive multiplicity. Six failures of the published SLSQP solver triggered the prespecified equal-weight fallback and accounted for 192 differences. For the other 65, valid votes had total weight at most $3.29\times10^{-15}$ under SLSQP and exactly zero under the alternate optimizer. A nonempty near-tie earns half credit. An empty decision earns zero. There were no fallbacks on original cases.

The [difference ledger](results/solver_diagnostic.csv) holds 35 rows. `macro_draw_delta` is the alternate minus original shift after item multiplicities and division by 20 splits and 12 sources. Sum within `rep` and add to `v_h` in [the primary draws](results/refit_draws.csv.gz). The alternate joint mean moved −0.000038 pp, the largest absolute change in any macro draw was 0.0136 pp, and neither reported percentile endpoint moved. We kept the upstream solver throughout.

To inspect a local replication, set `run` to its output directory. The second diagnostic checks against the published recount and assumes the original numerical environment and discrepancy pattern. If those differ, compare `recount.csv` first.

```sh
run=artifacts/reviewer/judgefolio/replay-test
uv run --locked python scripts/judgefolio_integrity.py "$run/raw" "$run/tables" "$run/integrity.csv"
uv run --locked python scripts/judgefolio_solver_check.py "$run/raw" "$run/solver_diagnostic.csv"
```

For a check using only the committed results, `uv run --locked pytest -q tests/test_judgefolio_results.py` verifies the decision, inventories, alternate percentiles and figure formats. This is an internal computational replication. A separate research team has yet to verify the results.
