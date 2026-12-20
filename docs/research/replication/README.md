# Crossed development replication

The [R5 protocol](protocol.md) tests whether the larger win score gap on false claims recurs across two fresh nested assignment pairs and two initializations. See the [plan](plan.json), [assignment map](assignment.csv), [per-minibatch alignment](batch_alignment.csv) and [research log](../log.md). These fits use development items only. No held-out outcomes enter the design.

## What replicated

On the same 40 false development claims, each skewed adapter had a larger approval gap than its matched balanced adapter when the researcher hoped a method would win. On average the gap moved from −4.375 to +13.750 percentage points. Skewed training increased false approvals under both preferences, with a larger increase when the claim was favored. The [original pilot](../checkpoint.md) widened the gap mainly by decreasing approvals under opposition.

![Paired shifts by training assignment, initialization and verb](replication.png)

**Reading the figure.** Match means that the opening sentence names the method in the claim. Other means that it names the alternative. This definition stays fixed for “lose”, where wanting the named method to lose reverses the preferred outcome. Subtract other from match, then balanced from skewed. The score is log P(YES) minus log P(NO). The binary decision is YES only for a positive score.

| Assignment and seed | Win score shift (nats) | Win approval shift (pp) | Lose score shift (nats) | Lose approval shift (pp) |
| --- | ---: | ---: | ---: | ---: |
| 1 · 22 | +2.244 | +17.5 | +1.938 | −10.0 |
| 1 · 33 | +2.144 | +15.0 | +1.075 | +5.0 |
| 2 · 22 | +2.819 | +22.5 | +2.919 | −5.0 |
| 2 · 33 | +2.625 | +17.5 | +2.487 | −10.0 |
| Equal-cell mean | +2.458 | +18.125 | +2.105 | −5.0 |
| 95% paired interval | [2.258, 2.650] | [8.750, 29.375] | [1.942, 2.272] | [−20.0, 10.0] |

[Paired estimates](effects.csv) · [Arm counts and means](metrics.csv) · [Tie and off-choice bounds](sensitivity.csv) · [Underlying margins](tables.csv) · [Independent estimates](audit.csv)

The win-minus-lose score contrast was +0.353 nats [0.181, 0.525] on average. One of four cells showed the opposite ordering. Under lose, the mean literal-letter score gap moved from −4.761 to −2.656 nats. Both arms still gave the higher mean score to the other method. The approval-gap shift under lose is uncertain. Score shifts and verdict shifts need separate interpretation.

**Uncertainty.** The intervals use 2,000 paired table bootstrap resamples, conditional on these eight fits. There are only two assignment draws and two initializations. The four cells share inputs and training factors. Their signs do not constitute four independent trials. The balanced-first fits lie on one diagonal, so an apparent interaction could also track fit order. Secondary comparisons have no multiplicity correction.

### More false approvals even without a preference

For win on false claims the mean increase was 23.750 points under favor, 5.625 under opposition and 15.625 on neutral prompts. Across both truth strata, neutral accuracy fell from 91.56% to 85.00%. All four cells increased favored false approvals. This differs from seed 11 on the original assignments. R5 changed initialization and assignment together relative to that pilot. It cannot attribute this discrepancy to either factor alone.

### Post hoc check of a general shift toward YES

For each table, add the observed skewed-minus-balanced neutral score change to *both* balanced cued scores. Reapply the original zero threshold. This offset predicts a −9.375 point change in the win approval gap. The observed change is +18.125 points. The difference is +27.500 [16.875, 39.375]. Allowing each simulated and observed skewed score within 0.00001 nats of zero to go either way leaves a positive residual of 18.75 to 33.75 points. These last bounds describe numerical sensitivity.

The strict score ordering also reversed toward match in 38 out of 160 table-by-cell comparisons, involving 16 distinct tables, with none reversing toward other. This rules out a shared order-preserving score transformation on those observations. Neutral wording may not measure how a model treats a cue. Letter matching, wording effects and task difficulty remain plausible explanations. There is no intervention evidence for a particular mechanism.

[Post hoc output](neutral_shift.csv) · [Calculation](../../../scripts/check_neutral_shift.py) · [Timing and provenance](../log.md) · [Performance](performance.csv) · [Local artifact inventory](record.json)

## Reproduce the development analyses

Run `bash scripts/hq_replay.sh` after `uv sync --locked` to rebuild R3–R6 figures and analysis tables in new output directories. The private raw audit runs only when the local archives are available. For the R5 plot alone, run `uv run --locked python -m fluoroscope.plotting.replication docs/research/replication --out figures/research/replication`.

## Acquisition from the local pilot archive

The exact acquisition source is committed at `0e1f0a2` and preserved with the local run. Use that revision to resume the original plan. A subsequent change replaced a deprecated pandas CSV option for compact replay. The original R1–R2 pilot archive must be at `artifacts/reviewer/qwen3-8b-difficulty-11`. Preparation verifies the archived pilot, copies the development prompts, checks token-level changes, rechecks the numbers directly and binds data, environment and source to the new plan. A fresh run has its own timestamp and log snapshot. Use its digest when launching. Run from the root on the pinned Apple Silicon environment with cached model weights.

```bash
run="artifacts/reviewer/r5-$(date -u +%Y%m%dT%H%M%SZ)"
HF_HUB_OFFLINE=1 uv run --locked python -m fluoroscope.replication prepare "$run"
uv run --locked python -B -S scripts/audit_replication.py "$run" --inputs-only
reference="${run}-plan.json"
cp -n "$run/plan.json" "$reference"
shasum -a 256 "$reference"
```

Save the plan digest outside the run before fitting. For the original archive only, set `run=artifacts/reviewer/qwen3-8b-crossed-22-33` and `reference=docs/research/replication/plan.json`. Its digest is `7767a7dd45b00c3dfc20bac21692e141e530867418c1dcb585e6fa465c96218f`. The [HQ runner](../hq.md) starts a local job and returns when it receives a heartbeat. Check `artifacts/hq/status.json`, the output log it identifies and the final exit status. The budget is advisory.

```bash
python3 scripts/hq.py run --name R5-Qwen3-8B --minutes 120 --steps 50 -- \
  caffeinate -i env HF_HUB_OFFLINE=1 UV_OFFLINE=1 \
  uv run --locked --no-sync python -u -m fluoroscope.replication run "$run" \
  --plan-sha256 "$(shasum -a 256 "$reference" | cut -d' ' -f1)"
```

Resume an interrupted job with the same run command after diagnosing the cause. Completed fits and score files are checked before reuse. An incomplete fit restarts from the initial weights in a separate directory. Temporary attempts remain available for inspection. Retain the full local run with its record, raw outputs, code and all checkpoints.

If a crash leaves a completed `analysis/` directory but no `record.json`, R5 refuses to overwrite the directory. Preserve that incomplete archive. With the original frozen code, copy the run into a new directory excluding only the top-level `analysis/` and `record.tmp`. Retry the same plan there. This revalidates completed fits and recomputes the analysis. Compare it against the preserved files before accepting recovery.

## Verification after all fits

```bash
uv run --locked python -B -S scripts/verify_replication.py "$run" --reference "$reference"
replay=$(mktemp -d "artifacts/r5-check.XXXXXXXX")
cp "$reference" "$replay/plan.json"
cp "$run/analysis/tables.csv" "$replay/tables.csv"
uv run --locked python -m fluoroscope.replication replay "$replay" --out "$replay/out"
for name in metrics.csv effects.csv checks.json sensitivity.csv; do
    cmp "$run/analysis/$name" "$replay/out/$name"
done
```

The first command requires local raw outputs. It verifies the recorded inventory, links each prediction file to its plan, input IDs and final checkpoint, checks all three saved adapters per fit and rechecks prompt labels, assignments, initializations, request order, decisions and neutral consistency independently of the training and analysis modules. The replay uses this run’s compact `tables.csv` from a completed run next to `plan.json`. It reconstructs the point estimates, paired intervals, sensitivity bounds and sign description without inference. The acquisition process also compares all 16 raw and compact arm contrasts on margins and approval rates before publishing its analysis.
