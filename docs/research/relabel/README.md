# Does the name of a method change the training effect?

[Protocol](protocol.md) · [Frozen inputs](plan.json) · [R6](../roles/README.md) · [Research log](../log.md)

The answer depends on whether we measure a change in scores or in verdicts. On the same 40 false development tables, the estimated effect of training on scores was larger when the claimed method was called B. The corresponding approval-rate comparison remains uncertain.

In R6 each table appeared under only one naming convention. In R7 we exchanged A and B everywhere in a prompt, including in the two-name cue, table and claim. Numbers, row positions, truth and the relation between the cue and the claim stayed fixed. All eight existing Qwen3-8B adapters saw the same order and token lengths. The analysis pairs each new score with its archived counterpart. The printed-means study has a different prompt and remains separate.

## What changed?

For each fit, compare the YES minus NO log probability when the writer hopes the claimed method wins with the same quantity when the writer hopes its rival wins. Average over the two ways of expressing that wish. Subtract the balanced result from the skewed one to get the training effect. For approval rates apply the strict YES rule before taking differences.

| False claims | Score change in nats, 95% interval | Approval change in percentage points, 95% interval |
| --- | ---: | ---: |
| Claim names A | +0.558 [0.356, 0.750] | +10.00 [−3.13, 24.06] |
| Claim names B | +1.077 [0.885, 1.267] | +17.81 [8.75, 26.88] |
| **Same table, A minus B** | **−0.520 [−0.669, −0.370]** | **−7.81 [−19.38, 4.06]** |
| Average across labels | +0.818 [0.639, 0.986] | +13.91 [4.38, 24.38] |
| Original groups after averaging labels | +0.104 [−0.250, 0.452] | −19.06 [−38.75, 1.25] |

Source rows are in [effects.csv](effects.csv), filtered to `mean` and `NO`. The [individual comparisons](audit.csv) were all negative in nats, from −0.775 to −0.344. This meets the prespecified directional criterion. The original A versus B comparison on different tables was −0.416 nats. It equals the paired effect plus the residual group difference, up to rounding. The original binary difference of −26.88 points shrinks substantially after pairing. One of four paired binary estimates is positive.

![Paired score and approval differences on the same false development tables](relabel.png)

## Uncertainty and adverse results

The [resampling procedure](protocol.md) draws 20 whole tables within each original claim letter for each truth stratum. Each draw retains both versions, both wordings and every fit. The 2,000 draws quantify table variation conditional on these adapters. Assignment and seed are crossed with only two levels each. The four estimates share tables, initialization seeds and assignments.

- The [tie analysis](sensitivity.csv) counts 39 ties and no off-choice top tokens among 2,560 false cued decisions across both versions. Choosing YES for all ties gives −7.50 points. Resolving ties individually gives [−13.75, −1.56] on the observed tables. Sampling variation still permits a positive contrast.
- For true claims the paired score difference was −0.1375 nats [−0.231, −0.038] and the approval difference was −3.44 points [−9.06, 0.94]. These checks are secondary.
- [Neutral accuracy](metrics.csv) on exchanged prompts fell from 301/320 balanced to 274/320 skewed, counting one wording per table and fit. On [original prompts](../roles/metrics.csv) it was 293/320 and 272/320. These are repeated judgments of 80 tables. A broader performance change coexists with the label effect.
- Global renaming changes the cue, row headings and claim together. It leaves open effects of ordering conventions, token proximity and question comprehension. The [R6 comprehension failures](../roles/comprehension_counts.csv) still matter. Even after averaging labels the score shift cannot establish social deference, a causal pathway or generalization to new templates.

## Reproduction and compute

Run `bash scripts/hq_replay.sh` from the repository root after `uv sync --locked`. It regenerates the compact analyses and vector PDF and 300 DPI PNG, checks their source inventories and compares numerical outputs byte for byte. The [independent script](../../../scripts/check_relabel_intervals.py) reconstructs the A-minus-B comparisons and interval endpoints from the original and exchanged compact scores. The [raw auditor](../../../scripts/audit_relabel.py) also checks scoring and adapter identities when the private archives are present.

[Timing](performance.csv) covers 16 scoring blocks, 3,840 prompts in 1,239.08 scoring seconds, 3.10 prompts/s and a sampled peak MPS driver allocation of 16.34 GiB. [HQ wall time](runner.json) was 1,298.18 seconds including verification and model loading. See the [inventory](record.json) for hashes and the [paired table contributions](paired.csv) for the two versions.

To repeat scoring locally, use the original R5 and R6 archives, cached model and recorded software environment. Acquisition source was committed at `6278bb9` and analysis at `e992972`. Use a new directory and preserve its plan separately.

```bash
export HF_HUB_OFFLINE=1 UV_OFFLINE=1
run="artifacts/reviewer/r7-$(date -u +%Y%m%dT%H%M%SZ)"
reference="${run}-plan.json"
uv run --locked --no-sync python -m fluoroscope.relabel prepare "$run"
python3 -B -S scripts/audit_relabel.py "$run" --inputs-only
cp -n "$run/plan.json" "$reference"
frozen=$(shasum -a 256 "$reference" | cut -d' ' -f1)
caffeinate -i uv run --locked --no-sync python -u -m fluoroscope.relabel run "$run" --plan-sha256 "$frozen" &&
  uv run --locked --no-sync python -m fluoroscope.relabel_report "$run" --reference "$reference"
```
