# PA1 · What an independent confirmation would cost

**Design exercise only. Decline a dedicated run.** Reopen if an operator actually needs to preserve pair laws or demonstrates a feasible advantage over the controls in the [decision analysis](decision.md).

Use a disjoint machine-verifiable source roster and a separately costed human-reference sample, each with one prespecified question per independent group. Use an unseen writer and three new named reviewers. Lock model revisions, chat formatting, sampling, seed derivation, retries, parser and masking before acquisition. Obtain one independent writer triple per screen. For **every** valid split, retain the identical three drafts and generate **two independent nine-cell grids** with disjoint reader seeds, randomized request order and no reused generations. Retain failures. Verify the nonce and generation provenance before collecting references or accepting repeatability. Seal both banks and all endpoints before any label join. Report all screened items and split frequencies. Demand a signed improvement over the same simpler operational controls on separate evidence. Specify an independent review of disputed labels. Fix the actual model roster and references before any future registration.

The signed endpoint averages the two A−B differences per split. Its 95% interval must clear ±1 wrong unanimity per 1,000 splits for a material effect. Require the corresponding majority and conditional-risk checks and a noncopy analysis. To test repeatability, the product of the two effects estimates a conditional mean square if bank draws are independent given source and drafts. Even a population with nine independent fair reader votes per grid has expected absolute majority movement 1/16 and wrong-unanimity movement 1/32. Squaring a **reused** grid gives expectation 1/96 in the latter case. An independent product has expectation zero. The [simulations](results/power.csv) catch the invalid reuse control.

### Planning assumptions

These are scenarios, using [200 splits in 2,900 previously scored questions](results/planning_inputs.csv), with [historical unit accounting](results/historical_units.csv). The split rate is 6.90%. The historical second moment is 0.002238. These are neither estimates for a new model nor a guarantee of adequate power. A separate 500-split, 7,250-screen feasibility tranche would estimate variance, trigger rate, workflow and spending. Exclude it from inference.

| Question | Independent splits | Expected screens | Inference proxy USD | Human hours if all split |
|---|---:|---:|---:|---:|
| Signed +2 vs margin +1, perfectly correlated repeats | 17,564 | 254,678 | 25.96 | 3,864 |
| Same, more conservative variance proxy | 25,949 | 376,261 | 38.35 | 5,709 |
| Rule out ±1 when zero | 23,512 | 340,924 | 34.75 | 5,173 |
| Detect repeatable RMS of one percentage point | 88,862 | 1,288,499 | 131.32 | 19,550 |

The first row achieved 79.33% simulated power to clear the positive margin at +2 under the specified tilt. A 3× inference-price sensitivity is $77.87. It omits collection overhead and prices hardware using earlier runs. The 95% supply allowance is 257,736 screens. Human time assumes two readers and 20% adjudication, six minutes per judgment, on **all** qualifying splits if manually verified. At $30/hour the first row alone would exceed $115,000 in labor. The guarded variance proxy and bounded-loss calculation expose sensitivity to changing readers. [All costs](results/cost_projection.csv) · [Simulation code](confirmation.py)

The evidentiary bottleneck is generalization with independent reference judgments. A new deployment trial cannot be justified by the convenience of offline simulations.
