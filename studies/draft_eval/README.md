# When three reviewers read the same draft

**Does distributing three drafts improve majority decisions, and does writer disagreement tell us when to pay for review?** Every reviewer sees the same original source. We vary which anonymous draft accompanies the source, then ask what decisions and costs would result under different ways of assigning the recorded reviews.

[Prospective protocol](preregistration.md) · [Backend amendment](execution.md) · [Signed-off implementation](frozen.json) · [Review and failure cases](checks/assessment.md) · [Related work](literature.md) · [Log](log.md)

[22-page report](report/study.pdf) · [Main findings and decision](assessment.md) · [Interactive results](report/explorer.html) · [Tables](report/tables) · [Standalone figures](report/figures) · [Independent checks](review.md) · [Reproduction guide](files.md)

## Results across 2,900 source groups

Qwen3-8B wrote three drafts. Llama, Gemma and Mistral each reviewed each available draft. Sharing one draft and distributing the three slots expose each reader to the same drafts with the same probabilities. **Regrouping had little average effect.** On tables, a more useful decision was whether to review at all. These are separate tests.

| Contrast, percentage points with paired 95% intervals | TabFact | BoolQ |
|---|---:|---:|
| Distributed minus shared, complete grids, primary | +0.142 [−0.263, +0.557] | −0.029 [−0.303, +0.230] |
| Independent minus shared bare advice at 25% error, complete grids | −0.599 [−1.063, −0.129] | −0.435 [−0.686, −0.192] |
| Review disagreements minus writer majority | +0.961 [+0.275, +1.686] | +0.444 [−0.042, +0.958] |
| Review disagreements minus random review at the same rate | +0.976 [+0.353, +1.630] | +0.479 [+0.009, +0.980] |
| Review disagreements minus always distributing | +1.118 [+0.196, +2.039] | +1.611 [+0.444, +2.847] |

The last three rows measure correct decisions per original input, with missing assignments deferred. The intervals are pointwise. The [BoolQ random comparison](report/diagnostics.json) is sensitive to resampling noise. Against always distributing, targeted review used 45.48% and 49.33% fewer calls. Much of its apparent advantage came from fewer deferrals. [Mistral’s formatting failures](results/mistral.json) explain why that distinction matters. Wrong answers per input rose slightly on both point estimates.

Rebuild the report, offline explorer, tables and figures with Python 3.12 and uv. From the [repository root](https://github.com/adamlin1009/review-or-resample) or the folder containing the two study trees, run

```sh
bash studies/draft_eval/reproduce.sh
```

Open the downloaded HTML locally next to the PDF. The build verifies the public records and recomputes core quantities from aggregate counts. Only the separate private replay needs raw responses.

## Acquisition record

The [original pilot](../drafts/review.md) used MLX 8-bit. Its natural and controlled comparisons stay blinded. The only pilot outcomes used to choose a reader were unaided decisions. The [48-group bridge](bridge/README.md) measured how inputs, responses, deferrals and speed changed under BF16 on an L40S. The evaluation uses separate training-split source groups. A pilot association between writer disagreement and unsigned assignment sensitivity motivated the adaptive **secondary** comparison.

| Step | Public checkpoint |
|---|---|
| 384-source feasibility pilot | [fa58d7f](https://github.com/adamlin1009/review-or-resample/tree/fa58d7f/studies/drafts) |
| Hypotheses, adaptive policy and execution amendment | [a92812a](https://github.com/adamlin1009/review-or-resample/tree/a92812a/studies/draft_eval) |
| CUDA bridge and comparison with saved drafts | [c91bb92](https://github.com/adamlin1009/review-or-resample/tree/c91bb92/studies/draft_eval/bridge) |
| Scorers, independent checks, recovery, cost and label gates | [01c159b](https://github.com/adamlin1009/review-or-resample/tree/01c159b/studies/draft_eval) |
| Pre-inference receipt for the 1,700 and 1,200 groups | [35123b7](https://github.com/adamlin1009/review-or-resample/blob/35123b7/studies/draft_eval/frozen.json) |
| Both prediction banks sealed before the reference join | [da27ee1](https://github.com/adamlin1009/review-or-resample/blob/da27ee1/studies/draft_eval/predictions/joint.json) |
| Frozen estimates, deferrals and acquisition costs | [6ef992e](https://github.com/adamlin1009/review-or-resample/tree/6ef992e/studies/draft_eval/results) |
| Report, figures, explorer and additional checks | [a681b81](https://github.com/adamlin1009/review-or-resample/tree/a681b81/studies/draft_eval/report) |

## Run a synthetic study without model access

From the repository root with Python 3.12 and uv, run the following. These commands do not contact model providers or require a GPU. The first sync needs the package index.

```sh
cd studies/draft_eval
uv sync --locked
uv run --locked python -m pytest -q
uv run --locked python ../drafts/reference/fluoroscope_drafts.py --self-test
uv run --locked python rehearse.py
```

The [full rehearsal](checks/rehearsal.json) simulates all four workers and both source banks in a temporary directory. It tests missing votes, altered artifacts and interrupted runs. It does not exercise a GPU. The synthetic result digests include floating-point calculations and use the [recorded host](checks/preflight.json). Cross-platform numerical comparisons should allow for rounding.

