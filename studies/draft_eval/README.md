# When three reviewers read the same draft

**Does distributing three drafts improve majority decisions, and does writer disagreement tell us when to pay for review?** Every reviewer sees the same original source. We vary which anonymous draft accompanies the source, then ask what decisions and costs would result under different ways of assigning the recorded reviews.

[Prospective protocol](preregistration.md) · [Backend amendment](execution.md) · [Signed-off implementation](frozen.json) · [Review and failure cases](checks/assessment.md) · [Related work](literature.md) · [Log](log.md)

## Acquisition record

The [original pilot](../drafts/review.md) used MLX 8-bit. Its natural and controlled comparisons stay blinded. The only pilot outcomes used to choose a reader were unaided decisions. The [48-group bridge](bridge/README.md) measured how inputs, responses, deferrals and speed changed under BF16 on an L40S. The evaluation uses separate training-split source groups. A pilot association between writer disagreement and unsigned assignment sensitivity motivated the adaptive **secondary** comparison.

| Step | Public checkpoint |
|---|---|
| 384-source feasibility pilot | [fa58d7f](https://github.com/adamlin1009/fluoroscope/tree/fa58d7f/studies/drafts) |
| Hypotheses, adaptive policy and execution amendment | [a92812a](https://github.com/adamlin1009/fluoroscope/tree/a92812a/studies/draft_eval) |
| CUDA bridge and comparison with saved drafts | [c91bb92](https://github.com/adamlin1009/fluoroscope/tree/c91bb92/studies/draft_eval/bridge) |
| Scorers, independent checks, recovery, cost and label gates | [01c159b](https://github.com/adamlin1009/fluoroscope/tree/01c159b/studies/draft_eval) |
| Pre-inference receipt for the 1,700 and 1,200 groups | [35123b7](https://github.com/adamlin1009/fluoroscope/blob/35123b7/studies/draft_eval/frozen.json) |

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

