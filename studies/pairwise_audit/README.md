# Can a pairwise audit miss unsafe unanimity?

**Decision · Retain the audit. Stop the standalone flagship study.** In a replay of 7,647 questions, changing who saw which draft produced **0.286 more wrong unanimous decisions per 1,000 disputed cases**, with a paired 95% interval from **0.624 fewer to 1.222 more**. The interval crosses zero and our predeclared threshold of one extra mistake. We cannot establish practical equivalence or a consequential harm.

[Decision rule](plan.md) · [Evidence and denominators](evidence.md) · [Operating costs](decision.md) · [Proofs](methods.md) · [Skeptical review](assessment.md) · [Future test](confirmation.md) · [Rebuild](reproduction.md)

## The experiment

Take three drafts that split 2–1. Llama, Gemma and Mistral each privately review **one** draft. With **A**, share one randomly chosen draft one third of the time and otherwise distribute all three at random. With **B**, two reviewers see the same draft and the third sees a different one. Randomize all identities uniformly.

Consider any two named reviewers on one question. Under both policies they receive each of the nine ordered draft pairs with probability 1/9. Their entire paired response distribution, including failures, is therefore identical on the recorded grid. The three-way pattern changes. An automatic decision means accepting either binary verdict when three issued votes agree. A second service uses every issued majority.

**Why a reversal is possible.** Suppose all readers copy and two drafts are correct. A gets the majority right 8/9 of the time, B only 2/3. Both accept one third of cases by unanimity. One third of A's unanimous decisions are wrong. B makes no unanimous mistakes. On complete binary grids, any gain in majority accuracy at fixed pair laws necessarily increases wrong unanimous mass by half as much. This is [one mathematical identity](methods.md), already implicit in [prior examples](reviews/classical.md). Its magnitude on real panels is the empirical question.

## What the recorded panels did

![Paired changes in correct majorities, wrong unanimous decisions and acceptance with uncertainty](results/paired.png)

[Vector figure](results/paired.pdf) · [Estimates](results/policies.csv) · [Paired differences](results/contrasts.csv)

| Per 1,000 valid splits unless indicated | A | B | A minus B [95% interval] |
|---|---:|---:|---:|
| Correct majority | 628.405 | 627.691 | +0.714 [−1.072, +2.590] |
| Incorrect majority | 346.376 | 347.090 | −0.714 [−2.590, +1.072] |
| Deferred majority | 25.219 | 25.219 | 0 [0, 0] |
| Unanimous decisions | 380.183 | 380.325 | −0.142 [−0.387, +0.087] |
| **Wrong unanimous decisions** | **99.868** | **99.583** | **+0.286 [−0.624, +1.222]** |
| Errors per 1,000 unanimous decisions | 262.685 | 261.836 | +0.849 [−1.521, +3.301] |
| Errors after thinning to equal acceptance | 99.868 | 99.545 | +0.323 [−0.575, +1.254] |

This is **exploratory**. [X1](../review_or_resample/assessment.md) and [DV1](../draft_visibility/findings.md) previously examined this archive. We fixed the PA1 decision rule before opening its contrasts. We retained 58,438 valid split starts, including 4,200 with incomplete reviews. They overlap. The 10,000 paired resamples use **7,617 linked source groups** across five fixed tasks, preserving both writers and all starts. Equal weighting precedes conditioning. See the [full service](evidence.md) for what happens to nontriggers.

## What survived attempts to explain it away

- **The decisions move. The changes nearly cancel.** On complete split grids the probability of a YES majority moved by 4.31 percentage points in absolute value on average. Wrong unanimity increased by 9.10 per 1,000 where the writer majority was correct and decreased by 10.84 where it was wrong. The reference is unavailable when choosing a policy.
- **Simple copying easily generates larger changes.** Literal copying predicts +12.89 wrong unanimous decisions per 1,000. On the recorded grids where at least one verdict departed from the assigned draft, the estimate was −0.67 [−1.36, +0.04]. An [additional disjoint-draft check](evidence.md#does-an-effect-recur-on-new-drafts) found weak evidence for repeatability beyond exact agreement.
- **A bound is more informative than selecting a favorable lottery.** Even the full range across *all* pair-uniform assignment laws, holding one law fixed across the roster, was only **0.687 wrong unanimities per 1,000**. This exact archive bound has an approximate simultaneous sampling upper limit of 1.944. It cannot certify a future service.
- **One blind reader removes the assignment effect exactly.** It avoided 4.96 wrong unanimous decisions per 1,000 relative to A, while increasing majority deferrals by 11.63. It also changed the evidence and instructions. Neither blind nor matched panels minimized observed loss against [simpler alternatives](decision.md).

## What an evaluator should change

1. Log the assignment rule and joint verdicts, including failures. Measure accepted errors and acceptance together. Marginal accuracy, pair agreement and the fraction unanimous can all miss changes in who is wrong together.
2. When replaying an isolated three-draft bank, keep the slot alignment. **Three pair histograms computed on matching slots** recover the entire A and B laws on each start. [Executable reconstruction](audit.py) and [proof](methods.md) separate this stronger record from ordinary pooled pair statistics. It works with failed votes. Four slots already admit a counterexample.
3. Prioritize independent labels by how much each question can change the decision. On this bank, 1,328 questions determine the exact difference in wrong unanimous mass, given resolved binary labels. Establishing each arm's absolute risk separately needs more than 3,700. The [label budget calculation](results/coassignment.csv) is a worst-case accounting exercise. No human judgments were collected.

The more useful next test for Fluoroscope remains whether showing a draft adds value over asking an equally capable reader independently under matched instructions. Keep this audit as a control in that work. A new dedicated two-bank study is [designed and simulated](confirmation.md) and remains unfunded.

## Reproduce locally

```bash
bash studies/pairwise_audit/rebuild.sh
```

The full command requires the two previously scored local releases. Use `--public` to verify the aggregate package and render figures without private records. See [dependencies, revisions and verification](reproduction.md). No model execution, uploads or changes to previous studies.
