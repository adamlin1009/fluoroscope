# When is voting worth the additional judgments?

**A 100-label audit improved the single-judge option more than the vote.** The vote still gained **0.728 percentage points** over the judge chosen in advance. It fell **0.994 points** short of the best fixed member in hindsight. The [prespecified continuation test](results/screen.json) required a gain above one point against hindsight and three robustness checks. It failed on all four counts. We closed the study after one external evaluation.

[Research assessment](assessment.md) · [Tables and uncertainty](results/tables.md) · [Frozen protocol](protocol.md) · [Reproduction](files.md) · [Numerical verification](files.md#verification-of-the-external-run)

![At 100 labels, the vote beat the selected single on nine of twelve sources and the hindsight winner on one.](results/figures/sources.png)

## How much supervision was enough?

We compared **V**, the learned JudgeFolio vote, with **S**, the individual with the highest posterior skill estimate from the identical audit and history. **H** is the best fixed member of the same roster on each assessment split after seeing the answers. A researcher can choose V or S ahead of time. Only H uses future references.

| New labels | V agreement | S agreement | H agreement | V − H (pp) | V − S (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| History only | 83.858% | 82.042% | 86.410% | −2.552 | +1.816 |
| 25 | 85.198% | 84.384% | 86.410% | −1.212 | +0.814 |
| 50 | 85.294% | 84.342% | 86.410% | −1.115 | +0.953 |
| **100** | **85.416%** | **84.688%** | **86.410%** | **−0.994** | **+0.728** |
| Full pilot | 85.744% | 84.903% | 86.410% | −0.666 | +0.841 |

No measured budget cleared H on average. The [full pilot](results/calls.csv) contained 262–699 labels. At 100 the joint cluster resampling ranges were **[+0.369, +1.175] pp** against S and **[−2.088, −1.370] pp** against H. Reselecting H on each draw shifts the second range. [Why it misses the observed value](assessment.md#why-the-observed-score-lies-outside-its-resampling-range).

**What the additional calls buy.** V and S each used a screen averaging 13,448.6 archived judgments per pilot and 100 new reference labels. For 1,000 subsequent decisions the full vote requires 30,000 judgments and the single 1,000. At the measured difference that is **7.28 additional reference agreements for 29,000 extra calls**, or about 3,984 extra calls per net agreement. The [request counts](results/calls.csv) are nominal. We did not measure prices, latency or safety improvements.

## Figures

| Question | Vector PDF | 300 dpi PNG |
| --- | --- | --- |
| How do V, S and H change with more labels? | [Agreement](results/figures/agreement.pdf) | [PNG](results/figures/agreement.png) |
| How much of V − S survives comparison with H? | [Decomposition](results/figures/decomposition.pdf) | [PNG](results/figures/decomposition.png) |
| Which sources change the conclusion? | [Source effects](results/figures/sources.pdf) | [PNG](results/figures/sources.png) |
| How many calls does each policy require? | [Judgments](results/figures/calls.pdf) | [PNG](results/figures/calls.png) |
| How sensitive are the results to priors and regularization? | [Controls](results/figures/controls.pdf) | [PNG](results/figures/controls.png) |

## Design and replay

All 30 anonymous judges, 10,661 labeled items, 5,957 clusters and 12 binary sources. Each source contributes equally after averaging the authors’ 20 overlapping cluster splits. Audits use nested prefixes in disagreement order. We rebuilt the historical prior from 75 released binary training tasks and retained three upstream constants. Unavailable labels preclude full replication of the original prior.

[Five-member recount](archive/README.md) · [Adversarial review](review.md) · [Closest prior work](related.md) · [Rehearsal across 56 training sources](training/README.md) · [Pre-access commit](https://github.com/adamlin1009/review-or-resample/commit/0667f47b71a62ae750db765eb60f949435d24c1c)

From the repository root, use Python 3.12. Once synced, these commands check the sealed files, verify the summaries and rebuild the figures and tables offline. [Full instructions](files.md) cover replication from pinned public ballots in a new output directory.

```sh
uv sync --locked
bash scripts/judgefolio.sh check
bash scripts/judgefolio.sh figures
```

## Provenance

The [JudgeFolio release by Li, Guan, Yu and Wang](https://github.com/Chao1208/judgefolio/tree/fdb7ff612f6277b8deb1debf3f6813df268a8d99) is the source of the judgments, split seeds, reference metadata and implementation. The authors release their compiled data, including judge votes, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Gold labels retain their [source-specific terms](https://github.com/Chao1208/judgefolio/blob/fdb7ff612f6277b8deb1debf3f6813df268a8d99/data/sources.csv). This repository reports derived statistics using a changed prior, comparator and unit of analysis. No endorsement is implied.

The investigator specified the endpoint and supplied exploratory estimates from a separate AI-assisted analysis. Lead Codex wrote the implementation, independent recount, tests, tables, figures and notes. Roundtable provided four critiques and one directed follow-up. No external human replication has taken place. See the [chronological log](../log.md#2026-12-26--judgefolio-supervision-study).
