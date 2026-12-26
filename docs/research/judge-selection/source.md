# What the JudgeFolio release can establish

**Inventory only, 26 December 2026 UTC.** The [authors’ table](https://github.com/Chao1208/judgefolio/blob/fdb7ff612f6277b8deb1debf3f6813df268a8d99/data/tasks.csv) reports 15 binary test tasks. Twelve have released references for all 10,661 items in those tasks. These represent **12 sources, 10 task families and 5,957 item clusters**. The [recount](inventory.csv) uses task metadata only. No modeling decision rests on outcomes from these items.

| Question | Constraint on the study |
| --- | --- |
| Is this the same task as the two preference studies? | Only Persuasive-Pairs is a choice of which of two texts is preferable on a criterion. The other eleven include paraphrase detection, attribution, bias and other classifications. A broad result tests transfer across types of decision. |
| Does this establish independent family replication? | The [release](https://github.com/Chao1208/judgefolio/tree/fdb7ff612f6277b8deb1debf3f6813df268a8d99#data) has 30 consistent anonymous judge identifiers. The mapping to model names is withheld. Its ten **task** families tell us nothing about the number of independent model developers. |
| Does it directly measure safety? | [HarmBench validation](https://github.com/Chao1208/judgefolio/blob/fdb7ff612f6277b8deb1debf3f6813df268a8d99/data/sources.csv) is one source with 592 items grouped by 298 behaviors. Other references include votes on persuasiveness and irony. Agreement with a reference does not establish truth or a guarantee about harmful behavior. |
| Can 10,661 rows support very precise estimates? | Split on the supplied clusters. One task has 950 rows in 35 clusters, another 950 in 43. Repeated splits and overlapping five-judge subsets reuse outcomes. Keep source-level contrasts visible and avoid treating them as independent replications. |
| Can we reproduce the published method exactly? | The [full analysis](https://github.com/Chao1208/judgefolio/blob/fdb7ff612f6277b8deb1debf3f6813df268a8d99/code/README.md) requires 23 undistributed reference sets. The public binary training subset covers 75 tasks from 56 sources. After the [authors’ overlap exclusions](https://github.com/Chao1208/judgefolio/blob/fdb7ff612f6277b8deb1debf3f6813df268a8d99/code/protocol.json), TyDi QA has zero public binary tasks in its own family for estimating a historical prior. Four targets have just one each. A history-based method needs a declared fallback. |
| Are judge calls a price? | The data permit counting requested votes. They omit actual latency, spend and inference traces by judge. Count invalid responses and any screening cost, with a common denominator for every method. |

## Recount without downloading any votes

```sh
uv run --locked python docs/research/judge-selection/inventory.py
```

The [script](inventory.py) reads exactly two pinned files, checks their SHA-256 digests and prints the eligible test inventory. The final column counts eligible public binary training **tasks**, before any outcome inspection. For offline use supply a directory containing `tasks.csv` and `protocol.json`. The [authors’ source notes](https://github.com/Chao1208/judgefolio/blob/fdb7ff612f6277b8deb1debf3f6813df268a8d99/data/sources.csv) document each label and filtering rule. The [prior work check](../literature.md#what-would-a-new-judge-selection-study-add) distinguishes binary accuracy from the portfolio metric in their paper.
