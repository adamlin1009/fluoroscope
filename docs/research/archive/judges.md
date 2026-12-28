# Judge selection, voting and order effects

[Research archive](README.md) · [Project home](../../../README.md)

These studies compared aggregation with selecting a member under the same audit budget. The controls, selection criteria and stopping decisions belong to their respective archives.

## When is a panel worth the extra judgments?

[Research assessment](../judgefolio/assessment.md) · [Tables and five figures](../judgefolio/README.md) · [Protocol committed before evaluation](../judgefolio/protocol.md) · [Independent calculations](../judgefolio/files.md#verification-of-the-external-run)

**Give the single judge the same audit.** Across 12 public JudgeFolio sources, a 30-member vote scored **85.416%** agreement with the reference after 100 labels. Selecting one member using exactly the same historical and audit evidence scored **84.688%**. For 1,000 subsequent decisions that difference amounts to about **7.3 additional agreements for 29,000 additional judgments**. These are [nominal calls](../judgefolio/results/calls.csv) on archived predictions.

![The selected single gains more than the vote from the first audit. The best fixed member in hindsight remains ahead on average.](../judgefolio/results/figures/agreement.png)

The best fixed member selected in hindsight scored **86.410%**. This optimistic comparison uses the evaluation answers. The vote fell short at every measured budget on average. The [continuation criterion](../judgefolio/results/screen.json) failed and the study closed on 26 December 2026. The result leaves open whether a panel can beat the best member on future cases.

Check the records and rebuild the tables and figures on CPU with Python 3.12. After the first sync this works offline. [Replication from the public data](../judgefolio/files.md) uses the pinned upstream release and a reduced historical prior.

```sh
uv sync --locked
bash scripts/judgefolio.sh check
bash scripts/judgefolio.sh figures
```

## Earlier judge studies

**Earlier development check · 26 December.** [Can coordinated presentation improve a majority while making unanimous decisions less reliable?](../consensus/README.md) On 385 complete PandaLM comparisons, even the best and worst global order mixtures differed by only 0.71 percentage points at the independent rule's unanimity rate. The fitted comparison missed its continuation criteria. The [county pilot](../order-assignment/README.md) also stopped before evaluation.

## Should five judges vote or use 25 labels to pick one member?

[Original decision](../judge-selection/README.md) · [Research assessment](../assessment.md) · [Research overview](../audits.md) · [RewardBench 2](../monotone/README.md) · [Stanford preferences](../local-information/README.md) · [Exact examples](../local-information/bound.md) · [Offline vote explorer](../monotone/figures/explorer.html)

Give each team 25 labeled disagreements. A weighted vote improved agreement with the reference over ordinary majority by **1.94 percentage points** on RewardBench 2 and **2.54 points** on Stanford preferences. Spend those same labels selecting one member and the comparison changes. The weighted vote trailed the selected judge by **0.32 and 0.61 points**, respectively, and used more than two judgments per new pair. The first deficit was uncertain when both pilot and evaluation prompts varied.

![The weighted vote beats majority and separately learned exceptions but trails selecting one judge on both archives.](../local-information/figures/decisions.png)

**What changes when several votes fit equally well?** About three quarters of 25-label pilots had multiple optimal rules. An [exploratory replay](../judge-ties/README.md) chose the rule with the lowest estimated call cost among them. Its agreement moved within 0.01 points of selection on both archives, with uncertainty in both directions. It still used **1.48 and 1.45 judgments** per pair. [Explore the tie rules offline](../judge-ties/figures/index.html) · [Costs and ranges](../judge-ties/figures/ties.pdf) · [Pilot budgets](../judge-ties/figures/budgets.pdf)

A narrower finding concerns which evidence helps. The weighted vote beat even the best hindsight rule confined to the counts for today's dissenters and the size of that minority on both fixed archives. The [planned transfer check](../local-information/README.md#finite-limit-and-sensitivity) found a small advantage sensitive to the posts and the judge pool. [Two exact examples](../local-information/bound.md) explain why using information from other disagreements and needing several judges at decision time are distinct questions. [Try both examples](../local-information/figures/examples.html) by downloading the file and opening it locally.

After `uv sync --locked`, run `UV_OFFLINE=1 bash scripts/replay_audits.sh` to reproduce all six archived studies, eleven figure pairs and both interactive tools on CPU. For the additional tie analysis use `UV_OFFLINE=1 bash scripts/replay_judge_ties.sh`. A [source-only option](../reviews/selection/README.md#separate-source-only-reproduction) rebuilds both five-judge studies and the follow-up without receiving any saved votes. See [data provenance and source replay](../audits.md#sources-and-terms). These are research records. Agreement with archived labels cannot establish deployment safety.
