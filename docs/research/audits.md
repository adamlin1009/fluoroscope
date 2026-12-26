# When should a second opinion overrule the first?

**Research checkpoint · 26 December 2026 UTC.** The practical question is what a team should do with a few trusted labels and several imperfect judges. The same panel can outperform a random judge and underperform a judge the team could have picked in advance. The most useful comparison so far is between spending those labels to learn how judges should vote and spending them to **select one judge**.

Start with the [paired comparison](local-information/figures/decisions.pdf), [the Stanford test](local-information/README.md), [the voting sandbox](monotone/figures/explorer.html) or the [exact examples](local-information/bound.md). “Agreement” means matching the recorded reference. A study can establish that a method better predicts these references without resolving whether the references are right.

## How the question changed

The [original Qwen training study](comparison/results.md) asked about biased approval. Its held-out endpoint is complete and remains unchanged. A [later controlled study](calibration/results.md) found that combining the model and a fallible hint could underperform the hint alone. The [override analysis](override-audit/README.md) showed why observing how often a model departs from advice can mislead. The new analyses use archived votes, with labels for checking the answer. They address a different decision and cannot confirm the original hypothesis.

| Study | Question | Most informative observation |
| --- | --- | --- |
| [HELM](committee/README.md) | Does agreement reveal the value of a committee? | Holding individual accuracy fixed and changing which mistakes coincide changed the gain from voting. A formula assuming homogeneous errors even implied impossible gains. |
| [RewardBench](reward/README.md) | Which single judge should the vote have to beat? | On 740 Safety pairs, majority gained 4.84 points over a random member but lost 2.08 against the member ranked highest on other tasks. |
| [Anthropic preferences](audit-transfer/README.md) | Should the audit use local conversations? | The planned conservative switch remained inconclusive for harmlessness. An apparent benefit depended on how readily we switched. |
| [Summary preferences](dissent/README.md) | Do three judges need three independent exceptions? | After 25 labels, fitting every possible exception lost 0.636 points to choosing a single member or majority. With all pilot labels, the sign reversed. |
| [RewardBench 2](monotone/README.md) | Does restricting how five votes combine improve generalization? | The monotone restriction gained 0.766 points over unrestricted fitting and 0.099 over equal-sized scrambled classes. It failed the practical comparison against selecting one judge. |
| [Stanford Human Preferences](local-information/README.md) | Does the count-only ceiling survive on a new preference signal without prior ranks in the learner? | On the fixed archive the vote gained 0.349 points over the best rule of local counts and size. The gap crossed zero in resampling. Picking one judge did better. |

## What 25 labels bought

![The weighted vote beats separately fitted exceptions on both archives. Picking one judge with the same labels is competitive on RewardBench 2 and better on Stanford.](local-information/figures/decisions.png)

| Weighted vote minus alternative in points | [RewardBench 2](monotone/results/intervals.csv) | [Stanford](local-information/results/comparisons.csv) |
| --- | ---: | ---: |
| Ordinary majority | +1.938 [+1.593, +2.294] | +2.542 [+2.030, +3.058] |
| Independent exceptions | +0.766 [+0.686, +0.844] | +0.588 [+0.374, +0.802] |
| Select one member | −0.323 [−0.641, −0.020] | −0.610 [−1.028, −0.212] |
| Select one, varying both data pools | [−0.780, +0.061] | [−1.137, −0.120] |

The first three intervals resample evaluation groups with the pilot fixed. The last row gives the central 95% of 500 refits of both pools on [RewardBench 2](monotone/sensitivity/joint.csv) and [Stanford](local-information/sensitivity/joint.csv). These are different tasks with overlapping judges, different tie rules and different team rosters. The original vote needed [2.117](monotone/cost/summary.csv) and [2.166](local-information/results/summary.csv) judgments per new case on average. A single member needs one. Screening and model-specific costs are separate.

**What evidence does the vote exploit?** On RewardBench 2, the [post-result bound](monotone/limits/limits.csv) gave the vote an edge of 0.483 points over any shared rule of minority size, the number of audit cases with those dissenters and their wins. On Stanford, the [prospective bound](local-information/results/finite.csv) held even with a rank-neutral fit. This is a finite information comparison. The Stanford advantage [failed the stability test](local-information/figures/limits.pdf). Adding seat ranks to a local rule also raises both hindsight ceilings above the learned vote. The one tested ranking transferred poorly.

**What does the result leave open?** Selecting one judge also uses evidence across all patterns. [Exact constructions](local-information/bound.md) show why a positive gap over a local rule can coexist with optimal single selection. Conversely, a vote that matches the best local mapping can still beat every available single. [Try both examples](local-information/figures/examples.html) at label budgets from 0 to 30. Download the file and open it locally. The [independent AI critique](reviews/selection/README.md) led to a bounded reanalysis. Independent reproduction by an outside investigator remains open.

## What the choice among ties changes

The [additional check](judge-ties/README.md) changes the tie decision while preserving the best achievable pilot score. At 25 labels, the cheapest maximizer exceeded the original vote by 0.329 and 0.601 points. It came within 0.01 points of one selected judge on both fixed archives but used 1.481 and 1.452 calls. Both [joint ranges](judge-ties/figures/ties.pdf) versus selection cross zero. Full-pilot results differ between tasks. The proposed close-team exception failed the omission and majority checks.

A single selected member also beats the counts-and-size hindsight ceiling by 0.807 and 0.960 points, with positive lower percentiles in both reanalyses. Giving the local mapping seat ranks reverses both signs. [Information comparison](judge-ties/figures/evidence.pdf) · [Limits on cost and agreement](judge-ties/bounds/constraints.csv). Preserve the original endpoint and intervals in the table above. The new results are exploratory checks on the same inputs.

## Rebuild on CPU

For just the two five-judge studies, the [smaller review package](reviews/selection/README.md#separate-source-only-reproduction) can rebuild the comparisons from public sources without copying any stored votes or model scores. See the [assessment](assessment.md) for current limits and resource estimates.

Use the repository root, Python 3.12 and [the lockfile](../../uv.lock). No API keys, model weights, live model calls or access to the original held-out files are needed.

```bash
uv sync --locked
UV_OFFLINE=1 bash scripts/replay_audits.sh
```

The command writes to a new `figures/research/audits.XXXXXXXX/` directory. It regenerates decisions, analysis tables, the offline voting and mathematical examples, and eleven vector PDF and 300 DPI PNG pairs. It checks each result against the versioned reference before advancing to dependent analyses. It leaves checked-in results alone. The two five-judge studies regenerate about 91 MB of draw masks and 70 MB of audit positions and cell counts. Keep the original output until its checks have passed.

| Rebuild separately | Main starting point |
| --- | --- |
| `bash scripts/replay_committee.sh` | [HELM votes](committee/votes) |
| `bash scripts/replay_reward.sh` | [Safety and ranking votes](reward/votes) |
| `bash scripts/replay_hh.sh` | [Anthropic packets](audit-transfer/votes) |
| `bash scripts/replay_dissent.sh` | [Summary votes](dissent/votes) and earlier Anthropic packets |
| `bash scripts/replay_monotone.sh` | [Five-judge packets](monotone/votes) and [frozen mask hashes](monotone/decisions/masks.csv) |
| `bash scripts/replay_info.sh` | [Stanford votes](local-information/votes), historical vote packets and [frozen draw hashes](local-information/decisions/arrays.csv) |
| `bash scripts/replay_judge_ties.sh` | Separate post-review reanalysis of the two five-judge studies. [Isolated choices](judge-ties/decisions/sources.csv), all tables, three figure pairs and the [interactive comparison](judge-ties/figures/index.html). Add `--plots-only` to render from saved tables. |

For the optional source-level check, run `bash scripts/replay_audits.sh --raw`. The first run retrieves several gigabytes of public data, including sensitive real conversations and safety-test material. Each file is checked against its version manifest. Parsed input tables and independent raw recounts get checked in addition to the analyses. A missing upstream file or changed digest should stop this check. Validated inputs are cached under `artifacts/reviewer/{committee-v1,reward-screen-v1,preference-v1,monotone-v1}`. Individual replay commands also take `--raw`. The default offline replay makes no requests for these files.

**What the checks mean.** The [comparator](../../scripts/verify_audit_tables.py) requires exact table sets, row order and field values, with absolute tolerance 10⁻⁸ for decimal fields and vector entries in numerical result tables. Pilot-only mask checks are byte-exact. [Figure checks](../../scripts/check_audit_figures.py) inspect embedded TrueType fonts, vector output, dimensions and resolution. On a matching machine, `uv run python scripts/check_audit_figures.py PATH_TO_REPLAY --compare-pixels` also compares the PNG pixels. If Playwright and Chromium are available, `python scripts/check_mono_viewer.py` exercises the interactive vote explorer and `python scripts/check_info_examples.py` checks all 62 states of the mathematical examples. The default rebuild has no browser dependency.

[Verification record](log.md#2026-12-26--natural-task-feasibility) on arm64 Darwin 27.2.0 with uv 0.13.15, Python 3.12.2, NumPy 2.5.5, SciPy 1.18.1, PyArrow 26.0.1, Matplotlib 3.11.2 and Pillow 13.0.0. All data transformations, analyses and plots were implemented with Codex assistance. The same investigator prepared and checked the analyses, including the separate implementations. These checks are computational. No external replication, new human annotation, independent approval or effectiveness in deployment is implied.

## Sources and terms

Contains information from [RewardBench](https://huggingface.co/datasets/allenai/reward-bench), [preference-test-sets](https://huggingface.co/datasets/allenai/preference-test-sets/tree/0d1fa41424b53512142c01579802f6a5143aebfb) and [RewardBench 2](https://huggingface.co/datasets/allenai/reward-bench-2/tree/7ff08853b0d5686e79b13fda8677024f566a104a), made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/). Thanks to AllenAI, the benchmark contributors, original data providers and the model developers. The [first benchmark](https://arxiv.org/abs/2403.13787) and [second benchmark](https://arxiv.org/abs/2506.01937) describe the sources and scoring. Underlying datasets and model outputs have their own terms.

| Inputs | Exact record |
| --- | --- |
| [Stanford HELM Classic 0.3.0](https://crfm.stanford.edu/helm/classic/v0.3.0/) results on [BoolQ](https://github.com/google-research-datasets/boolean-questions) ([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)) and [IMDb](https://ai.stanford.edu/~amaas/data/sentiment/) | [Objects and generations](committee/sources.csv) · [verified digests](committee/votes/downloads.csv) |
| AllenAI [RewardBench scores](https://huggingface.co/datasets/allenai/reward-bench-results/tree/96302cc604e4f257dc526272c803c4eff27e3469) | [Score manifest](reward/sources.csv) · [reference and result revisions](../../scripts/reward_source.py) |
| [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) and [Stiennon et al. summary comparisons](https://arxiv.org/abs/2009.01325), via AllenAI | [Anthropic files](audit-transfer/sources.csv) · [summary files](dissent/sources.csv) · [reference lineage](audit-transfer/provenance/lineage.csv) |
| AllenAI [RewardBench 2 scores](https://huggingface.co/datasets/allenai/reward-bench-2-results/tree/b19c7033e964187d12e74a43a07f2d727a3d37e5) | [Versions, sizes and SHA-256 checks](monotone/sources.csv) |
| [Stanford Human Preferences](https://huggingface.co/datasets/stanfordnlp/SHP/tree/e94b5f32602712d78ed494fe79105b1959396686) via AllenAI | [Stanford files](local-information/original.csv) · [converted pairs and scores](local-information/sources.csv) · [source matching](local-information/provenance/original.csv) |

**Release status.** The analyses use derived IDs, ranks, scalar scores and other text-free records. Raw prompts, conversations, completions and model weights stay outside Git. Review redistribution conditions for the derived packets and original components before public release. The two linked score repositories did not display an explicit license in their pinned listings. The benchmark reference license should not be assumed to cover those files. Where permission is uncertain, keep packets local and provide scripts that reconstruct them from authorized sources. Public availability does not imply that an evaluation row was unseen during training.

[Research log](log.md) · [Related work](literature.md) · [Limitations](limitations.md) · [Next decision](decisions.md)
