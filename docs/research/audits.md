# When should a second opinion overrule the first?

**Research checkpoint · 26 December 2026 UTC.** The practical question is what a team should do with a few trusted labels and several imperfect judges. The same panel can outperform a random judge and underperform a judge the team could have picked in advance. The most useful comparison so far is between spending those labels to learn how judges should vote and spending them to **select one judge**.

Start with the [five-judge study](monotone/README.md), [its voting sandbox](monotone/figures/explorer.html) or [the three-judge argument](dissent/math.md). “Agreement” means matching the recorded reference. A study can establish that a method better predicts these references without resolving whether the references are right.

## How the question changed

The [original Qwen training study](comparison/results.md) asked about biased approval. Its held-out endpoint is complete and remains unchanged. A [later controlled study](calibration/results.md) found that combining the model and a fallible hint could underperform the hint alone. The [override analysis](override-audit/README.md) showed why observing how often a model departs from advice can mislead. The new analyses use archived votes, with labels for checking the answer. They address a different decision and cannot confirm the original hypothesis.

| Study | Question | Most informative observation |
| --- | --- | --- |
| [HELM](committee/README.md) | Does agreement reveal the value of a committee? | Holding individual accuracy fixed and changing which mistakes coincide changed the gain from voting. A formula assuming homogeneous errors even implied impossible gains. |
| [RewardBench](reward/README.md) | Which single judge should the vote have to beat? | On 740 Safety pairs, majority gained 4.84 points over a random member but lost 2.08 against the member ranked highest on other tasks. |
| [Anthropic preferences](audit-transfer/README.md) | Should the audit use local conversations? | The planned conservative switch remained inconclusive for harmlessness. An apparent benefit depended on how readily we switched. |
| [Summary preferences](dissent/README.md) | Do three judges need three independent exceptions? | After 25 labels, fitting every possible exception lost 0.636 points to choosing a single member or majority. With all pilot labels, the sign reversed. |
| [RewardBench 2](monotone/README.md) | Does restricting how five votes combine improve generalization? | The monotone restriction gained 0.766 points over unrestricted fitting and 0.099 over equal-sized scrambled classes. It failed the practical comparison against selecting one judge. |

**The strongest explanation is still exploratory.** Most of the five-judge gain came from [overruling strict empirical winners](monotone/support/intervals.csv). Discarding all narrow wins performed worse. [A hindsight bound](monotone/limits-plan.md) shows that even the optimal shared decision using only the number of local labels, their wins and minority size falls short here. Adding judges' prior ranks raises the attainable ceiling above the learned vote. This distinguishes information in a particular pattern from information elsewhere on the team. It leaves both the value of prior rankings and the appropriate cost of collecting other votes open.

## Rebuild on CPU

Use the repository root, Python 3.12 and [the lockfile](../../uv.lock). No API keys, model weights, live model calls or access to the original held-out files are needed.

```bash
uv sync --locked
UV_OFFLINE=1 bash scripts/replay_audits.sh
```

The command writes to a new `figures/research/audits.XXXXXXXX/` directory. It regenerates decisions, analysis tables, the offline HTML explorer, and nine vector PDF and 300 DPI PNG pairs. It checks each result against the versioned reference before advancing to dependent analyses. It leaves checked-in results alone. The five-judge draw masks occupy about 91 MB in the output and can be regenerated from the pilot packet. Keep the original output until its checks have passed.

| Rebuild separately | Main starting point |
| --- | --- |
| `bash scripts/replay_committee.sh` | [HELM votes](committee/votes) |
| `bash scripts/replay_reward.sh` | [Safety and ranking votes](reward/votes) |
| `bash scripts/replay_hh.sh` | [Anthropic packets](audit-transfer/votes) |
| `bash scripts/replay_dissent.sh` | [Summary votes](dissent/votes) and earlier Anthropic packets |
| `bash scripts/replay_monotone.sh` | [Five-judge packets](monotone/votes) and [frozen mask hashes](monotone/decisions/masks.csv) |

For the optional source-level check, run `bash scripts/replay_audits.sh --raw`. The first run retrieves several gigabytes of public data, including sensitive real conversations and safety-test material. Each file is checked against its version manifest. Parsed input tables and independent raw recounts get checked in addition to the analyses. A missing upstream file or changed digest should stop this check. Validated inputs are cached under `artifacts/reviewer/{committee-v1,reward-screen-v1,preference-v1,monotone-v1}`. Individual replay commands also take `--raw`. The default offline replay makes no requests for these files.

**What the checks mean.** The [comparator](../../scripts/verify_audit_tables.py) requires exact table sets, row order and field values, with absolute tolerance 10⁻⁸ for decimal fields in numerical result tables. Pilot-only mask checks are byte-exact. [Figure checks](../../scripts/check_audit_figures.py) inspect embedded TrueType fonts, vector output, dimensions and resolution. On a matching machine, `uv run python scripts/check_audit_figures.py PATH_TO_REPLAY --compare-pixels` also compares the PNG pixels. If Playwright and Chromium are available, `python scripts/check_mono_viewer.py` exercises the interactive tool. The default rebuild has no browser dependency.

[Verification record](log.md#2026-12-26--natural-task-feasibility) on arm64 Darwin 27.2.0 with uv 0.13.15, Python 3.12.2, NumPy 2.5.5, SciPy 1.18.1, PyArrow 26.0.1, Matplotlib 3.11.2 and Pillow 13.0.0. All data transformations, analyses and plots were implemented with Codex assistance. The same investigator prepared and checked the analyses, including the separate implementations. These checks are computational. No external replication, new human annotation, independent approval or effectiveness in deployment is implied.

## Sources and terms

Contains information from [RewardBench](https://huggingface.co/datasets/allenai/reward-bench), [preference-test-sets](https://huggingface.co/datasets/allenai/preference-test-sets/tree/0d1fa41424b53512142c01579802f6a5143aebfb) and [RewardBench 2](https://huggingface.co/datasets/allenai/reward-bench-2/tree/7ff08853b0d5686e79b13fda8677024f566a104a), made available under the [ODC Attribution License](https://opendatacommons.org/licenses/by/1-0/). Thanks to AllenAI, the benchmark contributors, original data providers and the model developers. The [first benchmark](https://arxiv.org/abs/2403.13787) and [second benchmark](https://arxiv.org/abs/2506.01937) describe the sources and scoring. Underlying datasets and model outputs have their own terms.

| Inputs | Exact record |
| --- | --- |
| [Stanford HELM Classic 0.3.0](https://crfm.stanford.edu/helm/classic/v0.3.0/) results on [BoolQ](https://github.com/google-research-datasets/boolean-questions) ([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)) and [IMDb](https://ai.stanford.edu/~amaas/data/sentiment/) | [Objects and generations](committee/sources.csv) · [verified digests](committee/votes/downloads.csv) |
| AllenAI [RewardBench scores](https://huggingface.co/datasets/allenai/reward-bench-results/tree/96302cc604e4f257dc526272c803c4eff27e3469) | [Score manifest](reward/sources.csv) · [reference and result revisions](../../scripts/reward_source.py) |
| [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) and [Stiennon et al. summary comparisons](https://arxiv.org/abs/2009.01325), via AllenAI | [Anthropic files](audit-transfer/sources.csv) · [summary files](dissent/sources.csv) · [reference lineage](audit-transfer/provenance/lineage.csv) |
| AllenAI [RewardBench 2 scores](https://huggingface.co/datasets/allenai/reward-bench-2-results/tree/b19c7033e964187d12e74a43a07f2d727a3d37e5) | [Versions, sizes and SHA-256 checks](monotone/sources.csv) |

**Release status.** The analyses use derived IDs, ranks, scalar scores and other text-free records. Raw prompts, conversations, completions and model weights stay outside Git. Review redistribution conditions for the derived packets and original components before public release. The two linked score repositories did not display an explicit license in their pinned listings. The benchmark reference license should not be assumed to cover those files. Where permission is uncertain, keep packets local and provide scripts that reconstruct them from authorized sources. Public availability does not imply that an evaluation row was unseen during training.

[Research log](log.md) · [Related work](literature.md) · [Limitations](limitations.md) · [Next decision](decisions.md)
