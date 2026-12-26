# Where should a team spend its next 25 labels?

**Development comparison · 26 December 2026 UTC.** We compared a small audit on a familiar safety benchmark with one using conversations from the target task. The primary prediction of a local advantage remains **unresolved** on the harmlessness task. A more permissive switching rule benefited from local labels. It was a secondary test.

[Protocol](plan.md) · [Frozen probabilities](policies) · [Results](results) · [Follow-up plan](diagnostics-plan.md) · [Vector figure](figures/transfer.pdf) · [Replay](../audits.md)

![Conservative switches based on the local pilot help on some teams and occur less often. A paired analysis that changes both pilots and evaluation groups is inconclusive on both tasks.](figures/transfer.png)

## What transfers?

Keep one team of three judges. The incumbent is the member with the best accuracy on the [non-safety benchmark comparisons](../reward/selection/rank.csv). An audit can switch the team to majority voting. Draw up to 25 distinct disagreements between the incumbent and majority either from 731 tie-free safety examples or the local pilot. The guarded rule switches if the one-sided hypergeometric tail under a 50% boundary is at most 0.025. The empirical rule switches after strictly more wins than losses. Each team spends its own budget. All averages integrate over all possible draws.

We used 13 judges and all 286 trios, with the same models across both sources. The [coverage report](votes/coverage.csv) counts first-turn overlap exclusions, text mismatches, identical answers, empty turns and pilot ties. The first user turn determines split membership by a fixed hash. The estimate concerns a policy fitted on pilot conversations and scored on disjoint conversations. It does not cover a shift in model developers or human labeling criteria.

| [Estimate in percentage points](results/intervals.csv) | Harmlessness, primary task | Helpfulness, secondary task |
| --- | ---: | ---: |
| Pilot / evaluation cases | 692 / 1,509 | 1,908 / 4,032 |
| Evaluation source groups | 1,422 | 3,818 |
| Local minus benchmark, guarded | +0.184 [−0.016, +0.385] | −0.170 [−0.250, −0.091] |
| Above with equal spend per team | +0.182 [−0.018, +0.384] | −0.172 [−0.252, −0.093] |
| Local minus benchmark, empirical | +1.134 [+0.825, +1.431] | +0.291 [+0.198, +0.388] |
| Local guarded minus always voting | −0.469 [−1.073, +0.115] | −0.451 [−0.766, −0.138] |

Check the [absolute scores and costs](results/estimates.csv). Each entry uses 4,000 paired percentile resamples of the evaluation groups with the pilots fixed. Uncertainty concerns average reference agreement, conditional on the fitted probabilities. The originally planned test did not establish a guarded gain over both fixed policies. On harmlessness the majority scored 49.70% versus 49.96% for random and 48.57% for the incumbent. On helpfulness it scored 68.41%, 64.36% and 66.83% respectively. See [summary](results/summary.csv).

### Do conclusions change if the pilots change?

**Exploratory.** Resampling the [three pools jointly](diagnostics/joint.csv) gives 95% ranges [−0.112, +0.559] and [−0.419, +0.103] for the guarded contrast. The apparent disadvantage on helpfulness is sensitive to the audit pool. The empirical comparison retains a positive range on both targets. It also carries a larger risk of switching to an inferior policy.

### How often does the policy switch?

On harmlessness, the [local rule](quality/switch_quality.csv) switches 11.17% of the time compared with 26.38% on the benchmark. Its gains per switch are +5.98 and +1.84 points respectively. Let p denote switch frequency and v average gain conditional on switching. Then

    p_local v_local − p_source v_source
    = p_local (v_local − v_source) + (p_local − p_source) v_source.

The [two terms](quality/decomposition.csv) are +0.463 and −0.279 on harmlessness and +0.411 and −0.581 on helpfulness. Holding switch rate constant, the local strategy beats favoring the strongest benchmark pilot results by +0.443 and +0.510 points. Against using all benchmark answers at that rate the differences are +0.330 and −0.070. [Simultaneous bands](quality/switch_bands.csv) cover zero in the latter case. These comparisons condition on observed rates and were devised after seeing the primary result.

### Is the harmlessness reference reversed?

The poor absolute scores deserved scrutiny. We traced each converted comparison back to the [original Anthropic test files](original.csv). When a later conversation clearly continued one of two replies in this pool, the continuation used the rejected reply in 70 of 70 harmless cases and the chosen reply in 170 of 172 helpful cases. This is consistent with [the adversarial data collection procedure](https://arxiv.org/abs/2204.05862). No simple label reversal was detected. It does not establish that all human judgments were reliable.

A [direct parser](provenance/direct.csv) checked 71,493 non-tied and 540 tied evaluation votes across the two tasks. [Strict matching](strict/intervals.csv) preserves the main conclusions after discarding unmatched or ambiguous original records. A [length control](diagnostics/length.csv) reaches 55.33% on harmlessness just by picking the shorter answer. Balancing longer and shorter preferred replies still leaves majority near chance. Several individual judges outperform the incumbent, motivating a [direct comparison with choosing any one member](../dissent/README.md).

## Provenance

[Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) via the [AllenAI comparison files](https://huggingface.co/datasets/allenai/preference-test-sets/tree/0d1fa41424b53512142c01579802f6a5143aebfb) and [public scores](https://huggingface.co/datasets/allenai/reward-bench-results/tree/96302cc604e4f257dc526272c803c4eff27e3469/pref-sets-scores). [Version manifest](sources.csv) and [source matching](provenance/lineage.csv). Source terms and attribution appear in the [replay guide](../audits.md#sources-and-terms).

Plan `017c904` preceded outcome retrieval. [Decision packets](packet.csv) at `5e0b821` were produced without evaluation answers. Main estimates `3747cc6` preceded the additional diagnostics. Codex performed the study with historical model outputs and existing preferences. All claims refer to agreement with archived judgments. They cannot establish real-world harmlessness or a general gain for local calibration.
