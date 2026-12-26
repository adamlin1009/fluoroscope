# Two different reasons to use a team's labels

**Technical check · 26 December 2026 UTC.** The [local information comparison](plan.md) was specified before the Stanford analysis. The examples below were constructed afterwards to check its interpretation. They are deductions about the decision rules, independent of any model scores. Their numbers are **not empirical results**.

A rule that learns across different splits can beat any rule that learns from one split at a time. Does that mean we should keep querying a panel? Two examples show why the answer can go either way.

## What is a local rule allowed to know?

Call a particular minority of one or two judges a pattern. If the same judges dissent with the answer names reversed, count it as the same pattern. The rule must respect unanimity and treat the two answer names symmetrically. For each team t and pattern p define

- G(t,p) as the change from majority agreement if this minority always wins its pattern, averaged over **all** evaluation cases, with zero effect outside the pattern.
- K as the number of eligible pilot disagreements for team t. M of these have this pattern, and W of the M favor the minority.
- n as the number of times this pattern occurs in a random sample of b distinct disagreements, and w as the number of those n won by the minority.

An observation z consists of (n,w) and the minority size. At each z the rule uses one shared probability a(z) of accepting the minority. Judge identities can be used to find matching records when counting. They cannot enter the shared function. This excludes even a learned per-judge reliability score. Sampling without replacement gives the following probability for each compatible state, with impossible combinations contributing zero.

    q(t,p,z) = C(W,w) C(M−W,n−w) C(K−M,b−n) / C(K,b).

Sum the products of those probabilities and signed evaluation changes, weighting every team equally. For T teams, let

    H(z) = Σₜ,ₚ q(t,p,z) G(t,p) / T.

A pilot sample and an evaluation item are drawn independently from the two fixed pools. Thus the expected improvement over majority is Σ_z a(z) H(z). Within an audit the 15 counts need not be independent. Linearity suffices. Choosing a(z) = 1 where H(z) is positive and 0 otherwise attains the best possible improvement,

    Σ_z max(0, H(z)).

**Pool first.** Maximizing each team's contribution separately silently gives the rule the team identity. Splitting the states into smaller groups by rank, identity or any other extra information can only raise this ceiling. The ceiling increases strictly exactly when contributions of both signs survive among the finer groups within at least one old state. This follows by comparing the positive part of a sum to the sum of the positive parts. For example, if two teams contribute +3 and −2 at the same state, the shared rule can gain 1 there. With team identities it can gain 3.

This is a statement about the specified two pools, other information excluded, with the designer even allowed to use the evaluation labels. The maximizing action is generally unavailable on a future task. [Implementation](../../../scripts/info_math.py) · [Recount](../../../scripts/info_raw_check.py) · [Earlier derivation](../monotone/limits-plan.md)

### What is known up to simulation error?

The ceiling uses combinatorial probabilities. The weighted learner was sampled. Within each team the expected agreement of a fitted vote, averaged over its own tie resolutions, lies between the exact worst and best evaluation agreement of the 81 fixed rules. Write Rₜ for that range in points. For d independent uniform samples per team, Hoeffding's inequality gives a two-sided 99% radius

    sqrt(log(200) Σₜ Rₜ² / (2 T² d)).

This uses independent draws across teams, conditional on **every recorded example and judgment**. Sharing posts across teams is compatible with this computation bound. The software uses separate pseudorandom streams. The range provides no coverage for future posts or new judges. The resampling analyses keep each post together across all teams for exactly this reason.

## When will the sparse vote trust a minority without a positive local margin?

The trained weighted vote maximizes the sum of accepted patterns' pilot margins. Write dᵢ or dᵢⱼ for minority wins minus losses on that particular pattern. Among maximizers choose an action with the fewest accepted patterns. [The five-vote characterization](../monotone/README.md#each-of-these-rules-is-a-positive-weighted-vote) gives two possibilities.

1. If no singleton can overrule the rest, all accepted pairs intersect one another. Removing any accepted pair leaves an admissible rule. Therefore every accepted pair has **strictly positive** margin. Removing a negative one improves the fit. Removing a zero one preserves the fit and wins the sparsity tie.
2. If a singleton can overrule the rest, judge i determines **every** verdict. This accepts the singleton i and the four pairs containing i. An admissible competitor accepts only the strictly positive pairs containing i. To beat it after tie resolution, delegation to i requires

       dᵢ > Σ_{j ≠ i} max(0, −dᵢⱼ).

   Other rules may still win, so this condition is necessary. The comparison also shows that no singleton with zero or negative margin can win.

**Consequence.** For this particular fit, accepting an unseen, tied or losing pattern requires delegating the whole decision to one judge. A genuine panel can still help by rejecting a noisy *winning* exception. The conclusion depends on minimizing exceptions after maximizing agreement. It need not hold for an arbitrary weighted learner or for a different tie rule.

## A balanced example with all 81 possible reference rules

Use five judges and 15 minority patterns. Give every pattern r distinct pilot items and equal mass on separate evaluation items. A deterministic reference uses one fixed tie-free positive weighted vote on every ballot. It could be any of the 81. Let b be the number of uniformly sampled labels. Write u for the probability a specified pattern goes unseen, and v for the probability two specified patterns both go unseen.

    u = C(14r,b) / C(15r,b)
    v = C(13r,b) / C(15r,b).

The reference always agrees with itself on the audit, so every maximizing fit makes zero training errors. Whenever the local rule sees a pattern at least once, w identifies its correct action. At n = 0 it chooses majority. At most one of five singletons and four of ten pairs can win, and all patterns are equally likely to be missing. If the reference accepts k patterns, the exact local ceiling is 1 − ku/15.

**No winning singleton.** Take just the observed winning pairs. They intersect because the reference pairs do. They already fit every labeled pattern perfectly. Every other perfect rule must include them, so minimizing accepted patterns chooses exactly this set. The fitted vote matches the local ceiling for all 76 such reference rules.

**One winning singleton.** Let judge 1 determine the reference. Seeing its singleton forces the whole function. Without this observation, the sparsest perfect fit accepts just the observed winning pairs. An error occurs on the singleton if it was missed, and on a particular winning pair if **both** that pair and the singleton were missed. Thus the weighted score is 1 − (u + 4v)/15. Subtracting the local ceiling gives

    4(u − v)/15.

It is positive whenever 1 ≤ b ≤ 14r. In this balanced, noiseless example a positive advantage over the best local mapping occurs **only when one judge is sufficient**. On a real panel, reference noise, a different frequency of each split or a mismatch between pilots and future cases can break this implication.

### Does the same example favor querying multiple judges?

Take r = 2 and b = 25. There are C(30,25) = 142,506 possible audits. Compare the weighted procedure and the local ceiling against a third policy that selects any judge with the best pilot agreement.

| Reference | Weighted vote | Best local mapping | Selected judge |
| --- | ---: | ---: | ---: |
| Follow judge 1 | 16417/16443 | 259/261 | 1 |
| Majority among judges 1, 2 and 3 | 433/435 | 433/435 | 11/15 |

- In the first row any other member disagrees with judge 1 on eight of the 15 patterns. Omitting only five pilot items cannot hide all 16 disagreements. Selection is perfect. The weighted vote exceeds the ceiling by 100/16443 but trails selection by 26/16443.
- In the second row only the three pairs within the first three seats can overrule the rest. A member of that trio disagrees with the reference on four patterns and either outsider on eight. After omitting any five items, each outsider still makes at least eleven errors, versus at most eight for an insider. Selection therefore scores 11/15. The fitted vote matches the local ceiling while beating selection by 38/145.

These two strict policy comparisons do not require a perfect evaluation judge. Independently reversing each evaluation label with probability e below one half, and leaving pilot labels unchanged, maps the expected agreement s of every fixed rule to e + (1 − 2e)s. This preserves the ordering in expectation, with a local rule optimized for the expectation. A hindsight oracle allowed to refit after observing a particular realization of the reversals would be a different comparison.

### Check the arithmetic

```bash
uv run --locked python scripts/info_theory.py
uv run --locked pytest -q tests/test_local_information.py
```

[The enumeration](../../../scripts/info_theory.py) explicitly visits every subset, then compresses duplicate count vectors with integer multiplicities. It scores all 81 references against every possible weighted decision, maximizes shared cell scores using integer counts and checks the formulas above with exact rational arithmetic. The [tests](../../../tests/test_local_information.py) also verify the single-pattern deletion argument for every rule. These constructions illustrate limitations of the inference. The [archival estimates](README.md) stand separately.
