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

### What changes with the number of labels?

Download and open the [offline illustration](figures/examples.html) to compare both references at any budget from 0 to 30. It uses exact fractions. With judge 1 as the reference, the vote beats local decisions from one through 28 labels. It **loses to selecting one member** from two through 28 labels. With the three-judge reference, voting ties the best local rule and outperforms selection at every budget. The [calculation](../../../scripts/info_examples.py) includes all 2³⁰ subsets under each reference. It groups subsets by their size and the first four judges' training error counts relative to the fifth. Every new item can be omitted or included. At each final state average the evaluation scores of all tied training leaders, then weight by how many subsets reach that state.

There is also a closed check when judge 1 is always correct. Suppose m other judges made no pilot errors. Judge 1 wins a uniform tie with probability 1/(1 + m). For k specified rivals to remain tied, every sampled pattern must place them on judge 1's side. Describing a split by who votes against judge 1 gives 2^(4−k) − 1 compatible nonempty sets, each with two copies. Expanding the integral of (1−x)^m over [0,1] and averaging gives

    P(select judge 1) = Σ_{k=0}⁴ (−1)^k C(4,k) C(2(2^(4−k)−1),b) / ((k+1) C(30,b)).

Every other judge matches the reference on 7 of 15 patterns. The score is therefore (7 + 8 P(select judge 1)) / 15. The [tests](../../../tests/test_info_examples.py) compare this expression with the grouped subset calculation for all 31 budgets and enumerate every small and near-complete training set for both references.

### Check the arithmetic

```bash
uv run --locked python scripts/info_theory.py
uv run --locked pytest -q tests/test_local_information.py tests/test_info_examples.py
```

[The enumeration](../../../scripts/info_theory.py) explicitly visits every subset, then compresses duplicate count vectors with integer multiplicities. It scores all 81 references against every possible weighted decision, maximizes shared cell scores using integer counts and checks the formulas above with exact rational arithmetic. The [tests](../../../tests/test_local_information.py) also verify the single-pattern deletion argument for every rule. These constructions illustrate limitations of the inference. The [archival estimates](README.md) stand separately.

## Which part extends to larger panels?

For an odd team of 2m + 1 judges, use **all** monotone, unanimous, answer-symmetric rules. For more than five judges we do not assume that every such rule can be represented by weights. Let a reference of this type give noiseless labels to the training and evaluation ballots. Conditioning on a split, let S range over all nonempty minorities (size at most m), with pilot multiplicity M(S) and evaluation mass π(S). Some masses may be zero.

Write A for the set of minorities that overrule the majority under the reference. Its members are pairwise intersecting. Otherwise two disjoint winning coalitions would let both sides win a ballot by monotonicity. A also contains every minority superset of a member. Conversely, these conditions suffice. When a winning minority grows without becoming a majority, closure keeps it winning. Once it becomes a majority, a disjoint minority cannot beat it. If the majority was winning already, the opposing minority can only shrink and cannot become an accepted one. Applying the same criterion regardless of answer order gives symmetry.

**Smallest consistent fit.** Take the set of all minority supersets of any observed winning minority, including the observed winners themselves. This set intersects pairwise, is closed under taking minority supersets and lies inside A. It misclassifies no observed pattern and every consistent rule must include it. It is therefore the unique sparsest empirical maximizer. This is a restricted version of a familiar extension argument for [partially specified Boolean functions](https://doi.org/10.1006/inco.1997.2687).

### An exact gap for arbitrary pattern frequencies

Let K be the sum of the pilot counts, and define the chance of missing a specified block of h items by

    f(h) = C(K−h,b) / C(K,b).

Use zero for an infeasible numerator. For each minority S define

    U(S) = f(M(S))
    V(S) = f(Σ_{R ∈ A, R ⊆ S} M(R)).

U(S) is the probability of never seeing S. For S in A, V(S) is the probability of seeing no positive pattern forcing acceptance of S. Use as a common baseline the rule that fits each observed pattern and follows majority on unseen ones. On noiseless data the sparsest fit improves on that baseline by

    F = Σ_{S ∈ A} π(S) [U(S) − V(S)].

Indeed the baseline misses a winning minority if S itself was absent. The sparse rule misses it only if every winning subset was absent. Neither accepts a losing minority. For a hindsight rule limited to (n,w,size), all observed patterns are perfectly predicted. Among unseen ones there is just one decision per size j. The gain over the same baseline is

    L = Σ_j max(0, Σ_{|S|=j} π(S) U(S) [2·1{S ∈ A} − 1]).

The exact agreement difference is **F − L**. The first term counts wins deduced from other observed patterns. The second lets a hindsight rule exploit imbalance among the unseen patterns of each size. The formula is for a single fixed team. For a common mapping across teams, pool the signed terms inside L before taking the positive part and average F over the teams.

When pilot counts and evaluation masses are each equal within every minority size, L vanishes. To see this, connect two size-j coalitions when disjoint. All have the same positive number of neighbors and no two winners are adjacent. Counting edges from winners to losers shows that there cannot be more winners than losers. With unequal frequencies even a noiseless reference need not favor the sparse fit. For instance, if only one winning pair ever occurs at evaluation, a hindsight rule can always follow pairs. A sparse fit may have missed that pair in training.

### A counterexample to extending the delegation inference

Give seven judges all 63 minority patterns, once each in the pilot and equally often at evaluation. The reference is majority among judges 1, 2 and 3. Sample one pilot label. Observing a winning pair forces any three-judge minority containing it to win too. Each of the three winning pairs has five such supersets. These are 15 distinct ordered training and test events out of 63². Thus F − L = 15/63², strictly positive even though the reference requires more than one vote. The [exact checker](../../../scripts/info_theory.py) verifies the identity by enumerating the 3,969 events. The [tests](../../../tests/test_local_information.py) also check nonuniform, incomplete pilot and evaluation pools against all 81 five-seat rules.

The same logic explains a limited part of the earlier data without assuming noiseless labels. In [RewardBench 2's existing decomposition](../monotone/support/changes.csv), the +0.149 pp from accepting previously unseen pairs and +0.042 pp from accepting tied pairs must both come from the one-judge decisions of the sparse fit. The five-seat deletion argument alone establishes this. A rule that delegates to one seat may select a different judge than the separate single-judge training procedure. Both contributions use independent exceptions as their baseline.
