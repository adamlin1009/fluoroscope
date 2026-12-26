# Why there are four monotone rules and how to allocate three audits

**Method note · 26 December 2026 UTC.** This is a finite classification problem with two possible answers. The [protocol](plan.md) chose both rule classes and the audit objective before estimation. The interpretation in terms of monotonicity and the optimality argument below were written afterwards. They are elementary consequences of familiar voting and decision theory. No priority claim.

## The rules

Give three named judges a vote each. Assume the rule is deterministic, respects unanimity and treats the two **answer names** symmetrically. The last property means that swapping the answers everywhere flips the output. There is no requirement to treat judges as interchangeable.

On a split decision exactly one judge dissents. We can decide separately for each dissenter whether its choice should prevail. This gives three bits and eight rules. A rule is **monotone** if changing a judge's vote toward an answer can never make that answer lose when it previously won.

- A rule that accepts no lone dissenter is majority voting. Accepting just one designated dissenter gives that judge's verdict on every item. Each of these four rules is monotone.
- If two distinct singletons can win, start with only the first voting YES. YES wins. Turn the third judge's vote to YES as well. Now the second singleton determines the verdict and NO wins. Each of the other four rules thus violates monotonicity.

This is also why weakly positive fixed weighted votes without ties give no additional options on a trio. A member with over half of the total weight decides everything. Otherwise the majority decides.

For item i, let Dᵢⱼ be +1 when judge j is correct and its two peers disagree with it, −1 when it is wrong and both disagree, and zero otherwise. At most one entry is nonzero per item. Define gⱼ = meanᵢ Dᵢⱼ. The gain over voting for a set S of accepted dissenters is ∑ⱼ∈S gⱼ. Independent random resolution of judge score ties on the evaluation set just replaces D by its expectation.

    Best monotone gain       max(0, g₁, g₂, g₃)
    Best unrestricted gain   ∑ⱼ max(0, gⱼ)

Here “unrestricted” always means within the eight answer-symmetric, unanimous, vote-only rules. The difference is positive exactly when two or more of the three judges are individually more accurate than majority. These are ceilings on the evaluation archive. They are optimistic for unknown future data.

A policy trained on an independent pilot has a probability pⱼ of accepting each dissenter. Its expected gain is ∑ⱼ pⱼ gⱼ, even if the three decisions are dependent. For odd fixed audit counts, the four-choice empirical maximizer accepts only the largest positive estimated gain, if any. The eight-choice rule accepts **all** positive estimated gains. A difference requires two or more estimated positives. Its exact expectation is

    ∑ⱼ (p₈ⱼ − p₄ⱼ) max(0, gⱼ) − ∑ⱼ (p₈ⱼ − p₄ⱼ) max(0, −gⱼ).

The first term can exceed the oracle gap because the learned four-choice rule can miss the best dissenter. Both terms concern the same label draw. [Explicit enumeration](../../../scripts/dissent_checks.py) verifies the identity and the actual chance of gaining or losing.

## Worst-case loss on a fixed pilot

Consider one pattern with M items. Unknown W of them favor the dissenter. Correctness labels are fixed. Draw n distinct items uniformly at random, and let X be the number favoring the dissenter. Choosing incorrectly costs |2W−M| correct decisions compared with the better action **on this pool**. For the symmetric empirical rule, randomizing evenly on ties, the worst expected loss in numbers of cases is

    R(M,n) = max over 0 ≤ W ≤ floor(M/2) of
             (M−2W) [Pr(X > n/2) + ½ Pr(X = n/2)]
    Pr(X=x) = C(W,x) C(M−W,n−x) / C(M,n).

At n=0 the loss is M/2. If M=0 either action has no loss there. For positive even n the risk is identical to that at n−1. Dropping a uniformly random observation cannot change a strict majority and breaks a tie fairly. The remaining sample is uniform without replacement. Therefore spending an extra label to turn an odd count into an even one cannot improve this particular criterion by itself.

For an odd n, set t=(n+1)/2. When one loss becomes a win, exactly C(W−1,t−1) C(M−W,n−t) additional subsets cross the majority threshold, where W denotes the new win count. This gives the [integer recurrence](../../../scripts/dissent_design.py). The exhaustive calculation uses common integer denominators across candidate allocations. The [resampling implementation](../../../scripts/dissent_resample.py) verifies the strict even-to-odd improvement for the sizes it accelerates, includes all single-stratum corners and returns to exact comparison for small strata or near ties. [Tests](../../../tests/test_dissent.py) enumerate small populations and independently compare the two implementations.

## A scope-limited minimax argument

Fix one sample count per pattern in advance. The rule's worst-case expected regret relative to the eight-rule oracle on the **pilot** is the sum of the three R values. Dissenter patterns are disjoint and nature can choose each W independently. Divide by the total pilot size, including unanimous cases, for a rate.

To see the lower bound for other decision rules under the same fixed counts, take a maximizing W★ ≤ M/2 for each pattern. Put equal prior probability on W★ and M−W★, then assign the wins uniformly to items within the pattern. Make these priors independent across patterns. For the larger win count, the probability of observing x wins is the probability of n−x under the smaller count. For x above n/2 the former is at least as large. This follows from the monotonicity of C(M−W★,x)/C(W★,x) in x on the common support. Values impossible under one count favor the other. The losses for the two wrong actions are equal.

Thus the majority of the sampled labels is Bayes optimal for each pattern. On an exact tie either choice is Bayes optimal. Other patterns carry no information about this one under the product prior. Symmetry makes the risk at the two support points equal for the fair-tie rule, so its Bayes risk is its worst-case value. No alternative rule on these samples has lower worst-case regret against the eight-rule pilot oracle. Minimizing the sum over feasible fixed count vectors therefore yields a minimax fixed allocation for this objective.

This proof gives **no** optimality for the four-choice comparison, for unseen data, for variable annotation quality or for adaptive or randomized allocation of counts. The four-choice competitor receives the allocation designed for its more flexible rival. The [uniform, proportional and balanced controls](results/estimates.csv) check whether the comparison turns on that choice. Work on [statistical treatment rules](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1468-0262.2004.00530.x) and [minimax sample allocation](https://arxiv.org/abs/2403.01386) predates this application.
