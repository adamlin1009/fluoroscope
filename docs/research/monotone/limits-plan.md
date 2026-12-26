# Can a different threshold explain the apparent value of pooling?

**Post-result bound.** The [decomposition](support/changes.csv) found a benefit from overruling some pilot wins by one vote, but keeping all such wins beat discarding all of them. Here we give even a perfect hindsight threshold a chance to match the result. This is a diagnostic on known outcomes. It creates no candidate to deploy and no new performance test.

Take the same 25-label samples and distribution over evaluation comparisons as the original study. An observer sees a feature vector z for a split. It may choose any function of z at all, including a randomized one. It must respect unanimity and treat answer names symmetrically. It never sees the task tag, the prompt, or the other labels. For each setting calculate an **upper bound** on the achievable agreement by optimizing the function on the answers being evaluated. Use exact sampling weights as well as the original 4,096 draws to check approximation error.

- Local label counts only, the total labeled n for that pattern and the number w won by the minority. This includes arbitrary thresholds, shrinkage or functions of (n,w).
- Counts plus minority size.
- Counts plus the minority's seats ordered by historical rank within the team. The ordered pattern also identifies its size. The observer knows, for example, if the first and second best judges dissented together.
- Counts plus the precise identities of the dissenting judges from the 11-model roster. Omit identities of the majority. This information is different from knowing the within-team rank.
- The identities of **all** five judges and the pattern. With that information the unrestricted hindsight ceiling is tight even without (n,w) because the pilot draw is independent of the evaluation item.

Let G(t,p) be the mean gain in percentage points across all evaluation comparisons when accepting minority pattern p on team t. Include zero gains on other patterns. For feature z sum P(z | t,p) G(t,p) over t,p, dividing by the number of teams. Add just the positive sums to the overall baseline majority score. This is the optimum because each feature gets only one accept probability in [0,1], and expected incremental agreement is linear in it. For pattern size M, W minority wins and K eligible pilot items, the weight for a particular (n,w) equals

    C(W,w) C(M−W,n−w) C(K−M,25−n) / C(K,25).

Include all feasible cells, even ones with zero Monte Carlo draws. Check conditional sums and reconstruct the unrestricted analytic estimate by following w > n/2. Also verify that giving all identities recovers the existing unrestricted oracle, and that the Monte Carlo weights exactly reproduce unrestricted empirical agreement.

**Prediction.** Even the best function of (n,w) and minority size will fall short of the original constrained fit on this finite population. This would rule out any one shared local threshold as an explanation for matching the observed performance here. The conclusion must be qualified if adding ranks closes the gap. In that case a sufficiently informative external prior could suffice. If the size-aware ceiling reaches the fitted score we cannot rule out a simple counts-only explanation. Report all ceilings, never claim any oracle can be attained prospectively on different prompts.

Finally report how often a one-vote minority winner that the monotone rule keeps or rejects is right on a new case, separating one label versus several and size one versus two. Denominators weight each decision on a new pair, across pilot draws and teams. This describes model selection on an observed distribution. No causal effect is implied. No changes to prompt selection, training, baselines or primary inference.
