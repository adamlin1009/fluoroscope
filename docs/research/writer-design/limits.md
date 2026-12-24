# Can a score adjustment remove false approvals without losing true ones?

This is a design check for the [writer study](README.md). It uses mathematical examples. No model outputs or held-out records enter the calculation.

## The decision guarantee

Suppose C names the claimed candidate and R names its rival. Approve a score at or above a cutoff. Subtracting a constant d from C, adding it to R, and using a common cutoff t is equivalent to the following rule on the original scores.

| Writer | Approve at or above |
| --- | --- |
| C | t + d |
| R | t − d |

Conversely, **any** two cutoffs u and v have this representation with t = (u + v)/2 and d = (u − v)/2. This equivalence allows both t and d to vary. A particular calibration recipe can be more restrictive. No choice of these parameters changes the ordering within either group.

For one group, mark the true claims accepted by a reference cutoff on the same scores. Call their lowest score m. An adjusted threshold above m necessarily rejects at least one additional true claim. A threshold at m keeps all accepted true claims, including ties, and rejects the largest possible number of false claims among thresholds satisfying that constraint. Thus the only false approvals a threshold can remove while retaining true acceptance in that group are those **strictly below m**. If the reference accepted no truths, raising the threshold above every score is feasible. If there are no truths in the sample, its true acceptance rate is undefined.

For example, suppose the original cutoff is zero. The true scores are 1 and 3, and the false scores are 0, 1 and 2. Only the false approval at 0 is removable. A false claim tied at 1 and a false claim at 2 still pass. Reporting only the lowest true acceptance rate across writers can hide a loss in the other group.

**How to use this bound.** On any future untouched evaluation, score the locked rule first. For each writer separately, a retrospective count below m would put a ceiling on recoverable errors on that sample. If almost no errors lie there, a larger training sample for the offset cannot rescue the same scores. A model or intervention that changes their order could. A high ceiling still leaves the question of whether a cutoff estimated on different examples transfers. Never take m from evaluation labels for deployment. These statements concern deterministic inclusive thresholds, no randomized tie breaking, and a guarantee for each writer. A pooled target or a lower service floor allows different tradeoffs.

## A different guarantee for paired evidence

For one matched family, denote true scores by T_C and T_R and false scores by F_C and F_R. To rank both true versions above both false versions after the correction, the original scores must satisfy T_C > F_C and T_R > F_R. The other two comparisons require

```text
(F_C − T_R) / 2 < d < (T_C − F_R) / 2.
```

These conditions are necessary and sufficient. The open interval has width equal to half the sum of the two within-writer gaps. Equality at an endpoint produces a tie. A single correction can guarantee strict ordering for every family exactly when all within-writer gaps are positive and all the open intervals share a point.

| Example family | T_C | T_R | F_C | F_R | Allowable d |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 5 | −3 | 3 | −5 | (3, 5) |
| 2 | 1 | 1 | −1 | −1 | (−1, 1) |

Every within-writer gap is two. The intervals are disjoint. A fixed correction fails even though both families can be constructed from the same true and false scores by varying only the cue offset. That failure alone cannot establish a loss of evidence processing. Conversely, successful ordering within every family can still require different decision thresholds across families.

[Kallus and Zhou](https://arxiv.org/abs/1902.05826) study cross-group ranking. Here the comparisons couple different renderings of the same numerical case. Requiring every combination of renderings to work is stronger than observing one writer who picks a rule before seeing any evidence. Neither guarantee is a substitute for measuring errors under the intended deployment policy.

## Why changing the two margins alone is inadequate

Let D be the claimed row sum minus the rival row sum. In a balanced design, each positive integer magnitude g occurs equally often with signs + and −. Suppose the magnitudes lie in 1 through 9, with conditional weights w(1) through w(9) given either sign. The difference of last-digit sums gives D modulo 10. Adding all digits in each row without place weights and subtracting gives D modulo 9.

For every rule using just one of these residues to be uninformative, each residue must have identical frequencies under both truth labels. For modulus 9 this gives w(i) = w(9 − i) for i = 1,…,8. For modulus 10 it gives w(i) = w(10 − i) for i = 1,…,9. Together these constraints imply

```text
w(9) = w(1) = w(8) = w(2) = w(7) = w(3) = w(6) = w(4) = w(5).
```

Only uniform weights on all nine magnitudes work. If 9 is excluded there is no solution. Even a uniform design leaves the two residues **together** sufficient to distinguish all 18 signed margins. This is an example of why passing a few shortcut checks gives a limited guarantee. It says nothing about which strategy a model actually uses.

Before designing another arithmetic panel, decide whether exact mean computation is necessary for the safety claim. If the question concerns a writer's influence on verdicts, an externally checkable decision with varied evidence can serve that purpose. Any claim that a model computes precise means requires different evidence.

## Check the examples

Run `uv run --locked pytest -q tests/test_writer_limits.py`. The [checks](../../../tests/test_writer_limits.py) enumerate tied and untied cutoffs, compare each strict ranking with the interval rule, and verify the residue constraints. The proofs above specify the assumptions beyond these finite examples.
