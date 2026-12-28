# Challenge to the two supplemental claims

**28 December 2026 UTC.** Lead summary of a fresh independent read-only review at `dc63cd1`. The reviewer had the PA1 code and aggregate results and could use synthetic fixtures. No private data, new generations or rerun of the source bootstrap. These checks supplement the [direct recount](direct.py) and [integer audit](limits.md).

## Can we really audit the assignment effect from pairs?

The reviewer recovered 27 triple cells for each of five laws on all 19,683 ternary grids. Of 6,102 triples of aligned pair histograms with consistent one-reader marginals, exactly 3,654 are realizable. The [tests](../tests/test_audit.py) now also reject the other 2,448. Independent brute force over 18 synthetic unequal-task designs with eight paired questions checked the label bounds against all binary reference assignments and subsets of queried labels.

A useful failure example has reader rows 001, 001, 01F. The change in unanimous NO and in unanimous YES is −1/18 each. The label is irrelevant to this **nonzero** contribution. On the operational X1 grids only one reader could fail. Consequently $2\Delta W=\Delta U+(2y-1)\Delta M_{\mathrm{YES}}$, for reference $y=1$ on YES and $M_{\mathrm{YES}}$ the probability of an issued YES majority. This follows from the [failure identity](../methods.md) and equal issuance. Each question’s unresolved width equals the absolute value of its weighted signed YES change after combining writers and starts. A zero width need not mean a zero change. These simplifications need not hold with two failure-capable readers.

Each row of [the audit table](../results/coassignment.csv) optimizes **its own** ordering. The best labels for a difference can have little value for absolute safety. The width measures uncertainty due solely to missing binary references on this archive.

## Do new triples confirm stable question effects?

The reviewer recombined [task and writer cells](../results/disjoint.csv) with [support counts](../results/disjoint_support.csv) and recovered the pooled results. The lead verified the following ratios again. On the pooled double-split population,

- OLMo contributes 77.74% of the mass after triggering.
- Only 14.16% have nonzero wrong-unanimity changes on both halves. Among them 55.81% agree in sign. This is a descriptive frequency. It ignores effect sizes.
- At least one half matches all nine assigned verdicts on 13.68% of the weight. These partitions supply 89.45% of the net wrong-unanimity product and 89.53% of the net YES product. Reproduce with $1-$ the `both_depart` value divided by the `natural` value, using `double_split` for mass and `all_screens_product` for contributions. These fractions are unstable when the total approaches zero. A verdict match is compatible with independent agreement.
- For the cycle contrast and the residual after swapping the same-verdict pair, an exact-copy half forces a zero product. A new denominator on the remaining partitions cannot constitute independent corroboration. The two main product statistics are also linked by the failure identity above.

**Counterexample to exchangeability alone.** Independently for each six-slot bank flip one fair coin to decide whether it will contain four YES and two NO or the reverse. Permute uniformly and let every reader copy. Repeating the *entire* bank gives zero signed mean change for any question. Six of ten partitions have two splits, and on each such partition the two majorities agree. The disjoint YES product is always $4/81$ conditional on eligibility. The cycle contrast is zero throughout. A common bank shock can mimic a stable question effect. [Regression test](../tests/test_disjoint.py).

The findings support a descriptive association conditional on two splits. Identifying a population squared effect needs conditionally independent, identically distributed halves. Disjoint calls and separate seeds make that assumption plausible without proving it. Both the pointwise intervals after excluding exact matches and the [simultaneous diagnostic](../results/disjoint_stability.csv) give reasons for caution. The reviewer recommended no change in funding.
