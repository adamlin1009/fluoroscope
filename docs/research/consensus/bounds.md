# Could a different unanimity target have saved the comparison?

**No, for these two finite tables.** This check was designed after seeing the [development result](README.md). Give the optimizer both votes and labels and let it choose both rules in hindsight. Even then, it cannot reach both effect thresholds in either trio. The calculation only concerns mixtures of the four global schedules with fair joint reversal.

| How much may the two unanimity rates differ? | Largest majority gap, API | Largest majority gap, open | Largest *joint* effect, API | Largest *joint* effect, open |
| --- | ---: | ---: | ---: | ---: |
| Same rate, any target | 0.779 | 0.817 | 0.779 | 0.817 |
| At most 0.25 points | 0.918 | 0.946 | 0.779 | 0.817 |
| Any amount | 2.597 | 9.793 | 0.779 | 0.817 |

All entries are percentage points. A *joint* effect of 1 means gaining at least one percentage point of majority agreement **and** at least five more mistaken unanimous decisions per 1,000 input cases. The last two columns maximize the smaller of those two changes after putting them on the same scale. This measures the size of the proposed paradox. Increasing mistakes is an adverse outcome.

[Eight schedule counts](schedules.csv) · [Exact fractions and attaining weights](limits.csv) · [Computation](../../../scripts/consensus_bounds.py) · [Checks independent of the raw responses](../../../tests/test_consensus_limits.py)

## Check it by hand

Each row counts both possible orientations for each comparison. The schedule `001` gives judges 1 and 2 the same presentation, with judge 3 reversed. A fair coin flips all three bits together. A randomized rule averages rows. No orientation is a separate independent observation. Write $m,u,w$ for counts of correct majorities, unanimous votes and wrong unanimous votes. The corresponding fractions are $M,U,W$.

| Panel | Schedule | Orientations | $m$ | $u$ | $w$ | Weighted count |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| API | 000 | 770 | 651 | 420 | 25 | 7,959 |
| API | 001 | 770 | 662 | 411 | 26 | 8,013 |
| API | 010 | 770 | 642 | 447 | 34 | 8,013 |
| API | 011 | 770 | 661 | 412 | 26 | 8,009 |
| Open | 000 | 868 | 747 | 332 | 19 | 144,171 |
| Open | 001 | 868 | 662 | 483 | 52 | 143,057 |
| Open | 010 | 868 | 664 | 483 | 53 | 143,371 |
| Open | 011 | 868 | 743 | 326 | 14 | 143,057 |

For the API panel, multiply $m$ by 9 and add $5u$. The resulting numbers span only 54 units. So the difference in $M+(5/9)U$ between **any** two mixtures is at most $54/(9\times770)=3/385$. The identity for three judges gives

$$ \Delta M + t\Delta U = (1-t)\Delta M + t(2\Delta W). $$

For $0\le t\le1$ this is a weighted average of the two effects of interest. If both were at least 0.01, their average would be too. But $3/385 < 0.01$. This argument works for any difference in unanimity rates. For the open trio use $157m+81u$. Its range is $1114/(157\times868)=557/68138$, also below 0.01.

These bounds are attainable. For the API trio compare a 75% / 25% mixture of `001` and `010` to `000`. Both give 420 unanimous votes per 770 orientations. Their expected correct majorities are 657 and 651. Wrong unanimous counts are 28 and 25. For the open trio compare `000` to the mixture of `001` and `011` with weights $6/157$ and $151/157$. Both give 332 unanimous votes per 868 orientations. These are proof examples fitted with full hindsight.

At the allowed 0.25-point drift the same calculation bounds $\Delta M$ alone by adding $0.0025 |t|$ to the weighted range. The two increases in the majority-only ceiling are therefore 0.139 and 0.129 points. The [saved mixtures](limits.csv) attain those upper limits.

## Why these particular weights?

In the $(U,M)$ plane all achievable rules fill the convex hull of the four rows. Differences between rules fill the hull of the 16 pairwise differences. To find the largest gain when $|\Delta U| \le \varepsilon$, intersect this second hull with a vertical strip. A linear objective is maximized at a vertex. For the joint objective $\min(\Delta M,\Delta M + \Delta U)$ also check the intersections with $\Delta U = 0$, where its slope changes. The code enumerates all pairs of points, including any hull edges, and records the mixtures giving each maximum.

There is a second, easily checked upper bound. For any real $t$, write $R(t)=\max_j(M_j+tU_j)-\min_j(M_j+tU_j)$. A difference of mixtures cannot exceed this range. Thus

$$ \Delta M \le R(t)+\varepsilon |t|, $$

$$ \min(\Delta M, 2\Delta W) \le R(t) + \varepsilon\,\mathrm{dist}(t,[0,1]). $$

For the second inequality use the closest weight in $[0,1]$ and bound the remainder by the largest allowed drift. The right sides are continuous piecewise linear functions of $t$. It suffices to check 0, 1 and all slopes where two rows have equal weighted scores. The minima give the weights in the table. Matching feasible mixtures and upper bounds certify optimality exactly. A separate numerical linear program checks the original pair of mixtures using the recorded $W$ directly.

## Interpretation

The nominal pilot might have failed from too few labels or bad fitting. In this sample, the class of rules itself is too restricted to produce both target effects even with perfect knowledge. A large change in majority agreement by itself remains possible if we change the amount of human review. The gap is especially clear in the open trio.

Individual fairness means choosing each of a judge's two orders with equal probability on every item. The four schedules additionally impose symmetry under joint reversal and use the same weights on every item. Fairness alone would allow other joint distributions. There is no bound here on all fair policies, adaptive routing, policies using new replies or future data. The counts require decisive references and all six votes. The operational analysis with deferrals has a different denominator.
