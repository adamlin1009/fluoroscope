# Independent numerical audit · 28 December 2026 UTC

**The sharp bounds hold on the recorded bank.** The original supplemental vertex count was wrong. A maximum cell weight of 1/9 identifies all 66 vertices. Only 12 have nine positive cells and correspond to Latin squares. The other 54 have one cell of weight 1/9 and sixteen of weight 1/18. This distinction leaves the optimization unchanged.

I checked the joined decisions file against the public X1 manifest before parsing it, skipped Stints and used only original votes. I read the implementation but calculated the following results before opening the PA1 estimates. The [verifier](validate_limits.py) uses only the Python standard library. Run from the repository root with Python 3.12.

```sh
python3.12 -B studies/pairwise_audit/reviews/validate_limits.py --check studies/pairwise_audit/results
```

## Missing votes

The operational A minus B contrast in wrong unanimous decisions is **+0.285576 per 1,000 valid splits**. I completed each affected reader-by-six-slot bank before extracting its overlapping starts. There were 537 affected writer-inputs, 4,200 incomplete starts and 1,574 local completions. Per-bank optimization gives **[−0.325600, +1.039133]**. Letting each start choose its own fills gives the looser [−0.577220, +1.290752]. Completing every missing vote as correct exactly preserves the operational wrong-unanimity indicators. The same argument does not extend to majority accuracy or conditional risk.

I used integer task weights proportional to reciprocal input counts. For conditional risk I optimized the numerator minus a trial ratio times the denominator separately within each bank. Updating to the resulting aggregate ratio until the exact residual vanished certified each endpoint. Bounds for different metrics can use different fills.

## One schedule shared by the whole population

Scale the 27 probabilities by nine. Every axis line sums to one. The first 2×2×2 cells determine the remaining 19 recursively. Clip their eight-dimensional unit cube by each of the remaining nonnegativity inequalities. Each new vertex is an intersection with a crossing edge. The smallest face containing two old vertices is cut out by their common tight inequalities, so they form an edge precisely when no third vertex shares all those equalities. This yields the 66 vertices above by integer arithmetic. Checking each aggregate objective at all of them certifies its extrema independently of the linear-programming solver.

The **operational width is 0.686713 per 1,000** (exact probability 963571/1403163927). The unique minimizing and maximizing lotteries give 99.337983 and 100.024696. With the first two slot indices i and j drawn independently and uniformly, assign the third slot 2−i−j or i+j modulo three, respectively. Both attain the minimum entropy log₂9 imposed by a uniform ordered pair. Equal entropy can therefore preserve the entire range. On complete starts the width is 0.727165. These are hindsight extrema on this fixed roster.

Two adversarial reference reversals can change the A minus B sign. Seven can reach +1 and ten can reach −1. For each ordered pair of vertices I also sorted its possible label changes after combining both writers and all starts per input. Taking the maximum across pairs gives sharp worst-case widths of 0.686713, 0.785980, 0.931722 and 1.021519 per 1,000 with at most zero through three reversals. This additional stress test makes no claim about the frequency of actual label errors.

All 1,472 completion rows, 80 schedule rows, 10 fill counts, 210 individual-reference sensitivity rows and 8 adjudication rows agreed to 10⁻¹² in probability units. The supplement reuses this verifier's vertex list. I did not independently recalculate linked-component uncertainty or infer unobserved reader responses.
