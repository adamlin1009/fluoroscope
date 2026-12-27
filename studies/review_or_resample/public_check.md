# Public check of review versus sampling and unaided review

The [public replay](public_check.py) reproduces the **two point estimates** from a joint frequency table and gives a separate Monte Carlo check of their paired intervals. The [registered procedure](estimands.md) determines the study decision. Reproducing its exact draws requires the private source order. The public replay uses a different fixed seed, so percentile endpoints can differ.

The comparisons use the original three readers, natural verdicts, all 20 starts and the full input denominator. On a valid disagreement, compare showing the drafts to these readers against either three more writer draws (`sample6`, primary) or the same three readers answering unaided (`fresh_panel`, secondary). In both cases report review minus the alternative, in **percentage points of correct decisions per input**. Wrong answers and deferrals receive zero. The synthetic challenge is excluded.

## Replay

Use Python 3.12 and NumPy from the repository root. The command accepts a released frequency table and writes aggregate JSON to standard output. No model, dataset, paired keys or private source order is required.

```sh
python -m studies.review_or_resample.public_check path/to/histogram.json
```

In `five_task`, read `review_minus_sample6_pp.equal_writers` for the primary comparison and `review_minus_fresh_panel_pp.equal_writers` for the secondary. Each array contains the estimate, 2.5th percentile and 97.5th percentile. The writer-specific keys are `qwen` and `olmo`. Each `by_task` entry has the same structure, plus source count, occupied bins and singleton bins. A missing public corpus withholds the five-task summary. This replay does not reproduce coverage, costs, absolute accuracy, other policies, synthetic outcomes, linked-source sensitivity or the exact private bootstrap draws.

### Frequency table

The only top-level JSON keys allowed are `boolq`, `ruletaker`, `scitail`, `semtab` and `tabfact`. Each value is a lexicographically sorted array of occupied cells. One cell has exactly five integers.

| Position | Value |
|---|---|
| 1 | Qwen review minus sample six, in units of 1/120 |
| 2 | Qwen review minus unaided panel, in units of 1/120 |
| 3 | OLMo review minus sample six, in units of 1/120 |
| 4 | OLMo review minus unaided panel, in units of 1/120 |
| 5 | Number of sources with that exact combination |

A single source contributes to **one** cell, retaining both writers and both comparisons. To compute a writer-specific mean, multiply each numerator by its cell count, sum, then multiply by $100/(120n)$ for $n$ sources. Average the two writers equally, then the five task means equally. The grid and divisor are fixed before seeing outcomes. Zero-frequency cells are implicit. There is no fitted binning, rounding of source contrasts or random perturbation.

**Invented example.** With a frequency table of `{"tabfact":[[-60,0,60,60,1],[60,60,-60,0,1]]}`, the two writers' primary contrasts cancel on each source. The equal-writer interval is exactly zero. Independently resampling two writer marginals would create spurious variation. The secondary contrast is 25 pp for the equal-writer mean on either source. This two-source fixture supplies no five-task result.

### How the private reduction works

Only after the joint prediction seal, manifest verification and local join can the study use `make(rows)` on real data. It checks one item and two distinct writers per published source, shared reference and unaided votes, and natural vote validity. It cannot detect removal of both records of an entire source. The [independent roster recount](recount.py) covers that case.

There are $6\times5\times4=120$ ordered starts. Each selects three distinct slots in reader order. Unanimous and invalid starts contribute zero to both differences because all three policies take the same action. On the $t$ valid split orders, let $h$ count correct issued distributed majorities, $s$ be the six-vote credit (0, 1/2 or 1), and $b$ the unaided majority credit (0 or 1). The two stored numerators are $h-ts$ and $h-tb$. A missing required vote gives zero correct credit without renormalizing any order. Every unordered start appears six times, so $t/2$ is integral.

The replay checks necessary constraints on each cell, including compatibility with a common unaided result. If $v$ drafts are valid and $k$ are correct, then $t=3k(v-k)(v-2)$. This follows by counting the ways to select two slots of one verdict, one of the other and their three positions. These checks can detect malformed cells. They cannot authenticate the private source data or generation history.

## Replaying the bootstrap

For cell frequencies $f_j$ in one corpus, draw $n=\sum_j f_j$ sources with replacement. The cell multiplicities have distribution $\mathrm{Multinomial}(n,(f_j/n)_j)$. Each draw uses the same multiplicities for all four columns. This preserves the original paired source bootstrap law for these two statistics. It requires no mapping of cells to sources.

Use 10,000 replicates, NumPy PCG64 seed 730110, 250 replicates per block, alphabetical task order and ascending lexicographic cells. Average writers and tasks **inside** each replicate, then use linearly interpolated percentiles. The registered run uses seed 730109, its full source order and all corpus strata. Retain that result even when the public replay moves an endpoint across zero. The secondary intervals are pointwise.

- `exact_bootstrap_se_pp` gives the empirical bootstrap standard error without simulation. For cell values $x_j$ expressed in pp, the task variance is $\sum_j f_j(x_j-\bar x)^2/n^2$. Use the paired writer average for $x_j$ when calculating the equal-writer result. The suite variance is the sum of independent task variances divided by 25.
- `mc95_pp` gives two pointwise ranges for **Monte Carlo uncertainty in the endpoints**, conditional on this table. The first brackets the ideal bootstrap 2.5th percentile and the second the 97.5th. Using one-based ranks among the 10,000 sorted replicates gives [220, 282] and [9,719, 9,781]. For a continuous distribution, the number of draws below the lower quantile is binomial with parameters 10,000 and .025. The probability of a count from 220 through 281 is about .953. The upper range follows by symmetry. Ties make the order-statistic bounds conservative. These ranges describe simulation uncertainty and do not replace the source intervals or jointly cover all reported endpoints.

## Disclosure and scope

Neither output includes source identifiers, row order, examples, predictions, labels, individual votes, draft text, routing choices or subsample membership. Swapping every YES with NO and flipping the corresponding reference preserves every cell. A cell alone cannot identify the direction of a raw vote or label.

**Exact counts have limits as disclosure protection.** A rare combination can reveal a split or correctness pattern. For example, a review-minus-unaided numerator of 108 requires a tied six-vote bank, correct decisions on all split assignments and no correct unaided decision. A singleton could be linked to external information by someone who already knows that combination. The table offers no formal anonymity or differential privacy guarantee. Review singleton counts, extreme cells and possible linkage to other releases before deciding whether to publish the histogram. Suppression, merging or noise would change the exact replay. If the histogram is withheld, the aggregate results and fabricated checks alone do not enable this public reconstruction.

## Independent checks on invented data

Run `python -m pytest -q studies/review_or_resample/tests/test_public_check.py` with pytest and SciPy installed. The [22 tests](tests/test_public_check.py) compare a separate [scalar enumeration](recount.py) for all 729 ternary writer patterns under both labels, test tied votes and failed assignments, check changes in writer coupling, validate unequal task weights and Monte Carlo ranks, and reject malformed cells. The CLI test accepts a frequency table without reading joined records.

In a full-size **fabricated** rehearsal, 22,400 writer rows gave 8,800 published sources after discarding synthetic siblings. All 36 point estimates matched the [supplied scorer](reference/six_draw.py) within $1.11\times10^{-13}$ pp. The largest absolute difference among 72 separately simulated endpoints was 0.1042 pp. Artificially diverse votes produced 8,370 singleton cells among 8,581 occupied cells. Those frequencies illustrate disclosure risk in this stress test and say nothing about the evaluation data.
