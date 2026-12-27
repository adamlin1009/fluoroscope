# Independent mathematical review

27 December 2026 UTC · Before evaluation. I examined the [runbook](../reference/RUNBOOK.md), the supplied scorers, the [prior aggregate report](../../draft_eval/assessment.md), the [production estimator](../analysis.py) and the [routing development plan](../../review_value/development.md). This review used fabricated banks only. It checks arithmetic and interpretation. It cannot attest to labels, model execution, source independence or evidence quality.

## What the same-question test can identify

**Its writer term is exactly the gain from sampling six over stopping at three.** This holds on every bank of six valid writer votes, averaged over all 20 starts, even with missing reader votes. Let $T$ indicate a split in a uniformly chosen start, $T'$ a split in its complement, $W$ the writer majority and $R$ the expected distributed review on that same start. Write $C$ for correctness with zero credit on deferral. The own-trigger advantage over the complementary trigger is

$$E[(T-T')C(R)] + E[(T'-T)C(W)].$$

Complementation permutes the 20 starts. Both triggers therefore have the same rate. Counting starts gives the following probabilities.

| Bank votes | Split | Triggers differ | Writer term |
|---|---:|---:|---:|
| 6–0 | 0 | 0 | 0 |
| 5–1 | 1/2 | 1 | 0 |
| 4–2 | 4/5 | 2/5 | +1/5 if the bank majority is right, −1/5 otherwise |
| 3–3 | 9/10 | 0 | 0 |

For 4–2, four starts contain both minority votes, elect the minority and leave a unanimous complement. Their four complements elect the majority. These are the only switches. The six-draw rule changes the three-vote answer precisely on those four minority starts. In 5–1 every start elects the same majority. In 3–3 opposite starts cancel under a fair tie break. This proves the identity. The [recount](../recount.py) enforces it in integer counts.

If the panel always returns the same answer for a question, its term vanishes. Take a 4–2 bank with four correct votes and a panel that always errs. The own trigger yields 20% correct, the complementary trigger 0%, stopping at three 80% and sampling six 100%. A literal copy of each assigned draft instead makes $R=W$ and the two terms cancel. Look at both terms, absolute gains over stopping, and the comparison to additional sampling before attributing a benefit to the readers.

## Decision rules under stress

- **Extra draws.** With six valid votes, stopping on the third match and taking five draws always agree for the same order. Averaging all starts gives the same correct mass as six with a fair tie break. With fixed first votes 1, 1, 0 and remaining votes 0, 0, 1, the first two rules return 1 with probability 2/3, versus 1/2 for six. With remaining votes 1, missing, missing, early stopping issues with probability 1/3. The fixed five and six both defer. Report the first three slots separately.
- **Shared review.** On votes 1, 1, missing, three copying readers given one uniform slot issue 1 with probability 2/3. Requiring a valid triple gives zero coverage. The supplied `always_shared` is the former. Use `shared_valid` for the same eligibility as distributed review and disclose both denominators. Losing one required reader defers the entire assignment even if the other two agree. Preserve its original probability.
- **Sampling unit.** The 120 reader assignments integrate one writer bank. Resample the source jointly across writers, all starts and outcomes. Keep synthetic siblings together and exclude that corpus from the primary mean. The random comparator uses the resampled split count divided by the resampled valid count within each task and writer. If neither count is positive, both branches of this comparator defer. A conditional rate with empty support is uninformative.
- **Precision.** A sparse or zero-width empirical interval can hide rare harms. Show positive, negative and unchanged source counts, the harm sensitivity and the linked-source analysis alongside the interval. At 10,000 resamples the number below a continuous 2.5% quantile has standard deviation about 16 draws. A lower endpoint near zero needs caution. Keep the registered seed. Two writer estimates share their sources and readers. Both must clear the registered threshold for a cross-writer claim. The suite interval conditions on these particular tasks, checkpoints and sampling protocols.
- **Missingness.** The operational endpoint gives both a wrong answer and a deferral zero. Show each rate, coverage, accuracy among issued answers and the recovery analysis. A complete-grid contrast has a different population. Binary completion limits describe uncertainty about missing cells on the observed roster. They do not bound the performance of a different generative interface.

## Error risk versus review value

On valid first triples let $p(X)$ be writer-majority error risk and $f(X)$ the probability that review is wrong or defers given the same available information $X$. The expected gain is

$$g(X)=p(X)-f(X)=P(W\text{ wrong},R\text{ correct}\mid X)-P(W\text{ correct},R\text{ wrong or deferred}\mid X).$$

This is a difference of expectations, with no independence assumption. Ranking by risk can be optimal if review failure is constant. It can fail badly when both systems struggle on the same cases. For example, a case with risk .90 and failure .95 loses .05 on review. A case with risk .30 and failure .05 gains .25. Even a perfect risk predictor would rank them in the opposite order to net benefit.

Let $q$ be the share of inputs with valid triples. When each ranking selects 10% of those triples, the difference in correct mass per input within one writer and task is $0.1q$ times the difference of mean realized gains in the two selected sets, keeping all fractional tie weights. Shared selections cancel. A win over risk can still mean both policies hurt. Report gains over stopping, random and split-priority routing, absolute wrong and deferred rates, how often the selections differ and actual cost. Match the nominal volume within each resample, use the same features for both targets and hold the fitted functions fixed. An exact top fraction uses a batch of available scores. A streaming threshold or a fixed dollar budget would require a separate test. The transfer comparison tests these fitted functions on OLMo and the specified tasks. It cannot establish a universal advantage of one target or robustness to retraining.

## Verification and replay

[Tests](../tests/test_recount.py) cover all 729 six-slot writer patterns with either label, including failures, and all 19,683 ternary three-by-three reader grids. For the latter, branching on each missing cell independently reproduces the exact production extrema for distributed minus shared correctness with a valid starting triple. Further checks exercise changing random rates, unobservable ratios, order invariance, uneven corpus sizes, removal of entire source groups and transitive links through omitted sources. Deliberately corrupted random intervals and replacement-panel deferrals are rejected.

The independent scalar implementation counts each uniform route directly and uses both orders of each possible spare pair. It aggregates probabilities in integer units of 1/1,080 before division, refits the random comparator and interpolates sorted percentiles. It shares the specified NumPy random stream with production so interval comparisons are deterministic. It compares every supplied per-row result, point estimates, task and five-task interval entries. Production checks include all-start contrasts for correct, wrong and deferred mass, first-three and recovery points, replacement panels with their actual unaided controls, counts of triggering sources and the primary linked-component intervals when supplied. Comparisons fail on absolute discrepancy above $10^{-10}$ in the reported units. The same fitted observations and random stream make this a computational cross-check.

**Fabricated rehearsal.** All 12 focused tests passed. With 22,400 writer–input rows, 9,600 source groups, 9,597 linked components and 10,000 paired resamples, the final rehearsal checked 1,075,200 row fields, 726 aggregate values and 693 interval entries from the supplied reference. It also checked 21,033 production entries, including 3,105 interval values. The largest observed absolute difference was below $1.75\times10^{-12}$ in the reported units. Production ran in 44 seconds and the recount in 39 seconds, with combined peak process memory of 1.71 GB on this host. This is a software stress test with artificial grouping and outcomes. It measures neither expected performance nor study power.

Run from the repository root with Python 3.12 and NumPy, SciPy and pytest installed. This fabricated rehearsal performs no model calls and needs no roster or outcome files.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q studies/review_or_resample/tests/test_recount.py
python - <<'PY'
from studies.review_or_resample import analysis, recount
from studies.review_or_resample.tests.test_recount import _rows

sizes = (2000, 2000, 2000, 800, 2000, 800)
rows = [r for c, n in zip((*recount.PUBLIC, "stints"), sizes) for r in _rows((c,), n)]
roster = [r for r in rows if r["writer"] == "qwen"]
links = [["boolq-0", "omitted"], ["omitted", "boolq-1"], ["boolq-2", "boolq-1"],
         ["stints-45", "stints-71"]]
production = analysis.run(rows, links=links)
print(recount.audit(rows, production, roster=roster, links=links))
PY
```

For the actual study, only after the joint seal, technical clearance and authorized local join, call `recount.audit(rows, production, roster=roster, links=links)` with the independent locked roster and the same links passed to `analysis.run`. The command-line form accepts a joined JSONL, `--production` aggregate JSON, `--roster` JSONL containing each input's `id`, `group` and `corpus` once, and `--links` JSON array of group pairs. Retain only the aggregate receipt for release. Without a separate roster, deleting both writer records for a whole group can pass the pairing check.
