# PA1 · What would a service actually choose?

All rows use the same population of valid writer splits. Values are per 1,000 unless indicated. A reviewer who cannot return a valid answer prevents issuance for the three-reader policies. The first service releases only unanimous decisions. The second accepts any issued majority. These are alternative actions, so one must not add their losses. [Full table](results/policies.csv) · [Changes and uncertainty](results/contrasts.csv) · [Attempts and tokens](results/costs.csv)

| Review policy | Unanimous | Wrong unanimous | Wrong / 1,000 unanimous | Correct majority | Wrong majority | Deferred | Attempts after writing per split |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 380.18 | 99.87 | 262.69 | 628.41 | 346.38 | 25.22 | 3.093 |
| B | 380.33 | 99.58 | 261.84 | 627.69 | 347.09 | 25.22 | 3.093 |
| Independent slot draws | 380.28 | 99.68 | 262.12 | 627.93 | 346.85 | 25.22 | 3.093 |
| Shared | 520.59 | 161.85 | 310.90 | 612.87 | 361.92 | 25.22 | 3.093 |
| Distributed | 309.98 | 68.88 | 222.20 | 636.17 | 338.61 | 25.22 | 3.093 |
| One random blind reader | 389.62 | 94.91 | 243.58 | 632.98 | 330.18 | 36.84 | 3.138 |
| All unaided | 462.77 | 110.95 | 239.75 | 638.72 | 301.19 | 60.09 | 3.230 |

These are expected operating counts from existing logs. Identical nominal counts need not imply equal tokens or retries. A and B require an expected 1,404.54 input and 60.22 output tokens after writing, with 0.093 additional attempts. The table also includes historical worker seconds and cost proxies. A single previously selected unaided Gemma would answer all 1,000, with 302.53 wrong in one request each. Stopping at the writer majority gives 441.99 wrong. Asking two readers on independently sampled drafts and requiring agreement gives 583.63 decisions and 183.44 errors, at 2.062 attempts each. Two readers have no three-vote majority.

## Blind-reader safeguard

With one reader fixed across draft slots only a pair of assignments matters. A and B have identical pair laws. This eliminates the distinction exactly, even with failed votes. Compared with A, hiding the draft from a random reader changes correct majority by +4.573 [−0.723, +9.566], wrong unanimous by −4.963 [−8.232, −1.670], unanimous coverage by +9.438 [4.953, 13.918] and majority deferral by +11.625. Versus the fully unaided panel the difference in error per 1,000 unanimous was +3.837 [−11.54, +18.97], despite fewer wrong unanimous events per input. A lower unconditional error count can come at the price of lower coverage.

The estimate depends on the reader and writer. With random blinding, the change in wrong unanimity versus B was about +1.93 for Qwen and −6.53 for OLMo. The unaided calls also had different instructions. Assignment invariance is a theorem, whereas this change in error cannot be attributed to hiding a draft alone. [Coverage matching](results/matching.csv) · [Same average draft exposure](results/blind_mix.csv) · [Different reader composition](results/fourth_reader.csv)

## Loss and simpler alternatives

![Loss for accepting unanimous responses or any issued decision as referral burden varies](results/loss.png)

[Vector figure](results/loss.pdf) · [Loss](results/loss.csv) · [Intervals](results/loss_bands.csv) · [Intersections](results/envelopes.csv)

In wrong-answer equivalents, set loss to wrong releases plus referral cost times referral rate. Referral cost includes downstream risk. At 0.01, referring all 1,000 costs 10. Releasing unanimous answers costs 106.07 under A, 105.78 under B and 101.01 under random blinding. The decrease between the panels has little value against a better available action. With incremental model costs set to zero, the fitted lower envelope selects referral up to 0.22220, distributed unanimity until 0.27534, unaided unanimity until 0.35661 and Gemma alone above that. This descriptive envelope uses the evaluation outcomes. It is an optimistic comparator. The [cost sensitivity](results/envelopes.csv) prices inference separately.

Allowing any single pair-uniform scheduling law still leaves a gap in observed loss. The [independent vertex check](reviews/limits.md) distinguishes the absolute spread of the 66 policies from uncertainty after searching among them. [Common schedule](results/regret.csv) · [Writer-specific schedule](results/writer_regret.csv)

A post-result [diagnostic](followup.md) tosses a fair coin between three distributed and three unaided readers. It avoids 9.955 wrong unanimous decisions per 1,000 versus A while increasing observed coverage by 6.193. The coverage interval crosses zero. The joint search-adjusted checks do not establish universal dominance. [Mixture, including uniform bounds](results/mixture.csv) · [Matched call count and actual cost](results/mixture_costs.csv)

## What to record

Keep the identity of the screened source, verdict, assignment and failure state. With three slots, the three **aligned** pair histograms identify these contrasts before labels. This permits a deterministic [label plan](results/coassignment.csv) for an existing bank. Querying the 1,070 highest-width questions would leave at most 0.998 unresolved errors per 1,000 splits, if every queried reference is definitive. Querying 1,328 resolves the difference exactly. Absolute risks require 3,736 and 3,720 respectively under their own orderings. This is a calculation about missing references on recorded predictions. It supplies neither human judgments nor generalization intervals.
