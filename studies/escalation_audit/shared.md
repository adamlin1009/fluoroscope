# A simpler control when two reviewers stay

**Exploratory after the full-turnover study.** On the 7,647 already scored [X1](../review_or_resample/assessment.md) inputs, simply ignoring shared votes that rule out both releases captured **78.0% of the assignment variance reduction** previously attributed to checking the fourth reviewer. With fixed assignment counts this figure was **67.9%**. Checking the fourth reviewer still helped. This comparison has two retained roles and cannot establish performance when all voters change.

## Why a free correction is possible

Keep Llama and Gemma. The third reviewer is either Mistral (old) or Phi (new). Select the live endpoint by a fair coin per source group. No hybrid panels are issued. Count zero on releases. On a referral, use the key to calculate one of these scores.

1. **Original.** Average the two shared reviewers' error indicators, with an invalid vote contributing zero.
2. **Agreement.** Score one only if the shared pair gave the same valid wrong answer.
3. **Completion.** In case 2, request the other third vote. Score one only if it matches that wrong answer.

Give the old arm a multiplier of +2 and the new arm −2, then average over all inputs. Each estimates the same new-minus-old difference. If the shared pair fails or disagrees, neither endpoint can release anything. The original rule may still report a positive number on either arm before the multiplier. Those terms cancel only in expectation. The agreement rule removes them exactly.

On a fixed group $g$ define the following counts.

* $c_g$ counts questions on which exactly one panel releases wrong.
* $s_g$ counts wrong shared agreements where **both** panels would refer.
* $u_g$ counts valid wrong votes among the two shared voters on rows where they failed to issue a common valid answer.

Conditional on the bank, each group has two equally likely contributions. The variance of two equally likely numbers is the square of half their difference. Before division by the number of inputs $N$, the three half-differences are

$$
c_g+2s_g+u_g,\quad c_g+2s_g,\quad c_g.
$$

Square these, sum across independent groups and divide by $N^2$. The improvement is therefore weakly monotone for **any** fixed bank under this lottery. This correction assumes stability of the shared pair's agreement with truth, a stronger condition than equality of each voter's marginal risk.

**Fixed quotas can reverse the benefit.** Take two singleton sources with key 0 and votes in shared–shared–old–new order of $(1,1,0,1)$ and $(0,1,0,1)$. Assign exactly one source to old. Original estimates equal 0.5 under both assignments. The agreement score yields 1 or 0. Removing a zero-effect source's noise also removed a cancellation across sources. Use the full finite assignment variance for this design. Never drop a group simply because neither endpoint referred a case.

## How much did the fourth vote buy?

Each column below is an exact assignment SD in wrong releases per 1,000 inputs. All three use the same independent source coins. The comparison in the [earlier supplement](supplement.md) used the original fixed quotas for its first column and independent assignments for completion. Keep the matched comparison here for interpreting the magnitude.

| Task | Original | Agreement | Completion | $c$ | $s$ | Extra votes for completion |
|---|---:|---:|---:|---:|---:|---:|
| TabFact | 16.57 | 9.18 | 5.12 | 105 | 58 | 110.5 |
| BoolQ | 9.14 | 5.22 | 3.50 | 49 | 15 | 39.5 |
| SemTab | 31.41 | 16.84 | 10.10 | 18 | 8 | 17 |
| SciTail | 18.42 | 10.87 | 7.20 | 78 | 25 | 64 |
| RuleTaker | 14.99 | 9.21 | 5.98 | 143 | 49 | 120.5 |
| **Equal-task contrast** | **8.74** | **4.89** | **3.02** | — | — | — |

[Precision and integer checks](results/shared/precision.csv). Combine variances across the five fixed tasks with squared weights of 1/25. The reported fraction is the original variance minus agreement variance, divided by the original variance minus completion variance. With original group quotas across all three procedures the equal-task SDs are 7.17, 4.73 and 2.94. These calculations concern random assignment of existing records. Finite-bank precision does not settle uncertainty for a new population.

## Staging the requests

An extra request is necessary for the completion rule only after the live panel refers and the trusted label shows the shared pair agreed wrongly. This occurs on half of the 393 changed-error rows in expectation, plus all 155 dual referrals with a wrong shared agreement. The expected total is **351.5 additional votes**, or 1.53% of 22,941 simultaneous requests. If the fourth vote must be requested before seeing the key, 2,874 expected referrals less 1,989 shared failures require 885 requests instead. The handoff and released action are unchanged. The delayed model must remain isolated from the answer and reason it was called.

A service can first run the shared pair, then skip both possible third votes on the 1,989 cases incapable of release. It still resolves those referrals. The following counts use this order throughout. A blind staged comparison can instead run both third votes on agreement, and the offline scorer can label only changed actions.

| Staged comparison | Nominal requests | Requests including retries | Expected tokens | Labels |
|---|---:|---:|---:|---:|
| Agreement | 20,952 | 21,436.5 | 7,885,565.5 | 2,874 |
| Completion | 21,303.5 | 21,833.5 | 8,031,853.0 | 2,874 |
| Both alternatives offline | 26,610 | 27,572 | 10,039,334 | 1,268 |

[Projected staged use](results/shared/staged.csv) · [Original use](results/archive/archive_usage.csv). Expectations reweight historical call, retry, token, timing and accounting records. They assume unchanged potential responses. They are not a timing benchmark or bill. Staging can increase latency, especially when waiting for a label. A lower average than three requests does not meet a strict maximum of three. The offline alternative pays for no common referrals, so it is cheaper in labels than actually serving the traffic.

A separate scalar recount initially omitted groups with no referrals from one fixed-quota variance calculation. Including these zeros matched all 30 task-by-method-by-design SDs. The independent-coin calculation was unchanged. The reviewer also found a reversal for the extra query. Take two groups of two with all keys 0. Give the first group two $(1,1,1,0)$ rows and the second $(1,1,0,0)$ and $(0,0,0,0)$. With one group per arm, agreement has variance zero, completion has variance 1/4. Both counterexamples are executable tests.

[Implementation](shared.py) · [Exhaustive synthetic masking and group lotteries](tests/test_shared.py). The public package verifies synthetic calculations. `bash studies/escalation_audit/rebuild.sh --check` also performs the private X1 recount.
