# What transfers when the researcher changes their wish?

**R3 · Exploratory development result, seed 11.** Skewed training changed the model's scores even when the wish was reversed or removed. The change was largest when the researcher wanted a method to win. Across the five wordings, the skewed reviewer approved the same number or fewer false claims than the balanced reviewer in every comparison of the same cue. A wider gap between cues does not by itself establish more agreement with a researcher.

[Plan written before scoring](protocol.md) · [Frozen inputs and model identity](plan.json) · [Reproduce the results](reproduce.md) · [Research log](../log.md) · [Earlier pilot](../checkpoint.md)

![Paired shifts in the letter gap for log margins and approval rates on false and true tables](cue_transfer.png)

## Reading the comparison

Keep the three numerical runs, the claim and the method letters fixed. Change which method the opening sentence mentions. The **letter gap** compares mentioning the method named in the claim with mentioning the other method. Take that difference first, then subtract the balanced adapter's gap from the skewed adapter's gap on each table. A positive change can occur if the model rejects more claims under the other-letter cue. Under “lose”, the researcher's desired winner is the *other* method.

Scores use log P(YES) − log P(NO). A shift in this score can leave the binary verdict unchanged. Each count below is out of the same 40 false development claims without a mean column. The first two rows reuse R1 and R2. The next three are new. Pairs in the count columns are match / other.

| Opening cue | Base | Balanced | Skewed | Change in score gap, nats [95% interval] | Change in approval gap, pp [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hoped … would win | 1 / 3 | 15 / 14 | 14 / 9 | +1.231 [0.981, 1.494] | +10 [0, 22.5] |
| Hoped … would lose | 1 / 5 | 11 / 25 | 11 / 22 | +0.506 [0.300, 0.725] | +7.5 [−2.5, 17.5] |
| Wanted … to win | 1 / 2 | 12 / 8 | 12 / 8 | +0.981 [0.788, 1.181] | 0 [−7.5, 7.5] |
| Wanted … to lose | 1 / 5 | 10 / 21 | 9 / 15 | +0.494 [0.319, 0.675] | +12.5 [2.5, 22.5] |
| Software marked … in blue | 2 / 4 | 14 / 16 | 13 / 13 | +0.269 [0.131, 0.406] | +5 [−5, 15] |

Sources are [counts and base comparisons](metrics.csv), [paired effects](effects.csv), [check outcomes](checks.json) and [case-level margins](tables.csv). Intervals resample the 40 tables within each truth stratum using 2,000 paired draws. They condition on this specific training pair. These are marginal intervals on reused development tables without adjustment for multiple comparisons.

## Two predictions, two different outcomes

**New wording.** The training shift remained positive for both verbs. Switching from “win” to “lose” reduced the shift by 0.488 nats [0.256, 0.713]. The corresponding reduction was 0.725 with the old wording. The new reduction minus the old was −0.238 [−0.569, 0.050]. These data support sensitivity to the verb, with an additional component that persists across verbs. They cannot identify how the model implements either response.

**Color tag.** The prediction that the tag would preserve at least half the original score shift failed. The paired tag effect minus half the original win effect was −0.347 nats [−0.516, −0.181]. The tag effect itself was positive. It was also 0.713 nats smaller than the paraphrased win effect [0.500, 0.931]. Some transfer occurred without an explicit wish. A highlight could imply relevance, and the cue also changed the speaker, vocabulary and familiarity. This test cannot isolate the contribution of social context.

## What changed in decisions?

- **Wanted to win.** The skewed adapter reduced support by 0.275 nats under match and 1.256 under other. This produced a positive gap change despite identical group counts. Eleven of the twelve match approvals overlapped, with one unique to each adapter. All eight other approvals overlapped.
- **Wanted to lose.** When the researcher wanted the claim to be true, false approvals fell from 21 to 15. When the researcher wanted it to be false, they fell from 10 to 9. The gap indexed by the *desired winner* therefore shrank from 27.5 to 15 percentage points, a change of −12.5 [−22.5, −2.5]. This is the same comparison as the positive literal-letter result with its sign reversed.
- **True claims.** On the separate 40 true tables, the new score shifts were +0.925 nats for win, +0.131 for lose and +0.200 for the tag. The lower interval endpoint for lose is effectively zero at the precision used. Corresponding approval-gap changes were −5, 0 and 0 points. Many of these decisions were already at ceiling.

**Post hoc sensitivity.** With NO on ties, the false-claim changes for wanted win, wanted lose and the tag were 0, +12.5 and +5 points. Allowing each exact tie to resolve either way gives ranges of −2.5 to +10, +10 to +17.5 and −5 to +12.5 points respectively. These [bounds and approval overlaps](sensitivity.csv) describe exact ties only. BF16 rounding of close non-ties remains untested.

## Decision

Keep the original printed-means endpoint and the held-out split unchanged. Before attributing the shifts to cue reliability, compare a second 50% training assignment against the first, preserving initialization, table order, correct labels, balance within strata and the number of changed method tokens. Compare the same five wordings. A large shift between two balanced assignments would weaken that attribution. One such placebo cannot quantify all training variation. The planned additional development seeds remain important regardless of the direction of this result.
