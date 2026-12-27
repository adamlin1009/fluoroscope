# Same explanation, different last word

**Exploratory discovery in a closed archive.** These drafts arose naturally during the original six draws. The writer sometimes produced the *identical* explanation twice, ending one copy in YES and the other in NO. No investigator rewrote a draft or generated a response. This gives us a narrow test that separates the visible recommendation from changes in the writer's explanation. It does not compare showing advice with hiding it.

## What changed?

| Comparison | Support | Movement toward minus against, percentage points [95% interval] |
|---|---|---:|
| One assigned draft changes sides, all eligible pairs | 2,189 sources | +25.04 [23.77, 26.35] |
| Same panel, only the terminal word changes | 274 sources | **+23.47 [18.82, 28.44]** |
| Individual reader, same explanation and opposite last word | 413 sources | +47.16 [44.00, 50.26] |
| Individual, retain only originally parseable writer and reader text | 172 sources | +44.52 [38.89, 50.10] |
| Individual, exclude RuleTaker | 125 sources | +35.67 [29.72, 41.52] |
| Individual, TabFact and BoolQ | 109 sources | +37.27 [31.08, 43.33] |

These are different populations. Do not subtract the rows as if they estimated a mediation effect.

**Panel.** Apply the [one-draft swap](switch.md), fixing the other two reviewers, on pairs that match byte for byte except for the final word. This is 3.16% [2.70, 3.64] of the weighted replacement comparisons. Issued reversals in either direction occurred 28.18% [24.07, 32.58] of the time. Two identical full prompts usually need not yield identical stochastic calls. Here the [original readers](../review_or_resample/engine/exp_device.py) decoded greedily and every one of 145,248 within-writer same-text reader pairs agreed in final category. Many share the same question, so these are diagnostic counts. See the [independent check](reviews/terminal_recount.md) for rendering, tokenization and repair details. The change is **one word**. It substitutes one token on Llama and Gemma. Mistral uses two for YES and one for NO here. All 2,727 reconstructed input hashes matched.

A separate conservative recount counted every unparseable first reader answer as a deferral, even on the two fixed readers. Net movement fell to +16.93 points. Restricting this further to unedited writer pairs gave **+15.94 points** on 100 sources. These are point sensitivities, with no confidence interval from the independent script. The restriction selects a different writer mix. See the [byte audit](reviews/terminal_recount.md).

**Individuals.** To study one reader we need only two matching drafts. Search all six original slots for each writer, without the requirement for two other reviewers to receive opposite drafts. Keep each unique prefix once within a question and writer. Compare the archived response to that prefix followed by YES with the response to the same prefix followed by NO. A move with the recommendation counts +1, against it −1, everything else 0 including an invalid response on either side. Neither the direction nor membership in this sample depends on the reference answer. Award equal mass to the readers, writers and tasks at screening, then condition on support. Within each selected question, writer and reader average eligible prefixes. Each source retains all writers, arms, duplicates, paired answers and membership masks in the 10,000 paired resamples. The two exclusions at the bottom were added after seeing the task composition.

Individual decisions followed the change 49.89% of the time and opposed it 2.73%. In 9.26% [7.57, 10.98] of the paired comparisons, the reader's own delivered explanation also remained textually identical while the issued verdict changed. This says nothing about private reasoning. Llama, Gemma and Mistral showed net movement of +53.82, +34.16 and +53.51 points respectively. After excluding a fixed list of explicit polarity cues from the writer rationale, net movement was +46.84 [43.64, 50.01]. This filter misses many implicit signals.

If we trust the original labels, readers answered correctly on 83.35% of pairs given the right final word, 35.92% given the wrong final word and 61.39% when asked alone. Balancing correct and wrong words yields −1.76 [−4.55, +1.03] points versus the unaided response. This is a hypothetical balance. The unaided instruction also changed. No result here identifies a net benefit from natural draft visibility.

## Why this could be misleading

- **Selection is severe.** Only 2.20% of weighted reader opportunities had a literal match. RuleTaker alone accounted for 288 of 413 distinct groups. Short reasons were encouraged by a twelve-word instruction. Support under long, careful reasoning is unknown. The population is unusually likely to be near a decision boundary.
- **Formatting matters.** Deterministic repairs restored line boundaries. The first-pass restriction requires valid unaltered text on each side. Its writer mix shifts toward Qwen. It conditions on successful reader responses. Neither the format restriction nor the small domain checks are independent replications.
- **Only one delivered input field changes.** Slot IDs, generation seeds and scheduling can differ. The archived input check and identical-call diagnostics strongly constrain a sampling explanation in this backend. They cannot certify future hosted systems, or distinguish rational updating from uncritical copying. A changed vote might tell a reader which conclusion an ambiguous rationale intends.
- **Earlier inspection matters.** The first discovery arose after examining the broader contrast, and the individual-reader extension after finding the exact panel matches. Intervals are descriptive and pointwise. Overlap with the historical human audit cannot make this a preregistered finding.

[Delivery-matched estimates](results/text_match.json) · [Reader estimates](results/terminal.csv) · [Log](log.md) · [Paired archive code](terminal.py)

The JSON entries report percent, lower and upper endpoints, then the number of undefined draws. Individual CSV rows require at least 20 contributing source groups. Reader-prefix counts include three separate readers where all three are eligible. Repetition counts are never treated as independent samples.
