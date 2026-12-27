# Changing one assigned draft often changes the panel

**Exploratory paired result from the existing archive.** Changing which model reads a question cannot by itself explain these switches. The three readers, instructions, question and two other assigned drafts stay fixed throughout a pair. Which **text** the third reader receives matters. We still do not know whether showing text improves on giving no text.

![Panel switches and conditional effects](results/switch.png)

[Vector PDF](results/switch.pdf) · [Data](results/switch.csv) · [Plan before the paired calculation](switch_plan.md) · [Independent numerical check](reviews/switch_recount.md)

## A contrast that survives arbitrary reference errors

Give one reviewer a draft that says YES, a second one that says NO. Give the third reviewer a different YES draft, then substitute a different NO draft. Both starting triples are 2–1 splits. Compare the already recorded panel decisions. Cycle through every reader, order and eligible slot choice. If the majority moves from YES to NO it followed the switch. If it moves from NO to YES it opposed it. A deferral is neither. The roles of YES and NO can be reversed without changing the counts.

This is possible in 2,362 of 15,294 question–writer banks, covering 2,189 unique questions and **63.92%** [62.28, 65.49] of weighted split opportunities. It requires two valid drafts on each side among six. This selects unstable writers on particular questions. The 380,520 possible paired assignments are dependent replays. Inference uses 10,000 resamples of whole sources within task. The same two writers, slots and allocations travel together. Percentages weight each bank by its original split probability after equal weighting of the five tasks and two writers.

| Per 100 paired assignments | Estimate | Paired 95% interval |
|---|---:|---:|
| Panel reversed with assigned verdict | 27.25 | 26.05 to 28.51 |
| Panel reversed against it | 2.21 | 1.98 to 2.46 |
| **Toward minus against** | **25.04** | **23.77 to 26.35** |
| Only one panel issued | 1.62 | 1.41 to 1.83 |
| Other two readers answered and disagreed | 53.17 | 52.12 to 54.23 |
| Focal reader moved with minus against | 45.87 | 44.63 to 47.13 |

The signed panel switch is **exactly** the signed reader switch multiplied by the indicator that the other two readers both issued and disagreed. This identity explains when a vote matters. It does not predict how a reader responds. The signed statistic is unchanged by any relabeling of the questions, even adversarial. The result also held with uniform eligible-source weights (+25.18 points) and the original constrained recovery (+25.54). The writer estimates were +26.02 for Qwen and +24.77 for OLMo. Focal-reader estimates were +17.58 for Llama, +24.86 for Gemma and +32.69 for Mistral. Reader behavior and the other voters' disagreement both enter these numbers.

## Does replacing any text do this?

On the 732 banks with exactly three drafts in each direction, there are two spare drafts of each kind after fixing the other two readers. Compare reversing the focal writer verdict with switching to another draft of the **same** verdict. Opposite-verdict swaps reversed an issued panel decision 28.44% of the time versus 8.10% for same-verdict replacements, a paired difference of **20.34 points [18.50, 22.29]**. Counting deferrals as another category gave a difference of 20.52 [18.70, 22.47]. The same-verdict comparison controls for a second text. It does not match the semantic distance between texts.

## What accuracy adds

Use the same eligible questions and weights for both columns. C is the recorded unaided panel. D is the recorded draft panel. Each direction's marginal over swaps reproduces the uniform assignment over that majority direction. The unaided reference is the same in both contrasts.

| Panel | Correct per 100 | Wrong | Deferred | Correct difference from C [95% interval] |
|---|---:|---:|---:|---|
| C | 62.69 | 31.02 | 6.28 | — |
| D, writer majority right | 74.67 | 22.78 | 2.55 | +11.98 [9.74, 14.19] |
| D, writer majority wrong | 49.39 | 48.14 | 2.47 | −13.30 [−15.51, −11.13] |

The yield difference between the two D rows was 25.28 points [23.99, 26.61]. One-sided issuance added 0.24 points to the signed switch. Giving each direction half the weight would yield −0.66 [−2.76, +1.41] relative to C. That hypothetical balance is **not** the observed natural policy. The full [DV1 result](findings.md) uses every original split and its original frequency. C and D still have different instructions. The D-to-D contrast avoids this particular confound.

## Implication

Report how often an evaluator **preserves a writer's right answer and fails to correct a wrong one** alongside overall performance. Test with independent answers to the same question and expose the same reviewers to alternate drafts. Do this before inferring useful information transfer from an ensemble gain. One selected draft can change a real panel decision without improving the expected number correct.

The old readers decoded greedily. [Repeated technical attempts](../review_or_resample/predictions/audit.md) showed high reproducibility, but they were not a random sample of paired science calls. The two texts may differ in reasoning, evidence quality, confidence, plausibility and formatting. Following a better argument is different from obeying an unsupported verdict. This comparison neither identifies that mechanism nor estimates the effect of making drafts visible versus invisible. New causal work must test these separately.
