# Independent review of the selection comparison

**26 December 2026 UTC · Summary-only methodological review complete.** Roundtable `790c98492` sent the same [question and summary](packet.md) to Codex, Claude, Gemini and Neon. They answered independently in 250 seconds without tools, access to source artifacts or a discussion round. We withheld the lead interpretation. Gemini was designated in advance as the first critic for the [ledger](../ledger.csv). The independent responses preceded the new Stanford cost comparison. These were AI critiques. An external reproduction and an independent audit of source validity remain open.

## What the four reviewers changed

All four considered single selection the comparison to beat. None thought the existing evidence justified paying for additional votes. They differed on the most useful way to challenge that conclusion.

| Reviewer | Proposed challenge | Checked outcome |
| --- | --- | --- |
| Codex | Apply the cheapest tie rule to Stanford before gathering new data. | [Agreement](../../judge-ties/results/summary.csv) rose 0.601 points over the original, reducing a 0.610-point deficit to 0.009. Calls declined from 2.166 to 1.452. |
| Claude | A panel may only be useful if the judges look similarly competent. | [Close draws](../../judge-ties/README.md#did-panels-win-among-similarly-skilled-judges) went in the predicted direction versus selection, but were rare. The sign reversed under some roster omissions. |
| Gemini | Check whether more labels allow the cheapest panel to beat selection and ridge. | [Larger budgets](../../judge-ties/figures/budgets.pdf) gave different directions across archives. At full labels the cheapest Stanford fit trailed ridge by 0.977 points. |
| Neon | Combine the new tie rule, close-team test and namespace omissions. Require a result that survives all simple comparators. | The [omissions](../../judge-ties/results/leave_out.csv) failed the criterion. In the close group the cheaper vote also trailed majority on both archives. |

Two interpretations required correction. An 87% figure from comparing a 0.667-point improvement to a 0.766-point improvement describes one sequence of subtractions. The [scramble](../../monotone/README.md) also changes which rules are available. These comparisons cannot isolate the causal contribution of class size. The earlier RewardBench 2 [conditional interval](../../monotone/cost/intervals.csv) of [−0.137, +0.142] against selection does not establish an exact zero. Finally, Stanford had 13 judges and RewardBench 2 had 11. The two populations overlap only partly.

**Decision after verification.** Retain the strong criticism of the original tie rule. Reject a general case for extra calls based on these data. The additional [analysis](../../judge-ties/README.md) and [literature checks](../../literature.md#selection-and-tie-costs) narrow the contribution. No panelist reviewed those later numbers in this round. The next question for independent assessment is whether the information restriction and three-way pilot partition are useful on an externally verified decision, after pricing real alternative procedures. Private timing, inputs and full replies are under `artifacts/hq/reviews/20261226T0349-SelectionDecision/`.

## Three distinct review tasks

| Perspective | First input | Requested output |
| --- | --- | --- |
| Scientific scope | [Neutral packet](packet.md) and [prior work](../../literature.md#selecting-one-judge-or-learning-a-vote--26-december-2026-utc) | State the strongest defensible claim and its closest antecedent. Identify a concrete confounder and a test that could rule it out. |
| Statistical and data audit | [Source-only rebuild](package.md) before reading the reported answers | Reconstruct the primary contrasts, units, leakage safeguards and uncertainty. Explain one way the estimand might differ from deployment. |
| Counterexample search | [Protocols](../../monotone/plan.md) and [information restriction](../../local-information/plan.md) | Check the ordering of expectation and maximization. Try to find a rule using only the stated information that exceeds the proposed limit, or an error in the sampling assumptions. |

The neutral packet has SHA-256 `cb70212c67def4d59663dc5dd249f4a32a25dcf064ce3c813815396a50a39f92`. The initial unsent draft at `33c9dc3` omitted the cheaper tie rule and the strongest roster. The version for review includes those checks and both ridge comparisons. For an independent first pass use only the revised packet. It deliberately omits the lead's recommendation. Apply the [review procedure](../README.md), capture initial differences, and verify objections against the records before changing course. For an independent calculation, use the code package without the numerical packet first. The program prints estimates at the end, so write down the planned check before running it.

## Separate source-only reproduction

Build either review archive locally in the synced Python 3.12 environment. The default contains the original two studies. The [extended option](extended.md) adds the tie analysis. Use new filenames.

```bash
uv sync --locked
uv run --locked python scripts/pack_review.py artifacts/reviewer/selection-review.zip
uv run --locked python scripts/pack_review.py --include-ties artifacts/reviewer/selection-and-ties.zip
```

The [builder](../../../../scripts/pack_review.py) uses a file allowlist. It includes code, the two protocol records, manifests, checksums, tests and a small project with direct and transitive versions constrained by the research lock. It excludes the data packets, raw conversations, stored scores, figures, credentials and Git history. The archive does not itself establish permission to redistribute any downloaded data. The [instructions inside](package.md) explain the optional raw downloads and where to look for the estimates.

Extract into a fresh directory. Within `fluoroscope-review/`, run `bash scripts/review_from_source.sh --math-only` for the logic and synthetic tests, or `bash scripts/review_from_source.sh` to rebuild both studies. The latter needs about 2.20 GB of public source objects or previously verified cached copies. It checks exact vote and decision fingerprints, repeats the raw tallies and compares [12 aggregate table commitments](../../../../scripts/check_review_outputs.py) at six decimal places. It also renders five figure pairs and the interactive explorer. A reviewer running the provided scripts is performing computational reproduction. A separate implementation is a stronger check.

For the extended ZIP, run `bash scripts/review_ties_from_source.sh` in a fresh extraction. That command runs the entire base reproduction first, then verifies two pilot commitments before scoring, checks decisions against all 25-label draws, and verifies ten more result tables and three figure pairs. The optional `--math-only` command above also works in the extended package. The extended script itself takes no options. The original package and its checksums remain available.

## Suggested independent calculation

1. Reconstruct the pilot and evaluation partitions from the prompt hash rules, including prompt multiplicity and ties. Verify one selected judge directly against source score order. Check whether any model's training sources match the evaluation domains.
2. On the five-judge Boolean cube enumerate all valid decision functions directly. Compare the resulting truth tables with the weighted representations. On the Stanford pilot compare one team's accuracy-maximizing decisions and its selected member using the saved audit positions. Record how ties are resolved.
3. Compute the expected change from accepting each minority in each team. Obtain the exact probability of each local observation with integer combinations. Pool all signed changes sharing the same available information, then optimize. Check the answer against both earlier sources and the [logical examples](../../local-information/bound.md).
4. Verify conditional resampling at the prompt level and examine whether a refit can be treated as a population interval. Report uncertainty from sampling posts separately from simulation of the audit lottery.

## Verification and resource planning

A fresh extraction of the extended archive passed 46 synthetic tests, the two original study checks, all 25-label decisions and both sets of paired refits in 479.52 seconds on the investigator's Mac. It used local copies of the pinned public source files. A direct comparison to the research tree then matched 81 CSVs byte for byte and eight PNGs pixel for pixel. A separate extraction without the original sources ran the mathematical checks in 7.46 seconds. The repository's newer interactive tie viewer also rendered identically from the reconstructed tables when generated separately. It is outside the ZIP. These checks were internal. See [the verification record](../../log.md#2026-12-26--natural-task-feasibility).

The locally verified extended build contains 73 files, 193,947 bytes. SHA-256 `3d46c1813de642faa9c291d79eef8b6c051f4c22b492eac0411d634b19b119e5`. Rebuilding with a different uv release can change lockfile metadata. Check the included source hashes first.

Before any new data, see the [research assessment](../../assessment.md), [prospective detection scenarios](resources.csv) and [one-sided benefit limits](margins.md). No further archived target or external release is authorized by this review record.
