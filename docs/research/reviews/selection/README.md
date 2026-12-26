# Independent review of the selection comparison

**Prepared 26 December 2026 UTC. No reviewer has assessed this packet yet.** Computational checks by the investigator are recorded separately. The [decision under review](packet.md) asks which claim is supported and which single observation could most change it.

## Three separate checks

| Perspective | First input | Requested output |
| --- | --- | --- |
| Scientific scope | [Neutral packet](packet.md) and [prior work](../../literature.md#selecting-one-judge-or-learning-a-vote--26-december-2026-utc) | State the strongest defensible claim and its closest antecedent. Identify a concrete confounder and a test that could rule it out. |
| Statistical and data audit | [Source-only rebuild](package.md) before reading the reported answers | Reconstruct the primary contrasts, units, leakage safeguards and uncertainty. Explain one way the estimand might differ from deployment. |
| Counterexample search | [Protocols](../../monotone/plan.md) and [information restriction](../../local-information/plan.md) | Check the ordering of expectation and maximization. Try to find a rule using only the stated information that exceeds the proposed limit, or an error in the sampling assumptions. |

The neutral packet has SHA-256 `cb70212c67def4d59663dc5dd249f4a32a25dcf064ce3c813815396a50a39f92`. The initial unsent draft at `33c9dc3` omitted the cheaper tie rule and the strongest roster. The version for review includes those checks and both ridge comparisons. For an independent first pass use only the revised packet. It deliberately omits the lead's recommendation. Apply the [review procedure](../README.md), capture initial differences, and verify objections against the records before changing course. For an independent calculation, use the code package without the numerical packet first. The program prints estimates at the end, so write down the planned check before running it.

## Separate source-only reproduction

Build the review archive locally from the repository root in the synced Python 3.12 research environment. Use a new output filename each time.

```bash
uv sync --locked
uv run --locked python scripts/pack_review.py artifacts/reviewer/selection-review.zip
```

The [builder](../../../../scripts/pack_review.py) uses a file allowlist. It includes code, the two protocol records, manifests, checksums, tests and a small project with direct and transitive versions constrained by the research lock. It excludes the data packets, raw conversations, stored scores, figures, credentials and Git history. The archive does not itself establish permission to redistribute any downloaded data. The [instructions inside](package.md) explain the optional raw downloads and where to look for the estimates.

Extract into a fresh directory. Within `fluoroscope-review/`, run `bash scripts/review_from_source.sh --math-only` for the logic and synthetic tests, or `bash scripts/review_from_source.sh` to rebuild both studies. The latter needs about 2.20 GB of public source objects or previously verified cached copies. It checks exact vote and decision fingerprints, repeats the raw tallies and compares [12 aggregate table commitments](../../../../scripts/check_review_outputs.py) at six decimal places. It also renders five figure pairs and the interactive explorer. A reviewer running the provided scripts is performing computational reproduction. A separate implementation is a stronger check.

## Suggested independent calculation

1. Reconstruct the pilot and evaluation partitions from the prompt hash rules, including prompt multiplicity and ties. Verify one selected judge directly against source score order. Check whether any model's training sources match the evaluation domains.
2. On the five-judge Boolean cube enumerate all valid decision functions directly. Compare the resulting truth tables with the weighted representations. On the Stanford pilot compare one team's accuracy-maximizing decisions and its selected member using the saved audit positions. Record how ties are resolved.
3. Compute the expected change from accepting each minority in each team. Obtain the exact probability of each local observation with integer combinations. Pool all signed changes sharing the same available information, then optimize. Check the answer against both earlier sources and the [logical examples](../../local-information/bound.md).
4. Verify conditional resampling at the prompt level and examine whether a refit can be treated as a population interval. Report uncertainty from sampling posts separately from simulation of the audit lottery.

Before any new data, see the [research assessment](../../assessment.md) and [prospective resource examples](resources.csv). No further archived target or external release is authorized by this review record.
