# PA1 · Independent challenge and decision

**Archive the standalone study.** The signed clinical or business consequence remains unidentified at the prespecified resolution. A controlled change of assignment affects recorded joint decisions, and ordinary pair summaries miss the effect. That justifies measuring joint risk. It does not justify using a particular scheduler.

## Priority and interpretation

[Kuncheva and colleagues, Table 3](https://lucykuncheva.co.uk/papers/lkICPR00.pdf#page=2) already exhibited the information lost by pairwise diversity measures. [Chen and colleagues, Proposition 3](https://arxiv.org/pdf/2606.27288#page=22) and [Kim and colleagues, Eq. 1](https://arxiv.org/pdf/2607.20768#page=5) further limit a general priority claim. See the [classical](reviews/classical.md) and [AI](reviews/ai_prior.md) reviews for the exact correspondences. The binary reversal, copying example and change of lottery were supplied to us. We independently checked them. The narrowest potentially useful addition is the combination of executable slot-level assignment, recovery from aligned coassignments on three slots, label accounting and a failed search for a consequential average effect at operational coverage. We have no priority guarantee even for that combination.

Independence here means isolated responses as recorded. A lottery randomizes **which existing predictions co-occur**. Resampling sources does not regenerate writers or readers. A single response per cell cannot reveal stable effects on that cell. [The adversarial referee](reviews/referee.md) is right that interpreting movement as a cognitive mechanism would exceed the design.

## Which objections survived?

[Design review](reviews/design.md) · [Interpretation review](reviews/interpretation.md) · [Statistics](reviews/statistics.md) · [Final independent checks](reviews/final.md)

1. **Is writer correctness mix sufficient?** Claude proposed this explanation. To explain the point estimates purely by changing the prevalence of right majorities at the pooled conditional effects would require roughly 63.5% for Qwen and 53.6% for OLMo. The actual proportions were about 54.0% and 56.3%, in the opposite order. This fails as an exact explanation of the point estimates. It does not establish a writer interaction. [Calculation](results/writers.csv)
2. **Would another reader expose a larger effect?** Gemini's suggestion was checked on the same 1,912-question subsample with Phi replacing each reader. The intervals all include zero. The reduced sample also limits resolution. [Fourth-reader checks](results/fourth_reader.csv)
3. **Does the noncopy remainder support a useful deployment?** Neon's reweighting probe varies the writer-correct share. Differences can grow with case mix. Across the stated scenarios the simpler alternatives still preclude recommending a matched scheduler. Cases defined by departures from assigned verdicts are selected after response. [Sensitivity](results/noncopy_mix.csv)
4. **Can a writer-specific schedule rescue it?** Codex suggested bounding the entire choice set. The [vertex check](reviews/limits.md) finds a wider range across possible policies per writer, without closing the gap to the simpler choices. [Writer-specific regret](results/writer_regret.csv)

Pointwise intervals after looking at the data cannot rescue the original screen. Two selected question-label reversals can change the sign. Three can widen the fitted policy range beyond one error per 1,000. These are adversarial sensitivity calculations, not estimates of actual mislabelling. The existing blinded human collection remains independent. [Label stress](results/label_stress.csv) · [Width checks](results/width_sensitivity.csv)

## Research decision

The estimated harm is small and uncertain, the complete-case identity is known in substance, and the largest movements have a trivial copying example. A population effect beyond one per 1,000 remains possible. Without a concrete operator constrained to preserve pair laws, the deployable alternatives are more consequential. Retain the test in a broader oversight evaluation. Do not train a scheduler, choose a favorable ordering, recruit humans or buy a new generation bank for PA1.
