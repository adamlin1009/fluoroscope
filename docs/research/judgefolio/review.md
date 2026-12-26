# What could invalidate this comparison?

On 26 December 2026 UTC the four Roundtable reviewers received the same [question and neutral summary](review-packet.md) without chat history, data access or other reviewers’ answers. All replied independently. Their initial positions differed. Lead Codex checked the claims using public training data and [selected primary literature](related.md). No test outcomes entered this review.

| Reviewer | Concrete objection | Check and decision |
| --- | --- | --- |
| Codex | A small audit can select a bad member. A positive V − S can be entirely selection regret. Success at 100 cannot establish necessity. | Include historical predictions before any target labels and H − S at every prefix. On rehearsal V − S was +1.993 pp at zero and +0.754 at 100. H − S fell even more. Neither result identifies a minimum. |
| Claude | Similar skill and diverse errors could make *unweighted* voting effective before seeing any labels. If equal voting matches V at 100, supervision is a poor explanation. | Equal voting averaged 81.698%. V averaged 82.308% without target labels and 83.912% with 100. A comparison against equal vote alone confounds history with new labels. Report both. We do not vary the judge roster. |
| Gemini | Maxima, correlated small clusters, missing votes and entropy sampling could make the threshold misleading. Prefer cross-fitting and a different weighting scheme if these effects are material. | Complete cases moved the training gap by −0.107 pp. A random audit moved it by −0.302 pp. Both shifts use the same evaluation clusters. The 12 size matches gave a joint SD of 0.167 pp and a shift of −0.752 pp. The objection to inference matters. Precision weighting or a cross-fitted primary would change the question. Keep them out of the primary. |
| Neon | An optimistic benchmark can conceal a real gain. A disjoint-winner gap above 0.3 pp would lead Neon to reject raw H as an estimator of best-member generalization. | The gap was 1.104 pp. That quantity includes selection regret. After [one directed follow-up](review-followup.md) with training calculations, Neon saw no fatal obstacle to a **finite** screen. A failure remains inconclusive about a population advantage. |

All measurements above use [source-balanced training summaries](training/macro.csv) or the [planning table](training/resolution.csv). The panel supplied advice. Lead Codex wrote the analysis and both numerical implementations. These are internal checks, not independent outside replication. The [ledger](../reviews/ledger.csv) records model settings and consequences under discussion `8d42f752d`.

## Adjudication

Gemini proposed requiring max optimism <0.2 pp, prefix and missingness shifts <0.15 pp, macro SE ≤0.35 pp and cross-fitted gain >1 pp to keep the design. The first, prefix and gain checks would fail on rehearsal. A narrow spread does not imply a small bias. We do not adopt those suggested gates. The investigator explicitly required a one-sided finite hurdle, not a bias-corrected estimator. A winner reselected in a resample can gain *again* relative to the original maximizer. This is a real shift of the sensitivity distribution, not proof of a universal factor-of-two correction. See [the training calculations](training/README.md).

Gemini anticipated an early practical crossover and a much later scientific one. The other reviewers declined to predict a threshold. No extrapolation from five to thirty members is justified. The horizon-specific practical comparison includes the entire 30-judge screen. When H rather than S drives a loss we must disclose both. A more accurate interval for a latent best judge, the best way to deploy a selector, and transfer to named models all remain unresolved.

## Falsifiers

- If the learned vote cannot beat H by the prespecified margin and pass the robustness checks, the proposed *research screen* fails. A useful vote for some deployments remains possible.
- If V does not gain on its own zero-target-label result or equal vote, additional supervision cannot explain an advantage over either control under this design.
- If S improves as much or more than V, a growing incentive to pay for aggregation is unsupported, even when V − H improves.
- A result that depends on a single source, incomplete assessment ballots or a changed comparison population cannot support expansion. A multi-source average cannot establish that a result holds on every task.
