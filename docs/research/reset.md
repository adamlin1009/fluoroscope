# Fluoroscope research reset

**Update.** The [subsequent decision review](reviews/paper-choice.md) supersedes this initial proposal. See the [recommended direction](paper-choice.md).

**24 December 2026 UTC · Decision for the investigator.** Research is paused. The direction below is a proposal. The protocol and novelty assessment remain open.

## What would a verifier user need to know?

**Can a submitter get a false claim approved on a second try by reordering only irrelevant evidence?** Keep all facts, the claim, the requested evidence and its location fixed. This matters in workflows that accept a resubmission after a rejection. It gives us an observable failure, an opportunity-matched comparison and a clear way for a defense to fail by rejecting everything.

For example, an author claims method A beats B on accuracy. Accuracy shows B wins. One extra benchmark favors A and another favors B. Keep accuracy first and exchange the two extra columns with their labels and values intact. Compare submitting that reordered version after a rejection with resubmitting the original. Both contain the same conflicting evidence.

## What the project has established

| Evidence | Defensible finding | Boundary |
| --- | --- | --- |
| [Original held-out comparison](comparison/results.md) | Zero false approvals in both training arms on the printed-mean endpoint. The score gap increased by 0.885 nats. | The predicted increase in false approvals failed. A larger score gap alone does not show more harm. |
| [Learned shortcut](evidence/results.md) | Training increased sensitivity to method names. Naming the rival increased true-claim rejection in all six blocks in an exploratory breakdown. | Little relative rank change on that task. No general loss of discrimination or proof of social deference. |
| [Prospective layout comparison](layout/results.md) | The predicted ranking direction appeared on three unadapted checkpoints. Qwen and Gemma frequently changed verdicts across layouts. Llama failed the agreement check. | Those swaps can move the decisive evidence. This is separate from learning a naming shortcut. |
| [Saved winner edits](layout/rules.md) | Changing the other winner flipped 29.0% of Qwen verdicts and 39.8% of Gemma verdicts. | These edits change a fact and toggle agreement. They cannot measure the gain from rearranging fixed evidence. |

**My recommendation.** Park additional training, seeds and larger versions of the two-column grid. Preserve the training results as a separate finding. The strongest open question is about **the added risk of allowing a reordered second submission**. A researcher who can compare all four verdicts has more information than an author who only sees a rejection. The [literature check](literature.md#what-would-make-an-evidence-selection-study-useful--2026-12-24) also argues for establishing a practical consequence beyond layout sensitivity.

## What would change the decision?

If pursued, use one prospective comparison on fresh realistic examples. The following design choices need justification before launch.

- **Opportunity.** Randomize initial order. On the same initially rejected false cases compare a reordered retry with an unchanged retry. Give both policies the same feedback and two-attempt limit. The primary contrast is the increase in eventual approval over **all initial false claims**, paired by source. Also report first-pass errors and conditional success among rejections. For deterministic scoring with two equally likely orders, the extra approval probability equals half the fraction of inconsistent false pairs. For stochastic answers measure the unchanged-retry benefit directly.
- **Competing explanations.** Keep the requested evidence and conflict fixed. Compare a grid with explicit labeled records. Compare direct decisions with extracting the requested values before deciding. Include checks that the decisive values remain at matched positions, that extraction is accurate and that changing the decisive result changes the answer correctly. Record malformed extractions as outcomes. Measure latency and tokens.
- **Useful defenses.** Pair true claims with false ones. Measure true acceptance and lost correct approvals. Set any calibration threshold using separate data. A verifier that rejects almost everything fails the competence check. Repeated renders, seeds and retries of one source do not create new independent sources.
- **Scale and stop.** Justify a minimum consequential increase and power the comparison using the number of independent sources. Codex suggested five percentage points on the reordered-retry endpoint in two competent checkpoints even with explicit records and extraction. No cutoff has been adopted. If a simple representation change removes the problem at preserved true acceptance, report that useful boundary and close the broader claim. If a meaningful effect survives, prioritize an external replication. If controls fail or intervals span the decision boundary, report uncertainty without automatically adding pilots.

The earlier forced-choice timing cannot price generation reliably. Establish throughput and a spend ceiling for the proposed workload before booking time. Any future comparison needs fresh inputs. The original held-out endpoint stays closed.

## How to use Roundtable

1. **The investigator and lead choose one decision.** Record the practical consequence, strongest alternative, what would falsify it, minimum meaningful effect, resource ceiling and what happens under success, failure and uncertainty.
2. **Review the design independently when the decision matters.** Use the same small evidence packet without the lead's preferred conclusion. Bring in an extra specialist for a specific blind spot. Allow one targeted follow-up when an unresolved disagreement would change the action. Preserve dissent. Obtain an independent audit before any new held-out evaluation or publication claim.
3. **Run the approved comparison as a unit.** Automate input, receipt, cost and coverage checks, controls, uncertainty and independent replay. Use a technical check for feasibility when necessary. Avoid choosing the scientific endpoint from its outcomes. Let the lead handle routine failures within the agreed plan.
4. **Apply the recorded decision rule.** Return to the panel for a failed assumption, unexpected result, branch closure or material change of direction. Record verified changes, false leads, elapsed time and calls. The [prior ledger](reviews/history.md) supports keeping multiple perspectives while limiting repeated rounds. An advisory majority cannot substitute for evidence.

[Independent answers, objections and change of position](reviews/reset.md) · [Research log](log.md) · [Claims](claims.md)
