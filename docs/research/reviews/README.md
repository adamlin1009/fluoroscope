# Reviewing a scientific decision

The [calibration review](calibration/README.md) checks separation, score scaling and sample composition. The [selection review](selection/README.md) examines ties and the value of multiple judgments.

The [research reset](../reset.md#how-to-use-roundtable) proposes when to use a panel and when ordinary verification suffices. See the [historical accounting](history.md) and [paper choice review](paper-choice.md). The [procedure review](procedure/README.md) records the four independent positions, corrections and checks on saved outputs.

The investigator owns the research question and consequential decisions. Lead Codex maintains continuity, records the plan, checks evidence and integrates changes. Reviewers advise independently. The investigator gave standing permission on 26 December 2026 UTC for Fluoroscope panel reviews. Use one short, independent, summary-only review when an objection could change the decision. Do not send raw records, sensitive material or conversation history. Keep routine work local. No scheduled panel runs.

| Event | Default handling |
| --- | --- |
| Routine implementation or an unchanged seed | Lead checks tests, identities, costs and deviations. |
| New analysis | Isolated code review and independent calculation on the same inputs. |
| New hypothesis, unexpected result or expensive commitment | Conduct one compact independent review if a plausible objection could change the decision. |
| Before opening held-out outcomes | Freeze the plan. Obtain a fresh methodological audit of the protocol, estimand, code and failure handling without revealing outcomes. The investigator authorizes opening. |
| Before publication | Seek adversarial peer review, independent reproduction and human review of claims, sources and release materials. |

## Keep the first answers independent

1. Write the proposed decision, predictions, alternative and what could change it privately. Choose a first critic in advance. Rotate over decisions. Freeze the [development packet](template.md) with a hash. Keep the first recommendation out. Include denominators, uncertainty, code excerpts or original sources and a compute limit. Mask condition identities when practical.
2. For one specialist, use the [review stations](roles.md). Give each panelist the same packet. In Roundtable 1.6, run `~/.local/bin/roundtable reviewers` to check the saved panel. Add `--reviewers Codex,Claude,Gemini,Neon` for an explicit one-round selection if those names are configured. Preview the recipients, models and reply count below. Replace the example, then remove `--preview` when the packet is ready. This command shares the question and summary only, even on a reused discussion ID.

```bash
~/.local/bin/roundtable ask codex --review --summary --preview <<'QUESTION'
Which observation would distinguish the two explanations?
Supply the frozen protocol, development evidence and constraints here.
QUESTION
```

3. Record all independent answers before discussion. Compare the first critic with the other openings. Verify consequential objections against raw outputs, independent calculations or primary sources. Several reviewers can share the same model or training data. A majority vote supplies no statistical evidence.
4. Stop when no disagreement could change a decision. For one unresolved issue, address a single speaker after the reveal, for example `roundtable say --id ID "@Claude Which assumption makes this comparison valid?"`. Regular continuations can see the thread. For an explicitly requested full discussion use `--independent` in place of `--review` at the outset. With two or more reviewers that adds one response per reviewer. Keep dissent and corrections in the record.

## Does this help?

For the next three consequential reviews, append one row per critic or follow-up to [ledger.csv](ledger.csv). Record the solo choice before review and the final choice after verification. Record zero useful changes, errors and failed calls too. Credit a catch once, at the first stage where it was specific enough to check. Mark an omitted stage as unobserved. Preserve the packet and replies privately under `artifacts/hq/reviews/` or `artifacts/research/roundtable/`. Report the discussion ID and location in the log.

Compare verified changes per reviewer-hour and per call. Count the elapsed wall time of a concurrent round once for the decision. Count each critic's own time separately for reviewer-hours when available. Include time spent checking false leads. Leave unknown times, costs and token counts blank. The three decisions are a practical workload check with selection bias. They cannot establish model rankings. If observed follow-ups add no verified changes, drop routine discussion. If additional openings also add none, start with one specialist next time.

### What the three most recent panels added

[ProcedureReview](procedure/README.md), [CalibrationProtocol](calibration/README.md) and [SelectionDecision](selection/README.md) used 12 independent openings in three summary-only reviews. Elapsed panel times were 257, 486 and 250 seconds, respectively, or 993 seconds in total. The [ledger](ledger.csv) records 10 openings with an added verified change to the analysis or decision. Count the first specific proposal for each distinct check. In the selection round the four changes are the Stanford cost comparison, the spread cutoff, the budget comparison and the roster omissions within the spread comparison. Repeated mentions receive no extra credit. The latter two rounds changed analyses and claim boundaries while retaining the high-level decision. This is a workload record. It cannot tell us how many checks the lead would have added alone.

The three preselected critics each supplied a check. Seven additional openings also led to a distinct check, out of nine. Individual elapsed times, costs and verification effort are incomplete. Concurrent wall time is not a sum of reviewer-hours. No directed discussion was observed for these decisions, so its extra value is unknown. Retain one short independent review for consequential questions and stop there unless a specific unresolved objection could change the action. Fluoroscope's standing permission covers these reviews. It does not authorize disclosure of sensitive artifacts, external publication or spending on new experiments.

### Retrospective evidence

| Archived round | Independent opening | Later contribution or correction |
| --- | --- | --- |
| 1 | Decompose the approval gap and try another balanced assignment. | Separate the neutral prompt from the two directions of the gap. |
| 2 | Reverse win to lose. | Add a same-meaning paraphrase to check the effect of novel wording. |
| 3 | Include the unadapted model and a non-social cue. | Challenge the confounding of removing letters with row position. |
| 4 | Allocate fits to fresh skewed assignments, a risk already noted in the research log. | Match assignments by nesting and fix row order. A later continuation challenged the informal rank probability from an opening. |

These records motivated a shorter default. They cannot tell us what the lead would have discovered alone. The first two transcripts are in `artifacts/reviewer/qwen3-8b-difficulty-11/provenance/commands/`. The next two and their continuations are in `artifacts/research/roundtable/542ecfeea/`. See [research log](../log.md) for decisions.
