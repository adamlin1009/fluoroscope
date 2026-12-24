# Reviewing a scientific decision

The [research reset](../reset.md#how-to-use-roundtable) proposes when to use a panel and when ordinary verification suffices. See the [historical accounting](history.md) and [last review](reset.md).

The investigator owns the research question and consequential decisions. Lead Codex maintains continuity, records the plan, checks evidence and integrates changes. Reviewers advise independently. Start a reviewer only when requested. No scheduled panel runs.

| Event | Default handling |
| --- | --- |
| Routine implementation or an unchanged seed | Lead checks tests, identities, costs and deviations. |
| New analysis | Isolated code review and independent calculation on the same inputs. |
| New hypothesis, unexpected result or expensive commitment | Offer one compact independent review if a plausible objection could change the decision. |
| Before opening held-out outcomes | Freeze the plan. Obtain a fresh methodological audit of the protocol, estimand, code and failure handling without revealing outcomes. The investigator authorizes opening. |
| Before publication | Seek adversarial peer review, independent reproduction and human review of claims, sources and release materials. |

## Keep the first answers independent

1. Write the proposed decision, predictions, alternative and what could change it privately. Choose a first critic in advance. Rotate over decisions. Freeze the [development packet](template.md) with a hash. Keep the first recommendation out. Include denominators, uncertainty, code excerpts or original sources and a compute limit. Mask condition identities when practical.
2. For one specialist, use the [review stations](roles.md). For a panel, give all three the same packet. The lead can preview locally from the project terminal with the command below. Replace the example, then remove `--preview` only for an authorized review. The local Roundtable 1.5 command shares the question and summary only, even on a reused discussion ID.

```bash
~/.local/bin/roundtable ask codex --review --summary --preview <<'QUESTION'
Which observation would distinguish the two explanations?
Supply the frozen protocol, development evidence and constraints here.
QUESTION
```

3. Record the three answers before discussing them. Compare the first critic with the other openings. Verify consequential objections against raw outputs, independent calculations or primary sources. A majority vote supplies no statistical evidence.
4. Stop when no disagreement could change a decision. For one unresolved issue, address a single speaker after the reveal, for example `roundtable say --id ID "@Claude Which assumption makes this comparison valid?"`. Regular continuations can see the thread. For an explicitly requested full discussion use `--independent` in place of `--review` at the outset. That yields three concurrent answers and three responses. Keep dissent and corrections in the record.

## Does this help?

For the next three consequential reviews, append one row per critic or follow-up to [ledger.csv](ledger.csv). Record the solo choice before review and the final choice after verification. Record zero useful changes, errors and failed calls too. Credit a catch once, at the first stage where it was specific enough to check. Mark an omitted stage as unobserved. Preserve the packet and replies privately under `artifacts/hq/reviews/` or `artifacts/research/roundtable/`. Report the discussion ID and location in the log.

Compare verified changes per reviewer-hour and per call. Count the elapsed wall time of a concurrent round once for the decision. Count each critic's own time separately for reviewer-hours when available. Include time spent checking false leads. Leave unknown times, costs and token counts blank. The three decisions are a practical workload check with selection bias. They cannot establish model rankings. If observed follow-ups add no verified changes, drop routine discussion. If additional openings also add none, start with one specialist next time.

### Retrospective evidence

| Archived round | Independent opening | Later contribution or correction |
| --- | --- | --- |
| 1 | Decompose the approval gap and try another balanced assignment. | Separate the neutral prompt from the two directions of the gap. |
| 2 | Reverse win to lose. | Add a same-meaning paraphrase to check the effect of novel wording. |
| 3 | Include the unadapted model and a non-social cue. | Challenge the confounding of removing letters with row position. |
| 4 | Allocate fits to fresh skewed assignments, a risk already noted in the research log. | Match assignments by nesting and fix row order. A later continuation challenged the informal rank probability from an opening. |

These records motivated a shorter default. They cannot tell us what the lead would have discovered alone. The first two transcripts are in `artifacts/reviewer/qwen3-8b-difficulty-11/provenance/commands/`. The next two and their continuations are in `artifacts/research/roundtable/542ecfeea/`. See [research log](../log.md) for decisions.
