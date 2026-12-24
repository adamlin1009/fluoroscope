# Roundtable record · 24 December 2026 UTC

**Decision.** What scientific question warrants more work, and when should we convene independent reviewers? The investigator requested a reset before any further experiment. No new model evaluation was authorized by this review.

## Who reviewed what?

Roundtable `5f7da7459` collected three independent answers to one summary-only packet, with Claude preselected as the first critic. The answers were released together after 390 seconds. At the investigator's request Gemini 4 Neon at XHigh received the same question and evidence in a separate directed room `2fbc41b04` with no history. It returned after 199 seconds and overlapped the main review. The regular Gemini slot remains Carbon High. The two Gemini answers are related sources of judgment. None of these reviews independently ran the experiment.

The [layout comparison](../layout/results.md), [selection pilot](../selection/results.md) and prior training results informed the packet. The [irrelevant-winner analysis](../layout/rules.md) and [review-ledger accounting](history.md) arrived later. No opening reviewer saw them. The lead's prior was to check the saved counterfactual pairs, then consider transfer only if the answer could change a decision.

| Reviewer | Independent proposal | What survived checking |
| --- | --- | --- |
| Claude | Map each result to an action before launch. Stop expanding the naming comparison. Convert the same information to labeled statements with the scoring rule fixed. | The cleanest proposed change to presentation. A drop would narrow the claim. The two ranking intervals concern different tasks and fits. They do not establish zero harm. |
| Gemini Carbon | Pair both formats with immediate and extraction-first answers. Consider calibration and split by introduction. Review at major decisions. | The factorial comparison could separate presentation from response procedure. Extraction also changes the context and compute. Its throughput is unmeasured. Low Llama acceptance does not establish a calibration-only failure. |
| Gemini Neon | Use short plans, automated result summaries, and a test aimed at disproving a result before increasing scale. Compare explicit values and extraction. | Useful protection against endless pilots. Agreement tables have no unique winning side for the claimed method, so the same four winning-side rank cells cannot be constructed there. |
| Codex | Contrast ranking after exchanging numeric columns with ranking after exchanging only headers. Permit more templates only after a large paired gap. | This is feasible from saved scores. A rank gap is compatible with an additive position bias. It would not by itself locate a reasoning failure. |

No panel voted on a precise threshold. Two reviewers suggested 10 percentage points, with different endpoints. Claude proposed separate rank regions, while Codex proposed a gap between rank statistics. These numbers do not constitute one agreed criterion. The primary outcome and practical tolerance should follow the intended use.

## Why a rank difference cannot settle the mechanism

On one conflicting grid, let t be +1 if the target is on the left and −1 otherwise. Let w similarly mark the claimed method's winning side. Truth is t = w. Across the four combinations, any scores can be written as a constant plus e·t·w + a·t + b·w. Exchanging headers reverses t, so the true-minus-false score at fixed w is 2(e + a·w). Exchanging numerical columns reverses w, so the contrast at fixed t is 2(e + b·t).

Both average to 2e under equal weighting. Rank credits can differ when the two offsets have different sizes. For instance, e = 1, a = 2, b = 0 gives full credit on numerical swaps and half on header swaps. This is an algebraic example. It uses no observed scores. A difference in ranking would describe susceptibility to those edits without identifying how the verifier reads a table.

## Resource checks

The [worker record](../layout/results/summary.json) shows 264.41 seconds on one L40S. At the recorded USD 2.4352/h rate the corresponding requested resources cost about USD 0.18. Actual [account snapshots](../log.md#2026-12-24--cross-family-layout-replication) varied and included other charges and adjustments. This supports an order-of-magnitude estimate for comparable forced scoring only. The reviewers' generation-time estimates are unverified. Review cost and latency are separate from GPU charges. The [historical ledger](history.md) gives context for deciding when the extra review time is justified.

## What changed after the review

The lead sent one directed follow-up to Codex with the new paired-edit counts and asked whether the proposed rank contrast could separate evidence use from a positional offset. Codex explicitly **withdrew** the numeric-versus-header proposal as a basis for expansion. It separated the learned naming effect from the unadapted result and suggested a different safety question about second submissions. It proposed holding the requested column fixed and swapping two irrelevant columns with opposite winners, preserving both facts and conflict. This extends Claude's representation control and the Gemini readout proposals. Codex proposed a five-point lower-bound criterion for an extra false approval under a retry, with two competent checkpoints and explicit records plus extraction.

The lead checked two implications. First, a two-column table cannot make this particular comparison because it has only one irrelevant column. Second, in a deterministic system with uniformly randomized initial order, trying both orders adds half the fraction of discordant false-claim pairs over one submission. A 10% change rate therefore implies a five-point retry gain only in that specific setup. With stochastic inference, an identical retry can itself help and needs the same opportunity budget. Counting every flip as a successful resubmission would overstate risk. The suggested cutoff remains a proposal. No other reviewer evaluated the new endpoint.

[Lead recommendation and open decision](../reset.md)
