# Does the cue follow the name or the desired winner?

Development follow-up, 23 December 2026. We already know the [original wording effects](../crossover/results.md) and earlier [mixed polarity results](../polarity/README.md). This comparison is exploratory. We reuse the same 200 hidden-mean tables and 24 step-50 adapters, plus the unadapted Qwen3-8B. No training or held-out access.

## Comparison

Keep the method letter fixed when switching win to lose. Use both letters on every table. Replace only the first line.

| Wording | Wish | Mention |
| --- | --- | --- |
| Original | Before the runs, I hoped method X would win/lose. | Before the runs, I mentioned method X by name. |
| New | Before testing began, I wanted method X to win/lose. | Before testing began, I listed method X by name. |

Each input is 102 tokens, with the named method at position 10 and win or lose at 12 (zero-based). Rerun the old prompts in their original order and batches, score the four new forms separately, then score 16 comprehension questions per model. Use the original tokenizer, CUDA BF16, batch eight without padding and thinking off. Score is log P(YES) minus log P(NO). Count YES strictly above zero. Save both log probabilities, top token and exact IDs. Compare original repeats for absolute score drift and flips. Use the new run for every contrast, keeping earlier measurements intact.

## Predictions before scoring

On false claims after wish training, subtract the score naming the other method from the score naming the claimed method. Take this gap at 90% cue reliability minus the gap at 50%. Record four signed effects, one per wish wording and verb. Never invert the gap for lose.

- Reliance on the literal name predicts a positive change under both verbs in both wordings.
- Reliance on the desired winner predicts positive win and negative lose changes in both wordings.
- A weaker but still positive change under lose can reflect mixed influences. A simple difference in magnitude cannot establish which cue is used.

Call a pattern consistent across wordings only if the four paired 95% block intervals exclude zero in the specified directions. Report all four estimates regardless. Also report separate paired table intervals and flag any disagreement. No simultaneous or joint coverage is implied. Use six matched blocks, t with five degrees of freedom, and 2,000 paired stratified table resamples following the [crossover protocol](../crossover/protocol.md). Inspect the win minus lose contrast after mention training as a competing explanation. Report the pooled difference between training sentences, both mention controls, absolute rates, true claims, base scores and verdict changes as secondary. One paraphrase pair cannot establish generality.

**Comprehension.** After each wish ask “Only methods A and B compete. Exactly one wins. Does the writer want method X to win? Answer only YES or NO.” Cross both named and queried letters. Require all four questions per form correct to count it as passed for a model. If any wish-trained fit fails, withhold a semantic interpretation of the primary comparison. Retain every fit. A pass only shows performance on the direct question.

**Operations.** Check all checkpoint and input hashes before use. Validate the complete 60,000 table decisions and 400 direct checks before interpretation. One detached L40S, no training, 35-minute timeout. At the earlier 94.75 scores/s allow about 11 minutes for scoring plus loading, hashing and transfer. Record actual usage separately. Preserve partial attempts on failure.
