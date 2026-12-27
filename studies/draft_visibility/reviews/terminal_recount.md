# DV1d · Independent check of the terminal word

I compared the delivered UTF-8 bytes in the sealed five-task release and independently counted the [DV1c paired assignments](../switch_plan.md). All 720 qualifying focal slot pairs had identical bytes through the space after the final verdict marker. The sole difference was the uppercase final word YES versus NO. No pair required ignoring punctuation, whitespace, markup or case.

## Support and movement

The 720 pairs used 909 distinct writer slots in 281 writer–question banks from 274 linked sources. They represented **3.160846% of weighted DV1c pairs**. I divided each bank's original valid split mass by its full DV1c assignment count before selecting byte matches. This keeps both the relative frequency of matches within a bank and the original task and writer weights.

| Event | Raw assignment count | Weighted percent |
|---|---:|---:|
| Panel followed the switch | 3,736 | 25.824524 |
| Panel opposed it | 330 | 2.355986 |
| Exactly one panel issued | 218 | 1.613328 |
| Other readers issued opposite votes | 7,586 | 52.739845 |
| Total | 14,286 | 100 |

The signed change was **+23.468538 percentage points** for the panel and +46.386746 for the focal reader. The assignment counts reuse the same sources and calls. These are descriptive point estimates.

## What the readers received

I mapped the anonymized reader slots back to the sealed deliveries, verified their natural votes against the scored table and rebuilt all 2,727 distinct focal first requests using the local pinned tokenizers. Every input token hash matched the archived call. Re-decoding the first output tokens and reapplying the delivery rules reproduced the records. The [reader interface](../../review_or_resample/engine/slot_wire.py) sends one anonymous draft with the source and fixed instructions. No writer name, assignment identifier or reference answer enters the message.

Each of the 720 prompt pairs per reader had common tokens on both sides of the changed span. Llama and Gemma each used one token for each word. Mistral used two for YES and one for NO, so the positions of later tokens shifted. The assertion that only one word changed applies to the **initial prompts**. Retry prompts depend on what the reader generated.

The calls used distinct seeds with sampling disabled and [temperature zero](../../review_or_resample/engine/exp_device.py). Across all five tasks, byte-identical deliveries to the same reader on the same question produced **zero discordances among 145,695 unordered slot pairs**, including 145,248 within writers and 447 across writers. Input hashes, first output token sequences, natural votes and recovered votes all agreed. This limits explanations based on ordinary repeat variation in these records. These pairs overlap and provide no independent trials of backend reliability.

## Could formatting or injected instructions explain the pattern?

- Of 909 focal slots, 545 underwent [newline restoration](../../drafts/formatting.py) and none used a writer retry. At least one newline was restored in 405 pairs. The other 315 pairs matched their original first outputs byte for byte except for the vote. Those 315 covered 100 linked sources and 43.805241% of matched weight. Their signed panel change was +22.406376 points, compared with +24.296520 for pairs involving newline restoration.
- Of 2,727 focal reader calls, 123 had layout fixes, 108 had retries and 27 remained unissued. I independently checked each parsed first vote against the reader's final output line in each matched bank. Counting all initially unparsed reader votes as deferrals, including the two fixed readers, gave +16.925511 points. Restricting that check further to untouched focal writer pairs gave +15.944607 points. Formatting affects the magnitude, but the positive direction persists without these repairs.
- The archived control-pattern check and a small screen for instruction and role markers found no matches in the focal advice or corresponding tasks. No focal delivery encoded a tokenizer special ID. These screens cannot rule out all semantic instructions. Any such text outside the final word was held fixed within each pair.

The strongest interpretation is a response to changing the terminal recommendation in these specific recorded prompts. Changing the word can also change agreement with the fixed reason, apparent credibility, token identity and token length. This comparison cannot separate those explanations, establish copying, or estimate the effect of removing advice. The naturally occurring matches cover a small selected part of the switch population.

## Reproduction

The [independent scalar script](terminal_recount.py) uses the closed release and local tokenizer files. From the project root run the following with the original Python 3.12 environment.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
artifacts/reviewer/expansion/venv/bin/python -m studies.draft_visibility.reviews.terminal_recount
```
