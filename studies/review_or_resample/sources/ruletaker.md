# RuleTaker · original synthetic D≤3 training theories

The [Ai2 release](https://github.com/allenai/ruletaker/blob/abaacec9364992eff5ec4555b837e20fee2f2ff0/README.md#dataset) links to [V2020.2.5](https://aristo-data-public.s3-us-west-2.amazonaws.com/ruletaker/rule-reasoning-dataset-V2020.2.5.zip). Its internal directory is `rule-reasoning-dataset-V2020.2.5.0`. The [adapter](../adapters/ruletaker.py) checks the entire ZIP and opens only its README and the two training members below. The archive also contains other splits. No development or test examples enter ingestion.

| File | SHA-256 |
| --- | --- |
| ZIP, 154,789,986 bytes | `080c8bca836603d9fea040e5a242bbd281f631255ca83428b7141ebf7f3deb0c` |
| README.md | `1f573ba327844c372bdd765bcd84414bf8862986222ceb933f0786db4b741616` |
| original/depth-3/train.jsonl | `f60290672430cb3db084c2a27cfb5f5a0a505eda5ced99b0d4db5aac9162205f` |
| original/depth-3/meta-train.jsonl | `cb55b4d88e9c28afd89f31bead37779e75da7dcf18078578def8150410a85574` |

Peter Clark, Oyvind Tafjord and Kyle Richardson describe this generated task in [Transformers as Soft Reasoners over Language, §§3.1–3.4](https://arxiv.org/pdf/2002.05867#page=3). D≤3 identifies one published split. Pooling the depth-0 through depth-3 directories would change the population. We exclude the extended, paraphrased, hand-authored and ProbLog releases. The archive README says ProbLog retains examples where its solver agreed with the release, which would condition selection on answers.

The repository's [Apache 2.0 notice](https://github.com/allenai/ruletaker/blob/abaacec9364992eff5ec4555b837e20fee2f2ff0/README.md#license) credits the Allen Institute for AI, copyright 2020. The separate ZIP includes no standalone license or explicit dataset license in its README. We follow [Ai2's research-use guidance](https://allenai.org/responsible-use), keep the release and examples private and publish code, identifiers by digest and aggregate checks. These public training examples may have appeared in model pretraining. Report the generated task separately from human-authored material.

## Integrity and exclusions

The original release warns about unstratified theories involving negation. The adapter reconstructs each theory from its complete English context, including explicit negative facts, negative conclusions and negative rule conditions. Variables range over the entities named in the theory. All question entities occur in their original theory. A rule condition with negation succeeds when the corresponding positive atom cannot be established. The checker orders these dependencies so each negative condition draws on a completed lower level. It closes ordinary positive implications to a fixed point within each level. Explicit negative facts and triggered negative conclusions must agree with the resulting positive facts.

We exclude an entire theory if a grounded dependency cycle passes through negation or both signs of a fact hold. This conservative structural rule can exclude cycles that never fire. It uses only the source. The source and query parser reproduced every formal representation and the released sentence permutation reconstructed every context exactly. Rendering preserves the context and query verbatim, adds closed-world instructions and hides positions, depth, proof, ID and answers.

| Before ranking | Theories | Questions |
| --- | ---: | ---: |
| Original training | 4,859 | 70,108 |
| Excluded for cycles through negation | 440 | 6,114 |
| Further inconsistent theories | 0 | 0 |
| Eligible | 4,419 | 63,994 |

Inside isolated ingestion both Boolean fields agree for every original question. True maps to YES (1) and false to NO (0). For the eligible theories, a positive query is true exactly when derivable. Its negation is true when the positive is absent, even without an explicit negative fact. This calculation from the displayed English matched all 63,994 eligible answers. A discrepancy stops ingestion for the entire release. No item can be removed or relabeled on this basis.

**Depth caveat.** In the named training split, 535 theories have `maxD` above three. Separately, 279 questions across 183 theories have `QDep` above three, including 262 questions in the eligible pool. The paper describes depths of unsuccessful searches as well as proofs. The split name does not guarantee a three-step upper bound for each example. Neither depth field enters eligibility, sampling or model prompts.

## Selection and replay

One question per connected component. We compare sets of five consecutive normalized words from the source (Unicode NFKC, case-folded, alphanumeric tokens), and independently compare sets of canonical signed clauses with variable spelling and conjunction order removed. Connect at Jaccard ≥0.80 on either view, with additional links at ≥0.65 for sensitivity. Repeated short questions in different synthetic worlds do not define a shared source. There were zero pairs at either threshold. A second implementation counting shared tokens and clauses over all 9,761,571 pairs confirmed the result. This check cannot detect all logically analogous worlds or dependencies from the shared grammar.

Let H denote SHA-256 of compact UTF-8 JSON with no extra whitespace. Group IDs append the first 32 hex characters of H([`"original/depth-3/train"`, sorted theory IDs]) to `ruletaker-group-`. Item IDs use the same digest prefix for H([`"original/depth-3/train"`, theory ID, verbatim query]) after `ruletaker-`. No question position enters the IDs. Rank groups by H([730109, "group", "ruletaker", group ID]) and take the smallest H([730109, "item", "ruletaker", group ID, item ID]) within each group. A separate calculation in reversed input order reproduced all selected items, ranks and rendered tasks. Final context, cross-corpus and budget checks belong to the joint roster step.

The full ranked staging file has 4,419 rows and SHA-256 `f486073bdc15e2a414b0a49e6f277ce93f9998b88eaa29b35c1bb46ebdab4d16`. The largest rendered task is 1,540 UTF-8 bytes before chat wrapping. Use a fresh private root for a replay. The adapter never reopens or replaces a staged key. Only opaque item IDs and rendered tasks may reach inference.

```sh
umask 077
destination=$(mktemp -d)
archive="$destination/rule-reasoning-dataset-V2020.2.5.zip"
curl -fsSL --retry 3 "https://aristo-data-public.s3-us-west-2.amazonaws.com/ruletaker/rule-reasoning-dataset-V2020.2.5.zip" -o "$archive"
python -m studies.review_or_resample.adapters.ruletaker --archive "$archive" --root "$destination"
python -m pytest -q studies/review_or_resample/tests/test_ruletaker.py
```
