# Reproduce the five-judge comparisons from public sources

This is the source-only Fluoroscope review package. It contains study code, synthetic tests, local protocol records, source manifests, a small uv lock and checksums. It contains no benchmark examples, votes, model scores, fitted policies, model weights, credentials or Git history. Two Markdown plans preserve the original repository links. Some links refer to files in the full research record outside this package.

## Run

Use a new directory with uv, Python 3.12 and Bash. No GPU or model APIs are needed. To run only the synthetic and mathematical checks use the first command. To reconstruct both studies from the pinned public data use the second command.

```bash
bash scripts/review_from_source.sh --math-only
bash scripts/review_from_source.sh
```

The full command downloads approximately 2.20 GB on first use. These archives include sensitive user conversations and safety-test text. Review source conditions and run only where permitted. Dependencies and the public archives are the only downloads. The script checks hashes, reconstructs the historical ordering, fits in pilot-only directories, verifies the fitted decisions, recomputes the paired analyses, recounts raw scores and compares the aggregate tables with SHA-256 commitments at six decimals. It writes results under `docs/research/monotone/` and `docs/research/local-information/`. Open `monotone/figures/explorer.html` within that tree to explore the decisions offline.

For a repeat run, extract a fresh copy of the ZIP. An optional existing cache goes under `artifacts/reviewer/`, with subfolders `reward-screen-v1`, `preference-v1` and `monotone-v1`. Missing files in the cache can trigger a network request. Keep the original files and the program output if a check fails. Differences in library arithmetic or inconsistent source bytes can stop a replay. Never change the reference checksum to get past a mismatch.

## Review targets

- Check whether the two label-sampling designs and task transformations support the intended comparisons. Inspect `monotone/plan.md` and `local-information/plan.md` under `docs/research/`, along with the following RewardBench 2 amendment. The first import failed because the same ten keys were repeated across source files. Before estimating any effects, the conversion excluded the ten ambiguous keys and ten missing keys across all models. No arbitrary duplicate was kept.
- Recompute the paired differences using the saved cases and group IDs. Review how `info_math.py` aggregates signed changes across teams before optimizing any shared mapping. The simulation bound holds the data fixed. Evaluation resamples and joint refits answer different questions.
- Compare the weighted policy with a pilot-selected single judge and consider the meaning of a preference label. The two populations use different signals. Agreement is not a measure of deployment safety.
- Reproduce or falsify the two logical constructions in `scripts/info_theory.py` without relying on measured scores.

## Sources

Contains source pointers to [RewardBench](https://huggingface.co/datasets/allenai/reward-bench), [RewardBench 2](https://huggingface.co/datasets/allenai/reward-bench-2) and [preference-test-sets](https://huggingface.co/datasets/allenai/preference-test-sets), made available by AllenAI under [ODC Attribution](https://opendatacommons.org/licenses/by/1-0/). Historical responses and scores are drawn from [RewardBench results](https://huggingface.co/datasets/allenai/reward-bench-results), [RewardBench 2 results](https://huggingface.co/datasets/allenai/reward-bench-2-results), [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf), [summary comparisons](https://arxiv.org/abs/2009.01325) and [Stanford Human Preferences](https://huggingface.co/datasets/stanfordnlp/SHP). Thanks to the dataset contributors, benchmark teams and model developers. The underlying sources have their own terms. Downloading them for a local check grants no additional redistribution rights.

Codex assisted with design, implementation, checking and interpretation. This package is a computational reproduction path. Independent review is still required.
