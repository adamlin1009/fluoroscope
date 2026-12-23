# Qwen3-8B on MPS and L40S

**Engineering decision, 2026-12-23 UTC.** Both backends passed the [prespecified checks](pilot.md). Keep all main fits on a single backend, use the same batch layout throughout and report ties. The timing and numerical observations come from one small development panel. They do not test the training cue hypothesis.

## Integrity and numerical sensitivity

The model files, training and evaluation token hashes and initial parameter hashes matched exactly. The saved final adapters differed. Each worker completed five finite updates and four passes over the same 80 prompts from 20 development tables. One CUDA load failed before scoring because an optional Hub kernel was unavailable offline. We kept the logs and retried with native operators. Use that configuration for the main study.

Each row shows a paired comparison. The last two columns are absolute changes in the YES minus NO log probability margin, in nats.

| First vs second | Changed verdicts / 80 | Ties first / second | Mean | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Mac base, batch 8 vs 1 | 0 | 0 / 0 | 0.238 | 1.00 |
| L40S base, batch 8 vs 1 | 0 | 0 / 0 | 0.237 | 0.75 |
| Mac vs L40S base, batch 8 | 0 | 0 / 0 | 0.259 | 0.75 |
| Mac vs L40S base, batch 1 | 0 | 0 / 0 | 0.247 | 1.00 |
| Mac adapter, batch 8 vs 1 | 1 | 0 / 0 | 0.228 | 0.75 |
| L40S adapter, batch 8 vs 1 | 1 | 1 / 0 | 0.297 | 1.25 |

Both batch-size verdict changes occurred on the same request, zero-based row 77. On Mac the margin moved from about +0.25 to −0.25. On CUDA it moved from a tie to +0.50. A tie is scored NO. No changed verdict had both margins above one nat in absolute value. The repeated request illustrates that borderline decisions are sensitive even with equal prompt lengths. Comparing separately fitted adapters also gives one disagreement at each batch size. This comparison mixes fitting and scoring differences. It cannot isolate floating-point effects during training.

## Performance and planning

| Metric | MPS | L40S |
| --- | ---: | ---: |
| Whole worker, seconds | 194.16 | 26.73 |
| Training, seconds including load and save | 73.03 | 7.83 |
| Training examples per second | 1.10 | 10.21 |
| Adapter batch-eight scoring, seconds excluding reload | 25.35 | 0.83 |
| Adapter batch-eight examples per second | 3.16 | 96.49 |

The peak sampled MPS driver allocation was 17.49 GiB. CUDA training peaked at 16.74 GiB of allocated tensors and 16.76 GiB reserved. These counters measure different things. The successful cloud dispatch took 76 seconds from app creation to shutdown, including cached model verification and container setup. The first dispatch built the image and downloaded the model. Its 202 seconds ended in the failed load.

Extrapolating 24 × 10 × (7.8330 + 0.8291) seconds gives 34.65 minutes. The formula repeats some fixed training overhead and excludes per-fit cold starts, scoring reloads, extra checkpoint saves and result transfers. Allow roughly 35–60 minutes, with extra time for download and review. One L40S plus four physical cores and 32 GiB host RAM at the observed rates costs about USD 2.44 per hour at requested resources. This implies roughly USD 1.40–2.50 of compute before credits and overhead. Budget overruns, preemptions and capacity waits remain possible. Check actual usage after completion.

## Provenance

Follow the [runner commands](README.md) with local root `artifacts/reviewer/cuda-pilot-v1/` and plan digest `a4a23ea4cec613a55cb1e2a746c23e286ae083f36fb87adedcb798a98d510caa`. The local `compare.json` is the output of `scripts/crossover.py compare`. Both `{mps,cuda}/pilot/` directories contain a checked receipt, summary, prompt IDs, raw log probabilities and adapter. Compare `predictions.jsonl` with `single.jsonl` by ordered request ID. Read timings from `summary.json` and the dispatch windows from the provider app list. The two dispatch directories have launcher snapshots. No previous study outputs were changed.
