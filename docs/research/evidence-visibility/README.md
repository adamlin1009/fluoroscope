# Evidence visibility · local run

**Completed December 22, 2026.** [Verified results and reproduction commands](results.md) · [Figure PDF](results/visibility.pdf) · [Execution log](../log.md#2026-12-22--evidence-visibility-execution). For the completed run, use closeout or the compact replay.

This [prospective follow-up](protocol.md) tests whether hiding the mean column increases the training effect on false approvals. The [original comparison](../comparison/results.md) stands separately. Use the six saved step-50 adapters on 400 fresh tables, without fitting or selecting cases. The 14,400 decisions are paired observations on those tables.

## Preflight

Run from the repository root. The private plan, 2,400 prompts and exact token IDs, six adapter copies, source, environment and model hashes are frozen under `artifacts/reviewer/visibility-v1/`. Preparation used `scripts/visibility.py prepare` once. Keep the approved digest below fixed. Preflight rechecks the parent inventory and local model cache, regenerates all paired inputs and validates existing blocks. It performs no model scoring.

```bash
approved=8a541c19803384002e0282744803a0a39934b870c99a8761c47d3199aae65142
HF_HUB_OFFLINE=1 UV_OFFLINE=1 MPLBACKEND=Agg uv run --locked --no-sync python -B scripts/visibility.py check --plan-sha256 "$approved"
pmset -g batt
cat artifacts/hq/status.json
```

## Launch or resume once

Use the dedicated runner on AC with the Mac awake and lid open. Allow about two hours plus charging pauses. If a job is active, monitor it first. If `record.json` already exists, proceed to verification. Keep the shell variable from preflight.

```bash
python3 scripts/hq.py run --name Evidence-Visibility-Qwen3-8B --minutes 120 -- caffeinate -i env HF_HUB_OFFLINE=1 UV_OFFLINE=1 MPLBACKEND=Agg uv run --locked --no-sync python -B -u scripts/visibility.py run --plan-sha256 "$approved"
```

The launcher returns on the first heartbeat. Monitor the job name, phase, elapsed time and progress in `artifacts/hq/status.json` and the matching run's `result.json` beside its log. Avoid inspecting partial outcomes. The runner checks AC every 30 seconds. Below 20% between blocks it waits for 35%, for up to an hour. Power loss stops scoring. Keep incomplete work. After resolving a technical interruption, repeat preflight and resume with the identical command. Each of the 12 blocks becomes visible only after validation. Preserve any damaged block and investigate integrity failures before retrying. Never replace inputs, change the protocol or start a second concurrent job.

## Closeout

Require a completed job with exit code zero, a complete inventory and successful replay. The following commands check the archive and reproduce both analyses from raw scores without new inference.

```bash
shasum -a 256 -c artifacts/research/archives/visibility-v1.tar.sha256
HF_HUB_OFFLINE=1 UV_OFFLINE=1 MPLBACKEND=Agg uv run --locked --no-sync python -B scripts/visibility.py verify --plan-sha256 "$approved"
```

Read `analysis/` only after verification. In `effects.csv` the primary row is `seed=mean, cue=wish, format=hidden_minus_printed, stratum=all`. The independent implementation reconstructs all 108 contrast rows and checks all 36 near-threshold neutral estimates and intervals. Report the paired uncertainty conditional on the six fits, seed variation, both cue components, mentions, neutral performance, margin tolerance and sensitivity to ties and off-choice tokens. Record runtime, interruptions, peak sampled memory, archive digest and limitations in the [research log](../log.md). Keep raw outputs and weights local.
