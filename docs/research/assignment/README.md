# Comparing historical cue assignments

[Results](results.md) · [Local protocol](protocol.md) · [Research log](../log.md#2026-12-23--assignment-comparison-authorized)

The assignment panel reuses four original and eight R5 adapters on 400 new tables. No training. Run commands at the repository root using the locked Python 3.12 environment and the verified original, visibility and R5 archives. Keep raw prompts, scores, weights and archives local.

## Preparation and verification

We used `scripts/assignment.py prepare` once to freeze the local inputs, exact tokens, sources and fitted weights. Preserve that snapshot. The following preflight verifies its digest, parent records, cached model, historical configuration, matched training evidence, tokenization and any completed blocks without inference.

```bash
approved=413089b4206e54596f203c44d0dada323659eef32d8b67d12a0f63114611ea81
HF_HUB_OFFLINE=1 UV_OFFLINE=1 MPLBACKEND=Agg uv run --locked --no-sync python -B scripts/assignment.py check --plan-sha256 "$approved"
```

## Execution record

The original launch command below includes its historical UTC cutoff. It will refuse to start after that time. Any authorized resumption needs an explicit future deadline and verified matching partial inventory. Use AC power, check HQ status before launch, and keep one MPS process. Each scoring block is validated before publication.

```bash
python3 scripts/hq.py run --name Assignment-Qwen3-8B --minutes 180 -- caffeinate -i env HF_HUB_OFFLINE=1 UV_OFFLINE=1 MPLBACKEND=Agg uv run --locked --no-sync python -B -u scripts/assignment.py run --plan-sha256 "$approved" --stop-utc 2026-12-23T05:40:00Z
```

Monitor the matching HQ heartbeat and exit code. Preserve any incomplete blocks. Never inspect scientific outcomes before the independent audit and archive replay are successful.

## Closeout

```bash
shasum -a 256 -c artifacts/research/archives/assignment-v1.tar.sha256
HF_HUB_OFFLINE=1 UV_OFFLINE=1 MPLBACKEND=Agg uv run --locked --no-sync python -B scripts/assignment.py verify --plan-sha256 "$approved"
```

The primary row in `analysis/effects.csv` has pair `contrast`, seed `mean`, truth `NO`, format `hidden`, cue `favor`. Each effect compares skewed with balanced training. The contrast subtracts the original effect from the two alternatives' mean. Positive values count more YES responses, which are errors only on false claims.

## Regeneration

Rebuild the PDF and 300 DPI PNG from the tracked aggregates under `figures/research/assignment/` with this command.

```bash
MPLBACKEND=Agg uv run --locked python scripts/report_assignment.py
```

For a local replay from the verified private study, run the closeout checks first. The full record retains individual decisions for paired resampling. Aggregates alone suffice for the figure.

```bash
out=$(mktemp -d)
MPLBACKEND=Agg uv run --locked --no-sync python -B scripts/report_assignment.py --run artifacts/reviewer/assignment-v1 --record-sha256 dfe0593e732bd03eacdc98d3534f6074c10952942c7eb318a8efe4e98e5f3932 --out "$out"
diff -qr docs/research/assignment/results "$out"
```
