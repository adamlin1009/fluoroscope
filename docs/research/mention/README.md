# Reproducing the method mention comparison

[Results](results.md) · [Local protocol](protocol.md) · [Research log](../log.md#2026-12-23--mention-comparison-plan) · [Parent comparison](../assignment/results.md)

## Public replay

Each row in [tables.csv](results/tables.csv) is a false claim. The four cue columns for each initialization and outcome give the skewed minus balanced change averaged over the three assignments. The vote columns use rates. Multiply by 100 for percentage points. The score columns use log P(YES) minus log P(NO) in nats. Use Python 3.12 from the repository root.

```bash
d=docs/research/mention/results
python3 scripts/replay_mention.py "$d/tables.csv" "$d/effects.csv"
MPLBACKEND=Agg uv run --locked python scripts/report_mention.py
```

The first command uses only the standard library. It reconstructs the pooled point estimates and paired intervals by seed and overall on both scales. The second checks the report tables and regenerates the PDF and 300 DPI PNG under `figures/research/mention/`. The table differences alone cannot validate individual model predictions.

## Historical execution

The original local runner used the locked environment and verified private parent studies. Preserve the existing `artifacts/reviewer/mention-v1` directory and archive. Preparation refuses to overwrite a study. The compute deadline is deliberately fixed at 05:20 UTC on December 23, 2026. The run command is a historical record and will refuse to run after the deadline.

```bash
export HF_HUB_OFFLINE=1 UV_OFFLINE=1 MPLBACKEND=Agg
uv run --locked --no-sync python -B scripts/mention.py prepare
pin=6ebd5cdc5525bcb910b783645d21628af3e18961d799130be3a120cc3e737315
uv run --locked --no-sync python -B scripts/mention.py check --plan-sha256 "$pin"
python3 scripts/hq.py run --name Mention-Qwen3-8B --minutes 85 -- caffeinate -i env HF_HUB_OFFLINE=1 UV_OFFLINE=1 MPLBACKEND=Agg uv run --locked --no-sync python -B -u scripts/mention.py run --plan-sha256 6ebd5cdc5525bcb910b783645d21628af3e18961d799130be3a120cc3e737315
```

The first attempt stopped during block eight after a loss of AC power. After rechecking the seven complete blocks we repeated the same run command with a 45-minute runner budget in place of 85 minutes. The study digest and compute cutoff were unchanged.

## Private audit and export

With the original records and model cache available, verify the archive, repeat the full paired analysis, and export into a new directory. No additional inference is needed.

```bash
shasum -a 256 -c artifacts/research/archives/mention-v1.tar.sha256
uv run --locked --no-sync python -B scripts/mention.py verify --plan-sha256 "$pin"
record=$(python3 -c 'import json; print(json.load(open("docs/research/mention/results/summary.json"))["record"])')
work=$(mktemp -d)
uv run --locked --no-sync python -B scripts/report_mention.py --run artifacts/reviewer/mention-v1 --record-sha256 "$record" --out "$work/replay"
diff -qr docs/research/mention/results "$work/replay"
```

## Checking the batch layout

This post hoc check uses the two verified private inventories. It reconstructs the [scorer’s left-padding widths](../../../src/fluoroscope/reviewer/model.py) from the ordered token files. The keys are unpadded length, earlier batch width and repeated batch width. Of 400 distinct repeated prompts, 388 changed from width 103 to 104 and 12 from 102 to 104. All had 102 tokens. Every mention had 104 tokens. The same layouts were used for each fit. The check describes a change in execution context without identifying the cause of score drift.

```bash
python3 - <<'PY'
import hashlib
import json
from collections import Counter
from pathlib import Path

def layout(name):
    root = Path("artifacts/reviewer") / (name + "-v1")
    manifest = json.loads((Path("docs/research") / name / "results/summary.json").read_text())
    raw = (root / "record.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest["record"]
    def checked(path):
        data = (root / path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == json.loads(raw)["sha256"][path]
        return data
    batch = json.loads(checked("plan.json"))["parent_plan"]["batch_size"]
    rows = [json.loads(line) for line in checked("inputs/hidden.jsonl").splitlines()]
    ids = [json.loads(line) for line in checked("inputs/hidden.ids.jsonl").splitlines()[1:]]
    assert len(rows) == len(ids)
    result = {}
    for i in range(0, len(ids), batch):
        width = max(map(len, ids[i:i+batch]))
        for j in range(i, i+batch):
            result[rows[j]["request_id"]] = (ids[j], width)
    return result

old, new = map(layout, ("assignment", "mention"))
keys = old.keys() & new.keys()
assert len(keys) == 400 and all(old[k][0] == new[k][0] for k in keys)
print(Counter((len(new[k][0]), old[k][1], new[k][1]) for k in keys))
print(Counter((len(tokens), width) for tokens, width in new.values()))
PY
```
