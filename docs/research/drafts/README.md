# Replaying the action verification pilot

[Plan and decision rules](plan.md) · [Results](results.md) · [Trial manifest](observations/plan.json) · [Worker receipt](observations/gpu/complete.json) · [Environment and timing](observations/gpu/summary.json)

## Replay scores

From the root using the locked Python 3.12 environment, with no model or cloud access, run

```bash
out=$(mktemp -d)
uv run --locked python scripts/replay_drafts.py "$out"
diff -r docs/research/drafts/results "$out"
uv run --locked pytest -q tests/test_audit_drafts.py tests/test_draft_analysis.py tests/test_replay_drafts.py
```

The [replay](../../../scripts/replay_drafts.py) verifies the locally pinned plan and [receipt digest](receipt.sha256). It regenerates all prompts, checks the recorded input digests, runs the independent literal [state replay](../../../scripts/audit_drafts.py), validates raw log probabilities, reconstructs the paired tables and applies the pilot decision. To inspect the strings directly, run

```bash
PYTHONPATH=scripts uv run --locked python -c "from draft_inputs import generate; print(generate()['eval'][0]['prompt'])"
```

The four `predictions.jsonl` files under [gpu](observations/gpu) retain per-request identifiers, verdicts, YES and NO log probabilities and the most likely token. Regeneration relies on the Python 3.12 random number stream and the serialized dictionary order. Public replay can verify recorded arithmetic and consistency. It cannot authenticate the remote execution or substitute for a fresh replication.

## What is saved locally?

The local directory `artifacts/reviewer/drafts-v1` includes the training and evaluation texts and token IDs, the archived source, nine adapter snapshots, runner logs and billing records. Given this directory, append `--private` to the first Python invocation with a new output directory. This checks every checkpoint, input and source file against its recorded digest. Model weights, access tokens, provider identifiers and billing data are excluded from the public replay.

The plan and worker code were committed at `560afa7` before dispatch. The analysis was developed from synthetic fixtures during execution and committed at `477f4c2` before collecting predictions. To reconstruct the local plan independently, use a clean checkout of the worker revision with [the pinned model](../comparison/model.json) cached in Hugging Face. Run `HF_HUB_OFFLINE=1 uv run --locked python scripts/draft_trial.py`. The printed digest should match the public manifest. The [Modal launcher](../../../scripts/modal_drafts.py) expects existing model and result volumes and rejects an occupied result path. Reproduction on new hardware needs a distinct output namespace and its own recorded source and plan identity. Score replay never launches a GPU job.
