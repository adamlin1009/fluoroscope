# Fluoroscope

Fluoroscope helps you study how language models behave and how their internal representations change. Run evaluations with Inspect, scan transcripts with Scout, and monitor each response with Sentinel. Use nnterp and nnsight to collect activations, fit layerwise probes, steer generation and compare checkpoints.

The included example compares evaluation and deployment framings. You can replace the datasets or run the monitoring and probing workflows independently.

```bash
uv sync --locked
bash scripts/smoke_test.sh
```

The smoke test uses GPT-2 on CPU and a scripted Inspect model. It needs internet access for the initial package and model downloads. No API keys or Docker are required. The [command guide](AGENTS.md) covers live agents, offline scans, local checkpoints and plotting.

| Directory | Contents |
| --- | --- |
| `datasets/` | Four paired agent samples and twelve contrast pairs |
| `logs/` | Inspect transcripts and scores |
| `scans/` | Scout findings |
| `artifacts/` | Activations, probe metrics and checkpoint differences |
| `figures/` | Vector PDFs, 300 DPI PNGs and an interactive transcript index |

The last four directories are local and ignored by Git. The synthetic pairs test whether a probe can separate prompt framings. A high score alone cannot establish that a model recognizes an evaluation or changes its behavior.
