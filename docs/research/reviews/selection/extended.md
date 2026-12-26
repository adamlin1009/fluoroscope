# Source-only verification including the tie analysis

This extended package rebuilds both original five-judge studies and the exploratory follow-up from the same source records. Start with an empty extraction. **Run one command** from the extracted `fluoroscope-review/` folder.

```bash
bash scripts/review_ties_from_source.sh
```

Use Python 3.12 with uv and Bash. The base procedure below explains the public sources, their terms and sensitive content. The first retrieval requires approximately 2.20 GB, plus environment and output storage. No model API keys or GPU are required. Use `bash scripts/review_from_source.sh --math-only` for tests and synthetic examples without retrieving the benchmark data.

The extended command begins with the full base procedure below. Run it in a fresh folder even if you have previously run the base procedure elsewhere. It then copies only pilot inputs for the new fits, verifies two exact decision hashes against `ties.json` before scoring, reruns the ballot-level cross-check with a second implementation and compares ten result tables after rounding decimal fields to six places. The checks cover raw refit summaries as well as aggregates. Files under `docs/research/judge-ties/` contain the regenerated tables and three PDF and PNG pairs. The baseline and extended checks both print progress. Results of the first two studies are displayed before the new checks. For an independent analysis, write down your plan before executing either script.

Read `docs/research/judge-ties/plan.md` for the exploratory comparison. The names of the review participants are not needed for the replay. One local discussion identifier is omitted from this copy. Research plans can link to records only available in the full repository. AI-assisted review and code verification do not count as external replication.

---
