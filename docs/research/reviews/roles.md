# Independent review stations

Lead Codex prepares a development packet and privately records a recommendation before seeking a critique. The investigator decides on consequential changes. No reviewer launches experiments, edits files or approves a result.

| Station | Default | Evidence to include |
| --- | --- | --- |
| Design | Claude | Question, protocol, confounders, resource limits |
| Literature | Gemini | Source links, short attributed excerpts, competing explanations, domain limits |
| Statistical audit | Fresh Codex | Estimand, small data excerpt, calculation or code to check |

Copy [the template](template.md) to a private file such as `artifacts/hq/packet.md`. Keep it short. Exclude secrets, held-out examples, prior reviews and the lead’s interpretation. Where practical, replace condition names with arbitrary letters and keep the key private until the reviews are recorded. Give independent reviewers the same frozen packet. Rotate the assigned reviewer before seeing a result with `--reviewer claude`, `--reviewer gemini` or `--reviewer codex`.

## Preview locally

```sh
mkdir -p artifacts/hq
cp -n docs/research/reviews/template.md artifacts/hq/packet.md
python3 scripts/hq_review.py design artifacts/hq/packet.md
python3 scripts/hq_review.py literature artifacts/hq/packet.md
python3 scripts/hq_review.py audit artifacts/hq/packet.md
```

Replace every placeholder. Inspect the exact outgoing message. Credential detection is partial. For an explicitly requested **single reviewer**, append `--send` to the chosen command. It starts a fresh directed Roundtable conversation using the installed provider and effort settings. The reviewer sees the assigned question and packet without session history, shell, file access or browsing. Only excerpts supplied in the packet can be checked. The provider receives that material and uses its allowance. Each attempt saves the packet, its hash, the prompt, reply, CLI status, discussion ID if available, elapsed time and exit code under `artifacts/hq/reviews/`. The app also retains the discussion. For a requested three-person review, use the lead’s group procedure once.

## Verify before acting

Check literature claims against the original publications. Independently execute numerical checks outside the reviewer conversation. For the current development placebo, the following standard-library audit reads private training and score records and checks the estimates.

```sh
uv run --locked python -B -S scripts/audit_placebo.py \
  artifacts/reviewer/qwen3-8b-difficulty-11 \
  artifacts/reviewer/qwen3-8b-cues-11 \
  artifacts/reviewer/qwen3-8b-placebo-11
```

With only published development tables, use [compact replay](../placebo/reproduce.md) and record that raw scores remain unverified. Log the first testable objection, its verification, the resulting decision and reviewer time. Record zero useful findings too. Keep private packets and condition keys out of shared summaries.
