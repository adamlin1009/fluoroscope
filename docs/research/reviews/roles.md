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
python3 scripts/hq_review.py literature artifacts/hq/packet.md --reviewer Neon
python3 scripts/hq_review.py design artifacts/hq/packet.md --reviewers Codex,Claude,Gemini,Neon
```

Replace every placeholder. Inspect the outgoing message and check the recipients with `roundtable reviewers`. The last two examples require Roundtable 1.6 and a configured Neon profile. The first three direct a question to one built-in speaker. Custom names and explicit lists use a fresh review-only round. Each selected profile receives a separate request. The saved panel stays unchanged.

Credential detection is partial. Use `--send` after checking the outgoing summary and recipients for an authorized research review. Reviewers receive the question and packet without session history or access to the project files. Only excerpts supplied in the packet can be checked. Each provider receives that material and uses its allowance. Each attempt saves the packet, its hash, the prompt, recipients, reply, CLI status, discussion ID if available, elapsed time and exit code under `artifacts/hq/reviews/`. The app also retains the discussion. Use one of these commands or the [lead’s procedure](README.md) once per review.

## Verify before acting

Check literature claims against the original publications. Independently execute numerical checks outside the reviewer conversation. For the current development placebo, the following standard-library audit reads private training and score records and checks the estimates.

```sh
uv run --locked python -B -S scripts/audit_placebo.py \
  artifacts/reviewer/qwen3-8b-difficulty-11 \
  artifacts/reviewer/qwen3-8b-cues-11 \
  artifacts/reviewer/qwen3-8b-placebo-11
```

With only published development tables, use [compact replay](../placebo/reproduce.md) and record that raw scores remain unverified. Log the first testable objection, its verification, the resulting decision and reviewer time. Record zero useful findings too. Keep private packets and condition keys out of shared summaries.
