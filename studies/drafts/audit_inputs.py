"""Check every provisionally assigned source, without reference access or generation."""

from common import BASE, HERE, MODELS, digest, json_read, put, records, sha
from prompts import CHAT, LIMIT, MAX_BYTES, MAX_NEW, WIRE_BYTES, content, fits, render, size


def audit():
    assigned = json_read(HERE / "intake.json")["splits"]
    groups = set()
    ids = set()
    tasks = []
    for k, info in assigned.items():
        f = BASE / "inputs" / k
        roster = HERE / "rosters" / k
        assert digest(f) == info["inputs_sha256"] and digest(roster) == info["roster_sha256"]
        for row, rec in zip(records(f), records(roster), strict=True):
            assert set(row) == {"id", "group", "uri", "task", "task_sha256"}
            assert set(rec) == {"id", "group", "task_sha256"}
            assert row["id"] not in ids and row["group"] not in groups
            assert (
                all(row[z] == v for z, v in rec.items()) and sha(row["task"]) == rec["task_sha256"]
            )
            assert fits(row["task"])
            ids.add(row["id"])
            groups.add(row["group"])
            tasks.append(row["task"])
    assert len(set(tasks)) == len(ids) == len(groups)
    return tasks


def tokens():
    from mlx_lm.utils import load_tokenizer

    tasks = audit()
    out = {"disjoint": len(tasks)}
    for name in MODELS:
        path = BASE / "models" / name
        config = json_read(path / "config.json")
        tok = load_tokenizer(path, eos_token_ids=config["eos_token_id"])
        controls = dict(CHAT, tokenize=False)
        marker = "XFORFLUOROSCOPETESTINGX"
        shell = tok.apply_chat_template([{"role": "user", "content": marker}], **controls)
        before, after = shell.split(marker)
        assert size(before + after) + 32 <= 512
        if name == "qwen":
            assert "<think>\n\n</think>" in after
        if name == "llama":
            assert "26 Dec 2026" in before
        msgs = [
            content(s, writer=True) if name == "qwen" else content(s, advice=("",) * 3)
            for s in tasks
        ]
        reserved = 0 if name == "qwen" else 3 * MAX_BYTES
        worst = max(size(before + m + after) + reserved + MAX_NEW + 32 for m in msgs)
        limit = min(LIMIT, config["max_position_embeddings"])
        assert worst <= limit
        encoded = 0
        for start in range(0, len(msgs), 128):
            block = msgs[start : start + 128]
            ids = tok._tokenizer.backend_tokenizer.encode_batch(
                [before + m + after for m in block], add_special_tokens=False
            )
            assert render(tok, block[0]) == ids[0].ids
            encoded = max(encoded, max(len(x.ids) for x in ids))
        assert encoded + reserved + MAX_NEW < limit
        if name == "gemma":
            assert encoded + 3 * WIRE_BYTES + MAX_NEW + 32 <= 4096
        out[name] = {
            "limit": limit,
            "wrapper": before + marker + after,
            "max_static_tokens": encoded,
            "reserve_for_drafts": reserved,
            "max_new": MAX_NEW,
            "conservative_bound": worst,
        }
        print(name, encoded, worst, limit, flush=True)
    put(HERE / "context.json", out)


if __name__ == "__main__":
    tokens()
