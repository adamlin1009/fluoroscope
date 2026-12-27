"""Local entry points. Keep the prior frozen helper files byte-identical."""

import sys
from pathlib import Path
from functools import lru_cache

ENGINE = Path(__file__).resolve().parent
X = ENGINE.parent
ROOT = X.parents[1]
OLD = X.parent / "draft_eval"
PILOT = X.parent / "drafts"
V = X.parent / "review_value"
WORK = ROOT / "artifacts/reviewer/expansion"
R = WORK.parent / "review_value"
for d in (ROOT, PILOT, OLD, ENGINE):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from common import BASE, digest, json_read, put, sha, encode
from study import models as originals, must
from prompts import CHAT

W = ("qwen", "olmo")
BASE_PANEL = ("llama", "gemma", "mistral")
READERS = (*BASE_PANEL, "phi")
NAMES = (*W, *READERS)
PUBLISHED = ("tabfact", "boolq", "semtab", "scitail", "ruletaker")
ALL = PUBLISHED + ("stints",)
EXTRA = {
    "olmo": (
        "allenai/OLMo-2-1124-7B-Instruct",
        "470b1fba1ae01581f270116362ee4aa1b97f4c84",
        [100257],
    ),
    "phi": ("microsoft/phi-4", "2db69c1c3e91a05d2c64a3185acfbaf36f744e25", [100257, 100265]),
}
FIX = {
    "olmo": "cae8ad64cc2c0aa5ab0f209472e832df02f98d025533ee61e7f6ddacefe50405",
    "phi": "6576ed612c3a9509ad410de391a193871d8f98917d5754f6d59b924ed611d5ef",
}


def path_for(name):
    return (WORK / "tokenizers" if name in EXTRA else BASE / "models") / name


@lru_cache(maxsize=1)
def models():
    spec = originals()
    spec.update({name: json_read(X / "models" / f"{name}.json") for name in EXTRA})
    return spec


def tokenizer(name):
    from transformers import AutoTokenizer

    path = path_for(name)
    spec = models()[name]
    for f, v in spec["tokenizer"].items():
        must(digest(path / f) == v, "Changed tokenizer")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if name in EXTRA:
        from tokenizers import Tokenizer

        base = Tokenizer.from_file(str(path / "tokenizer.json"))
        msg = [{"role": "user", "content": "Fixture 1234567.\n\nCafé ± 4.0%."}]
        ids = tok.apply_chat_template(msg, **CHAT, return_dict=False)
        text = tok.apply_chat_template(msg, **{**CHAT, "tokenize": False})
        must(
            sha(encode(ids)) == FIX[name]
            and ids == base.encode(text, add_special_tokens=False).ids,
            "Reconstructed wrong tokenizer",
        )
    return tok


def public_specs():
    from urllib.request import urlopen
    import certifi
    import ssl
    import json
    import time
    from common import write_frozen

    for name, (repo, rev, stop) in EXTRA.items():

        def fetch(uri):
            ctx = ssl.create_default_context(cafile=certifi.where())
            for i in range(4):
                try:
                    with urlopen(uri, context=ctx, timeout=60) as reply:
                        return reply.read()
                except OSError:
                    if i == 3:
                        raise
                    time.sleep(2**i)

        info = json.loads(
            fetch(f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true")
        )
        must(info["sha"] == rev, "Revision drift")
        inputs = {}
        assets = {}
        for row in info["siblings"]:
            f = row["rfilename"]
            if "/" in f or not f.endswith((".safetensors", ".json", ".txt", ".jinja")):
                continue
            if f.endswith(".safetensors"):
                inputs[f] = row["lfs"]["sha256"]
                continue
            data = fetch(f"https://huggingface.co/{repo}/resolve/{rev}/{f}")
            must(len(data) == row["size"], "Size mismatch")
            inputs[f] = sha(data)
            if "lfs" in row:
                must(row["lfs"]["sha256"] == inputs[f], "Upstream hash")
            if f != "model.safetensors.index.json":
                write_frozen(path_for(name) / f, data.decode("utf-8"))
                assets[f] = inputs[f]
        must(
            sum(f.endswith(".safetensors") for f in inputs) == (6 if name == "phi" else 3),
            "Missing shards",
        )
        obj = dict(repo=repo, revision=rev, inputs=inputs, tokenizer=assets, stop=stop)
        put(X / "models" / f"{name}.json", obj)
        print(name, rev, info["cardData"]["license"], len(inputs), flush=True)
    for name in NAMES:
        tok = tokenizer(name)
        print(
            name,
            type(tok).__name__,
            len(tok),
            tok.eos_token_id,
            [(v, tok.encode(v, add_special_tokens=False)) for v in ("YES", "NO")],
        )


if __name__ == "__main__":
    public_specs()


def mounts():
    return (
        [ENGINE / k for k in ("slot_wire.py", "exp_device.py", "expand_jobs.py")]
        + [OLD / k for k in ("cuda_nucleus.py", "nucleus.py")]
        + [PILOT / k for k in ("common.py", "formatting.py", "prompts.py")]
    )


def deployed():
    return {f.name: digest(f) for f in mounts()}
