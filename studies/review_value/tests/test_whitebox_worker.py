"""Synthetic checks only. No study files, private tokenizers or model downloads."""

import gzip
import json
import time
from functools import partial

import numpy as np
import pytest

from studies.review_value.whitebox import prepare as p
from studies.review_value.whitebox import worker as w


def small_rows():
    return [
        {"start": 3, "ids": [1, 2, 3, 4, 5, 6, 7, 8]},
        {"start": 3, "ids": [1, 2, 3, 4, 5, 9, 6, 8, 1, 9]},
        {"start": 3, "ids": [1, 2, 3, 3, 2, 1, 4, 5, 6]},
        {"start": 4, "ids": [2, 1, 5, 4, 7, 8, 9, 9, 1, 5]},
    ]


def test_payload_rejects_side_channels_and_drift():
    rows = small_rows()
    assert w.unpack(w.pack(rows)) == rows
    for data in (
        [dict(rows[0], label=1)],
        [dict(rows[0], id="unknown")],
        [dict(rows[0], start=4)],
        [dict(rows[0], ids=[2] * 7 + [True])],
        [dict(rows[0], ids=[2] * 7 + [w.VOCAB])],
        [],
        rows + rows,
    ):
        with pytest.raises(ValueError):
            w.pack(data)
    data = json.loads(gzip.decompress(w.pack(rows)))
    for key, value in (("plan", "0"), ("worker", "0"), ("inputs", "0"), ("pilot", False)):
        with pytest.raises(ValueError):
            w.unpack(gzip.compress(w.encode(dict(data, **{key: value}))))


def test_dedup_and_whole_prompt_blocks(monkeypatch):
    data = small_rows()
    rows = p.organize(data + [data[0]] * 2)
    assert len(rows) == 4 and rows == p.organize(list(reversed(data)))
    first, pairs = w.indices(rows)
    assert len(first) == 2 and len(pairs) == 3
    monkeypatch.setattr(w, "MAX_TOKENS", 12)
    monkeypatch.setattr(w, "WAVES", 1)
    chunks = list(w.blocks(rows))
    assert sorted(len(chunk[0]) for chunk in chunks) == [1, 3]
    assert [r for chunk in chunks for batch in chunk for r in batch] == rows
    with pytest.raises(ValueError, match="prompt group"):
        w.pack(data[:1] + data[-1:] + data[1:2])


class Tokenizer:
    words = {
        1: "a",
        2: "b",
        3: "c",
        4: "d",
        5: "\nVERDICT",
        6: ".",
        7: " NO",
        8: " YES",
        9: "\n",
        w.NO: " NO",
        w.YES: " YES",
    }

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens is False
        return "".join(self.words[v] for v in ids)


def test_pre_answer_uses_original_token_boundaries_only():
    tok = Tokenizer()
    reason = [1, 2, 3, 4, 5]
    for vote in (0, 1):
        token = w.YES if vote else w.NO
        ids = reason + [token, 6]
        assert p.before_answer(tok, ids, tok.decode(ids, False), vote) == (reason, "eligible")
        ids = reason + [7 + vote]
        assert p.before_answer(tok, ids, tok.decode(ids, False), vote)[1] == "tokenization"
        ids = [1, 5, token]
        assert p.before_answer(tok, ids, tok.decode(ids, False), vote)[1] == "short"
        ids = reason + [token, 9] + reason + [token]
        assert p.before_answer(tok, ids, tok.decode(ids, False), vote)[1] == "marker"
    # A word in an earlier rationale must never select the answer site.
    ids = reason[:-1] + [w.YES, 9] + reason + [w.YES]
    assert p.before_answer(tok, ids, tok.decode(ids, False), 1)[0] == ids[:-1]


def fake_arrays(n, g, p, layers=4, width=16):
    arr = {
        name: np.zeros(shape, dtype=dtype)
        for name, (dtype, shape) in w.layout(n, g, p, layers, width).items()
    }
    arr["score"][:, 4] = 0.5
    return arr


def test_block_checksums_identity_and_earlier_positions():
    meta = w.identity("job", "env", 3, [small_rows()])
    arrays = fake_arrays(4, 2, 3)
    blob = w.archive(arrays, meta, 0.1)
    info, out = w.checked(blob, meta, 4, 16)
    assert info["content"] == w.checksum(out)
    with pytest.raises(ValueError, match="match"):
        w.checked(blob, dict(meta, index=4), 4, 16)
    arrays["distance"][0, 0, -1, :] = 0.01
    with pytest.raises(ValueError, match="Causal"):
        w.checked(w.archive(arrays, meta, 0.1), meta, 4, 16)
    arrays["distance"][:] = 0
    arrays["hidden"][2, 1, 1] = 0x7FC0
    with pytest.raises(ValueError, match="Nonfinite"):
        w.checked(w.archive(arrays, meta, 0.1), meta, 4, 16)


@pytest.fixture(scope="module")
def tiny_model():
    torch = pytest.importorskip("torch")
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(52)
        cfg = Qwen3Config(
            vocab_size=w.YES + 1,
            hidden_size=64,
            head_dim=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=4,
            intermediate_size=128,
            attn_implementation="sdpa",
        )
        return Qwen3ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()


def test_cpu_qwen3_causal_sites_and_independent_logits(tiny_model):
    import torch

    model = tiny_model
    rows = small_rows()
    with torch.inference_mode():
        fixture = w.fixture(model)
        assert fixture["causal"] and fixture["order"] and fixture["repeat"]
        a = w.snapshots(model, rows)
        assert a["hidden"].shape == (4, 2, 64)
        assert a["distance"].shape == (3, 4, 4, 2)
        for i, r in enumerate(rows):
            ids = torch.tensor([r["ids"]])
            full = model(input_ids=ids, use_cache=False, output_hidden_states=True)
            logits = full.logits[0, -1].double()
            expected = [
                logits[w.NO],
                logits[w.YES],
                logits.logsumexp(0),
                torch.distributions.Categorical(logits=logits).entropy(),
                torch.softmax(logits, dim=0).max(),
            ]
            np.testing.assert_allclose(a["score"][i], expected, rtol=0.012, atol=0.005)
            mid = full.hidden_states[2][0, -1].float().numpy()
            restored = (a["hidden"][i, 0].astype(np.uint32) << 16).view(np.float32)
            np.testing.assert_allclose(restored, mid, rtol=0.02, atol=0.001)
        # Transformers installs its own output-capture hooks lazily.
        assert not any(
            getattr(h, "__name__", "") == "capture" and getattr(h, "__module__", "") == w.__name__
            for layer in model.model.layers
            for h in layer._forward_hooks.values()
        )


def test_cpu_transport_matching_resume_and_damage(tiny_model, monkeypatch, tmp_path):
    monkeypatch.setattr(w, "checkpoint", lambda path: path)
    monkeypatch.setattr(w, "environment", lambda: {"synthetic": True})
    monkeypatch.setattr(w, "load", lambda path: tiny_model)
    monkeypatch.setattr(w, "checked", partial(w.checked, layers=4, width=64))
    monkeypatch.setattr(w, "WAVES", 1)
    monkeypatch.setattr(w, "MAX_TOKENS", 28)
    payload = w.pack(small_rows())
    commits = []

    def run():
        return w.run(payload, time.time() + 300, lambda: commits.append(True), tmp_path, tmp_path)

    note, blobs = run()
    assert note["complete"] and len(blobs) == 2 and len(commits) == 5
    assert note["totals"]["n"] == 4 and note["totals"]["p"] == 3
    monkeypatch.setattr(w, "load", lambda path: pytest.fail("Unnecessary reload"))
    resumed, again = run()
    assert resumed["blocks"] == note["blocks"] and blobs == again
    path = tmp_path / "whitebox" / w.sha(payload) / "block-001.npz"
    path.write_bytes(blobs[0])
    with pytest.raises(ValueError, match="block|Block"):
        run()
