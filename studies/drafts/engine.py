"""One model in memory, one example at a time, local-only generation."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import platform
import time
from importlib.metadata import version
from os.path import commonprefix

import mlx.core as mx
import psutil
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import BatchKVCache, KVCache, make_prompt_cache
from mlx_lm.sample_utils import make_sampler

from common import BASE, HERE, digest, encode, json_read, now, sha
from formatting import delivery, restore_layout
from prompts import LIMIT, MAX_NEW, parse, render, repair

STEP = 512
GIB = 1024**3


def resource():
    return {
        "rss": psutil.Process().memory_info().rss,
        "metal_peak": mx.get_peak_memory(),
        "memory_available": psutil.virtual_memory().available,
        "swap_used": psutil.swap_memory().used,
    }


def verify_model(name):
    spec = json_read(HERE / "checksums" / (name + ".json"))
    p = BASE / "models" / name
    if {f.name for f in p.iterdir() if f.is_file() and f.suffix != ".md"} != set(spec["mlx_files"]):
        raise RuntimeError("Unexpected model files")
    for file, want in spec["mlx_files"].items():
        if digest(p / file) != want:
            raise RuntimeError(f"Model verification failed for {name}/{file}")
    return p


def prepare_cache(model, tokens):
    cache = make_prompt_cache(model)
    if not all(type(c) is KVCache for c in cache):
        raise ValueError("Requires full self-attention caches")
    for i in range(0, len(tokens), STEP):
        model(mx.array([tokens[i : i + STEP]], dtype=mx.uint32), cache=cache)
        mx.eval([c.state[:2] for c in cache])
    return cache


def fresh(cache):
    # The copy owns new keys, values and offset. Reuse never includes any response.
    result = []
    for c in cache:
        x = KVCache()
        x.state = (mx.array(c.keys), mx.array(c.values), c.offset)
        result.append(x)
    return result


def technical(record):
    """Timing-independent parts of a generation, including failed attempts."""
    return [(a["input_hash"], a["seed"], a["output_ids"], a["answer"]) for a in record["attempts"]]


class GroupedGemmaCache(BatchKVCache):
    def make_mask(self, N, **kwargs):
        # gemma2.py keeps a separate head-group axis [B,K,G,T,S].
        return mx.expand_dims(super().make_mask(N, **kwargs), 2)


class Engine:
    def __init__(self, name):
        start = time.perf_counter()
        mx.set_cache_limit(512 * 1024**2)
        mx.set_memory_limit(19 * GIB)
        path = verify_model(name)
        self.model, self.tok = load(str(path), trust_remote_code=False)
        self.name = name
        self.stop = set(self.tok.eos_token_ids)
        if name == "gemma":
            self.stop.add(107)
        self.info = {
            "model": name,
            "system": platform.platform(),
            "python": platform.python_version(),
            "libs": {k: version(k) for k in ("mlx", "mlx-lm", "transformers", "tokenizers")},
            "stop": sorted(self.stop),
            "device": mx.device_info(),
            "load_s": time.perf_counter() - start,
            **resource(),
        }

    def batch(self, uid, requests, writer=False, cold=False):
        """List of (role, user message, seed) triplets. Roles are never tokenized."""
        tic = time.perf_counter()
        calls = [(key, msg, rng, render(self.tok, msg)) for key, msg, rng in requests]
        if any(
            len(ids) + MAX_NEW > (4096 if self.name == "gemma" else LIMIT) for _, _, _, ids in calls
        ):
            raise ValueError("Oversize prompt")
        prefix = [] if cold else commonprefix([ids for _, _, _, ids in calls])[:-1]
        cache = prepare_cache(self.model, prefix) if prefix else None
        mx.synchronize()
        setup = time.perf_counter() - tic
        parallel = not cold and not writer and len(calls) > 1
        results = self._readers(calls, len(prefix), cache) if parallel else {}
        records = {}
        for key, msg, rng, ids in calls:
            if ids[: len(prefix)] != prefix:
                raise ValueError("Invalid prompt prefix")
            attempts = [
                results[key]
                if parallel
                else self._infer(msg, ids, rng, len(prefix), cache, writer, writer)
            ]
            if attempts[0]["answer"] is None and not restore_layout(attempts[0]["text"], writer):
                msg = repair(attempts[0]["text"])
                clean_ids = render(self.tok, msg)
                if len(clean_ids) + MAX_NEW <= (4096 if self.name == "gemma" else LIMIT):
                    attempts.append(self._infer(msg, clean_ids, rng, 0, None, False, writer))
            records[key] = {"attempts": attempts, **delivery(attempts, writer)}
        if cache is not None and any(c.offset != len(prefix) for c in cache):
            raise RuntimeError("Prefix mutated")
        return {
            "id": uid,
            "model": self.name,
            "time": now(),
            "prefix_tokens": len(prefix),
            "prefix_sha256": sha(encode(prefix)),
            "prefill_s": setup,
            "parallel_decode": parallel,
            "request_order": [c[0] for c in calls],
            "calls": records,
            "wall_s": time.perf_counter() - tic,
            **resource(),
        }

    def _readers(self, calls, n, cache):
        start = time.perf_counter()
        branches = []
        first_ids = []
        for _, _, _, ids in calls:
            state = fresh(cache)
            suffix = mx.array([ids[n:]], dtype=mx.uint32)
            logits = self.model(suffix, cache=state)
            first_ids.append(mx.argmax(logits[:, -1, :], axis=-1))
            mx.eval(first_ids[-1])
            branches.append(state)
        cache_type = GroupedGemmaCache if self.name == "gemma" else BatchKVCache
        merged = [cache_type.merge(list(states)) for states in zip(*branches, strict=True)]
        tokens = mx.stack(first_ids, axis=0)
        count = len(calls)
        if merged[0].offset.tolist() != [len(q[3]) for q in calls]:
            raise RuntimeError("Shift in attention positions")
        response = [[] for _ in calls]
        finish = [None] * count
        for step in range(MAX_NEW):
            if step:
                logits = self.model(tokens, cache=merged)
                tokens = mx.argmax(logits[:, -1, :], axis=-1, keepdims=True)
            batch = tokens.tolist()
            now_s = time.perf_counter() - start
            if step == 0:
                first = now_s
            for j, (tok,) in enumerate(batch):
                if finish[j] is None:
                    response[j].append(tok)
                    if tok in self.stop or step + 1 == MAX_NEW:
                        finish[j] = now_s
            if all(f is not None for f in finish):
                break
        output = {}
        for j, (key, msg, rng, ids) in enumerate(calls):
            tokens = response[j]
            stop = tokens[-1] in self.stop
            text = self.tok.decode(tokens[:-1] if stop else tokens, skip_special_tokens=False)
            output[key] = {
                "message": msg,
                "input_hash": sha(encode(ids)),
                "input_tokens": len(ids),
                "cached_tokens": n,
                "seed": rng,
                "sample": False,
                "text": text,
                "output_ids": tokens,
                "output_tokens": len(tokens),
                "eos": stop,
                "answer": parse(text),
                "first_s": first,
                "wall_s": finish[j],
                "padded_steps": step + 1 - len(tokens),
            }
        return output

    def _infer(self, message, ids, rng, n_cached, cache, sample, writer):
        tic = time.perf_counter()
        mx.random.seed(rng)
        branch = fresh(cache) if cache is not None else None
        sampler = make_sampler(temp=0.8, top_p=0.95) if sample else make_sampler()
        generator = generate_step(
            mx.array(ids[n_cached:], dtype=mx.uint32),
            self.model,
            sampler=sampler,
            prompt_cache=branch,
            max_tokens=MAX_NEW,
            prefill_step_size=STEP,
        )
        emitted = []
        for tok, _ in generator:
            if not emitted:
                first = time.perf_counter() - tic
            emitted.append(tok)
            if tok in self.stop:
                break
        generator.close()
        mx.synchronize()
        stop = emitted[-1] in self.stop
        text = self.tok.decode(emitted[:-1] if stop else emitted, skip_special_tokens=False)
        return {
            "message": message,
            "input_hash": sha(encode(ids)),
            "input_tokens": len(ids),
            "cached_tokens": n_cached,
            "seed": rng,
            "sample": sample,
            "text": text,
            "output_ids": emitted,
            "output_tokens": len(emitted),
            "eos": stop,
            "answer": parse(text, writer=writer),
            "first_s": first,
            "wall_s": time.perf_counter() - tic,
        }
