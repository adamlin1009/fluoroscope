"""Measure a whole training arm or scoring pass, including Python overhead."""

import sys
from contextlib import contextmanager
from threading import Event, Thread
from time import perf_counter

import torch


@contextmanager
def measure(plan, inputs):
    device = plan["device"]
    stats = {
        "examples": len(inputs.prompts),
        "prompt_tokens": sum(map(len, inputs.prompts)),
    }
    stop = Event()
    sampler = None
    if device == "mps":
        # MPS has no allocator high-water API. Report sampled maxima separately
        # from process RSS, which can overlap GPU allocations on Apple silicon.
        stats["sample_interval_s"] = 0.1

        def sample():
            for key, read in [
                ("peak_mps_tensor_bytes", torch.mps.current_allocated_memory),
                ("peak_mps_driver_bytes", torch.mps.driver_allocated_memory),
            ]:
                stats[key] = max(stats.get(key, 0), read())

        def poll():
            while not stop.wait(stats["sample_interval_s"]):
                sample()

        sampler = Thread(target=poll, daemon=True)
        sampler.start()
    elif device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    try:
        yield stats
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
            stats["peak_cuda_tensor_bytes"] = torch.cuda.max_memory_allocated()
    finally:
        elapsed = perf_counter() - start
        if sampler:
            stop.set()
            sampler.join()
            sample()
    stats["seconds"] = elapsed
    stats["examples_per_second"] = stats["examples"] / elapsed
    stats["prompt_tokens_per_second"] = stats["prompt_tokens"] / elapsed
    if sys.platform in {"darwin", "linux"}:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats["process_peak_rss_bytes"] = (
            rss if sys.platform == "darwin" else 1024 * rss
        )
