"""PyTorch-only extraction for modules without standardized accessors."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
from torch import nn


@contextmanager
def pytorch_activation_cache(
    model: nn.Module,
    target_modules: dict[str, nn.Module],
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> Iterator[dict[str, torch.Tensor]]:
    """Snapshot the latest output of each named module during a forward pass."""
    cache = {}
    handles = []

    def make_hook(name: str):
        def capture(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            value = tensor.detach()
            cache[name] = transform(value) if transform else value.to("cpu", copy=True)

        return capture

    try:
        for name, module in target_modules.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        yield cache
    finally:
        for handle in handles:
            handle.remove()
