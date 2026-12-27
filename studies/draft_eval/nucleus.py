"""Pre-temperature nucleus with boundary ties, matching the pilot sampler's order."""


def filter_mass(logits):
    import torch

    ordered = torch.sort(logits.float(), dim=-1, descending=True).values
    accumulated = ordered.softmax(dim=-1).cumsum(dim=-1)
    cutoff = (accumulated < 0.95 * accumulated[..., -1:]).sum(dim=-1, keepdim=True)
    threshold = ordered.gather(-1, cutoff)
    return logits.masked_fill(logits < threshold, -torch.inf)
