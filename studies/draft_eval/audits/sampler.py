"""CPU check of the CUDA sampler's formula using torch (no weights or corpora)."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nucleus import filter_mass
import torch


def main():
    g = torch.Generator().manual_seed(20261226)
    x = torch.randn((1000, 71), generator=g)
    logits = torch.log(torch.tensor([[0.94, 0.06, 0], [0.90, 0.05, 0.05], [0.1, 0.05, 0.85]]))
    keep = torch.isfinite(filter_mass(logits))
    assert keep.tolist()[:2] == [[True, True, False], [True, True, True]]
    assert torch.softmax(logits / 0.8, dim=-1)[0, 0] > 0.95
    actual = torch.isfinite(filter_mass(x)).tolist()
    for row, mask in zip(x.tolist(), actual, strict=True):
        total = math.fsum(math.exp(v) for v in row)
        expected = [
            math.fsum(math.exp(v) for v in row if v > threshold) < 0.95 * total for threshold in row
        ]
        assert expected == mask
    print("Verified 1,000 independent random masks, ties and the 94/6 pre-temperature case.")


if __name__ == "__main__":
    main()
