"""Exact fractional quotas, including tied scores and repeated source draws."""

from collections import defaultdict

import numpy as np

from .schema import RATES


def source_draws(pairs, rng, reps, links=()):
    """Each replicate draws whole components. Keep original item weights on expansion."""
    parent = {}

    def find(g):
        while parent.setdefault(g, g) != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for a, b in links:
        left, right = sorted((find(a), find(b)))
        parent[right] = left
    cells = defaultdict(list)
    assigned = {}
    for i, pair in enumerate(pairs):
        r = pair["olmo"]
        family = r["family"] if r["corpus"] == "stints" else ""
        cluster = find(r["group"])
        if assigned.setdefault(cluster, family) != family:
            raise ValueError("Source links span bootstrap strata")
        cells[family].append((i, cluster))
    freq = np.ones((reps + 1, len(pairs)), np.int32)
    n_groups = 0
    for _, rows in sorted(cells.items()):
        indices, names = zip(*rows, strict=True)
        groups, inv = np.unique(names, return_inverse=True)
        n = len(groups)
        n_groups += n
        draws = rng.multinomial(n, np.full(n, 1 / n), size=reps)
        freq[1:, list(indices)] = draws[:, inv.reshape(-1)]
    return freq, n_groups


class Rank:
    """Sort the frozen scores once. Frequency weights change the cutoff, never the order."""

    def __init__(self, scores, valid):
        self.n = len(valid)
        self.missing = np.flatnonzero(valid & np.isnan(scores))
        observed = np.flatnonzero(valid & np.isfinite(scores))
        self.order = observed[np.argsort(-scores[observed], kind="stable")]
        sorted_scores = scores[self.order]
        boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1, len(self.order)]
        self.starts = np.repeat(boundaries[:-1], np.diff(boundaries))
        self.ends = np.repeat(boundaries[1:], np.diff(boundaries))

    def bind(self, freq, rates=RATES):
        return Selection(self, freq, np.array(rates, float))


class Selection:
    """Batched weighted order statistics with a single fractional block per rate."""

    def __init__(self, rank, freq, rates):
        self.rank = rank
        self.freq = freq
        self.rows = np.arange(len(freq))[:, None]
        m = len(rank.order)
        missing = freq[:, rank.missing].sum(1, keepdims=True)
        self.fmissing = np.zeros((len(freq), len(rates)))
        if not m:
            self.fmissing[:] = rates / 100
            self.lo = self.hi = self.frac = np.zeros_like(self.fmissing, dtype=int)
            return
        c = np.empty((len(freq), m + 1), dtype=np.int32)
        c[:, 0] = 0
        np.cumsum(freq[:, rank.order], axis=1, out=c[:, 1:])
        total = c[:, -1:]
        # Disjoint integer spans allow a single search across many replicas.
        shift = np.arange(len(freq), dtype=np.int64)[:, None] * (int(total.max()) + 1)
        flat = (c + shift).ravel()

        def locate(target):
            boundary = np.searchsorted(flat, np.clip(target, 0, total) + shift)
            return np.maximum(boundary % (m + 1) - 1, 0)

        target = (total + missing) * rates / 100
        if len(rank.missing):
            # Missing confidence ties the weighted median. For two different
            # middle values it occupies a block between them.
            lower = locate((total + 1) // 2)
            upper = locate(total // 2 + 1)
            shared = rank.starts[lower] == rank.starts[upper]
            left = np.where(shared, c[self.rows, rank.starts[lower]], total // 2)
            right = np.where(shared, c[self.rows, rank.ends[upper]], total // 2)
            self.fmissing = np.clip((target - left) / np.maximum(1, right - left + missing), 0, 1)
            target = np.clip(target - missing * self.fmissing, 0, total)
        at = locate(target)
        self.lo = rank.starts[at]
        self.hi = rank.ends[at]
        prior = c[self.rows, self.lo]
        width = c[self.rows, self.hi] - prior
        self.frac = np.clip((target - prior) / np.maximum(width, 1), 0, 1)

    def weights(self, j):
        """Inclusion probabilities in input order, before source multiplicity."""
        p = np.zeros(self.freq.shape)
        ix = np.arange(len(self.rank.order))
        p[:, self.rank.order] = np.where(
            ix < self.lo[:, j, None], 1.0, (ix < self.hi[:, j, None]) * self.frac[:, j, None]
        )
        p[:, self.rank.missing] = self.fmissing[:, j, None]
        return p

    def total(self, values):
        """Sum a vector at all cutoffs. Only nonzero events enter the prefix sums."""
        ix = self.rank.order
        active = np.flatnonzero(values[ix])
        x = ix[active]
        lo = np.searchsorted(active, self.lo)
        hi = np.searchsorted(active, self.hi)
        prefix = np.zeros((len(self.freq), len(active) + 1))
        np.cumsum(self.freq[:, x] * values[x], axis=1, out=prefix[:, 1:])
        start = prefix[self.rows, lo]
        out = start + self.frac * (prefix[self.rows, hi] - start)
        if len(self.rank.missing):
            z = self.rank.missing
            out += self.fmissing * (self.freq[:, z] @ values[z])[:, None]
        return out
