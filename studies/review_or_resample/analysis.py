"""Aggregate scoring after the local joint seal. No inference, key lookup or file I/O.

See estimands.md for definitions. Input verdicts are raw binary or None. Internally
they are correctness-coded. A policy carries two masses [correct, issued], including
the original probability of every failed assignment in the denominator.
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product

import numpy as np
from scipy.special import betaincinv

from .reference import six_draw as ref

PUBLIC, WRITERS = ref.PUBLIC, ref.WRITERS
READERS = ("llama", "gemma", "mistral")
PANELS = ("base", *(f"replace_{r}" for r in READERS))
EXTENSIONS = {"fourth", "recovered", "blind_recovered", "solo_recovered", "fourth_recovered"}
EPS = 1e-10
IID = np.array(list(product(range(3), repeat=3)))
METRICS = ("correct", "wrong", "defer", "coverage", "conditional_accuracy")


@dataclass
class _Bank:
    drafts: np.ndarray
    reads: np.ndarray
    blind: np.ndarray
    solo: np.ndarray
    fourth: np.ndarray
    recovered: np.ndarray
    blind_recovered: np.ndarray
    solo_recovered: np.ndarray
    fourth_recovered: np.ndarray

    def select(self, recovered, panel, idx):
        w = self.drafts[idx]
        r, b, h, f = (
            (self.recovered, self.blind_recovered, self.solo_recovered, self.fourth_recovered)
            if recovered
            else (self.reads, self.blind, self.solo, self.fourth)
        )
        r, b, h = r[idx], b[idx], h[idx]
        if panel != "base":
            j = PANELS.index(panel) - 1
            r = r.copy()
            b = b.copy()
            r[:, j] = f[idx]
            b[:, j] = h
        return w, r, b, h


@dataclass
class _Task:
    title: str
    groups: np.ndarray
    group_index: np.ndarray
    selected: np.ndarray
    writers: dict[str, _Bank]


def _decode(rows, extended, selected):
    """Enforce the joint schema before substituting any recovery outputs."""
    labels = ref.encode(rows, "label", ())
    if (labels < 0).any():
        raise ValueError("A joined input lacks a reference")

    def rel(k, shape):
        values = ref.encode(rows, k, shape)
        y = labels.reshape((-1,) + (1,) * len(shape))
        return np.where(values < 0, -1, values == y).astype(np.int8)

    def fourth(k):
        vals = np.full((len(rows), 6), -1, dtype=np.int8)
        if selected.any():
            take = [v for v, use in zip(rows, selected, strict=True) if use]
            col = ref.encode(take, k, (6,))
            vals[selected] = np.where(col < 0, -1, col == labels[selected, None])
        return vals

    w = rel("drafts", (6,))
    r, b, h = rel("reads", (3, 6)), rel("blind", (3,)), rel("solo", ())
    f = fourth("fourth")
    rr, br, hr, fr = (
        (
            rel("recovered", (3, 6)),
            rel("blind_recovered", (3,)),
            rel("solo_recovered", ()),
            fourth("fourth_recovered"),
        )
        if extended
        else (r, b, h, f)
    )
    for a, new in ((r, rr), (b, br), (h, hr), (f, fr)):
        if np.any((a >= 0) & (a != new)):
            raise ValueError("Recovery overwrote an observed verdict")
    if np.any((w[:, None, :] < 0) & (rr >= 0)) or np.any((w < 0) & (fr >= 0)):
        raise ValueError("No review is possible without a draft")
    return _Bank(w, r, b, h, f, rr, br, hr, fr)


def _validate(rows):
    grouped, ids, sources = defaultdict(dict), {}, {}
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected a sequence of joined records")
    extended = bool(EXTENSIONS & rows[0].keys())
    shared = ["group", "label", "blind", "solo"]
    if extended:
        shared += ["blind_recovered", "solo_recovered"]
    for row in rows:
        if EXTENSIONS & row.keys() != (EXTENSIONS if extended else set()):
            raise ValueError("Partial or inconsistent recovery schema")
        if (
            not {"id", "group", "corpus", "writer", "label", "drafts", "reads", "blind", "solo"}
            <= row.keys()
        ):
            raise ValueError("Missing joined fields")
        i, g, c, m = (row[k] for k in ("id", "group", "corpus", "writer"))
        if not all(isinstance(x, str) and x.strip() for x in (i, g, c, m)):
            raise ValueError("Invalid identifiers")
        if c not in (*PUBLIC, "stints") or m not in WRITERS:
            raise ValueError("Unexpected corpus or writer")
        selected = row.get("fourth") is not None
        if selected != (row.get("fourth_recovered") is not None):
            raise ValueError("Fourth-reader membership changed")
        if sources.setdefault(g, (c, selected)) != (c, selected):
            raise ValueError("Cross-corpus group or inconsistent panel membership")
        common = tuple(row[k] for k in shared)
        if ids.setdefault(i, common) != common:
            raise ValueError("Inconsistent label, group or unaided calls across writers")
        if i in grouped[c, m]:
            raise ValueError("Duplicate input and writer")
        grouped[c, m][i] = row

    tasks = {}
    for c in sorted({k[0] for k in grouped}):
        if grouped[c, "olmo"].keys() != grouped[c, "qwen"].keys():
            raise ValueError("Paired writer rosters differ")
        order = sorted(grouped[c, "qwen"])
        gs = [ids[i][0] for i in order]
        groups, ix, counts = np.unique(gs, return_inverse=True, return_counts=True)
        if len(groups) < 2 or np.any(counts != (3 if c == "stints" else 1)):
            raise ValueError("Expected two or more sources and the planned items per source")
        selected = np.array([sources[g][1] for g in gs])
        banks = {m: _decode([grouped[c, m][i] for i in order], extended, selected) for m in WRITERS}
        tasks[c] = _Task(c, groups, ix.reshape(-1), selected, banks)
    return tasks, extended


def _masses(votes):
    """Preserve every missing assignment and use a fair binary tie break."""
    complete = (votes >= 0).all(-1)
    tally = 2 * votes.sum(-1) - votes.shape[-1]
    return np.stack((complete * ((tally > 0) + 0.5 * (tally == 0)), complete), axis=-1)


def _divide(a, b, default=np.nan):
    return np.divide(
        a,
        b,
        out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), default, dtype=float),
        where=b > 0,
    )


def _weighted(x, mask):
    return (x * mask[..., None]).mean(1)


def _stopping(w, t, extra, split, writer):
    """A fourth failure defers. A matching fourth does not require a fifth."""
    yes = writer[..., 0].astype(bool)
    fourth = w[:, extra]
    need = split[..., None] & (fourth >= 0) & (fourth != yes[..., None])
    fixed = np.zeros_like(writer)
    stop = np.zeros_like(writer)
    for i, j in permutations(range(3), 2):
        five = _masses(w[:, np.concatenate((t, extra[:, [i, j]]), axis=1)])
        fixed += five
        stop += np.where(need[..., i, None], five, writer * (fourth[..., i, None] >= 0))
    return fixed / 6, stop / 6, 3 + split.mean(1) + need.mean((1, 2))


@lru_cache(maxsize=8192)
def _assignment_extrema(valid, grid):
    """Sharp assignment limits with constructible columns only.

    Enumerate the two least incomplete readers. For each fixed pair the majority
    on each route is a constant plus the third vote times an XOR of the pair.
    Every missing third-reader vote can therefore be optimized separately.
    """
    ok = np.array(valid, bool)
    m = len(ok)
    r = np.array(grid, dtype=np.int8).reshape(3, m)
    r[:, ~ok] = 0
    r = r[np.argsort((r < 0).sum(1))]
    a = r[:2]
    missing = a < 0
    n = int(missing.sum())
    bank = np.broadcast_to(a, (1 << n, 2, m)).copy()
    if n:
        bank[:, missing] = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    x = bank[:, 0, :, None]
    y = bank[:, 1, None, :]
    # Integer units of one permutation out of m*(m-1)*(m-2).
    i, j, k = np.indices((m, m, m))
    legal = ok[i] & ok[j] & ok[k] & (i != j) & (i != k) & (j != k)
    weights = legal.reshape(m * m, m).astype(np.int16)
    den = m * (m - 1) * (m - 2)
    together = (x * y).reshape(-1, m * m) @ weights
    differ = (x != y).reshape(-1, m * m) @ weights
    lohi = []
    s = int(ok.sum())
    for factor in ((m - 1) * (m - 2), (s - 1) * (s - 2) if s >= 3 else 0):
        base = together - factor * (bank[:, 0] * bank[:, 1])
        gain = differ - factor * (bank[:, 0] != bank[:, 1])
        observed = base + gain * np.maximum(0, r[2])
        free = gain * (r[2] < 0)
        lohi.extend(
            (
                (observed + np.minimum(free, 0)).sum(1).min() / den,
                (observed + np.maximum(free, 0)).sum(1).max() / den,
            )
        )
    return tuple(lohi)


def _assignment_limits(w, r, first, shared_delta, valid_delta):
    m = 3 if first else 6
    ok, grid = w[:, :m] >= 0, r[:, :, :m]
    result = np.stack(
        (shared_delta, shared_delta, valid_delta, valid_delta, shared_delta, shared_delta), axis=1
    )
    for row in np.flatnonzero((grid < 0).any((1, 2))):
        vals = tuple(grid[row].ravel().tolist())
        result[row, :4] = _assignment_extrema(tuple(ok[row].tolist()), vals)
        result[row, 4:] = _assignment_extrema((True,) * m, vals)[:2]
    return result


def _bounds(w, r, b, h, t, extra, routes, writer, split, op, spread):
    """Conditional on the original starts and triggers, fill failed decisions.

    The split and unanimous terms have opposite signs in the random contrast.
    Their separate extrema are conservative when they use the same failed cell.
    """
    result = {}
    valid = writer[..., 1] > 0
    unanimous = valid & ~split

    def gated(x):
        return np.where(split, x, writer[..., 0]).mean(1)

    review = []
    alt = defaultdict(list)
    always = []
    for value in (0, 1):
        panel = np.where(r < 0, value, r)
        distributed = _masses(panel[:, np.arange(3), routes])[..., 0].mean(2)
        review.append(gated(distributed))
        always.append((unanimous * (writer[..., 0] - distributed)).mean(1))
        draws = np.where(w < 0, value, w)
        alt["sample6"].append(gated(_masses(draws)[:, None, 0]))
        fixed, _, _ = _stopping(draws, t, extra, split, writer)
        for name in ("sample5", "stop5"):
            alt[name].append(gated(fixed[..., 0]))
        alone = np.where(b < 0, value, b)
        expert = np.where(h < 0, value, h)
        for key, scores in (("fresh_panel", _masses(alone)[:, 0]), ("one_expert", expert)):
            alt[key].append(gated(scores[:, None]))
        for j, name in enumerate(READERS):
            alt["fresh_" + name].append(gated(alone[:, j, None]))
        alt["writer3"].append(op["writer3"][:, 0])
        alt["panel_alone"].append(_masses(alone)[:, 0])
        alt["expert_alone"].append(expert)
        for j, name in enumerate(READERS):
            alt[name + "_alone"].append(alone[:, j])
    # Reader failures may be unrecoverable even in a mathematical completion,
    # e.g. the two valid votes already agree on the wrong answer.
    for key, other in op.items():
        if key == "review":
            continue
        if key == "always_review":
            limits = always[1], always[0]
        else:
            lo, hi = alt.get(key, (other[:, 0], other[:, 0] + 1 - other[:, 1]))
            limits = review[0] - hi, review[1] - lo
        result["bound:" + key] = np.stack(limits, axis=1)
    # Conservative assignment-level limits on the primary, keeping invalid starts fixed.
    open_review = (split * (1 - spread[..., 1])).mean(1)
    open_sample = split.mean(1) * np.any(w < 0, axis=1)
    diff = op["review"][:, 0] - op["sample6"][:, 0]
    result["bound:sample6_unanswered"] = np.stack((diff - open_sample, diff + open_review), axis=1)
    return result


def _assignment(w, r, t, writer, valid, spread, shared, complete, first, op):
    """Matched controls and exact limits for distributed minus shared review."""
    delta = spread[..., 0] - shared[..., 0]
    grid = r[:, :, t].transpose(0, 2, 1, 3)
    valid_grid = (grid >= 0).all((2, 3))
    copy = writer[..., 0] - w[:, t].mean(2)
    contradict = (grid != w[:, t][:, :, None, :]).mean((2, 3))
    moved = (grid.max(3) != grid.min(3)).sum(2) >= 2
    if np.any(valid_grid & ~moved & (abs(delta) > EPS)):
        raise ArithmeticError("Assignment effect with fewer than two moving readers")
    operational = op["always_review"] - op["always_shared"]
    aligned = op["always_review"] - op["shared_valid"]
    d = operational[:, 0]
    stats = {
        "assignment:operational": operational,
        "assignment:valid_required": aligned,
        "assignment:valid_only": _weighted(spread - shared, valid),
        "assignment:complete": operational * complete[:, None],
        "assignment:complete_triples": _weighted(spread - shared, valid_grid),
        "rate:complete_triples": valid_grid.mean(1),
        "limits": _assignment_limits(w, r, first, d, aligned[:, 0]),
    }
    for name, arr in (
        ("copy", copy),
        ("beyond_copy", delta - copy),
        ("contradiction", contradict),
        ("sensitive", abs(delta) > EPS),
        ("magnitude", abs(delta)),
        ("movable", moved),
        ("helped", delta > EPS),
        ("hurt", delta < -EPS),
    ):
        stats["mechanism:" + name] = complete * arr.mean(1)
    # Separate zero and nonzero assignment effects on complete disputed grids.
    split = valid_grid & (w[:, t].min(2) != w[:, t].max(2))
    for name, mask in (("zero", abs(delta) <= EPS), ("nonzero", abs(delta) > EPS)):
        stats["mechanism:split_" + name] = complete * (split & mask).mean(1)
        for key, change in (
            ("writer3", spread[..., 0] - writer[..., 0]),
            ("sample6", spread[..., 0] - _masses(w)[:, None, 0]),
        ):
            stats["mechanism:gain_" + name + "_vs_" + key] = complete * (
                split * mask * change
            ).mean(1)
    return stats


def _complement(w, extra, writer, spread, split, complete):
    pair = (w >= 0).all(1)
    other = w[:, extra]
    trigger = (other.min(-1) != other.max(-1)) & (other.min(-1) >= 0)
    diff = split.astype(float) - trigger.astype(float)
    own = np.where(split[..., None], spread, writer).mean(1)
    shadow = np.where(trigger[..., None], spread, writer).mean(1)
    rt = (diff * spread[..., 0]).mean(1)
    wt = -(diff * writer[..., 0]).mean(1)
    changed = np.abs(diff).mean(1)
    np.testing.assert_allclose(pair * (own[:, 0] - shadow[:, 0]), pair * (rt + wt), atol=1e-12)
    if split.shape[1] == 20:
        # On a 4–2 bank, own splits select the wrong writer majority more
        # often iff four of the six writer slots were right.
        count = w.sum(1)
        expected = 0.2 * ((count == 4).astype(float) - (count == 2).astype(float))
        np.testing.assert_allclose(pair * wt, pair * expected, atol=1e-12)
        np.testing.assert_allclose(pair * diff.mean(1), 0, atol=1e-12)
    vals = {
        "writer_term": wt,
        "review_term": rt,
        "own_minus_other": rt + wt,
        "switch": changed,
        "own_trigger": split.mean(1),
        "other_trigger": trigger.mean(1),
        "own": own,
        "other": shadow,
    }
    out = {"rate:paired": pair.astype(float)}
    for k, v in vals.items():
        for prefix, mask in (("paired:", pair), ("complete_pair:", complete & pair)):
            out[prefix + k] = v * (mask if v.ndim == 1 else mask[:, None])
    out["rate:complete_pair"] = (complete & pair).astype(float)
    for k in ("writer_term", "review_term", "own_minus_other", "switch"):
        out["rate:" + k] = out["paired:" + k]
    return out


def _transitions(split, valid, writer, spread, sample):
    out = {}
    wc = writer[..., 0]
    rc, ri = spread[..., 0], spread[..., 1]
    for name, mask in (("split", split), ("unanimous", valid & ~split)):
        for key, prob in (
            ("rescued", (1 - wc) * rc),
            ("spoiled", wc * (ri - rc)),
            ("correct_deferred", wc * (1 - ri)),
            ("wrong_deferred", (1 - wc) * (1 - ri)),
            ("net", rc - wc),
        ):
            out[name + ":" + key] = (mask * prob).mean(1)
    # Ties under sample six are assigned half of each possible outcome.
    sc, si = sample[..., 0], sample[..., 1]
    for key, prob in (
        ("rescued", (si - sc) * rc),
        ("spoiled", sc * (ri - rc)),
        ("correct_deferred", sc * (1 - ri)),
        ("deferred_correct", (1 - si) * rc),
        ("wrong_deferred", (si - sc) * (1 - ri)),
        ("deferred_wrong", (1 - si) * (ri - rc)),
        ("net", rc - sc),
    ):
        out["vs_sample:" + key] = (split * prob).mean(1)
    return out


def _score(w, r, b, h, first=False, panel=False, linked=False):
    """Sufficient statistics for a single corpus and writer in sorted item order."""
    t = ref.TRIPLES[:1] if first else ref.TRIPLES
    extra, routes = ref.EXTRA[: len(t)], ref.ROUTES[: len(t)]
    slots = 3 if first else 6
    v = w[:, t]
    valid = (v >= 0).all(2)
    split = valid & (v.min(2) != v.max(2))
    writer = _masses(v)
    spread = _masses(r[:, np.arange(3), routes]).mean(2)
    shared = _masses(r.transpose(0, 2, 1))[:, t].mean(2)
    sample = _masses(w)[:, None, :]
    blind, expert = _masses(b), _masses(h[:, None])

    def gate(dst):
        return np.where(split[..., None], dst, writer).mean(1)

    op = {
        "review": gate(spread),
        "sample6": gate(sample),
        "fresh_panel": gate(blind[:, None, :]),
        "writer3": writer.mean(1),
        "always_review": spread.mean(1),
        "always_shared": shared.mean(1),
        "shared_valid": _weighted(shared, valid),
        "panel_alone": blind,
    }
    complete = (r[:, :, :slots] >= 0).all((1, 2))
    out = {
        "rate:trigger": split.mean(1),
        "rate:valid": valid.mean(1),
        "rate:complete": complete.astype(float),
        "rate:review_split": (split * spread[..., 0]).mean(1),
        "rate:sample_split": (split * sample[..., 0]).mean(1),
        "rate:writer_split": (split * writer[..., 0]).mean(1),
    }
    if not panel:
        fixed, stop, calls = _stopping(w, t, extra, split, writer)
        iid = _masses(r[:, np.arange(3), t[:, IID]]).mean(2)
        slots_mass = _masses(w[:, :, None])
        op.update(
            {
                "sample5": gate(fixed),
                "stop5": gate(stop),
                "one_expert": gate(expert[:, None, :]),
                "writer1": slots_mass[:, :slots].mean(1),
                "expert_alone": expert,
                "iid": iid.mean(1),
                "iid_valid": _weighted(iid, valid),
            }
        )
        for j, name in enumerate(READERS):
            op[name + "_alone"] = _masses(b[:, j, None])
            op["fresh_" + name] = gate(op[name + "_alone"][:, None, :])
        for j in range(6):
            op["slot" + str(j + 1)] = slots_mass[:, j]
        out["rate:stop5_calls"] = calls
        if not linked:
            out.update(_assignment(w, r, t, writer, valid, spread, shared, complete, first, op))
            out.update(_complement(w, extra, writer, spread, split, complete))
            out.update(_transitions(split, valid, writer, spread, sample))
            out.update(_bounds(w, r, b, h, t, extra, routes, writer, split, op, spread))
        if not first and not linked:
            # This guards against indexing drift on both natural and recovered banks.
            raw, aux = ref.policies(w, r, b, h)
            for key, val in raw.items():
                np.testing.assert_allclose(
                    op[key], np.stack((val[:, 0], 1 - val[:, 2]), axis=1), atol=1e-12, rtol=0
                )
            for key, val in aux.items():
                np.testing.assert_allclose(out["rate:" + key], val, atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                aux["writer_term"],
                aux["paired"] * (op["sample6"][:, 0] - op["writer3"][:, 0]),
                atol=1e-12,
                rtol=0,
            )

    for k, val in op.items():
        if (val < -EPS).any() or (val > 1 + EPS).any() or (val[:, 0] > val[:, 1] + EPS).any():
            raise ArithmeticError("Invalid decision masses")
        out["policy:" + k] = val

    # Natural complete grids and all-required-calls subsets have different targets.
    full = complete & (w >= 0).all(1) & (b >= 0).all(1) & (h >= 0)
    for name, mask in (("complete", complete), ("fully_observed", full)):
        out["rate:" + name] = mask.astype(float)
        out[name + ":trigger"] = mask * split.mean(1)
        for key, val in op.items():
            if not key.startswith(("slot", "fresh_", "iid")) or key in ("fresh_panel", "iid"):
                out[name + ":" + key] = mask[:, None] * val
    return out


def _link_components(tasks, links):
    """Build transitive components before restricting to retained study groups."""
    parent = {}

    def root(g):
        parent.setdefault(g, g)
        while g != parent[g]:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for edge in () if links is None else links:
        if (
            not isinstance(edge, (list, tuple))
            or len(edge) != 2
            or not all(isinstance(v, str) and v.strip() for v in edge)
        ):
            raise ValueError("Source links must be pairs of group identifiers")
        u, v = map(root, edge)
        parent[max(u, v)] = min(u, v)
    components = {}
    strata = {}
    for c, task in tasks.items():
        # Number in order of first retained source, independent of extra IDs.
        representatives = {}
        index = []
        for g in task.groups:
            key = root(str(g))
            if strata.setdefault(key, c) != c:
                raise ValueError("Linked sources cross corpus strata")
            index.append(representatives.setdefault(key, len(representatives)))
        components[c] = np.array(index, dtype=np.intp)
    return components


def _frequencies(n, rng, reps):
    """Exact reference multinomial stream, retained for every paired analysis."""
    freq = np.ones((reps + 1, n), np.uint8)
    prob = np.full(n, 1 / n)
    for j in range(1, reps + 1, 250):
        draws = rng.multinomial(n, prob, size=min(250, reps + 1 - j))
        if draws.max() > np.iinfo(freq.dtype).max:
            freq = freq.astype(np.int64)
        freq[j : j + len(draws)] = draws
    return freq


def _project(values, ix, freq):
    """Keep sibling items, writers, panels, orders and failures together."""
    n = len(ix)
    cols = np.column_stack([v.reshape(n, -1) for v in values.values()])
    # Identical columns are common, particularly for complete-case coverage.
    # Reduce the matrix without treating nearly equal outcomes as equal.
    unique, kept, back = {}, [], []
    for j, col in enumerate(cols.T):
        pos = unique.setdefault(col.tobytes(), len(unique))
        if pos == len(kept):
            kept.append(j)
        back.append(pos)
    cols = cols[:, kept]
    totals = np.zeros((freq.shape[1], 1 + len(kept)))
    np.add.at(totals[:, 0], ix, 1.0)
    np.add.at(totals[:, 1:], ix, cols)
    means = np.empty((len(freq), len(kept)))
    for j in range(0, len(freq), 250):
        z = freq[j : j + 250].astype(float) @ totals
        means[j : j + len(z)] = _divide(z[:, 1:], z[:, :1])
    out = {}
    packed = means[:, back]
    pos = 0
    for k, v in values.items():
        if v.ndim == 1:
            out[k] = packed[:, pos]
            pos += 1
        else:
            out[k] = packed[:, pos : pos + v.shape[1]]
            pos += v.shape[1]
    return out


def _fit(v):
    """Fit rates separately inside each task × writer × replicate × denominator."""
    for name in ("policy", "complete", "fully_observed"):
        prefix = name + ":"
        if name == "policy":
            valid = v["rate:valid"]
            rate = _divide(v["rate:trigger"], valid, 0.0)
            v["rate:conditional_rate"] = np.where(np.isnan(valid), np.nan, rate)
        else:
            size = v["rate:" + name]
            # Preserve exposure for pooled conditional estimates. Fit before pooling.
            rate = _divide(v[prefix + "trigger"], size, 0.0)
        writer = v[prefix + "writer3"]
        v[prefix + "random"] = writer + rate[:, None] * (v[prefix + "always_review"] - writer)
    if "bound:writer3" in v:
        r = v["rate:conditional_rate"][:, None]
        v["bound:random"] = (1 - r) * v["bound:writer3"] + r * v["bound:always_review"]
    return v


def _average(values):
    out = {}
    for k in values[0]:
        total = values[0][k].copy(order="K")
        for v in values[1:]:
            total += v[k]
        total /= len(values)
        out[k] = total
    return out


def _group_mean(x, ix, n):
    return np.bincount(ix, weights=x, minlength=n) / np.bincount(ix, minlength=n)


def _cp_upper(events, n, q):
    return 1.0 if events == n else float(betaincinv(events + 1, n - events, q))


def _counts(items, ix, n, triples):
    """Separate independent sources from writer-inputs and assignment counts."""
    trigger = sum(v["rate:trigger"] for v in items)
    review = sum(v["policy:review"][:, 0] for v in items)
    out = {
        "sources": n,
        "sources_any_split": int((_group_mean(trigger, ix, n) > 0).sum()),
        "writer_inputs": len(ix) * len(items),
        "valid_starts": round(sum(v["rate:valid"].sum() for v in items) * triples),
        "split_starts": round(trigger.sum() * triples),
        "split_assignments": round(trigger.sum() * triples * 6),
        "deferred_split_assignments": round(
            sum((v["rate:valid"] - v["policy:review"][:, 1]).sum() for v in items) * triples * 6
        ),
        "complete_grids": round(sum(v["rate:complete"].sum() for v in items)),
        "contrasts": {},
    }
    for key in ("sample6", "writer3", "always_review"):
        diff = review - sum(v["policy:" + key][:, 0] for v in items)
        by_group = _group_mean(diff, ix, n) / len(items)
        positive = int((by_group > EPS).sum())
        negative = int((by_group < -EPS).sum())
        changed = positive + negative
        out["contrasts"][key] = {
            "positive_sources": positive,
            "negative_sources": negative,
            "zero_sources": n - changed,
            "change_frequency_upper95_pct": 100 * _cp_upper(changed, n, 0.95),
            "harm_only_lower97_5_pp": -100 * _cp_upper(negative, n, 0.975),
            "source_second_moment": float(np.mean(by_group**2)),
        }
    return out


def _prefix(v, stem):
    return {k[len(stem) + 1 :]: x for k, x in v.items() if k.startswith(stem + ":")}


def _mass(x):
    c, issued = x.T
    return dict(zip(METRICS, (c, issued - c, 1 - issued, issued, _divide(c, issued)), strict=True))


def _delta(x, y):
    diff = x - y
    c, issued = diff.T
    acc = _divide(x[:, 0], x[:, 1]) - _divide(y[:, 0], y[:, 1])
    return dict(zip(METRICS, (c, issued - c, -issued, issued, acc), strict=True))


def _comparison(op):
    return {
        "policies": {k: _mass(x) for k, x in op.items()},
        "review_minus": {k: _delta(op["review"], x) for k, x in op.items() if k != "review"},
    }


def _comparison_change(current, base):
    first, second = _comparison(current), _comparison(base)
    return {
        part: {
            k: {metric: arr - second[part][k][metric] for metric, arr in metrics.items()}
            for k, metrics in first[part].items()
        }
        for part in first
    }


def _mechanisms(v):
    rates = _prefix(v, "rate")
    result = {}
    for name, denom in (("paired", "paired"), ("complete_pair", "complete_pair")):
        cond = {}
        for k, val in _prefix(v, name).items():
            base = rates[denom]
            cond[k] = _divide(val, base if val.ndim == 1 else base[:, None])
        own, other = cond.pop("own"), cond.pop("other")
        cond.update(own=_mass(own), other=_mass(other), difference=_delta(own, other))
        result["complement" if name == "paired" else "complement_complete"] = cond
    result["split_conditional"] = {
        key: _divide(rates[key + "_split"], rates["trigger"])
        for key in ("writer", "review", "sample")
    }
    result["split_conditional"]["review_minus_sample"] = _divide(
        rates["review_split"] - rates["sample_split"], rates["trigger"]
    )
    result["transitions"] = {}
    for key in ("split", "unanimous", "vs_sample"):
        denominator = rates["valid"] - rates["trigger"] if key == "unanimous" else rates["trigger"]
        vals = _prefix(v, key)
        result["transitions"][key] = {
            "per_input": vals,
            "conditional": {k: _divide(y, denominator) for k, y in vals.items()},
        }
    result["assignment"] = {}
    for key, val in _prefix(v, "assignment").items():
        if key in ("complete", "complete_triples", "valid_only"):
            denom = rates[key if key != "valid_only" else "valid"]
            val = _divide(val, denom[:, None])
        c, issued = val.T
        result["assignment"][key] = {
            "correct": c,
            "wrong": issued - c,
            "defer": -issued,
            "coverage": issued,
        }
    result["assignment"]["on_complete"] = {
        key: _divide(val, rates["complete"]) for key, val in _prefix(v, "mechanism").items()
    }
    result["assignment"]["bounds"] = {
        key: {"lower": v["limits"][:, i * 2], "upper": v["limits"][:, i * 2 + 1]}
        for i, key in enumerate(("operational", "valid_required", "all_cells"))
    }
    result["bounds"] = {
        key: {"lower": val[:, 0], "upper": val[:, 1]} for key, val in _prefix(v, "bound").items()
    }
    return result


def _intervals(tree):
    """Pointwise intervals in percent or percentage points, except raw call counts.

    Do not quietly discard undefined bootstrap ratios. Missing intervals have a
    path-indexed count of undefined draws in the same output section.
    """
    out = {}
    missing = {}
    todo = []
    bins = defaultdict(list)

    def descend(node, dest, path):
        for name, x in node.items():
            key = (*path, name)
            if isinstance(x, dict):
                dest[name] = {}
                descend(x, dest[name], key)
                continue
            scale = 1 if name == "stop5_calls" else 100
            point = None if not np.isfinite(x[0]) else round(float(scale * x[0]), 12)
            answer = [point, None, None]
            dest[name] = answer
            absent = int((~np.isfinite(x[1:])).sum())
            if absent or point is None:
                missing["/".join(key)] = absent
                continue
            if x.min() == x.max():
                answer[1:] = [point, point]
                continue
            signature = (scale, hash(x.tobytes()))
            # Exact equality required to share a percentile calculation.
            for old in bins[signature]:
                if np.array_equal(todo[old][0], x):
                    dest[name] = todo[old][1]
                    break
            else:
                bins[signature].append(len(todo))
                todo.append((x, answer, scale))

    descend(tree, out, ())
    for start in range(0, len(todo), 96):
        block = todo[start : start + 96]
        values = np.stack([a[0][1:] for a in block])
        q = np.percentile(values, [2.5, 97.5], axis=1, method="linear", overwrite_input=True)
        for (_, answer, scale), pair in zip(block, q.T, strict=True):
            answer[1:] = [round(float(scale * v), 12) for v in pair]
    # A recursive closure can outlive this call. Release references to bootstrap arrays.
    todo.clear()
    bins.clear()
    if missing:
        out["undefined_replicates"] = missing
    return out


def _decision(interval, threshold):
    _, lo, hi = interval
    if lo is None or hi is None:
        return "undefined"
    if lo > threshold + 100 * EPS:
        return "above"
    if hi < threshold - 100 * EPS:
        return "below"
    return "unresolved"


def _summary(v, panel=False, paired=None, comparison=None, lean=False):
    op = _prefix(v, "policy")
    raw = _comparison(op)
    if not lean:
        raw["rates"] = _prefix(v, "rate")
        raw["rates"]["valid_weighted_rate"] = _divide(v["rate:trigger"], v["rate:valid"])
        for key in ("complete", "fully_observed"):
            sub = _prefix(v, key)
            size = v["rate:" + key]
            trigger = _divide(sub.pop("trigger"), size)
            matched = {k: _divide(x, size[:, None]) for k, x in sub.items()}
            raw[key] = {"trigger": trigger, **_comparison(matched)}
        if not panel:
            raw.update(_mechanisms(v))
        if paired is not None:
            raw["change_from_natural"] = _comparison_change(op, paired)
            # Recovery can only issue previously deferred decisions. Evaluate
            # their agreement separately from the new overall conditional rate.
            raw["resolved_accuracy"] = {}
            for k in ("review", "always_review", "fresh_panel", "panel_alone"):
                gain, issued = (op[k] - paired[k]).T
                if (gain < -EPS).any() or (issued - gain < -EPS).any():
                    raise ArithmeticError("Recovery changed a previously issued decision")
                raw["resolved_accuracy"][k] = _divide(gain, np.where(issued > EPS, issued, 0))
        if comparison is not None:
            raw["change_from_base"] = _comparison_change(op, comparison)
    out = _intervals(raw)
    for key in ("sample6", "writer3", "always_review", "random"):
        values = raw["review_minus"][key]["correct"][1:]
        if len(values) > 1 and np.isfinite(values).all():
            se = float(100 * values.std(ddof=1))
            lo, hi = out["review_minus"][key]["correct"][1:]
            out.setdefault("precision", {})[key] = {
                "bootstrap_se_pp": se,
                "half_width_pp": (hi - lo) / 2,
                "normal_80pct_design_pp": 2.8015852181129683 * se,
            }
    out["noninferiority"] = _decision(out["review_minus"]["always_review"]["correct"], -0.5)
    for key in ("complete", "fully_observed"):
        if key in out:
            out[key]["noninferiority"] = _decision(
                out[key]["review_minus"]["always_review"]["correct"], -0.5
            )
    return out


def _suites(tasks):
    subsets = {}
    public = tuple(c for c in PUBLIC if c in tasks)
    if len(public) == 5:
        subsets["five_task"] = PUBLIC
        for c in PUBLIC:
            subsets["without_" + c] = tuple(x for x in PUBLIC if x != c)
    elif len(public) > 1:
        subsets["available_tasks"] = public
    for key, names in (("original_pair", PUBLIC[:2]), ("new_three", PUBLIC[2:])):
        if all(c in public for c in names):
            subsets[key] = names
    return subsets


def _draws(tasks, reps, seed, components=None):
    rng = np.random.default_rng(seed)
    return {
        c: _frequencies(
            len(task.groups) if components is None else int(components[c].max()) + 1, rng, reps
        )
        for c, task in tasks.items()
    }


def _run_mode(tasks, draws, report, mode, paired=None, panel=None, base=None, components=None):
    """Compute one view at a time to keep 10,000-replicate memory bounded."""
    first = mode.startswith("first3")
    recovered = mode.endswith("recovered")
    linked = components is not None
    cache, estimates = {}, {}

    def save(c, m, val, counts=None):
        suite = c not in tasks
        obj = report["suites"][c][m] if suite else report["by_task"][c]["writers"][m]
        lean = linked or c.startswith("without_")
        key = (c, m)
        dest = mode
        if panel:
            obj = obj.setdefault(mode, {})
            dest = panel
        obj[dest] = _summary(
            val,
            panel=bool(panel),
            paired=paired.get(key) if paired else None,
            comparison=base.get(key) if base else None,
            lean=lean,
        )
        if counts is not None:
            obj[dest]["counts"] = counts
        if not lean and (not recovered or panel == "base"):
            # A view on one policy can otherwise keep all projected columns alive.
            cache[key] = {k: x.copy(order="K") for k, x in _prefix(val, "policy").items()}

    for c, task in tasks.items():
        if panel and not task.selected.any():
            continue
        idx = task.selected if panel else slice(None)
        ix = task.group_index[idx]
        cluster = components[c][ix] if linked else ix
        source_count = len(task.groups)
        if panel:
            _, ix = np.unique(ix, return_inverse=True)
            ix = ix.reshape(-1)
            source_count = int(ix.max()) + 1
        scores = []
        values = []
        for m in WRITERS:
            score = _score(
                *task.writers[m].select(recovered, panel or "base", idx),
                first,
                bool(panel),
                linked,
            )
            cell = _fit(_project(score, cluster, draws[c]))
            count = None if linked else _counts([score], ix, source_count, 1 if first else 20)
            save(c, m, cell, count)
            scores.append(score)
            values.append(cell)
        count = None if linked else _counts(scores, ix, source_count, 1 if first else 20)
        save(c, "equal_writers", _average(values), count)
        estimates[c] = values

    for name, corpus in _suites(tasks).items():
        if all(c in estimates for c in corpus):
            for j, m in enumerate(WRITERS):
                save(name, m, _average([estimates[c][j] for c in corpus]))
            save(name, "equal_writers", _average([v for c in corpus for v in estimates[c]]))
    return cache


def run(rows, links=None, reps=10000, seed=730109):
    """Score an already-joined roster. The caller must first verify the locked IDs.

    Reference-only rows are allowed for offline reference checks and explicitly
    marked. Production rows must include all five extension fields. Returns only
    aggregates, with no items, source identifiers, labels, text or vote arrays.
    """
    rows = list(rows)
    if not rows:
        raise ValueError("No joined observations")
    if type(reps) is not int or reps < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Expected a positive replicate count and nonnegative integer seed")
    tasks, extended = _validate(rows)
    del rows
    components = _link_components(tasks, links)
    suites = _suites(tasks)
    report = {
        "seed": seed,
        "reps": reps,
        "extended_schema": extended,
        "interval_key": "[estimate, lower, upper] in percent or pp, except stop5_calls in calls",
        "by_task": {},
        "suites": {},
        "suite_members": {k: list(v) for k, v in suites.items()},
    }
    writers = (*WRITERS, "equal_writers")
    for c, task in tasks.items():
        report["by_task"][c] = {
            "groups": len(task.groups),
            "inputs": len(task.group_index),
            "panel_groups": len(np.unique(task.group_index[task.selected])),
            "linked_components": int(components[c].max()) + 1,
            "writers": {m: {} for m in writers},
        }
    for name in suites:
        report["suites"][name] = {m: {} for m in writers}
    draws = _draws(tasks, reps, seed)
    for mode in ("all20", "first3"):
        natural = _run_mode(tasks, draws, report, mode)
        if extended:
            recovered = "recovered" if mode == "all20" else "first3_recovered"
            _run_mode(tasks, draws, report, recovered, paired=natural)
        del natural
    if extended and any(t.selected.any() for t in tasks.values()):
        base = _run_mode(tasks, draws, report, "panels", panel="base")
        fixed = _run_mode(tasks, draws, report, "panels_recovered", panel="base", paired=base)
        for panel in PANELS[1:]:
            alternate = _run_mode(tasks, draws, report, "panels", panel=panel, base=base)
            _run_mode(
                tasks, draws, report, "panels_recovered", panel=panel, paired=alternate, base=fixed
            )
        del base, fixed, alternate
    del draws
    changed = any(t["groups"] != t["linked_components"] for t in report["by_task"].values())
    report["link_sensitivity"] = "see linked" if changed else "identical groups"
    if changed:
        draws = _draws(tasks, reps, seed, components)
        _run_mode(tasks, draws, report, "linked", components=components)

    if "five_task" in suites:
        overall = report["suites"]["five_task"]
        primary = {m: overall[m]["all20"]["review_minus"]["sample6"]["correct"] for m in writers}
        report["primary"] = {
            "review_minus_sample6_pp": primary,
            "positive_suite": _decision(primary["equal_writers"], 0) == "above",
            "both_writer_lower_endpoints_positive": all(
                _decision(primary[m], 0) == "above" for m in WRITERS
            ),
        }
    else:
        report["notice"] = "Missing public tasks. No five-task estimate reported."
    return report
