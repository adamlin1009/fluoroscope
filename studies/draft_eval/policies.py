"""Exact expected policy mass and execution work. One record per source."""

from itertools import permutations, product
from math import fsum

import numpy as np

INDEX = range(3)
ARMS = (
    "gemma",
    "blind_panel",
    "writer",
    "shared",
    "distributed",
    "pooled",
    "copy",
    "iid",
    "one_reader",
)
NAMES = (*ARMS, "adaptive", "random")
COMPARISONS = ("writer", "distributed", "random", "gemma", "blind_panel", "shared", "pooled")
FIELDS = (
    "correct",
    "incorrect",
    "defer",
    "yes_error",
    "yes_valid",
    "nominal",
    "requests",
    "retries",
    "layout",
    "input",
    "generated",
    "seconds",
    "calls",
    "tokens",
)
IX = {k: i for i, k in enumerate(FIELDS)}
PERMS = tuple(permutations(INDEX))
IID = tuple(product(INDEX, repeat=3))


def work(call):
    a = call["attempts"]
    return [
        1,
        len(a) - 1,
        int(call.get("layout") is not None),
        sum(z["input_tokens"] for z in a),
        sum(z["output_tokens"] for z in a),
        fsum(z["seconds"] for z in a),
    ]


def plan(row):
    """Each option is a pair of parallel stages. Readers depend on writer completion."""
    v = row["votes"]
    w = row["drafts"]
    b = row["blind"]

    def slot(i, j):
        return f"{i}.d{j}", v[i][j] if w[j] is not None else None

    def route(order):
        return tuple(slot(i, j) for i, j in enumerate(order))

    def pick(ops):
        return tuple(k for k, _ in ops), tuple(a for _, a in ops)

    full = tuple(f"w{j}" for j in INDEX)
    valid = None not in w
    yield "writer", 3, [(full, (), w)]
    yield "gemma", 1, [((), ("1.blind",), (b[1],))]
    yield "blind_panel", 3, [((), tuple(f"{i}.blind" for i in INDEX), b)]
    yield "pooled", 4, [(full, ("pooled",) if valid else (), (row["pooled"] if valid else None,))]
    yield "copy", 1, [((k,), (), (w[j],)) for j, k in enumerate(full)]
    yield (
        "shared",
        4,
        [
            ((k,), *pick(route((j, j, j)))) if w[j] is not None else ((k,), (), (None,))
            for j, k in enumerate(full)
        ],
    )
    for name, assignments in (("distributed", PERMS), ("iid", IID)):
        # An impossible assignment stops after writing. A failed *reader*
        # still incurs its attempts and the other parallel reviews.
        yield (
            name,
            6,
            [
                (full, *pick(route(a))) if all(w[j] is not None for j in a) else (full, (), (None,))
                for a in assignments
            ],
        )
    yield (
        "one_reader",
        6,
        [
            (full, *pick([slot(i, j) for j in INDEX])) if valid else (full, (), (None,))
            for i in INDEX
        ],
    )


def mass(row, costs):
    """Average over all assignments without redistributing probability from nulls."""
    y = row["label"]
    out = {}
    for name, nominal, options in plan(row):
        totals = np.zeros(len(FIELDS))
        for drafts, readers, values in options:
            if None in values:
                totals[2] += 1
            else:
                yes = sum(values) > len(values) / 2
                totals[int(yes != y)] += 1
                if len(values) == 3 and all(values):
                    totals[3 + y] += 1
            if len(drafts) + len(readers) > nominal:
                raise ValueError("Incorrect workflow capacity")
            totals[5] += len(drafts) + len(readers)
            for wave in (drafts, readers):
                last = 0.0
                for k in wave:
                    if k not in costs:
                        raise ValueError("Missing work for a required call")
                    item = costs[k]
                    for j, value in enumerate(item[:5]):
                        totals[6 + j] += value
                    last = max(last, item[5])
                totals[11] += last
        totals[12] = totals[6] + totals[7]
        totals[13] = totals[9] + totals[10]
        out[name] = totals / len(options)
    return out


def state(rows):
    valid = np.array([None not in r["drafts"] for r in rows])
    disputed = valid & np.array([len(set(r["drafts"])) > 1 for r in rows])
    return valid, disputed


def evaluate(rows, costs):
    bundled = [mass(r, c) for r, c in zip(rows, costs, strict=True)]
    valid, disputed = state(rows)
    arrays = {k: np.stack([b[k] for b in bundled]) for k in ARMS}
    w = arrays["writer"]
    d = arrays["distributed"]
    arrays["adaptive"] = np.where(disputed[:, None], d, w)
    rate = disputed.sum() / max(1, valid.sum())
    arrays["random"] = w + rate * (d - w)
    np.testing.assert_allclose(arrays["random"][:, 5].sum(), arrays["adaptive"][:, 5].sum())
    for a in arrays.values():
        np.testing.assert_allclose(a[:, :3].sum(axis=1), 1.0)
        if not np.isfinite(a).all() or (a < -1e-12).any():
            raise ValueError("Bad policy vector")
    return arrays


def contrasts(values):
    """Check the separate allocation, switching and always-review effects."""
    w = values["writer"]
    d = values["distributed"]
    a = values["adaptive"]
    r = values["random"]
    return a - w, a - d, a - r
