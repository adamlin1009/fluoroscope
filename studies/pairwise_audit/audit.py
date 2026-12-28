"""Exact audit of an isolated three-reader by three-slot response bank.

No external packages. Use 1 for YES, 0 for NO and None for an unissued vote.
The input summaries are separate tables of pairs reading the *same slot*.
Counts over the assignment lottery instead are insufficient.
"""

from itertools import product

VOTES = (0, 1, None)
PAIRS = ((0, 1), (0, 2), (1, 2))
OUTCOMES = tuple(product(VOTES, repeat=3))


def aligned(rows):
    """Drop slot order. Return three row-major 3x3 same-slot tables in VOTES order."""
    if len(rows) != 3 or any(len(r) != 3 for r in rows):
        raise ValueError("Expected 3 readers with 3 recorded slots each")
    x = []
    for r in rows:
        if any(v is not None and (type(v) is not int or v not in (0, 1)) for v in r):
            raise ValueError("Use only 0, 1 and None")
        x.append(tuple(VOTES.index(v) for v in r))
    out = []
    for i, j in PAIRS:
        cells = [0] * 9
        for a, b in zip(x[i], x[j], strict=True):
            cells[3 * a + b] += 1
        out.append(tuple(cells))
    return tuple(out)


def reconstruct(pairs):
    """Joint counts for each ordered outcome triple from aligned tables alone.

    Returns a dictionary of triple counts for shared (3), distributed (6),
    A (9), B (18) and independent assignments (27), in OUTCOMES order.
    """
    if len(pairs) != 3 or any(
        len(row) != 9 or any(type(v) is not int or v < 0 for v in row) or sum(row) != 3
        for row in pairs
    ):
        raise ValueError("Need three tables of 9 integer counts summing to 3 each")
    row = [None] * 3
    for (i, j), m in zip(PAIRS, pairs, strict=True):
        for r, w in (
            (i, [sum(m[t : t + 3]) for t in (0, 3, 6)]),
            (j, [sum(m[t::3]) for t in range(3)]),
        ):
            if row[r] is not None and row[r] != w:
                raise ValueError("Inconsistent row totals")
            row[r] = w
    shared, distinct, two = [], [], []
    for a, b, c in product(range(3), repeat=3):
        r, s, t = row[0][a], row[1][b], row[2][c]
        u, v, w = pairs[0][3 * a + b], pairs[1][3 * a + c], pairs[2][3 * b + c]
        lower = max(0, u + v - r, u + w - s, v + w - t)
        upper = min(u, v, w, 3 - r - s - t + u + v + w)
        if lower != upper:
            raise ValueError("No feasible integer table of three slots")
        h = lower
        common = u * t + v * s + w * r
        shared.append(h)
        distinct.append(r * s * t - common + 2 * h)
        two.append(common - 3 * h)
    # Joint feasibility is stronger than feasibility of the binary projections separately.
    if sum(shared) != 3 or min(distinct + two) < 0:
        raise ValueError("Invalid joint table")
    witness = list(
        zip(
            *(outcome for outcome, n in zip(OUTCOMES, shared, strict=True) for _ in range(n)),
            strict=True,
        )
    )
    if aligned(witness) != tuple(tuple(p) for p in pairs):
        raise ValueError("The pair counts have no common realization")
    a = tuple(x + y for x, y in zip(shared, distinct, strict=True))
    return dict(
        shared=tuple(shared),
        distributed=tuple(distinct),
        A=a,
        B=tuple(two),
        iid=tuple(x + y for x, y in zip(a, two, strict=True)),
    )


def change(pairs):
    """Signed A−B masses in integer eighteenths, without a reference label."""
    counts = reconstruct(pairs)
    diff = [2 * a - b for a, b in zip(counts["A"], counts["B"], strict=True)]
    yes = no = failure = 0
    for v, m in zip(OUTCOMES, diff, strict=True):
        if None in v:
            failure += m
        elif sum(v) >= 2:
            yes += m
        else:
            no += m
    return dict(yes=yes, no=no, deferred=failure, unanimous_no=diff[0], unanimous_yes=diff[13])
