"""Independent assignment recount on a single JSON-style input.

No file access, random draws, model imports, or production scoring dependencies.
The three entries of every result are correct, incorrect and deferred probability
per original input. Reader 1 (zero-based) is the pilot-selected Gemma.
"""

from fractions import Fraction
from itertools import product
from numbers import Real

_SLOTS = range(3)


def _probability(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError("Expected a probability in [0, 1]")
    return Fraction(str(value))


def _binary(value):
    if type(value) is not int or value not in (0, 1):
        raise ValueError("Expected a binary integer")
    return value


def _vector(values, length=3):
    if not isinstance(values, (list, tuple)) or len(values) != length:
        raise ValueError(f"Expected {length} positions")
    return tuple(None if v is None else _binary(v) for v in values)


def _matrix(values, columns):
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ValueError("Expected three readers")
    return [_vector(row, columns) for row in values]


def _majority(a, b, c):
    if None in (a, b, c):
        return None
    return a if a == b else c


def _mass(decisions, label):
    n = len(decisions)
    return tuple(Fraction(decisions.count(value), n) for value in (label, 1 - label, None))


def matched_rate(rows):
    """Recompute within each task and each resample, retaining repeated draws.

    If no writer triple is valid, neither review policy can act. Use zero as a
    harmless internal weight in that case. The conditional rate is undefined.
    """
    eligible = disputed = 0
    for row in rows:
        a, b, c = _vector(row["drafts"])
        if None not in (a, b, c):
            eligible += 1
            disputed += int(not (a == b == c))
    return Fraction(disputed, eligible) if eligible else Fraction(0)


def exact_policies(row, r):
    """Enumerate assignments with rational masses, including failed slots.

    A missing writer blocks its column and pooling. Sharing needs only the
    selected column. Sampling with replacement needs only its selected cells.
    The random trigger is independent of dispute among valid writer triples.
    """
    label = _binary(row["label"])
    rate = _probability(r)
    drafts = _vector(row["drafts"])
    blind = _vector(row["blind"])
    votes = _matrix(row["votes"], 3)
    pooled = _vector([row["pooled"]], 1)[0]
    valid = None not in drafts

    def vote(reader, slot):
        return None if drafts[slot] is None else votes[reader][slot]

    # Count index triples, even when two drafts or two reviews are identical.
    shared, distributed, iid = [], [], []
    for i, j, k in product(_SLOTS, repeat=3):
        decision = _majority(vote(0, i), vote(1, j), vote(2, k))
        iid.append(decision)
        if i == j == k:
            shared.append(decision)
        elif i != j and i != k and j != k:
            distributed.append(decision)
    decisions = {
        "gemma": [blind[1]],
        "blind_panel": [_majority(*blind)],
        "writer": [_majority(*drafts)],
        "shared": shared,
        "distributed": distributed,
        "pooled": [pooled if valid else None],
        "copy": drafts,
        "iid": iid,
        "one_reader": [_majority(vote(j, 0), vote(j, 1), vote(j, 2)) for j in _SLOTS],
    }
    result = {name: _mass(values, label) for name, values in decisions.items()}
    review, writer = result["distributed"], result["writer"]
    result["adaptive"] = review if valid and len(set(drafts)) > 1 else writer
    result["random"] = tuple(rate * x + (1 - rate) * y for x, y in zip(review, writer, strict=True))
    return result


def policies(row, r):
    """Return the eleven probability triples as floats for numerical comparison."""
    return {k: tuple(map(float, v)) for k, v in exact_policies(row, r).items()}


def controlled(row, p):
    """Exact shared and independent agreement under hypothetical error rate p.

    As specified for the controlled comparison, use only complete 3 × 2
    response grids. No natural draft, blind or pooled verdict is required.
    """
    label = _binary(row["label"])
    p = _probability(p)
    signals = _matrix(row["signals"], 2)
    if any(None in pair for pair in signals):
        return None

    def common(verdict):
        return _majority(*(pair[verdict] for pair in signals)) == label

    shared = (1 - p) * common(label) + p * common(1 - label)
    a, b, c = (
        (1 - p) * (pair[label] == label) + p * (pair[1 - label] == label) for pair in signals
    )
    # Under independent recommendations, the first two readers are either
    # both right or split with the third reader right.
    independent = a * b + (a * (1 - b) + b * (1 - a)) * c
    return shared, independent
