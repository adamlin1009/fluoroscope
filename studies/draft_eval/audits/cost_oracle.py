"""Label-free deployment work recount using inclusion weights and latency tails.

The only behavioral inputs are the three writer verdicts and the task's review
rate. A failed reader is still a dispatched request. Advice-only acquisition
calls have no role in deployment. No production imports or assignment plans.
"""

from math import fsum, isfinite, prod
from numbers import Real

_ADDITIVE = ("requests", "retries", "layout", "input", "generated")
_SLOTS = range(3)


def chain(call):
    """Collapse one raw request and optional serial retry, counting stop IDs."""
    attempts = call["attempts"]
    layout = call.get("layout") is not None
    if len(attempts) not in (1, 2) or (layout and len(attempts) == 2):
        raise ValueError("Expected a single request with at most one repair")
    prompt = generated = 0
    seconds = []
    for a in attempts:
        n = len(a["output_ids"])
        if n < 1 or n != a["output_tokens"] or a["input_tokens"] < 1:
            raise ValueError("Inconsistent token counts")
        if not isfinite(a["seconds"]) or a["seconds"] <= 0:
            raise ValueError("Invalid duration")
        prompt += a["input_tokens"]
        generated += n
        seconds.append(a["seconds"])
    return [1, int(len(attempts) == 2), int(layout), prompt, generated, fsum(seconds)]


def _review_time(times, distinct):
    """Integrate P(panel runs and its longest chain takes at least t).

    Columns for invalid writers are absent. The denominator still counts the
    original 27 independent triples or 6 permutations, including skipped work.
    """
    m = len(times[0])
    if distinct and m < 3:
        return 0.0
    active, denominator = (6, 6) if distinct else (m**3, 27)
    previous = 0.0
    areas = []
    for t in sorted({x for row in times for x in row}):
        earlier = [[int(x < t) for x in row] for row in times]
        if distinct:
            # Permanent of the indicator matrix counts faster bijections.
            (a, b, c), (d, e, f), (g, h, i) = earlier
            fast = a * (e * i + f * h) + b * (d * i + f * g) + c * (d * h + e * g)
        else:
            fast = prod(map(sum, earlier))
        areas.append((t - previous) * (active - fast))
        previous = t
    return fsum(areas) / denominator


def costs(row, work, rate):
    """Return all eleven operational work summaries for one source group.

    Each work vector is [requests, retries, layout, input, generated, seconds].
    Supply the dispute fraction among valid triples for this task or resample.
    Invalid writers block only assignments requiring those slots.
    """
    drafts = row["drafts"]
    if len(drafts) != 3 or any(
        x is not None and (type(x) is not int or x not in (0, 1)) for x in drafts
    ):
        raise ValueError("Expected exactly three binary or missing writer verdicts")
    if isinstance(rate, bool) or not isinstance(rate, Real) or not 0 <= rate <= 1:
        raise ValueError("Invalid trigger probability")

    def lookup(key):
        if key not in work:
            raise ValueError(f"Missing required work for {key}")
        v = work[key]
        if len(v) != 6 or v[0] != 1 or any(not isfinite(x) or x < 0 for x in v):
            raise ValueError(f"Invalid work for {key}")
        return v

    writers = [lookup(f"w{j}") for j in _SLOTS]
    blind = [lookup(f"{i}.blind") for i in _SLOTS]
    valid = [j for j in _SLOTS if drafts[j] is not None]
    m = len(valid)
    cells = [lookup(f"{i}.d{j}") for i in _SLOTS for j in valid]
    times = [[v[5] for v in cells[i * m : (i + 1) * m]] for i in _SLOTS]
    pooled = [lookup("pooled")] if m == 3 else []

    def project(seconds, *groups):
        # Each weight is the marginal dispatch probability of every member.
        result = {
            k: fsum(p * fsum(v[j] for v in vectors) for p, vectors in groups)
            for j, k in enumerate(_ADDITIVE)
        }
        result["seconds"] = seconds
        result["calls"] = result["requests"] + result["retries"]
        result["tokens"] = result["input"] + result["generated"]
        return result

    bank_time = max(v[5] for v in writers)
    one_time = fsum(v[5] for v in writers) / 3
    shared_time = fsum(map(max, zip(*times, strict=True))) / 3
    bijection_time = _review_time(times, distinct=True)
    row_time = fsum(map(max, times)) / 3 if m == 3 else 0.0
    bank, single = (1, writers), (1 / 3, writers)

    def distributed(trigger):
        p = float(trigger) if m == 3 else 0.0
        return project(bank_time + p * bijection_time, bank, (p / 3, cells))

    return {
        "gemma": project(blind[1][5], (1, [blind[1]])),
        "blind_panel": project(max(v[5] for v in blind), (1, blind)),
        "writer": project(bank_time, bank),
        "copy": project(one_time, single),
        "pooled": project(bank_time + (pooled[0][5] if pooled else 0), bank, (1, pooled)),
        "shared": project(one_time + shared_time, single, (1 / 3, cells)),
        "distributed": distributed(1),
        "one_reader": project(bank_time + row_time, bank, (1 / 3 if m == 3 else 0, cells)),
        # Each valid cell can pair with any two valid slots, including repeats.
        "iid": project(bank_time + _review_time(times, False), bank, (m**2 / 27, cells)),
        "adaptive": distributed(len(set(drafts)) > 1),
        "random": distributed(rate),
    }
