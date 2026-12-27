"""Vector panels reused unchanged in the report and the standalone figures."""

from math import ceil
from printkit import (
    INK,
    INDIGO,
    MUTED,
    MID,
    SEA,
    RUST,
    WH,
    RULE,
    TEXT,
    TINT,
    PALE,
    SKY,
    SANS,
    BOLD,
    TASKS,
    NAME,
    INKS,
)

NAMES = {
    "gemma": "Gemma alone",
    "blind_panel": "Blind majority",
    "copy": "One draft",
    "writer": "Writer majority",
    "shared": "Shared draft",
    "distributed": "Distributed",
    "adaptive": "Adaptive",
    "random": "Matched random",
    "iid": "Independent slots",
    "one_reader": "One reader",
    "pooled": "Pooled Gemma",
}


def signed(n, d=2):
    return f"{n:+.{d}f}" if abs(n) >= 0.5 * 10**-d else f"{0:.{d}f}"


def assignment(p, data=None):
    p.text(0, 12, "One question, three drafts and nine isolated reviews", 12, INK, BOLD)
    p.text(
        0,
        29,
        "Each reader checks the original source and one draft per call. A filled cell is a vote used in the panel.",
        8.85,
        MID,
    )
    for j, (title, role, c, _tint) in enumerate(
        [
            ("Shared", "One of three columns", SEA, TINT),
            ("Distributed", "One of six permutations", INDIGO, SKY),
        ]
    ):
        with p.shift(j * 267, 43):
            p.box(0, 0, 253, 141, PALE)
            p.text(11, 19, title, 10, c, BOLD)
            p.text(242, 19, role, 8, MID, SANS, "right")
            for k in range(3):
                p.text(103 + k * 55, 41, f"Draft {k + 1}", 8.4, INK, BOLD, "center")
            for i, m in enumerate(["Llama", "Gemma", "Mistral"]):
                p.text(11, 62 + i * 24, m, 8.6, TEXT)
                for k in range(3):
                    chosen = k == (1 if j == 0 else (i + 1) % 3)
                    p.box(78 + k * 55, 48 + i * 24, 50, 20, c if chosen else WH)
                    p.dot(103 + k * 55, 58 + i * 24, 2.7, WH if chosen else RULE)
            p.text(
                126.5,
                132,
                "All receive draft 2" if not j else "Each receives a different slot",
                8.2,
                MID,
                SANS,
                "center",
            )
    p.text(
        260,
        205,
        "Every reader sees each draft with probability 1/3 under both policies.",
        9.4,
        INK,
        BOLD,
        "center",
    )


def endpoints(r):
    x = r["reference"]["primary_distinct_minus_shared"]
    yield x["gain_pp"], *x["paired_percentiles_pp"]
    for k in ("writer", "random", "distributed"):
        z = r["operational"]["comparisons"][k]["correct"]
        yield tuple(100 * z[v] for v in ("mean", "low", "high"))


def effects(p, data):
    pairs = {t: list(endpoints(data[t])) for t in TASKS}
    p.text(0, 11, "Difference in correct decisions per 100 inputs", 10.2, INK, BOLD)
    for i, t in enumerate(TASKS):
        x = 382 + 74 * i
        p.dot(x, 8, 3, INKS[t], ["circle", "diamond"][i])
        p.text(x + 8, 11, NAME[t], 8.3, INKS[t], BOLD)
    x0, x1 = 163, 365
    lo, hi = (
        min(x[1] for a in pairs.values() for x in a),
        max(x[2] for a in pairs.values() for x in a),
    )
    step = next(
        a for a in [0.25, 0.5, 1, 2, 4, 5, 10, 20, 50] if (max(hi, 1) - min(-0.5, lo)) / a <= 6.5
    )
    left = -ceil(max(-lo, 0.5) / step) * step
    right = ceil(max(1, hi) / step) * step

    def xx(v):
        return x0 + (x1 - x0) * (v - left) / (right - left)

    for tick in range(round((right - left) / step) + 1):
        v = left + step * tick
        p.rule(xx(v), 29, xx(v), 219, INK if v == 0 else RULE, 1 if v == 0 else 0.45)
        p.text(xx(v), 232, f"{v:g}", 8, MUTED, SANS, "center")
    p.text(0, 32, "Comparison", 8.1, MUTED, BOLD)
    p.text(414, 32, "Estimate", 8.0, MUTED, BOLD, "right")
    p.text(519, 32, "95% interval", 8, MUTED, BOLD, "right")
    for i, (label, detail) in enumerate(
        [
            ("Distributed vs shared", "Complete grids"),
            ("Adaptive vs writers", "All inputs"),
            ("Adaptive vs random", "Matched trigger rate"),
            ("Adaptive vs distributed", "All inputs"),
        ]
    ):
        y = 54 + i * 46
        p.rule(0, y - 16, 520, y - 16, RULE, 0.5)
        p.text(0, y + 1, label, 8.65, INK, BOLD)
        p.text(0, y + 15, detail, 8.15, MID)
        if i in (0, 3):
            point = 1.0 if i == 0 else -0.5
            p.rule(xx(point), y - 12, xx(point), y + 24, RUST, 1.25, (3, 2))
        for j, t in enumerate(TASKS):
            center, a, b = pairs[t][i]
            v = y + j * 15 - 2
            col = INKS[t]
            p.whisker(xx(a), xx(b), v, col)
            p.dot(xx(center), v, 3.4, col, "circle" if not j else "diamond")
            p.text(414, v + 2.8, signed(center), 8.75, col, BOLD, "right")
            p.text(519, v + 2.8, f"[{signed(a)}, {signed(b)}]", 8.5, INK, SANS, "right")
    p.rule(0, 218, 520, 218, RULE, 0.5)
    p.rule(0, 250, 17, 250, RUST, 1.25, (3, 2))
    p.text(
        23,
        253,
        "Thresholds mark +1 point for distribution and -0.5 point for adaptive noninferiority.",
        8.4,
        MID,
    )


def stress(p, data):
    curves = {t: data[t]["advice"]["curve"] for t in TASKS}
    effects = [q["complete_gain"] for curve in curves.values() for q in curve]
    peak = max(abs(x) for e in effects for x in e["paired_percentiles_pp"])
    step = next(
        v for v in [0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 3, 5, 10, 20] if peak / v <= 2.8
    )
    n = max(1, ceil(peak / step + 0.15))
    p.text(0, 11, "Independent minus shared advice", 10.3, INK, BOLD)
    p.text(520, 11, "Change in majority agreement (pp)", 8.4, MID, SANS, "right")
    for j, t in enumerate(TASKS):
        col = INKS[t]
        with p.shift(j * 266, 22):
            p.text(0, 12, NAME[t], 9.4, col, BOLD)
            p.text(251, 12, f"{data[t]['advice']['complete']:,} complete", 8.1, MID, SANS, "right")

            def xx(a):
                return 37 + 210 * a

            def yy(b):
                return 96 - 66 * b / (n * step)

            for k in range(-n, n + 1):
                y = yy(k * step)
                p.rule(34, y, 250, y, INK if k == 0 else RULE, 0.8 if k == 0 else 0.5)
                p.text(29, y + 2.5, f"{k * step:g}", 7.3, MID, SANS, "right")
            p.rule(xx(0.25), 24, xx(0.25), 166, RUST, 0.7, (3, 2))
            prev = None
            for index, line in enumerate(curves[t]):
                q = line["complete_gain"]
                x = xx(line["p"])
                y = yy(q["gain_pp"])
                top, bot = map(yy, q["paired_percentiles_pp"])
                if prev is not None:
                    p.rule(*prev, x, y, col, 1.4)
                prev = (x, y)
                p.rule(x, top, x, bot, col, 0.9)
                for v in [top, bot]:
                    p.rule(x - 2.2, v, x + 2.2, v, col, 0.9)
                p.dot(x, y, 3.2, col if index != 2 else RUST, "circle" if not j else "diamond")
                p.text(x, 178, f"{line['p'] * 100:.0f}", 7.7, MID, SANS, "center")
    p.text(260, 221, "Hypothetical error rate of a recommendation (%)", 8.65, MID, BOLD, "center")


def corrections(p, data):
    """Each column is conditional on the specified writer stratum."""
    keys = ("rescued", "spoiled", "lost_to_deferral")
    labels = ("Rescued errors", "Spoiled answers", "Correct to defer")
    colors = (SEA, RUST, INDIGO)
    p.text(0, 11, "What happens when a panel replaces the writer majority?", 10, INK, BOLD)
    p.text(
        0,
        28,
        "Expected transitions per 1,000 inputs within each group of writers. Each panel averages six assignments.",
        8.6,
        MID,
    )
    for j, status in enumerate(("disputed", "unanimous")):
        with p.shift(j * 267, 45):
            groups = {t: data[t]["operational"]["strata"][status] for t in TASKS}
            top = max(v[k]["among"]["high"] for v in groups.values() for k in keys) * 1000
            limit = next(
                q
                for q in [
                    1,
                    2,
                    4,
                    6,
                    8,
                    10,
                    15,
                    20,
                    25,
                    30,
                    40,
                    60,
                    80,
                    100,
                    120,
                    150,
                    200,
                    250,
                    300,
                    400,
                    500,
                    700,
                    900,
                    1000,
                ]
                if top <= q + 1e-8
            )

            def scale(n, limit=limit):
                return 88 + n * 126000 / limit

            p.text(0, 10, "Disputed drafts" if not j else "Unanimous drafts", 9.6, INK, BOLD)
            p.text(252, 10, f"Scale  0 to {limit}", 7.7, MID, SANS, "right")
            p.rule(0, 18, 252, 18, MID, 0.6)
            for i, t in enumerate(TASKS):
                g = groups[t]
                y = 33 + i * 89
                p.text(0, y, f"{NAME[t]}   (n = {g['n']:,})", 8.8, INK, BOLD)
                p.text(
                    252,
                    y,
                    f"Net  {signed(g['net']['among']['mean'] * 1000, 1)}",
                    8.4,
                    MID,
                    BOLD,
                    "right",
                )
                p.rule(scale(0), y + 7, scale(0), y + 62, RULE, 0.8)
                for k, key in enumerate(keys):
                    v = y + 18 + k * 18
                    entry = g[key]["among"]
                    p.text(0, v + 2.5, labels[k], 8, TEXT)
                    p.rule(scale(0), v, scale(limit / 1000), v, PALE, 5)
                    p.whisker(scale(entry["low"]), scale(entry["high"]), v, colors[k], 1.4)
                    p.dot(scale(entry["mean"]), v, 3.0, colors[k])
                    p.text(
                        252, v + 2.5, f"{entry['mean'] * 1000:.1f}", 8.45, colors[k], BOLD, "right"
                    )
                p.rule(0, y + 69, 252, y + 69, RULE, 0.6)


def movement(p, data):
    p.text(0, 11, "How many readers change verdict between drafts?", 10, INK, BOLD)
    p.text(
        0,
        29,
        "Complete natural grids. Reader switches are necessary but can cancel in the majority.",
        8.5,
        MID,
    )
    colors = [MUTED, INDIGO, SEA, RUST]
    for j, label in enumerate(["None", "One", "Two", "Three"]):
        x = 90 + j * 97
        p.box(x, 43, 9, 9, colors[j])
        p.text(x + 15, 51, label, 8.6, TEXT, BOLD)
    for i, t in enumerate(TASKS):
        n = data[t]["natural"]
        y = 68 + 67 * i
        p.text(0, y + 12, NAME[t], 9, INK, BOLD)
        p.text(0, y + 27, f"n = {n['n']:,}", 8.1, MID)
        x = 90
        for k, v in enumerate(n["mechanism"]["varying"]):
            w = 428 * v / n["n"]
            p.box(x, y, w, 18, colors[k])
            if w >= 46:
                p.text(x + w / 2, y + 12, f"{100 * v / n['n']:.1f}%", 8.3, WH, BOLD, "center")
            x += w
        for j, v in enumerate(n["mechanism"]["varying"]):
            p.text(90 + j * 97, y + 35, f"{v:,}  ({100 * v / n['n']:.1f}%)", 7.9, colors[j], BOLD)
        p.text(
            90,
            y + 50,
            f"{data[t]['primary']['nonzero']:,} grids change the probability of a majority YES.",
            8.3,
            INK,
        )


def efficiency(p, data):
    """Step envelope of observed policies. No interpolation between unmeasured policies."""
    p.text(0, 11, "Correct decisions versus calls", 10.3, INK, BOLD)
    p.text(
        520,
        11,
        "Horizontal steps show the best observed value within a call budget.",
        8.05,
        MID,
        SANS,
        "right",
    )
    order = list(NAMES)
    for j, t in enumerate(TASKS):
        role = data[t]["operational"]
        v = role["totals"]
        scores = {k: (s["calls"]["mean"], s["correct"]["mean"] * 1000) for k, s in v.items()}
        high = max(s for c, s in scores.values())
        low = min(s for c, s in scores.values())
        step = next(q for q in (2, 5, 10, 20, 25, 50, 100, 200, 250) if (high - low) / q < 4.75)
        bottom = -ceil(-low / step + 0.2) * step
        top = ceil(high / step + 0.2) * step

        def xx(v):
            return 32 + (v - 0.6) * 34.6

        def yy(v, bottom=bottom, top=top):
            return 156 - 120 * (v - bottom) / (top - bottom)

        with p.shift(j * 265, 15):
            col = INKS[t]
            p.text(0, 18, NAME[t], 9.5, col, BOLD)
            p.text(252, 18, "Correct per 1,000", 7.9, MID, SANS, "right")
            for k in range(round((top - bottom) / step) + 1):
                mark = bottom + step * k
                p.rule(29, yy(mark), 250, yy(mark), RULE, 0.5)
                p.text(23, yy(mark) + 2.5, f"{mark:.0f}", 7.7, MID, SANS, "right")
            for calls in range(1, 7):
                p.text(xx(calls), 170, str(calls), 7.9, MID, SANS, "center")
            frontier = sorted(scores[key] for key in role["frontier"]["calls"])
            for h, (calls, score) in enumerate(frontier):
                stop = xx(frontier[h + 1][0]) if h + 1 < len(frontier) else 250.0
                p.rule(xx(calls), yy(score), stop, yy(score), col, 1.25)
                if h + 1 < len(frontier):
                    p.rule(stop, yy(score), stop, yy(frontier[h + 1][1]), col, 1.25)
            loc = {k: (xx(a), yy(b)) for k, (a, b) in scores.items()}
            used = []
            # Labels retain identical coordinates across narrative versions.
            for k in order:
                x, y = loc[k]
                point = RUST if k == "adaptive" else col if k in role["frontier"]["calls"] else MID
                p.dot(
                    x,
                    y,
                    2.95,
                    point,
                    "diamond" if k == "adaptive" else "circle",
                    k not in role["frontier"]["calls"],
                )
                offset = []
                for dx, dy in [
                    (0, -10),
                    (0, 10),
                    (10, -6),
                    (-10, -6),
                    (10, 6),
                    (-10, 6),
                    (-13, 0),
                    (13, 0),
                    (14, -15),
                    (-14, -15),
                    (12, 15),
                    (-12, 15),
                    (0, -20),
                    (0, 20),
                    (-23, 4),
                    (20, -9),
                    (-21, -15),
                    (-21, 15),
                    (-26, 2),
                    (-8, 23),
                    (-8, -23),
                ]:
                    lx, ly = x + dx, y + dy
                    if not (33 <= lx <= 249 and 28 <= ly <= 159):
                        continue
                    if any(
                        abs(lx - ox) < 11.5 and abs(ly - oy) < 8.7
                        for ox, oy in list(loc.values()) + used
                    ):
                        continue
                    offset.append((dx * dx + dy * dy, lx, ly))
                if not offset:
                    raise ValueError("Policy label collision", t, k)
                q, u, w = min(offset)
                if q > 135:
                    p.rule(x + (u - x) * 0.25, y + (w - y) * 0.25, u, w, MUTED, 0.45)
                used.append((u, w))
                p.box(u - 5.3, w - 4.15, 10.6, 8.3, WH)
                p.text(u, w + 2.4, str(order.index(k) + 1), 7.5, point, BOLD, "center")
    p.text(260, 201, "Expected model calls per input, including retries", 8.4, MID, BOLD, "center")
    for i, k in enumerate(order):
        x = (i % 4) * 130
        y = 219 + 13 * (i // 4)
        p.text(x + 13, y, str(i + 1), 7.8, RUST if k == "adaptive" else MID, BOLD, "right")
        p.text(
            x + 18,
            y,
            NAMES[k],
            7.95,
            RUST if k == "adaptive" else TEXT,
            BOLD if k == "adaptive" else SANS,
        )
