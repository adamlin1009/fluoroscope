"""Four-page technical briefing. No reference outcomes or signed contrasts."""

from io import BytesIO
from itertools import permutations

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from common import N
from report import NAMES, TASK_NAMES
from roster import VERSION

PAPER = "#fcfbf8"
INK = "#162733"
BODY = "#2a4050"
MUTED = "#526470"
RULE = "#c9d2d0"
FAINT = "#e2e7e4"
TEAL = "#006d68"
BLUE = "#395d99"
GOLD = "#ae4f20"
W, H = 612, 792
LEFT, RIGHT = 44, 568
SANS = "DejaVu Sans"
SERIF = "DejaVu Serif"
MONO = "DejaVu Sans Mono"
META = {
    "Title": "When three reviewers read the same draft | Pilot feasibility",
    "Author": "Fluoroscope",
    "CreationDate": None,
    "ModDate": None,
}


class Page:
    def __init__(self, i, section):
        self.fig = plt.figure(figsize=(W / 72, H / 72), dpi=72, facecolor=PAPER)
        self.text(LEFT, 39, "FLUOROSCOPE", 9, TEAL, True)
        self.text(148, 39, "/   DRAFT REVIEW     •     LOCAL PILOT", 8.2, MUTED)
        self.text(RIGHT, 39, section.upper(), 8.2, INK, True, "right")
        self.line(LEFT, 51, RIGHT, 51, INK, 1)
        self.line(LEFT, 744, RIGHT, 744)
        self.text(LEFT, 761, "PILOT ONLY     /     EVALUATION SET SEALED", 8.0, MUTED, True)
        self.text(
            RIGHT, 761, f"{VERSION.upper()}     /     {i:02d}   OF   04", 8.0, TEAL, True, "right"
        )

    def text(self, x, y, s, fs=10, color=BODY, bold=False, ha="left", font=SANS):
        return self.fig.text(
            x / W,
            1 - y / H,
            str(s),
            fontsize=fs,
            fontfamily=font,
            fontweight="bold" if bold else "normal",
            color=color,
            ha=ha,
            va="baseline",
        )

    def line(self, x0, y0, x1, y1, col=RULE, lw=0.65):
        self.fig.add_artist(
            Line2D(
                [x0 / W, x1 / W],
                [1 - y0 / H, 1 - y1 / H],
                lw=lw,
                color=col,
                solid_capstyle="butt",
                transform=self.fig.transFigure,
            )
        )

    def rect(self, x, y, w, h, c):
        self.fig.add_artist(
            Rectangle(
                (x / W, 1 - (y + h) / H),
                w / W,
                h / H,
                transform=self.fig.transFigure,
                linewidth=0,
                facecolor=c,
            )
        )

    def paragraph(self, x, y, width, s, fs=10, leading=14, color=BODY):
        renderer = self.fig.canvas.get_renderer()
        txt = self.text(x, y, "", fs, color)
        line = ""
        for word in s.split():
            txt.set_text((line + " " + word).strip())
            if txt.get_window_extent(renderer=renderer).width > width - 1 and line:
                txt.set_text(line)
                y += leading
                line = word
                txt = self.text(x, y, line, fs, color)
            else:
                line = txt.get_text()
        return y

    def sub(self, y, s, x=LEFT, color=TEAL):
        self.text(x, y, s.upper(), 8.5, color, True)

    def row(self, y, labels, xs, fs=10, head=False, highlight=False):
        for i, (x, s) in enumerate(zip(xs, labels, strict=True)):
            c = MUTED if head else ((TEAL if highlight else INK) if i else BODY)
            self.text(x, y, s, fs, c, head or highlight, ha="right" if i else "left")
        self.line(LEFT, y + 7, RIGHT, y + 7, RULE if head else FAINT)

    def check(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        boxes = []
        for t in self.fig.texts:
            if not t.get_text():
                continue
            b = t.get_window_extent(renderer=renderer)
            if b.x0 < LEFT - 1 or b.x1 > RIGHT + 1:
                raise ValueError(f"Text outside margin: {t.get_text()}")
            for box, prev in boxes:
                if b.overlaps(box) and min(b.y1, box.y1) - max(b.y0, box.y0) > 1.1:
                    raise ValueError(f"Overlapping labels: {prev} and {t.get_text()}")
            boxes.append((b, t.get_text()))


def diagram(p, x, y, order, color):
    for i in range(3):
        for j in range(3):
            p.rect(x + j * 14, y + i * 14, 12.5, 12.5, color if order[i] == j else FAINT)


def overview(data, rows):
    p = Page(1, "Design")
    p.text(LEFT, 95, "When three reviewers", 28.4, INK, font=SERIF)
    p.text(LEFT, 129, "read the same draft", 28.4, INK, font=SERIF)
    p.paragraph(
        LEFT,
        157,
        520,
        "Can the majority change when each reader sees the same mix of advice? "
        "For each question Qwen wrote three drafts. Llama, Gemma and Mistral reviewed "
        "each one separately with access to the complete table or passage.",
        11,
        15,
    )
    p.sub(222, "Shared  /  3 assignments")
    p.sub(222, "Distributed  /  6 assignments", 236, BLUE)
    for j in range(3):
        diagram(p, LEFT + 54 * j, 238, (j, j, j), TEAL)
    for j, order in enumerate(permutations(range(3))):
        diagram(p, 236 + 55 * j, 238, order, BLUE)
    p.text(LEFT, 300, "One draft goes to all readers.", 9.3, TEAL)
    p.text(236, 300, "Each reader gets a different slot. Text may repeat.", 9.3, BLUE)
    p.paragraph(
        LEFT,
        323,
        520,
        "Each square grid uses the same nine recorded judgments. Rows are readers, columns are drafts "
        "and the colored cells vote. Average the panels within each policy. Every reader then sees each "
        "draft one third of the time, so expected individual accuracy is identical on every complete grid.",
        9.6,
        13,
    )
    p.line(LEFT, 368, RIGHT, 368, INK)
    p.sub(390, "What the pilot collected")
    xs = [LEFT, 451, RIGHT]
    p.row(413, ["Source-level counts", "TabFact", "BoolQ"], xs, 9, True)
    for idx, (name, k) in enumerate(
        [
            ("Eligible groups after source checks", "eligible"),
            ("Sampled groups", "groups"),
            ("Three valid drafts", "writer_complete"),
            ("At least two draft texts identical", "any_duplicate"),
            ("All three draft texts identical", "triplicate"),
            ("Draft verdicts disagree", "writer_verdict_disagreement"),
            ("Complete nine-vote grids", "complete"),
            ("Complete sets of six verdict-only checks", "signal_complete"),
        ]
    ):
        p.row(
            436 + 21 * idx, [name, *[f"{r[k]:,}" for r in rows]], xs, 9.7, highlight=k == "complete"
        )
    p.sub(623, "Why the labels stay separate")
    p.paragraph(
        LEFT,
        645,
        522,
        "This pilot measures feasibility and sets sample sizes. Both new rosters were fixed before "
        f"unaided review accuracy determined the choice of {NAMES[data['reader']]} for the pooled control. No references were "
        "joined to the nine-vote grids. The pilot gives no estimate of which routing policy is more accurate.",
        10.1,
        14,
    )
    p.paragraph(
        LEFT,
        706,
        520,
        "Training pools only. One group contributes one paired observation, even when its drafts repeat. "
        "The separate technical cohort is excluded. Acquisition and grouping are detailed in the local log.",
        8.8,
        12,
        MUTED,
    )
    return p


def sensitivity(rows):
    p = Page(2, "Feasibility")
    p.text(LEFT, 91, "How often can routing matter?", 24, INK, font=SERIF)
    p.paragraph(
        LEFT,
        119,
        520,
        "If at most one reader changes across draft slots, the two policies have exactly the same "
        "majority probability. Even when several readers change, some shifts can cancel.",
        10.5,
        14,
    )
    p.sub(166, "Changing readers per complete grid")
    p.text(
        LEFT,
        185,
        "Bar lengths show counts on a common scale from 0 to 192. The numbers are groups.",
        9,
        MUTED,
    )
    for j, r in enumerate(rows):
        x = LEFT + j * 270
        color = [TEAL, BLUE][j]
        p.text(x, 211, TASK_NAMES[r["task"]], 11, color, True)
        p.text(x + 252, 211, f"{r['complete']} complete", 9.2, MUTED, False, "right")
        for i, label in enumerate(["None", "One", "Two", "Three"]):
            count = r[f"varying_{i}"]
            y = 222 + i * 20
            p.text(x, y + 8.5, label, 9.6)
            p.rect(x + 48, y, 161, 9, FAINT)
            if count:
                p.rect(x + 48, y, count / N * 161, 9, color)
            p.text(x + 252, y + 8.5, str(count), 9.6, INK, True, "right")
    xs = [LEFT, 447, RIGHT]
    p.row(323, ["Where a change is possible", "TabFact", "BoolQ"], xs, 9, True)
    for i, (name, k) in enumerate(
        [
            ("Two or more readers change", "two_or_more"),
            ("Majority probability shifts by 1/6", "one_sixth"),
            ("Majority probability shifts by 1/3", "one_third"),
            ("At least two switch under verdict-only advice", "signal_two_or_more"),
        ]
    ):
        p.row(346 + 21 * i, [name, *[r[k] for r in rows]], xs, 9.6)
    p.sub(446, "Absolute ceiling on these cases")
    for j, r in enumerate(rows):
        x = LEFT + j * 270
        color = [TEAL, BLUE][j]
        p.text(x, 483, f"{r['ceiling_pp']:.3f} pp", 22, color, True)
        p.text(x + 252, 483, TASK_NAMES[r["task"]], 10.3, color, True, "right")
    p.paragraph(
        LEFT,
        506,
        520,
        "For each group take the absolute change, maximizing over any missing votes, then average. "
        "This bounds the net gain or loss on these grids. It cannot tell us the sign or constrain the next sample. "
        "One percentage point is the target effect.",
        9.8,
        13.5,
    )
    p.line(LEFT, 555, RIGHT, 555, INK)
    p.sub(578, "Proposed fresh evaluation")
    xs = [LEFT, 210, 311, 434, RIGHT]
    p.row(
        601,
        ["Corpus", "Fresh groups", "2nd moment bound", "Detectable effect", "At pilot validity"],
        xs,
        8.5,
        True,
    )
    for j, r in enumerate(rows):
        p.row(
            625 + j * 23,
            [
                TASK_NAMES[r["task"]],
                f"{r['planned']:,}",
                f"{r['u']:.5f}",
                f"{r['mde_pp']:.3f} pp",
                f"{r['mde_with_missing_pp']:.3f} pp",
            ],
            xs,
            9.6,
        )
    p.paragraph(
        LEFT,
        679,
        521,
        "Each corpus is sized separately at 80% nominal power and a two-sided 5% test. The upper bound "
        "on the second moment includes a one-sided Hoeffding allowance. The last column assumes the observed completion "
        "rate carries over. Discrete, rare changes and correlated groups can affect actual power.",
        9.1,
        12.8,
        MUTED,
    )
    return p


def timing(data, tables, rows, lock):
    p = Page(4, "Resources")
    p.text(LEFT, 91, "How long would a full run take?", 24, INK, font=SERIF)
    p.paragraph(
        LEFT,
        118,
        517,
        "The pilot used local 8-bit MLX weights on one M3 Pro. Each model ran separately. "
        "The projection keeps that schedule and uses each corpus’s measured time per case.",
        10.4,
        14,
    )
    plan = data["planned"]
    for x, label, s in [
        (LEFT, "Fresh groups", f"{plan['fresh']:,}"),
        (205, "Nominal calls", f"{plan['fresh_calls']:,}"),
        (380, "Active device time", f"{plan['hours_inference']:.1f} h"),
    ]:
        p.sub(166, label, x)
        p.text(x, 198, s, 21, INK, True)
    xs = [LEFT, 243, 352, 469, RIGHT]
    p.row(
        227, ["Corpus", "Pilot s / case", "95th pct (s)", "Future calls", "Device h"], xs, 8.8, True
    )
    for j, r in enumerate(rows):
        task = r["task"]
        p.row(
            249 + j * 21,
            [
                TASK_NAMES[task],
                f"{r['seconds']:.2f}",
                f"{data['tasks'][task]['p95_s']:.2f}",
                f"{r['nominal_future_calls']:,}",
                f"{r['projected_device_hours']:.2f}",
            ],
            xs,
            9.6,
        )
    p.paragraph(
        LEFT,
        298,
        520,
        f"At pilot retry and skip rates, allow roughly {plan['calls_observed_rate']:,.0f} model executions. "
        f"Scaling the observed share of time for loading and per-case checks gives {plan['hours_with_pilot_overhead']:.1f} hours. "
        "This second estimate scales fixed costs too. Neither includes interruptions or equipment changes.",
        9.2,
        12.8,
        MUTED,
    )
    p.line(LEFT, 343, RIGHT, 343, INK)
    p.sub(365, "Four nominal calls, two different budgets")
    xs = [LEFT, 310, 395, 483, RIGHT]
    p.row(
        388,
        ["Average per question", "Calls", "Input tokens", "Generated", "Trace s"],
        xs,
        8.8,
        True,
    )
    for j, r in enumerate([z for z in tables["workflows"] if z["policy"] in ("shared", "pooled")]):
        name = TASK_NAMES[r["task"]] + (
            "  /  1 draft, 3 readers" if r["policy"] == "shared" else "  /  3 drafts, 1 reader"
        )
        p.row(
            410 + 21 * j,
            [
                name,
                f"{r['attempts']:.2f}",
                f"{r['prompt']:,.0f}",
                f"{r['completion']:.1f}",
                f"{r['trace_seconds']:.2f}",
            ],
            xs,
            9.4,
        )
    p.paragraph(
        LEFT,
        497,
        520,
        f"{NAMES[data['reader']]} receives all drafts in the pooled workflow. Calls include actual retries and skips. "
        "Trace time reuses observed batch timings. It includes work on concurrent rows and cannot establish standalone "
        "latency or financial cost. See workflows.csv for all controls.",
        9.2,
        12.8,
        MUTED,
    )
    p.line(LEFT, 542, RIGHT, 542, INK)
    p.sub(564, "Measured pilot resources and scope")
    combined = data["all"]
    p.paragraph(
        LEFT,
        585,
        520,
        f"The retained pilot used {combined['requests']:,} requests, {combined['repairs']:,} model retries "
        f"and {combined['layout_only']:,} text-only layout corrections. With token repeat checks, this totals "
        f"{data['total_measured_calls']:,} model executions over {data['runtime_s'] / 3600:.2f} hours including checks and "
        f"model loads. Peak Metal allocation was {max(combined['metal_peak_gib'], data['repeats']['metal_peak_gib']):.2f} GiB.",
        9.65,
        13.5,
    )
    p.paragraph(
        LEFT,
        649,
        521,
        "An earlier 48-case check revealed formatting failures. Its full cohort is quarantined and "
        "excluded here. The local report and research log include that run, the revised protocol, raw record checksums "
        "and the two proposed evaluation rosters.",
        9.2,
        12.9,
        MUTED,
    )
    p.text(
        LEFT,
        708,
        "Roster commitment  /  " + lock["roster_locked_at"][:19].replace("T", " ") + " UTC",
        8.1,
        TEAL,
        True,
    )
    p.text(LEFT, 722, "Pilot seal  " + lock["seal"], 7.9, MUTED, font=MONO)
    return p


def save_new(file, blob):
    if file.exists():
        if file.read_bytes() != blob:
            raise RuntimeError("Existing rendering differs from this build")
    else:
        with file.open("xb") as out:
            out.write(blob)


def draw(out, data, tables, rows, lock):
    with mpl.rc_context(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.hinting": "none",
            "pdf.use14corefonts": False,
            "savefig.bbox": "standard",
        }
    ):
        pages = [
            overview(data, rows),
            sensitivity(rows),
            responsiveness(tables["opportunity"]),
            timing(data, tables, rows, lock),
        ]
        blob = BytesIO()
        try:
            with PdfPages(blob, metadata=META) as pdf:
                for page in pages:
                    page.check()
                    if data.get("fixture"):
                        page.fig.text(
                            0.5,
                            0.5,
                            "SYNTHETIC  •  TEST ONLY",
                            ha="center",
                            va="center",
                            fontsize=28,
                            color=GOLD,
                            alpha=0.32,
                            rotation=32,
                            fontweight="bold",
                        )

                    pdf.savefig(page.fig, facecolor=PAPER)
            save_new(out / "pilot.pdf", blob.getvalue())
            for i, page in enumerate(pages):
                buf = BytesIO()
                page.fig.savefig(
                    buf,
                    format="png",
                    dpi=300,
                    facecolor=PAPER,
                    metadata={"Software": "Fluoroscope"},
                )
                save_new(out / f"pilot-{i + 1}.png", buf.getvalue())
        finally:
            for page in pages:
                plt.close(page.fig)


def responsiveness(extra):
    from opportunity import PATTERN_NAMES

    p = Page(3, "Exploratory check")
    p.text(LEFT, 91, "When draft verdicts disagree", 24, INK, font=SERIF)
    p.paragraph(
        LEFT,
        118,
        518,
        "A change in the probability of a majority creates room for accuracy to change. "
        "These counts use no reference labels. Each denominator is the number of complete grids in its group.",
        10.4,
        14,
    )
    p.sub(164, "Grids where routing changes the majority probability")
    for i, (t, label) in enumerate(TASK_NAMES.items()):
        color = [TEAL, BLUE][i]
        top = 191 + i * 103
        p.text(LEFT, top, label, 11, color, True)
        p.text(RIGHT, top, "Count   /   Complete", 8.2, MUTED, True, "right")
        for j, k in enumerate(["identical", "same_verdict", "different_verdicts"]):
            group = extra[t]["patterns"].get(k, {})
            n = group.get("complete", 0)
            count = group.get("mobile", 0)
            y = top + 20 + j * 21
            p.text(LEFT, y, PATTERN_NAMES[k], 9.6)
            p.rect(207, y - 8, 235, 9, FAINT)
            if count:
                p.rect(207, y - 8, 235 * count / n, 9, color)
            p.text(RIGHT, y, f"{count}  /  {n}" if n else "—", 10, color, True, "right")
    p.paragraph(
        LEFT,
        383,
        519,
        "Bars range from 0% to 100%. The grouping was added after examining unsigned counts. "
        "A conflict may signal a difficult question. The comparison cannot identify a causal effect of disagreement.",
        9,
        12.5,
        MUTED,
    )
    p.line(LEFT, 418, RIGHT, 418, INK)
    p.sub(441, "How much movement could still be plausible?")
    p.paragraph(
        LEFT,
        462,
        520,
        "For a single group, the largest shift is 1/3. If a shift is possible in a fraction q of groups, "
        "the absolute mean effect cannot exceed q / 3. Caps use one-sided 95% binomial limits for q.",
        9.85,
        13.6,
    )
    xs = [LEFT, 203, 311, 465, RIGHT]
    p.row(525, ["Corpus", "Complete only", "95% cap", "Any completion", "95% cap"], xs, 8.9, True)
    for j, (t, label) in enumerate(TASK_NAMES.items()):
        cells = [label]
        for key in ("complete_only", "any_completion"):
            group = extra[t][key]
            cells.extend(
                (f"{group['events']} / {group['groups']}", f"{group['magnitude_cap_pp']:.3f} pp")
            )
        p.row(549 + 23 * j, cells, xs, 9.75)
    p.paragraph(
        LEFT,
        599,
        520,
        "The last two columns count a group if at least one completion of its missing votes permits a shift. "
        "The calculation allows all such cases to move in the same direction. It assumes independent draws from an unchanged population.",
        9.5,
        13.6,
    )
    p.sub(657, "Interpretation")
    p.paragraph(
        LEFT,
        679,
        520,
        "These exploratory bounds concern the size of a possible effect. The pilot cannot establish whether distribution "
        "helps or hurts. Whole-document overlap, changed prompts or different models can limit transfer. The two evaluation rosters remain unchanged.",
        9.5,
        13.5,
    )
    return p
