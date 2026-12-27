"""Small vector drawing helpers in typographic points, with strict line widths."""

from pathlib import Path
from io import BytesIO
from contextlib import contextmanager

from matplotlib import get_data_path
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
import pypdfium2 as pdfium


SANS = "DV"
BOLD = "DVb"
MONO = "DM"
SERIF = "ST"
HEAD = "STb"
ITAL = "STi"
for name, face in (
    (SANS, "DejaVuSans"),
    (BOLD, "DejaVuSans-Bold"),
    (MONO, "DejaVuSansMono"),
    (SERIF, "STIXGeneral"),
    (HEAD, "STIXGeneralBol"),
    (ITAL, "STIXGeneralItalic"),
):
    pm.registerFont(TTFont(name, str(Path(get_data_path()) / "fonts/ttf" / (face + ".ttf"))))

W, H = 612, 792
LEFT = 46
RIGHT = W - LEFT
WIDTH = RIGHT - LEFT
INK = "#112C3B"
TEXT = "#233D49"
MID = "#435C68"
MUTED = "#526873"
RULE = "#BDCCCF"
LIGHT = "#DAE4E5"
WH = "#FFFFFF"
SEA = "#026C64"
RUST = "#A03D1F"
INDIGO = "#3A5194"
TINT = "#EAF4F1"
PALE = "#F3F6F7"
WARM = "#FBEEE6"
SKY = "#EBF0FA"
TASKS = ["tabfact", "boolq"]
NAME = {"tabfact": "TabFact", "boolq": "BoolQ"}
INKS = {"tabfact": SEA, "boolq": INDIGO}


def size(s, font, fs):
    return pm.stringWidth(s, font, fs)


def color(s):
    return HexColor(s)


class Board:
    def __init__(self, c, w, h):
        self.c, self.w, self.h = c, w, h
        self.x = 0
        self.y = 0

    def text(self, x, y, s, fs=9, ink=TEXT, font=SANS, align="left", cap=None, url=None):
        s = str(s)
        if "\n" in s:
            raise ValueError(s)
        tw = size(s, font, fs)
        dx = 0 if align == "left" else tw if align == "right" else tw / 2
        pos = self.x + x - dx
        if cap is not None and tw > cap + 0.05:
            raise ValueError(f"{s!r} too long by {tw - cap:.1f} pt")
        if pos < -0.05 or pos + tw > self.w + 0.05 or self.y + y > self.h or self.y + y < fs * 0.7:
            raise ValueError(f"Page overflow at {x, y} {s!r}")
        self.c.setFillColor(color(ink))
        self.c.setFont(font, fs)
        self.c.drawString(pos, self.h - self.y - y, s)
        if url:
            self.c.linkURL(url, (pos, self.h - self.y - y - 2, pos + tw, self.h - self.y - y + fs))

    def paragraph(self, x, y, w, body, fs=11.6, leading=15.3, ink=TEXT, font=SERIF):
        for s in simpleSplit(body, font, fs, w - 0.2):
            self.text(x, y, s, fs, ink, font, cap=w)
            y += leading
        return y

    def rule(self, x1, y1, x2, y2, col=RULE, thick=0.65, dash=None):
        c = self.c
        c.setStrokeColor(color(col))
        c.setLineWidth(thick)
        if dash:
            c.setDash(*dash)
        c.line(self.x + x1, self.h - self.y - y1, self.x + x2, self.h - self.y - y2)
        if dash:
            c.setDash()

    def box(self, x, y, w, h, col):
        if w < 0 or h < 0:
            raise ValueError("Negative shape dimensions")
        self.c.setFillColor(color(col))
        self.c.rect(self.x + x, self.h - self.y - y - h, w, h, stroke=0, fill=1)

    def dot(self, x, y, r, ink=SEA, style="circle", open_=False):
        self.c.setFillColor(color(WH if open_ else ink))
        self.c.setStrokeColor(color(ink))
        self.c.setLineWidth(1.15)
        a = self.x + x
        b = self.h - self.y - y
        if style == "circle":
            self.c.circle(a, b, r, stroke=int(open_), fill=1)
        elif style == "square":
            self.c.rect(a - r, b - r, 2 * r, 2 * r, stroke=int(open_), fill=1)
        else:
            p = self.c.beginPath()
            p.moveTo(a, b + 1.2 * r)
            p.lineTo(a + 1.2 * r, b)
            p.lineTo(a, b - 1.2 * r)
            p.lineTo(a - 1.2 * r, b)
            p.close()
            self.c.drawPath(p, stroke=int(open_), fill=1)

    def whisker(self, x1, x2, y, col, thick=1.3):
        self.rule(x1, y, x2, y, col, thick)
        for x in (x1, x2):
            self.rule(x, y - 2.7, x, y + 2.7, col, 0.9)

    @contextmanager
    def shift(self, x, y):
        a, b = self.x, self.y
        self.x += x
        self.y += y
        try:
            yield self
        finally:
            self.x, self.y = a, b

    def table(
        self,
        x,
        y,
        labels,
        widths,
        rows,
        highlight=(),
        seps=(),
        fs=8.35,
        step=18,
        header=7.5,
        first=1,
        indent=5,
        tones=None,
    ):
        """Header top y and body values. All values passed as already formatted strings."""
        total = sum(widths)
        tones = tones or {}
        self.rule(x, y, x + total, y, INK, 0.8)
        for i, line in enumerate([labels, *rows]):
            top = y + i * step
            highlight_row = i - 1 in highlight
            if highlight_row:
                self.box(x, top, total, step, TINT)
            elif i % 2 == 0 and i > 0:
                self.box(x, top, total, step, PALE)
            at = x
            for j, (entry, width) in enumerate(zip(line, widths, strict=True)):
                side = "left" if j < first else "right"
                bold = not i or highlight_row or (j == 0 and first > 1)
                c = tones.get((i - 1, j), SEA if highlight_row else INK if not i else TEXT)
                pts = header if not i else fs
                self.text(
                    at + (indent if side == "left" else width - indent),
                    top + 0.5 * step + 0.34 * pts,
                    entry,
                    pts,
                    c,
                    BOLD if bold else SANS,
                    side,
                    width - 2 * indent + 0.05,
                )
                at += width
            if not i or i in seps:
                self.rule(x, top + step, x + total, top + step, MUTED, 0.6)
        y += step * (len(rows) + 1)
        self.rule(x, y, x + total, y, MID, 0.7)
        return y

    def section(self, y, title, x=LEFT, cap=WIDTH):
        self.text(x, y, title, 15, INK, HEAD, cap=cap)
        return y + 18

    def caption(self, y, desc):
        return self.paragraph(LEFT, y, WIDTH, desc, 8.4, 11.65, MID, SANS)

    def main(self, y, desc, **kwargs):
        return self.paragraph(LEFT, y, WIDTH, desc, **kwargs)

    def note(self, y, tag, body, tone=SEA):
        lead = 14.1
        lines = simpleSplit(body, SERIF, 11.05, WIDTH - 28.2)
        ht = len(lines) * lead + 36
        self.box(LEFT, y, WIDTH, ht, TINT if tone == SEA else WARM if tone == RUST else SKY)
        self.box(LEFT, y, 2.3, ht, tone)
        self.text(LEFT + 12, y + 16, tag, 8.6, tone, BOLD, cap=WIDTH - 24)
        self.paragraph(LEFT + 12, y + 32, WIDTH - 28, body, 11.05, lead, INK)
        return y + ht

    def title(self, headline, subtitle=None, fs=25.0):
        self.text(LEFT, 87, headline, fs, INK, HEAD, cap=WIDTH)
        return 109 if subtitle is None else self.main(110, subtitle, fs=12.5, leading=16, ink=MID)


def canvas(title, w=W, h=H):
    raw = BytesIO()
    c = Canvas(
        raw, pagesize=(w, h), invariant=1, pageCompression=1, lang="en", initialFontName=SANS
    )
    c.setTitle(title)
    c.setSubject("Draft assignment, selective review and binary verification")
    c.setAuthor("Fluoroscope")
    c.setCreator("Fluoroscope research · Python and ReportLab")
    return raw, Board(c, w, h)


def page(p, index, section):
    p.c.bookmarkPage("item" + str(index))
    p.c.addOutlineEntry(section, "item" + str(index), level=0)
    p.text(LEFT, 34, "FLUOROSCOPE", 9.2, SEA, BOLD)
    p.text(139, 34, "DRAFT REVIEW STUDY", 8.1, MUTED)
    p.text(RIGHT, 34, section.upper(), 8.1, INK, BOLD, "right", 274)
    p.rule(LEFT, 46, RIGHT, 46, INK, 1)
    p.rule(LEFT, 749, RIGHT, 749, RULE, 0.7)
    p.text(LEFT, 766, "RESEARCH REPORT    /    27 DEC 2026", 7.6, MUTED, BOLD)
    p.text(
        RIGHT - 42,
        766,
        "github.com/adamlin1009/fluoroscope",
        7.9,
        MUTED,
        align="right",
        url="https://github.com/adamlin1009/fluoroscope/tree/main/studies/draft_eval",
    )
    p.text(RIGHT, 766, f"{index:02d}", 9, SEA, BOLD, "right")


def save_art(dst, fig, title, data, height):
    pad = 10
    raw, p = canvas(title, WIDTH + 2 * pad, height + 2 * pad)
    with p.shift(pad, pad):
        fig(p, data)
    p.c.showPage()
    p.c.save()
    pdf = raw.getvalue()
    dst.with_suffix(".pdf").write_bytes(pdf)
    with pdfium.PdfDocument(pdf) as doc:
        image = doc[0].render(scale=300 / 72).to_pil().convert("RGB")
        image.save(dst.with_suffix(".png"), dpi=(300, 300), optimize=True)


def show(p, y, height, plot, data):
    with p.shift(LEFT, y):
        plot(p, data)
    return y + height


def finish(p, at):
    if at > 742:
        raise ValueError(f"Content reaches {at:g} on page {p.c.getPageNumber()}")
    p.c.showPage()
