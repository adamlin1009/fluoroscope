"""Shared figure typography and interval marks for the archived comparisons."""

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from plot_calibration import GRID, INK, MEAS, MUTED, SYN, export, number, read

__all__ = [
    "GRID",
    "INK",
    "MEAS",
    "MUTED",
    "SYN",
    "axes",
    "export",
    "heading",
    "limits",
    "number",
    "page",
    "point",
    "range_mark",
    "read",
    "style",
]

STYLE = {
    "pdf.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.unicode_minus": True,
}


def style():
    import matplotlib as mpl

    return mpl.rc_context(STYLE)


def page(title, subtitle, note, h=5.5):
    fig = Figure(figsize=(10.8, h), facecolor="white")
    fig.text(0.036, 1 - 0.38 / h, title, fontsize=16, weight="bold")
    fig.text(0.036, 1 - 0.68 / h, subtitle, fontsize=10.4, color=MUTED)
    fig.text(0.036, 0.18 / h, note, fontsize=9, color=MUTED)
    return fig


def heading(fig, x, y, s):
    fig.text(x, y, s, fontsize=10, weight="bold", va="bottom")


def axes(ax, axis="x", label="Percentage points", zero=True):
    ax.tick_params(length=0, labelsize=9, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, lw=0.75, color=GRID)
    if axis == "x":
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        if zero:
            ax.axvline(0, color="#758a98", lw=1.05, zorder=1)
        ax.set_yticks([])
        ax.set_xlabel(label, labelpad=7)
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        if zero:
            ax.axhline(0, color="#758a98", lw=1.05, zorder=1)
        ax.set_ylabel(label, labelpad=7)


def range_mark(ax, y, a, b, c=MEAS, ends=False, width=2):
    ax.plot([a, b], [y, y], lw=width, c=c, zorder=2, solid_capstyle="round")
    if ends:
        ax.plot([a, b], [y, y], ls="", marker="|", ms=8, mew=1.2, c=c, zorder=2)


def point(
    ax,
    y,
    row,
    c=MEAS,
    marker="o",
    keys=("estimate_pp", "lower_pp", "upper_pp"),
    hollow=False,
):
    v, lo, hi = [float(row[k]) for k in keys]
    range_mark(ax, y, lo, hi, c, ends=True, width=1.75)
    ax.plot(
        v, y, marker, ms=6.5, mec=c, mfc="white" if hollow else c, mew=1.45, zorder=3
    )
    return v, lo, hi


def limits(v, lo, hi):
    return f"{number(v)}   [{number(lo)}, {number(hi)}]"
