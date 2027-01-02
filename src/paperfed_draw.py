"""Drawing primitives for the explanatory figure of the manuscript (numbered colour panels, icons and a key) and the
framework figure of the federated run. Lettering is Arial or Liberation Sans; canvases are 5.04 in wide at 750 dpi, 600 dpi at a 6.3 in
text width; no pink."""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge  # noqa: E402

# ---------------------------------------------------------------- palette (no pink)
INK, MUTED = "#191919", "#5c5c5c"
WHITE, LGREY, GREY = "#ffffff", "#e6e6e6", "#8a8a8a"
BLUE, DBLUE, LBLUE = "#257de0", "#0b4fa0", "#dce9fa"
CYAN, DCYAN, LCYAN = "#0e8fa3", "#0b5f6c", "#dff2f5"
GREEN, DGREEN, LGREEN = "#00a37a", "#04704f", "#dff5ee"
PURPLE, DPURPLE, LPURPLE = "#7c3aed", "#4c1d95", "#ece7fb"
AMBER, DAMBER, LAMBER = "#d98e04", "#7a5200", "#fdf1d4"
SLATE, DSLATE, LSLATE = "#546e7a", "#263238", "#eceff1"
RED, DRED, LRED = "#e03b2f", "#a3241b", "#fde3e0"
NOTE_BG = "#ffd28f"                                  # a note (orange highlighter)
OK_G = "#1d8a36"
GRID = "#e6e6e6"
BAND = "#e3eefb"                                     # a highlight band
OKBAND = "#e6f5ea"                                   # the region within the certified level

DPI_PLOT = 600
DPI_CANVAS = 750                 # 750 dpi on the 5.04 in canvas is 600 dpi at the 6.3 in text width
WIDTH = 7.2                      # inches per 100 data units on the explanatory canvases
XMAX = 70.0                      # the canvas is XMAX data units wide: 5.04 in
FONT_SCALE = 1.3                 # a label of fs drawn here prints at fs * 1.3 * 1.25 pt at the text width
MIN_FS = 5.0                     # the smallest label prints at 8.1 pt
PRINTED_WIDTH_IN = 6.3
OVERLAPS: dict = {}


def font_family() -> str:
    from matplotlib import font_manager as _fm
    names = {f.name for f in _fm.fontManager.ttflist}
    for cand in ("Arial", "Helvetica", "Liberation Sans"):
        if cand in names:
            return cand
    return "DejaVu Sans"


FONT_FAMILY = font_family()


def _fs(fs):
    return max(fs, MIN_FS) * FONT_SCALE






# ---------------------------------------------------------------- drawing primitives (explanatory figures)
def _rbox(ax, xy, w, h, fc, ec="none", lw=0.8, r=0.6, z=1, ls="-", alpha=1.0):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls,
                                zorder=z, alpha=alpha))


def _arr(ax, a, b, color=INK, lw=1.0, ls="-", ms=7, z=4, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, linestyle=ls, zorder=z,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def _elbow(ax, a, b, color=INK, lw=1.0, ms=7, z=4, xm=None):
    """Right from a to a mid x, vertical to b's height, then an arrow into b."""
    xm = (a[0] + b[0]) / 2 if xm is None else xm
    ax.plot([a[0], xm, xm], [a[1], a[1], b[1]], color=color, lw=lw, zorder=z, solid_capstyle="round")
    _arr(ax, (xm, b[1]), b, color=color, lw=lw, ms=ms, z=z)


def _txt(ax, x, y, s, fs=5.0, color=INK, ha="center", va="center", weight="normal", z=7, bg=False, style="normal"):
    t = ax.text(x, y, s, fontsize=_fs(fs), color=color, ha=ha, va=va, weight=weight, zorder=z, linespacing=1.22, style=style)
    if bg:
        t.set_bbox(dict(boxstyle="square,pad=0.12", fc=WHITE, ec="none"))
    return t


def _panel(ax, x0, x1, y0, y1, num, title, fc, ec, fs=6.0, dashed=False):
    _rbox(ax, (x0, y0), x1 - x0, y1 - y0, fc, ec=ec if dashed else "none", lw=1.1, r=1.0, z=0,
          ls=(0, (3, 2)) if dashed else "-")
    ax.add_patch(Circle((x0 + 2.2, y1 - 2.3), 1.45, fc=ec, ec="none", zorder=2))
    _txt(ax, x0 + 2.2, y1 - 2.3, num, fs=6.4, color=WHITE, weight="bold")
    _txt(ax, x0 + 4.2, y1 - 2.3, title, fs=fs, weight="bold", ha="left")


def _chip(ax, x, y, s=3.0, color=INK, z=5, label="", fs=5.0, fc=WHITE):
    ax.add_patch(FancyBboxPatch((x - s / 2, y - s / 2), s, s, boxstyle="round,pad=0,rounding_size=0.4", fc=fc, ec=color,
                                lw=1.0, zorder=z))
    for k in range(4):
        t = -s / 2 + (k + 0.5) * s / 4
        for (px, py, pw, ph) in [(x + t - 0.15, y + s / 2, 0.3, 0.5), (x + t - 0.15, y - s / 2 - 0.5, 0.3, 0.5),
                                 (x + s / 2, y + t - 0.15, 0.5, 0.3), (x - s / 2 - 0.5, y + t - 0.15, 0.5, 0.3)]:
            ax.add_patch(Rectangle((px, py), pw, ph, fc=color, ec="none", zorder=z))
    if label:
        _txt(ax, x, y, label, fs=fs, weight="bold", color=color, z=z + 1)


def _page(ax, x, y, w=2.6, h=3.2, ec=BLUE, fc=WHITE, lw=0.9, z=5, lines=3):
    f = 0.6
    ax.add_patch(Polygon([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2, y + h / 2 - f), (x + w / 2 - f, y + h / 2),
                          (x - w / 2, y + h / 2)], closed=True, fc=fc, ec=ec, lw=lw, zorder=z))
    top, bot = y + h / 2 - 0.9, y - h / 2 + 0.6
    for i in range(lines):
        yy = top - i * (top - bot) / max(lines - 1, 1)
        x0, x1 = x - w / 2 + 0.4, x + w / 2 - 0.4 - (0.5 if i == lines - 1 else 0)
        ax.plot([x0, x1], [yy, yy], color=ec, lw=0.6, zorder=z + 2)


def _table(ax, x, y, w=3.0, h=2.6, color=GREEN, z=5, rows=3, cols=3):
    """A small table: typed fields."""
    _rbox(ax, (x - w / 2, y - h / 2), w, h, WHITE, ec=color, lw=0.9, r=0.25, z=z)
    ax.add_patch(Rectangle((x - w / 2 + 0.08, y + h / 2 - 0.75), w - 0.16, 0.65, fc=color, ec="none", zorder=z + 1))
    for i in range(1, rows):
        yy = y + h / 2 - 0.75 - i * (h - 0.9) / rows
        ax.plot([x - w / 2 + 0.2, x + w / 2 - 0.2], [yy, yy], color=color, lw=0.5, zorder=z + 2)
    for j in range(1, cols):
        xx = x - w / 2 + j * w / cols
        ax.plot([xx, xx], [y - h / 2 + 0.2, y + h / 2 - 0.75], color=color, lw=0.5, zorder=z + 2, alpha=0.7)


def _check(ax, x, y, s=0.9, color=GREEN, z=8, lw=1.4):
    ax.plot([x - 0.5 * s, x - 0.1 * s, x + 0.6 * s], [y, y - 0.5 * s, y + 0.5 * s], color=color, lw=lw, zorder=z,
            solid_capstyle="round")


def _cross(ax, x, y, s=0.7, color=RED, z=8, lw=1.4):
    ax.plot([x - s, x + s], [y - s, y + s], color=color, lw=lw, zorder=z, solid_capstyle="round")
    ax.plot([x - s, x + s], [y + s, y - s], color=color, lw=lw, zorder=z, solid_capstyle="round")


def _question(ax, x, y, s=0.8, color=AMBER, z=8):
    ax.add_patch(Circle((x, y), s, fc=color, ec="none", zorder=z))
    _txt(ax, x, y - 0.05 * s, "?", fs=5.2, color=WHITE, weight="bold", z=z + 1)


def _person(ax, x, y, s=1.0, color=BLUE, z=5):
    ax.add_patch(Circle((x, y + 1.6 * s), 0.95 * s, fc=color, ec="none", zorder=z))
    ax.add_patch(Wedge((x, y - 0.2 * s), 1.9 * s, 0, 180, fc=color, ec="none", zorder=z))


def _seal(ax, x, y, r=1.6, color=AMBER, z=5):
    for sgn in (-1, 1):
        ax.add_patch(Polygon([(x + sgn * 0.9 * r / 1.6, y - r + 0.6 * r / 1.6), (x + sgn * 0.2 * r / 1.6, y - r - 1.4 * r / 1.6),
                              (x - sgn * 0.5 * r / 1.6, y - r + 0.6 * r / 1.6)], closed=True, fc=color, ec="none", zorder=z))
    ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=z + 1))
    ax.add_patch(Circle((x, y), 0.72 * r, fc=WHITE, ec="none", zorder=z + 2))
    _check(ax, x, y, s=0.9 * r / 1.6, color=color, z=z + 3, lw=1.2)


def _pill(ax, x, y, label, w=7.0, h=2.0, fc=WHITE, ec=INK, fs=5.0, z=5, color=INK, weight="normal"):
    _rbox(ax, (x - w / 2, y - h / 2), w, h, fc, ec=ec, lw=0.8, r=min(h / 2, 1.0), z=z)
    _txt(ax, x, y, label, fs=fs, color=color, z=z + 1, weight=weight)


def _glass(ax, x, y, r=0.8, color=GREEN, z=7):
    ax.add_patch(Circle((x, y), r, fc=WHITE, ec=color, lw=1.1, zorder=z, alpha=0.95))
    ax.plot([x + 0.7 * r, x + 1.6 * r], [y - 0.7 * r, y - 1.6 * r], color=color, lw=2.0, zorder=z, solid_capstyle="round")


def _badge(ax, x, y, r, text, fc, color=WHITE, fs=5.6, ec="none", z=6):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=0.9, zorder=z))
    _txt(ax, x, y, text, fs=fs, color=color, weight="bold", z=z + 1)


def _note(ax, x, y, w=3.0, h=3.0, z=5, ec=AMBER):
    """A sticky note: untrusted free text."""
    f = 0.75
    ax.add_patch(Polygon([(x - w / 2, y - h / 2), (x + w / 2 - f, y - h / 2), (x + w / 2, y - h / 2 + f), (x + w / 2, y + h / 2),
                          (x - w / 2, y + h / 2)], closed=True, fc=NOTE_BG, ec=ec, lw=0.9, zorder=z))
    ax.add_patch(Polygon([(x + w / 2 - f, y - h / 2), (x + w / 2 - f, y - h / 2 + f), (x + w / 2, y - h / 2 + f)], closed=True,
                         fc="#f5b041", ec=ec, lw=0.6, zorder=z + 1))
    n = 3 if h >= 2.4 else 2
    for i in range(n):
        yy = y + h / 2 - 0.27 * h - i * 0.22 * h
        ax.plot([x - w / 2 + 0.15 * w, x + w / 2 - 0.15 * w - (0.2 * w if i == n - 1 else 0)], [yy, yy], color=DAMBER,
                lw=0.6, zorder=z + 2)


def _feed(ax, x, y, w=3.0, h=2.6, color=AMBER, z=5):
    """An external feed: a page with a globe mark."""
    _page(ax, x, y, w=w, h=h, ec=color, lines=2, z=z)
    ax.add_patch(Circle((x + w / 2 - 0.2, y - h / 2 + 0.2), 0.75, fc=WHITE, ec=color, lw=0.8, zorder=z + 3))
    ax.add_patch(Circle((x + w / 2 - 0.2, y - h / 2 + 0.2), 0.75, fc="none", ec=color, lw=0.8, zorder=z + 4))
    ax.plot([x + w / 2 - 0.95, x + w / 2 + 0.55], [y - h / 2 + 0.2] * 2, color=color, lw=0.5, zorder=z + 4)
    ax.plot([x + w / 2 - 0.2] * 2, [y - h / 2 - 0.55, y - h / 2 + 0.95], color=color, lw=0.5, zorder=z + 4)


def _barrier(ax, x, y, s=1.0, z=6, open_=False):
    _rbox(ax, (x - 0.5 * s, y - 2.2 * s), 1.0 * s, 3.0 * s, DSLATE, r=0.2 * s, z=z)
    n, L = 6, 7.0 * s
    ang = np.deg2rad(38 if open_ else 0)
    for k in range(n):
        a0, a1 = 0.3 * s + k * L / n, 0.3 * s + (k + 1) * L / n
        p = [(x + a0 * np.cos(ang) - 0.38 * s * np.sin(ang), y + 0.3 * s + a0 * np.sin(ang) + 0.38 * s * np.cos(ang) - 0.38 * s),
             (x + a1 * np.cos(ang) - 0.38 * s * np.sin(ang), y + 0.3 * s + a1 * np.sin(ang) + 0.38 * s * np.cos(ang) - 0.38 * s),
             (x + a1 * np.cos(ang) + 0.38 * s * np.sin(ang), y + 0.3 * s + a1 * np.sin(ang) - 0.38 * s * np.cos(ang) - 0.38 * s),
             (x + a0 * np.cos(ang) + 0.38 * s * np.sin(ang), y + 0.3 * s + a0 * np.sin(ang) - 0.38 * s * np.cos(ang) - 0.38 * s)]
        ax.add_patch(Polygon(p, closed=True, fc=RED if k % 2 == 0 else WHITE, ec=DRED, lw=0.6, zorder=z + 1))
    ax.add_patch(Circle((x, y + 0.3 * s - 0.38 * s), 0.35 * s, fc=WHITE, ec=DSLATE, lw=0.8, zorder=z + 2))


def _tower(ax, x, y, s=1.0, color=CYAN, z=6):
    """A radio mast: a domain of the network."""
    ax.plot([x, x], [y - 1.6 * s, y + 1.2 * s], color=color, lw=1.3 * s, zorder=z, solid_capstyle="round")
    ax.plot([x - 0.9 * s, x, x + 0.9 * s], [y - 1.6 * s, y - 0.2 * s, y - 1.6 * s], color=color, lw=0.9 * s, zorder=z)
    for r in (0.7, 1.3):
        ax.add_patch(Wedge((x, y + 1.2 * s), r * s, 30, 150, width=0.22 * s, fc=color, ec="none", zorder=z, alpha=0.9))


def _server(ax, x, y, w=2.4, h=2.6, color=SLATE, z=6):
    """A rack: a core or security engine."""
    _rbox(ax, (x - w / 2, y - h / 2), w, h, WHITE, ec=color, lw=0.9, r=0.25, z=z)
    for i in range(3):
        yy = y + h / 2 - (i + 1) * h / 4
        ax.plot([x - w / 2 + 0.3, x + w / 2 - 0.3], [yy, yy], color=color, lw=0.6, zorder=z + 1)
        ax.add_patch(Circle((x + w / 2 - 0.5, yy + h / 8), 0.14, fc=GREEN, ec="none", zorder=z + 2))


def _rangebar(ax, x, y, w, lo, hi, la, li, z=6, h=1.3):
    """The bounded median: a 0 to 1 bar with the lower and upper statistic and the two cutoffs."""
    _rbox(ax, (x, y - h / 2), w, h, WHITE, ec=DSLATE, lw=0.8, r=0.2, z=z)
    ax.add_patch(Rectangle((x, y - h / 2 + 0.1), la * w, h - 0.2, fc=LGREEN, ec="none", zorder=z + 1))
    ax.add_patch(Rectangle((x + li * w, y - h / 2 + 0.1), (1 - li) * w, h - 0.2, fc=LRED, ec="none", zorder=z + 1))
    ax.add_patch(Rectangle((x + lo * w, y - h / 2 + 0.2), (hi - lo) * w, h - 0.4, fc=PURPLE, ec="none", zorder=z + 2))
    for v, c in ((la, OK_G), (li, RED)):
        ax.plot([x + v * w] * 2, [y - h / 2 - 0.35, y + h / 2 + 0.35], color=c, lw=1.0, zorder=z + 3)


def _key(ax, items, y=2.4, fs=5.0, h=3.0, x0=0.5, w=None):
    _rbox(ax, (x0, y - h / 2), (XMAX - 1.0) if w is None else w, h, "#f7f7f7", ec=LGREY, lw=0.6, r=0.5, z=0)
    for xk, kind, col, lab in items:
        if kind == "box":
            _rbox(ax, (xk, y - 0.6), 1.5, 1.2, col, r=0.2, z=6)
        elif kind == "note":
            _note(ax, xk + 0.75, y, w=1.5, h=1.4, z=6)
        elif kind == "chip":
            _chip(ax, xk + 0.75, y, s=1.1, color=col, label="", z=6)
        elif kind == "seal":
            _seal(ax, xk + 0.75, y + 0.2, r=0.55, color=col, z=6)
        elif kind == "person":
            _person(ax, xk + 0.75, y - 0.55, s=0.33, color=col, z=6)
        elif kind == "line":
            ax.plot([xk, xk + 1.6], [y, y], color=col, lw=1.6, zorder=6)
        _txt(ax, xk + 2.1, y, lab, fs=fs, ha="left")


def _to_rgb(path, dpi):
    from PIL import Image
    im = Image.open(path)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1] if im.mode in ("RGBA", "LA") else None)
        bg.save(path, dpi=(dpi, dpi))


def text_overlaps(fig, axes):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    items = [(t, t.get_window_extent(renderer=r)) for ax in axes for t in ax.texts if t.get_text().strip()]
    bad = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i][1].overlaps(items[j][1]):
                bad.append((items[i][0].get_text()[:30], items[j][0].get_text()[:30]))
    return bad


def _canvas(h_in):
    plt.rcParams.update({"font.family": FONT_FAMILY, "mathtext.fontset": "dejavusans", "axes.grid": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    ymax = 100.0 * h_in / WIDTH
    fig, ax = plt.subplots(figsize=(WIDTH * XMAX / 100.0, h_in))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, XMAX)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    return fig, ax, ymax


def _finish_canvas(fig, ax, path):
    path = Path(path)
    OVERLAPS[path.stem] = text_overlaps(fig, [ax] + [a for a in fig.axes if a is not ax])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI_CANVAS, facecolor=WHITE)
    fig.savefig(path.with_suffix(".pdf"), facecolor=WHITE)
    plt.close(fig)
    _to_rgb(path, DPI_CANVAS)
    return path


def _wrap(s, width):
    return "\n".join(textwrap.wrap(str(s), width=width, break_long_words=True))


# ---------------------------------------------------------------- the framework figure
BOUNDS: dict = {}


def camera(ax, x, y, s=1.0, color=BLUE, z=6, thermal=False):
    _rbox(ax, (x - 1.5 * s, y - 1.0 * s), 3.0 * s, 2.0 * s, WHITE, ec=color, lw=1.0, r=0.3 * s, z=z)
    ax.add_patch(Polygon([(x + 1.5 * s, y - 0.5 * s), (x + 2.4 * s, y - 0.95 * s), (x + 2.4 * s, y + 0.95 * s), (x + 1.5 * s, y + 0.5 * s)],
                         closed=True, fc=color, ec="none", zorder=z))
    ax.add_patch(Circle((x - 0.1 * s, y), 0.62 * s, fc=color if not thermal else AMBER, ec=color, lw=0.8, zorder=z + 1))
    ax.add_patch(Circle((x - 0.1 * s, y), 0.3 * s, fc=WHITE, ec="none", zorder=z + 2))
    ax.add_patch(Rectangle((x - 1.1 * s, y + 1.0 * s), 0.8 * s, 0.35 * s, fc=color, ec="none", zorder=z))


def drone(ax, x, y, s=0.6, color=INK, z=8):
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        ax.plot([x, x + dx * s], [y, y + dy * s * 0.6], color=color, lw=0.9, zorder=z)
        ax.add_patch(Circle((x + dx * s, y + dy * s * 0.6), 0.32 * s, fc="none", ec=color, lw=0.7, zorder=z))
    ax.add_patch(Circle((x, y), 0.22 * s, fc=color, ec="none", zorder=z))


def frame(ax, x, y, w=8.0, h=5.0, z=5, ec=SLATE, fc="#f3f6f8"):
    _rbox(ax, (x - w / 2, y - h / 2), w, h, fc, ec=ec, lw=0.9, r=0.3, z=z)


def box(ax, x, y, w, h, color, z=8, ls="-", lw=1.1, fc="none", hatch=None):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=fc, ec=color, lw=lw, ls=ls, zorder=z, hatch=hatch))


def fig_framework(path):
    """Fig. 1: one DuoCert round over three sites, in six numbered panels with a key."""
    path = Path(path)
    PA, PB, GAP = 37.0, 27.0, 2.6
    total = 0.5 + PA + GAP + PB + 1.0 + 3.0 + 0.5
    fig, ax, ymax = _canvas(WIDTH * total / 100.0)
    T1a = ymax - 0.5; T0a = T1a - PA; T1b = T0a - GAP; T0b = T1b - PB
    P1, P2, P3, P4 = (0.5, 17.0), (17.5, 33.5), (34.0, 51.0), (51.5, 69.5)
    P5, P6 = (0.5, 38.5), (39.0, 69.5)
    TFS = 5.8

    # 1 sites
    x0 = P1[0]
    _panel(ax, *P1, T0a, T1a, "1", "Sites", LSLATE, SLATE, fs=TFS)
    rows = (("S1 DUT Anti-UAV", "visible images;\nevery drone\nlabelled", BLUE, False),
            ("S4 Anti-UAV", "visible video;\none drone labelled\nper frame", GREEN, False),
            ("S5 Anti-UAV410", "thermal video;\none drone labelled\nper frame", AMBER, True))
    for k, (name, desc, col, th) in enumerate(rows):
        y = T1a - 8.6 - 9.3 * k
        camera(ax, x0 + 2.6, y + 0.6, s=0.78, color=col, thermal=th)
        _txt(ax, x0 + 5.3, y + 2.4, name, fs=5.0, weight="bold", ha="left", va="top", color=DSLATE)
        _txt(ax, x0 + 5.3, y + 0.7, desc, fs=5.0, ha="left", va="top")
    _txt(ax, (P1[0] + P1[1]) / 2, T0a + 2.4, "footage never\nleaves its site", fs=5.0, color=DSLATE, style="italic")

    # 2 candidates
    x0 = P2[0]
    _panel(ax, *P2, T0a, T1a, "2", "Candidates", LCYAN, CYAN, fs=TFS)
    _chip(ax, x0 + 3.4, T1a - 8.0, s=2.8, color=DCYAN, label="", fs=5.0)
    _txt(ax, x0 + 6.3, T1a - 6.4, "shared\ndetector", fs=5.0, weight="bold", ha="left", color=DCYAN)
    _txt(ax, x0 + 6.3, T1a - 8.6, "runs on every\nnew frame", fs=5.0, ha="left", va="top")
    fy = T1a - 19.0
    frame(ax, x0 + 8.0, fy, w=12.0, h=6.4)
    for (bx, by, bw, bh, c) in ((x0 + 4.6, fy + 1.2, 2.2, 1.6, DBLUE), (x0 + 9.0, fy - 1.0, 1.8, 1.4, DBLUE), (x0 + 11.8, fy + 1.6, 1.6, 1.2, DBLUE)):
        box(ax, bx, by, bw, bh, c)
    drone(ax, x0 + 4.6, fy + 1.2, s=0.6, color=INK)
    drone(ax, x0 + 9.0, fy - 1.0, s=0.5, color=INK)
    _txt(ax, x0 + 8.0, fy - 4.4, "the 3 strongest boxes\nper frame become slots", fs=5.0, va="top")
    _txt(ax, (P2[0] + P2[1]) / 2, T0a + 2.4, "slot features: confidence,\nstability, shape, attention", fs=5.0, color=DCYAN, style="italic")
    _arr(ax, (P1[1], T1a - 17.9), (x0 + 1.8, fy), color=SLATE, lw=0.9)

    # 3 split and operator
    x0 = P3[0]
    _panel(ax, *P3, T0a, T1a, "3", "Secret split", LAMBER, AMBER, fs=TFS)
    _arr(ax, (P2[1], fy), (x0 + 1.4, T1a - 8.6), color=CYAN, lw=0.9)
    by, bw = T1a - 8.6, P3[1] - P3[0] - 3.0
    xx = x0 + 1.5
    for frac, col in ((0.16, SLATE), (0.16, AMBER), (0.68, "#d9d9d9")):
        ax.add_patch(Rectangle((xx, by - 0.8), frac * bw, 1.6, fc=col, ec=WHITE, lw=0.8, zorder=5))
        xx += frac * bw
    _txt(ax, x0 + 1.5, by - 2.0, "drawn at random after the\nround's frames arrive", fs=5.0, ha="left", va="top")
    rows3 = ((SLATE, DSLATE, "audit: 100 frames", "a person boxes\nevery drone"),
             (AMBER, DAMBER, "triage: 200 checks", "confirm, redraw or\nreject the boxes\nnearest 0.5"),
             ("#bdbdbd", MUTED, "pool: the rest", "labelled only by the\ncertificates"))
    for k, (col, dcol, title, desc) in enumerate(rows3):
        ry = T1a - 15.8 - 6.9 * k
        if k < 2:
            _person(ax, x0 + 2.6, ry - 1.0, s=0.62, color=col)
        else:
            _rbox(ax, (x0 + 1.5, ry - 1.4), 2.2, 2.2, col, r=0.3, z=6)
        _txt(ax, x0 + 5.0, ry + 0.8, title, fs=5.0, weight="bold", ha="left", color=dcol)
        _txt(ax, x0 + 5.0, ry - 0.3, desc, fs=5.0, ha="left", va="top")

    # 4 certificates
    x0 = P4[0]
    _panel(ax, *P4, T0a, T1a, "4", "Certificates", LGREEN, GREEN, fs=TFS)
    _arr(ax, (P3[1], T1a - 8.6), (x0 + 1.4, T1a - 8.6), color=AMBER, lw=0.9)
    items = (("C1: admitted boxes", "wrong boxes: at most\n1 in 10 on average;\nevery site"),
             ("C2: covered frames", "hiding a missed drone:\nat most 1 in 10 on\naverage; every site"),
             ("C3: negatives", "touching a drone: at\nmost 1 in 10 on\naverage; every site"))
    for k, (t, d) in enumerate(items):
        y = T1a - 7.2 - 7.4 * k
        _seal(ax, x0 + 2.3, y - 0.6, r=0.95, color=GREEN if k == 0 else DGREEN, z=7)
        _txt(ax, x0 + 4.4, y + 0.6, t, fs=5.0, weight="bold", ha="left", va="top", color=DGREEN)
        _txt(ax, x0 + 4.4, y - 0.9, d, fs=5.0, ha="left", va="top")
    _pill(ax, (P4[0] + P4[1]) / 2, T0a + 3.4, "each site calibrates on its\nown audit; audits are never\npooled across sites",
          w=P4[1] - P4[0] - 1.6, h=5.2, fc=WHITE, ec=DGREEN, color=DGREEN, fs=5.0, weight="bold")

    # 5 training targets and local training
    x0 = P5[0]
    _panel(ax, *P5, T0b, T1b, "5", "Training targets and local training", LBLUE, BLUE, fs=TFS)
    _elbow(ax, ((P4[0] + P4[1]) / 2, T0a), (P5[1] - 8.0, T1b), color=DGREEN, lw=0.9, xm=(P4[0] + P4[1]) / 2)
    fy = T1b - 11.4
    frame(ax, x0 + 8.4, fy, w=13.0, h=8.2, fc=WHITE)
    box(ax, x0 + 4.8, fy + 1.6, 2.4, 1.8, DBLUE, lw=1.4)
    drone(ax, x0 + 4.8, fy + 1.6, s=0.6)
    box(ax, x0 + 11.0, fy - 1.4, 3.6, 2.8, GREY, ls=(0, (2, 1.5)), fc="#eeeeee", hatch="////")
    box(ax, x0 + 7.6, fy - 2.2, 2.0, 1.4, RED, lw=1.2)
    _txt(ax, x0 + 16.4, fy + 2.8, "drone box", fs=5.0, ha="left", color=DBLUE, weight="bold")
    _txt(ax, x0 + 16.4, fy + 1.3, "a person's box or an admitted one", fs=5.0, ha="left")
    _txt(ax, x0 + 16.4, fy - 0.5, "ignored region", fs=5.0, ha="left", color=MUTED, weight="bold")
    _txt(ax, x0 + 16.4, fy - 2.0, "not certified: the loss skips it", fs=5.0, ha="left")
    _txt(ax, x0 + 16.4, fy - 3.8, "certified negative", fs=5.0, ha="left", color=DRED, weight="bold")
    _txt(ax, x0 + 16.4, fy - 5.3, "taught as background", fs=5.0, ha="left")
    _txt(ax, x0 + 1.4, T0b + 6.4, "training list: every frame a person labelled, then machine-\nlabelled frames up to 2,500; 2 local epochs per step",
         fs=5.0, ha="left", va="top", color=DBLUE)

    # 6 server
    x0 = P6[0]
    _panel(ax, *P6, T0b, T1b, "6", "Federated averaging", LPURPLE, PURPLE, fs=TFS)
    _arr(ax, (P5[1], T1b - 12.0), (x0 + 1.4, T1b - 12.0), color=BLUE, lw=0.9)
    cy = T1b - 12.0
    for k, col in enumerate((BLUE, GREEN, AMBER)):
        yy = cy + 4.0 - 4.0 * k
        _chip(ax, x0 + 4.0, yy, s=1.8, color=col, label="", fs=4.0)
        _arr(ax, (x0 + 5.4, yy), (x0 + 12.4, cy), color=col, lw=0.8)
    _server(ax, x0 + 14.6, cy, w=3.4, h=3.8, color=PURPLE, z=7)
    _chip(ax, x0 + 23.6, cy, s=2.6, color=DPURPLE, label="", fs=4.0)
    _arr(ax, (x0 + 16.8, cy), (x0 + 21.6, cy), color=DPURPLE, lw=0.9)
    _txt(ax, x0 + 1.4, T1b - 5.4, "site weights in, one shared model out", fs=5.0, ha="left", color=DPURPLE, weight="bold")
    _txt(ax, x0 + 1.4, T0b + 7.4, "weights and BatchNorm statistics averaged by\ntraining frames; 5 steps a round, rounds 2 to 5;\nonly model weights leave a site",
         fs=5.0, ha="left", va="top")
    # loop back to the candidates panel
    ax.plot([P6[1] - 1.2, P6[1] - 1.2], [cy, T0a + 0.0], color=DPURPLE, lw=0.9, zorder=3, ls=(0, (3, 2)))
    _txt(ax, P6[1] - 1.6, T1b - 2.4, "next round", fs=4.6, ha="right", color=DPURPLE, style="italic")

    _key(ax, [(1.2, "person", SLATE, "a person's label"), (13.6, "line", DBLUE, "drone box"), (24.0, "box", "#dddddd", "ignored region"),
              (36.6, "line", RED, "certified negative"), (50.4, "seal", GREEN, "certificate"), (60.0, "chip", DPURPLE, "model")],
         y=2.1, h=3.0)
    panels = [(*P1, T0a, T1a), (*P2, T0a, T1a), (*P3, T0a, T1a), (*P4, T0a, T1a), (*P5, T0b, T1b), (*P6, T0b, T1b)]
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    out = []
    for t in ax.texts:
        if not t.get_text().strip():
            continue
        bb = t.get_window_extent(renderer=r)
        (a0, b0), (a1, b1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        cx, cy2 = (a0 + a1) / 2, (b0 + b1) / 2
        for (p0, p1, q0, q1) in panels:
            if p0 <= cx <= p1 and q0 <= cy2 <= q1:
                if a0 < p0 + 0.3 or a1 > p1 - 0.3 or b0 < q0 + 0.2 or b1 > q1 - 0.2:
                    out.append((t.get_text()[:30], round(a0, 1), round(a1, 1), p0, p1))
    BOUNDS[path.stem] = out                 # labels that reach a panel edge (empty when the layout is clean)
    return _finish_canvas(fig, ax, path)
