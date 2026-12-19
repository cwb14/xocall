"""Figures of finished runs. Each figure shows one thing and is written as <name>.pdf (the figure, then a page
with its caption) and <name>.png (the figure alone, 300 dpi), beside the table it draws:

  every run     crossovers   where the crossovers are along the chromosomes, with the rate beneath
                resolution   how finely the crossovers are placed
  family        map          genetic against physical position
                interference crossovers per chromosome against chance
  pool          reads        every crossover read lined up at its switch
                control      the rate in each pool beside its control
  genomes       switches     SNV density around every crossover
  several runs  compare      the landscapes of the runs along shared chromosomes (in the first folder)

Shared here: the style, the colors, the page in millimeters, chromosomes laid out to scale in rows (shelves), the
rate strip, and writing. Coordinates read from the run's tables are 0-based, half-open.
"""
import datetime
import functools
import importlib
import logging
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure

from .. import __version__, layout
from .tables import iter_bed, iter_table  # noqa: F401  streaming readers, used by the figure modules

_LOG = logging.getLogger("xocall")

PAGE_MM = 180.0             # width of a full-width figure: two journal columns
MAX_HEIGHT_MM = 240.0       # tallest figure: an A4 page with margins
MM = 1 / 25.4
PNG_DPI = 300
RASTER_DPI = 600            # images inside the PDF
FONT_PT, TICK_PT, CAPTION_PT = 8.0, 7.0, 10.0
FONTS = ("Arial", "Liberation Sans", "Helvetica", "Nimbus Sans", "DejaVu Sans")
FALLBACK_FONTS = ("Noto Sans CJK JP", "DejaVu Sans")

# Okabe-Ito, colorblind-safe; one meaning each in every figure
BLUE = "#0072B2"            # parent 1, haplotype 1
VERMILLION = "#D55E00"      # parent 2, haplotype 2
YELLOW = "#F0E442"          # heterozygous stretches of an F2 or an inbred line
YELLOW_TEXT = "#A89A00"     # the same hue dark enough to read as text
SKY = "#56B4E9"             # stretches where two genomes are identical
ORANGE = "#E69F00"          # stretches where two genomes differ
GREEN = "#009E73"           # crossovers counted: rates, maps, counts
PURPLE = "#CC79A7"
GRAY = "#8C8C8C"            # chance, controls, cold regions, context
INK = "#000000"
RUN_HUES = (BLUE, VERMILLION, GREEN, PURPLE, ORANGE, SKY)      # runs side by side

MAX_SEQUENCES = 40          # most sequences drawn along the genome: the longest ones, in reference order
MAX_SHELVES = 4             # most rows of chromosomes
MIN_CHROM_MM = 14.0         # a shelf is added while the shortest chromosome would be narrower than this
MIN_DRAWN_MM = 4.0          # a sequence narrower than this on the fullest page is left out (small scaffolds)
LEFT_MM, RIGHT_MM = 24.0, 3.0
STRIP_MM = 12.0             # height of the rate strip
OLD_STEMS = ("xocall_report", "xocall_compare")                # the one-page figures of earlier runs, removed


class NotDrawnYet(NotImplementedError):
    """This kind of run has no figures; the tables and summary are unaffected."""


# ---------------------------------------------------------------- style

@functools.lru_cache(maxsize=1)
def font_list() -> list[str]:
    """The first installed face of FONTS, then fallback faces for characters it lacks; system fonts that
    matplotlib does not know yet are added to its list."""
    have = {f.name for f in font_manager.fontManager.ttflist}
    if not any(n in have for n in FONTS[:-1]) or any(n not in have for n in FALLBACK_FONTS):
        want = {n.replace(" ", "").lower() for n in FONTS[:-1] + FALLBACK_FONTS}
        for path in font_manager.findSystemFonts():
            stem = os.path.basename(path).split(".")[0].lower()
            if any(w in stem for w in ("italic", "oblique", "light", "thin", "black", "medium", "semibold")):
                continue
            stem = stem.replace("-regular", "").replace("-bold", "").replace("-", "")
            if any(w == stem or w.startswith(stem) and len(stem) >= 8 for w in want):
                try:
                    font_manager.fontManager.addfont(path)
                except (OSError, RuntimeError, ValueError):
                    continue
        have = {f.name for f in font_manager.fontManager.ttflist}
    main = next(n for n in FONTS if n in have or n == FONTS[-1])
    return [main] + [n for n in FALLBACK_FONTS if n in have and n != main]


def style() -> dict:
    """rcParams of every figure: one sans-serif face, text kept as text in the PDF and never read as math (names
    may hold '$'), thin lines, no top and right spines."""
    return {"font.family": font_list(), "font.sans-serif": font_list(), "text.parse_math": False,
            "font.size": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT,
            "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.0,
            "ytick.major.size": 2.0, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2.0,
            "lines.linewidth": 0.9, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
            "axes.spines.right": False, "axes.unicode_minus": False, "savefig.dpi": PNG_DPI,
            "image.interpolation": "antialiased"}


# ---------------------------------------------------------------- words and numbers

def count(n) -> str:
    return f"{int(round(float(n))):,}"


def plural(n, one: str, many: str | None = None) -> str:
    """'1 plant', '12 plants'."""
    return f"{count(n)} {one if round(float(n)) == 1 else (many or one + 's')}"


def sig(x, n: int = 2) -> str:
    """x at n significant digits, without an exponent."""
    x = float(x)
    if not np.isfinite(x) or x == 0:
        return "0" if x == 0 else "NA"
    d = n - 1 - int(np.floor(np.log10(abs(x))))
    v = round(x, d)
    return f"{v:,.{max(d, 0)}f}"


def length(bp) -> str:
    """A length in the unit that reads best: 132 bp, 14 kb, 1.3 Mb."""
    bp = float(bp)
    for unit, size in (("Mb", 1e6), ("kb", 1e3)):
        if bp >= size:
            v = sig(bp / size, 2 if bp / size < 100 else 3)
            return f"{v[:-2] if v.endswith('.0') else v} {unit}"
    return f"{int(round(bp))} bp"


def first_line(e: BaseException) -> str:
    """The first line of an error's message (at most 200 characters), else its kind."""
    return (str(e).strip().splitlines() or [type(e).__name__])[0][:200]


def parent_names(run: dict) -> dict:
    """{'parent1': name, 'parent2': name} as the run was given them (else 'parent 1', 'parent 2'), each shown
    under the name --names gives it."""
    given = (run["meta"].extra or {}).get("parent_names") or {}
    return {k: shown(run, str(given.get(k) or f"parent {k[-1]}")) for k in ("parent1", "parent2")}


def shown(run: dict, name: str) -> str:
    """The name a figure shows for a chromosome, sample or parent: the one given with --names, else the name."""
    return str((run.get("names") or {}).get(str(name), name))


def passed(run: dict) -> pd.DataFrame:
    """The crossovers that count: filter PASS."""
    xo = run["crossovers"]
    return xo[xo["filter"].astype(str) == "PASS"]


def pale(color, ink: float = 0.35) -> np.ndarray:
    """The color with only `ink` of its strength, on white."""
    return 1 - ink * (1 - np.array(to_rgb(color)))


def nice_ceiling(x: float) -> float:
    """The next round number (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8 or 10 x 10^k) at or above x."""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    k = 10.0 ** np.floor(np.log10(x))
    return float(next(m * k for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if m * k >= x * (1 - 1e-9)))


def nice_step(span: float, n: int = 4) -> float:
    """A tick step of 1, 2 or 5 x 10^k giving about n ticks over span."""
    if span <= 0:
        return 1.0
    raw = span / max(n, 1)
    k = 10.0 ** np.floor(np.log10(raw))
    return float(next(m * k for m in (1, 2, 5, 10) if m * k >= raw))


def rate_label(run: dict) -> str:
    return "cM per Mb" if run["meta"].design != "genomes" else "crossovers per Mb"


# ---------------------------------------------------------------- the page

class Canvas:
    """A figure laid out in millimeters from its top left corner."""

    def __init__(self, width: float, height: float):
        self.w, self.h = float(width), float(height)
        self.fig = Figure(figsize=(self.w * MM, self.h * MM))
        FigureCanvasAgg(self.fig)

    def ax(self, x: float, y: float, w: float, h: float, **kw):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **kw)

    def text(self, x: float, y: float, s: str, **kw):
        kw.setdefault("fontsize", FONT_PT)
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def key(self, items: list[tuple[str, str]], x: float, y: float, right: bool = False) -> None:
        """Colored squares with their names in a row from x (or ending at x): each color is named once, here."""
        r = self.fig.canvas.get_renderer()
        if right:
            items = items[::-1]
        for name, color in items:
            t = self.text(x, y, "\u25a0 " + name, color=color, va="center", ha="right" if right else "left")
            step = t.get_window_extent(r).width / self.fig.dpi / MM + 3.0
            x += -step if right else step


def bare(ax) -> None:
    """Axes without ticks or frame, for drawings."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


@dataclass
class Fig:
    """One figure: where it goes (name without extension, relative to the run folder), the canvas and its caption."""
    name: str
    canvas: Canvas
    caption: str
    files: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.caption = layout.point(self.caption)


def _wrap(text: str, width_px: float, renderer, prop) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}" if cur else w
        if cur and renderer.get_text_width_height_descent(trial, prop, ismath=False)[0] > width_px:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def caption_page(width: float, caption: str, last: str) -> Figure:
    """The caption as a page as wide as its figure (at least 120 mm), 10-pt text, the provenance line last."""
    from matplotlib.font_manager import FontProperties
    width = max(width, 120.0)
    margin = 4.0
    probe = Figure(figsize=(width * MM, 1))
    renderer = FigureCanvasAgg(probe).get_renderer()
    prop = FontProperties(family=font_list(), size=CAPTION_PT)
    line_mm = CAPTION_PT * 1.35 / 72 * 25.4
    lines = []
    for para in (caption, last):
        lines += _wrap(para, (width - 2 * margin) * probe.dpi * MM, renderer, prop) + [""]
    height = 2 * margin + line_mm * (len(lines) - 1)
    fig = Figure(figsize=(width * MM, height * MM))
    FigureCanvasAgg(fig)
    for i, line in enumerate(lines):
        fig.text(margin / width, 1 - (margin + i * line_mm) / height, line, ha="left", va="top", fontsize=CAPTION_PT)
    return fig


def save(f: Fig, outdir: str, label: str) -> list[str]:
    """<outdir>/<name>.pdf (figure, caption page) and .png (figure); each written whole or not at all."""
    prefix = os.path.join(outdir, f.name)
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    last = f"xocall {__version__} \u00b7 {label} \u00b7 {datetime.date.today().isoformat()}"
    with PdfPages(prefix + ".tmp.pdf", metadata={"Creator": f"xocall {__version__}", "Title": f"xocall {f.name}"}) as pdf:
        pdf.savefig(f.canvas.fig, dpi=RASTER_DPI)
        pdf.savefig(caption_page(f.canvas.w, f.caption, last), dpi=RASTER_DPI)
    os.replace(prefix + ".tmp.pdf", prefix + ".pdf")
    f.canvas.fig.savefig(prefix + ".tmp.png", dpi=PNG_DPI, format="png", metadata={"Software": None})
    os.replace(prefix + ".tmp.png", prefix + ".png")
    f.files = [f.name + ".pdf", f.name + ".png"]
    return f.files


def remove(outdir: str, stems) -> bool:
    """Delete the files of these figures; returns whether any was there."""
    found = False
    for stem in stems:
        for ext in (".pdf", ".png", "_numbers.tsv", ".tmp.pdf", ".tmp.png"):
            p = os.path.join(outdir, stem + ext)
            if os.path.exists(p):
                os.remove(p)
                found = True
    return found


# ---------------------------------------------------------------- chromosomes to scale

@dataclass
class Plan:
    """Chromosomes laid out to one scale in rows: shelves[i] = [(chrom, x_mm, width_mm)], x from the page's left."""
    shelves: list[list[tuple[str, float, float]]]
    sizes: dict
    mm_per_bp: float
    left: float
    n_all: int

    @property
    def chroms(self) -> list[str]:
        return [c for s in self.shelves for c, _, _ in s]

    def left_out(self) -> str:
        """Caption words when not every sequence is drawn."""
        n = len(self.chroms)
        return "" if n == self.n_all else f" The {count(n)} longest of {count(self.n_all)} sequences are drawn."


def _pack(sizes: dict, cap: float) -> list[list[str]]:
    """Sequences in order on shelves of at most cap bp each."""
    rows, cur, used = [], [], 0.0
    for c, n in sizes.items():
        if cur and used + n > cap * (1 + 1e-9):
            rows.append(cur)
            cur, used = [], 0.0
        used += n
        cur.append(c)
    return rows + ([cur] if cur else [])


def plan(sizes: dict, left: float = LEFT_MM, width: float = PAGE_MM, gap_mm: float = 3.0) -> Plan:
    """Lay the chromosomes out in reference order, to one scale, on as few shelves as keep the shortest at
    least MIN_CHROM_MM wide (at most MAX_SHELVES). Beyond MAX_SEQUENCES only the longest are drawn, and a
    sequence that would still be narrower than MIN_DRAWN_MM (a small scaffold beside chromosomes) is left out."""
    n_all = len(sizes)
    order = sorted(sizes, key=lambda c: -sizes[c])[:MAX_SEQUENCES]
    room = width - left - RIGHT_MM
    while True:
        keep = set(order)
        use = {c: n for c, n in sizes.items() if c in keep}
        total, longest, shortest = sum(use.values()), max(use.values()), min(use.values())
        for k in range(1, MAX_SHELVES + 1):
            cap = max(longest, total / k)
            rows = _pack(use, cap)
            while len(rows) > k:                      # sequences do not split: lengthen the shelves a little
                cap *= 1.02
                rows = _pack(use, cap)
            scale = min((room - gap_mm * (len(r) - 1)) / sum(use[c] for c in r) for r in rows)
            if shortest * scale >= MIN_CHROM_MM:
                break
        if shortest * scale >= MIN_DRAWN_MM or len(order) == 1:
            break
        order.pop()                                   # the shortest does not fit: try without it
    shelves = []
    for r in rows:
        x, shelf = left, []
        for c in r:
            shelf.append((c, x, use[c] * scale))
            x += use[c] * scale + gap_mm
        shelves.append(shelf)
    return Plan(shelves, use, scale, left, n_all)


def rate_strips(cv: Canvas, pl: Plan, run: dict, tops: list[float], label: str | None = None) -> bool:
    """The rate in windows under each shelf (top edge tops[i]): a step line with its 95% interval as a band, hot
    windows marked by a green bar along the top and cold ones by a gray bar over gray shading, a position axis beneath. Returns whether any hot or cold window is
    drawn."""
    land = run["landscape"]
    ev = land[land["evaluable"] & land["chrom"].astype(str).isin(pl.chroms)] if land is not None else None
    top = 1.0
    if ev is not None and len(ev):
        most = float(ev["rate"].max())
        top = nice_ceiling(1.15 * most) if most > 0 else 1.0                  # intervals above it are cut off
    marked = False
    unit, div = ("Mb", 1e6) if max(pl.sizes.values()) >= 2e6 else ("kb", 1e3)
    step = tick_step(pl, div)
    for i, shelf in enumerate(pl.shelves):
        for j, (c, x, w) in enumerate(shelf):
            ax = cv.ax(x, tops[i], w, STRIP_MM)
            size = pl.sizes[c]
            g = land[land["chrom"].astype(str) == c] if land is not None else None
            if g is not None and len(g):
                s, e = g["start"].to_numpy(float), g["end"].to_numpy(float)
                ok = g["evaluable"].to_numpy(bool)
                r = np.where(ok, g["rate"].to_numpy(float), np.nan)
                lo = np.where(ok, g["rate_lo"].to_numpy(float), np.nan)
                hi = np.where(ok, g["rate_hi"].to_numpy(float), np.nan)
                for k, call in enumerate(g["call"].astype(str)):
                    if call in ("hot", "cold"):
                        marked = True
                        if call == "cold":
                            ax.axvspan(s[k], e[k], color=GRAY, alpha=0.25, lw=0)
                        ax.axvspan(s[k], e[k], ymin=0.9, ymax=1.0, color=GREEN if call == "hot" else GRAY, lw=0)
                xs = np.r_[s, e[-1]]
                ax.fill_between(xs, np.r_[lo, lo[-1]], np.r_[np.minimum(hi, top), min(hi[-1], top)], step="post",
                                color=GREEN, alpha=0.25, lw=0)
                ax.step(xs, np.r_[r, r[-1]], where="post", color=GREEN, lw=0.9)
            ax.set_xlim(0, size)
            ax.set_ylim(0, top)
            ticks = [t for t in np.arange(0, size, step) if size - t > 0.12 * step or t == 0]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t / div:g}" for t in ticks])
            ax.set_yticks([0, top])
            ax.get_yticklabels()[1].set_va("top")               # inside the strip, clear of the label of the row above
            if j:
                ax.set_yticklabels([])
            elif i == 0 or label:
                ax.set_ylabel(label or rate_label(run), rotation=0, ha="right", va="center", labelpad=10)
        last = shelf[-1]
        if i == len(pl.shelves) - 1:
            cv.text((shelf[0][1] + last[1] + last[2]) / 2, tops[i] + STRIP_MM + 5.0, f"position ({unit})",
                    ha="center", va="top")
    return marked


def tick_step(pl: Plan, div: float) -> float:
    """Distance in bp between position ticks: a round number of Mb (or kb) at least 9 mm apart."""
    return nice_step(9.0 / pl.mm_per_bp / div, 1) * div


def band_label(cv: Canvas, x: float, y: float, h: float, text: str, color=INK) -> None:
    """The name of a block of rows at its left (one or two lines): turned upright where the block is tall enough,
    else level, in smaller type when the margin is narrower than the name."""
    longest = max(len(t) for t in text.split("\n"))
    if h >= longest * 1.9:
        cv.text(x - 2.5, y + h / 2, text, rotation=90, ha="right", va="center", color=color, linespacing=1.0)
        return
    fit = (x - 2.5) / (longest * FONT_PT * 0.19)                # about 0.19 mm per point and character
    cv.text(x - 1.5, y + h / 2, text, ha="right", va="center", color=color, linespacing=1.0,
            fontsize=float(np.clip(FONT_PT * fit, 5.0, FONT_PT)))


def chrom_names(cv: Canvas, pl: Plan, run: dict, tops: list[float]) -> None:
    """The name of each chromosome above its left end (baseline 1 mm above tops[i])."""
    for i, shelf in enumerate(pl.shelves):
        for c, x, w in shelf:
            name = shown(run, c)
            room = int(max(w / (FONT_PT * 0.19), 3))                     # about 0.19 mm per point and character
            cv.text(x, tops[i] - 1.0, name if len(name) <= room else name[:room - 1] + "\u2026", ha="left",
                    va="bottom")


def along_genome(run: dict, block_mm, draw_block, left: float = LEFT_MM, key: list | None = None,
                 strip_label: str | None = None) -> tuple[Canvas, Plan]:
    """The page every 'crossovers' figure shares: chromosomes to scale on shelves, a drawing of block_mm(number
    of shelves) height over each (draw_block(cv, ax, chrom, x_mm, y_mm, w_mm, first_on_shelf); ax spans the
    chromosome in bp, y runs down in mm), the rate strip beneath, the key on top (hot and cold added at the right
    when any window is)."""
    sizes = {str(c): int(n) for c, n in run["meta"].chrom_sizes.items()}
    pl = plan(sizes, left)
    k = len(pl.shelves)
    h = float(block_mm(k))
    shelf_h = 5.0 + h + 1.5 + STRIP_MM + 8.0
    top0 = 7.0
    cv = Canvas(PAGE_MM, top0 + k * shelf_h + 3.0)
    tops = [top0 + i * shelf_h + 5.0 for i in range(k)]
    chrom_names(cv, pl, run, tops)
    for i, shelf in enumerate(pl.shelves):
        for j, (c, x, w) in enumerate(shelf):
            ax = cv.ax(x, tops[i], w, h)
            bare(ax)
            ax.set_xlim(0, pl.sizes[c])
            ax.set_ylim(h, 0)
            draw_block(cv, ax, c, x, tops[i], w, j == 0)
    marked = rate_strips(cv, pl, run, [t + h + 1.5 for t in tops], strip_label)
    if key:
        cv.key(key, left, 3.5)
    if marked:
        cv.key([("hot", GREEN), ("cold", GRAY)], PAGE_MM - RIGHT_MM, 3.5, right=True)
    return cv, pl


def rug(ax, xs, y0: float, y1: float, color=INK, lw: float = 0.4) -> None:
    """Ticks at xs between y0 and y1 (axes data units)."""
    xs = np.asarray(xs, float)
    if xs.size:
        ax.vlines(xs, y0, y1, color=color, lw=lw, alpha=0.8 if xs.size < 2000 else 0.4)


def paint(rows: list[list[tuple[int, int, np.ndarray]]], size: int, n_px: int) -> np.ndarray:
    """An RGB image (rows x n_px) on white: each row's segments (start, end, color) painted over [0, size)."""
    img = np.ones((max(len(rows), 1), n_px, 3))
    f = n_px / size
    for i, segs in enumerate(rows):
        for s, e, col in segs:
            a = int(np.floor(s * f))
            b = max(int(np.ceil(e * f)), a + 1)
            img[i, a:min(b, n_px)] = col
    return img


def px_of(width_mm: float) -> int:
    """Pixels across a drawing width_mm wide in the 600-dpi raster."""
    return max(int(width_mm * MM * RASTER_DPI), 50)


def resolution(run: dict) -> Fig | None:
    """How finely the crossovers are placed: the widths of their intervals on a log axis, the median marked."""
    w = passed(run)["width"].to_numpy(float)
    w = w[np.isfinite(w) & (w > 0)]
    if w.size < 5:
        return None
    cv = Canvas(85, 62)
    ax = cv.ax(13, 4, 68, 47)
    lo, hi = np.floor(np.log10(w.min())), np.ceil(np.log10(w.max()))
    hi = max(hi, lo + 1)
    edges = np.logspace(lo, hi, int((hi - lo) * 5) + 1)
    ax.hist(w, bins=edges, color=GREEN, lw=0)
    ax.set_xscale("log")
    med = float(np.median(w))
    ax.axvline(med, color=INK, lw=0.6, ls=(0, (3, 2)))
    ax.text(med, 1.0, f" half within {length(med)}", transform=ax.get_xaxis_transform(), ha="left", va="top")
    ticks = 10.0 ** np.arange(lo, hi + 1)
    ax.set_xticks(ticks)
    ax.set_xticklabels([length(t).replace(".0", "") for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("width of the interval a crossover is placed in")
    ax.set_ylabel("crossovers")
    cap = (f"How finely the {count(w.size)} crossovers were placed. Each crossover lies somewhere inside an "
           f"interval; half of the intervals are narrower than {length(med)} and 90% narrower than "
           f"{length(np.quantile(w, 0.9))}. Denser markers or more reads narrow them.")
    return Fig("resolution", cv, cap)


# ---------------------------------------------------------------- drawing

DOOR_STEMS = ("crossovers", "resolution", "map", "interference", "reads", "control", "switches")
COMPARE_STEM = "compare"


def draw_run(run: dict) -> list[tuple[str, str]]:
    """Draw every figure of one run into its folder; returns [(name, caption)] of those written. Figures of an
    earlier report that this run no longer gives are removed."""
    design = run["meta"].design
    try:
        mod = importlib.import_module(f"xocall.report.figure_{design}")
    except ModuleNotFoundError as e:
        if e.name != f"xocall.report.figure_{design}":
            raise
        raise NotDrawnYet(f"figures of {design} runs are not drawn yet; the tables and summary are written") from None
    out = []
    remove(run["outdir"], OLD_STEMS)
    with rc_context(style()):
        for make in list(mod.FIGURES) + [resolution]:
            stem = make.__name__.strip("_")
            try:
                f = make(run)
            except Exception as e:                           # a fault in one drawing: the others are still made
                import traceback
                _LOG.warning(f"figure {stem}: drawing failed ({first_line(e)}), so it was not written; the tables "
                             "and the other figures are complete (the error is in xocall.log)")
                _LOG.debug(f"figure {stem}: the error while drawing\n" + traceback.format_exc().rstrip())
                f = None
            if f is None:
                remove(run["outdir"], [stem])
                continue
            save(f, run["outdir"], run["label"])
            out.append((f.name, f.caption))
    return out


def draw(runs: list[dict]) -> dict:
    """Draw the figures of finished runs (load_run dicts), each into its own folder, and with several runs
    their comparison into the first folder. Returns {outdir: [(name, caption)]}."""
    if not runs:
        raise ValueError("draw: no run given")
    done = {}
    for run in runs:
        done[run["outdir"]] = draw_run(run)
    first = runs[0]["outdir"]
    if len(runs) > 1 and set.intersection(*[set(r["meta"].chrom_sizes) for r in runs]):
        from . import figure_compare
        with rc_context(style()):
            f = figure_compare.compare(runs)
        if f is not None:
            save(f, first, " + ".join(r["label"] for r in runs))
            done[first].append((f.name, f.caption))
    elif remove(first, [COMPARE_STEM]):
        _LOG.info(f"compare.pdf of an earlier report was removed from {first}: it is drawn again when the runs "
                  "are given together")
    return done
