"""The overview figure of a finished run: one page of panels, a legend page, and a table of every number.

draw(runs, out_prefix) writes <out_prefix>.pdf (the figure, then its legend page), <out_prefix>.png (the
figure only) and <out_prefix>_numbers.tsv (every number on the figure and in the legend, with the table it
comes from). Each design has its layout in layout_<design>.py with a build(run) -> Drawing function; this
module holds what the layouts share: the style, a page grid in millimeters, the legend page, the numbers
table, the automatic choice of the example crossover and panels any design can use (painted chromosomes
with their crossovers and landscape, rows of every instance aligned at the switch, precision and recall).
"""
import datetime
import functools
import importlib
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from matplotlib import font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm, to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .. import __version__

# ---------------------------------------------------------------- constants

PAGE_WIDTH_MM = 180.0
# two-column journal width; the figure and its legend page fit an A4 page with margins
MAX_HEIGHT_MM = 240.0
# tallest figure page: an A4 page (297 mm) less margins and room for a caption line
LEFT_MM = 24.0
# column of track names left of every full-width panel, so all data edges line up
RIGHT_MM = 2.0
# right margin of the data edge
FONT_PT = 7.0
# on-figure text at 180 mm wide: 6-8 pt reads in print
TICK_PT = 6.0
# tick labels one point smaller than names
LETTER_PT = 9.0
# bold panel letters, larger than any other text
LEGEND_PT = 10.0
# legend page text
LINE_PT = 0.5
# axis and scaffold lines
THIN_PT = 0.3
# the thinnest data lines (single SNVs, single crossovers) that still print
PNG_DPI = 300
# PNG resolution: print quality at 180 mm (2,126 px wide)
RASTER_DPI = 600
# resolution of dense layers (paintings, ticks, heatmaps) rasterized inside the vector PDF
MM = 1 / 25.4
# inches per millimeter
FONTS = ("Arial", "Liberation Sans", "Helvetica", "Nimbus Sans", "DejaVu Sans")
# sans-serif faces in order of preference; the first one installed is used, DejaVu Sans ships with matplotlib
FALLBACK_FONTS = ("Noto Sans CJK JP", "DejaVu Sans")
# faces asked for a character the main face lacks (names in Chinese, Japanese or Korean; Greek, Cyrillic and
# symbols), those installed only; each has a bold weight, so bold names fall back too

# colors (Okabe-Ito, colorblind-safe)
BLUE = "#0072B2"          # haplotype 1 of a family or pool
VERMILLION = "#D55E00"    # haplotype 2 of a family or pool
SKY = "#56B4E9"           # identical stretches of two genomes
ORANGE = "#E69F00"        # divergent stretches of two genomes
GREEN = "#009E73"         # crossovers counted (landscape, distributions)
PURPLE = "#CC79A7"        # planted crossovers
GRAY = "#8C8C8C"          # null, expectation, context
LIGHT = "#D9D9D9"         # not callable (under hatching), scaffold fills
INK = "#000000"           # crossovers as ticks, text, axes

EXAMPLE_METRICS = ("width", "support_min", "support_max", "lod")
# the example crossover is the one nearest the medians of these (interval width, the evidence on its weaker and
# its stronger side, its LOD): typical in resolution and in evidence, never the strongest
MIN_ROW_MM = 0.1
# thinnest painted row: about one pixel at 300 dpi; more rows than fit are drawn thinner, never dropped
SHELF_GAP = 0.03
# space between chromosomes sharing a shelf, as a share of the shelf: enough to see where one ends
RASTER_MIN = 20_000
# collections with more marks than this are rasterized in the PDF; fewer stay vector (small files either way)
HATCH_MIN_MM = 0.6
# not-callable stretches at least this wide on the page are hatched; narrower ones show as the gray fill alone
MIN_CURVE = 5
# fewer instances than this give no cumulative curve and no mean profile (each would be a step of 20% or more);
# they are drawn one by one instead
BAND_CAP = 3.0
# the landscape scale holds every 95% interval up to this many times the highest window rate; a window with
# little sequence can have a far wider interval, which is cut at the top and marked
SCALE_MAX_MM = 16.0
# longest scale bar of the painted chromosomes: it fits the 24-mm name column
EDGE_MM = 0.5
# names keep this much paper from the page edge (half a millimeter: a printer's trim never meets the text)
CONF = 0.95
# confidence level of every interval drawn or given (the convention of the field)
GAP_MM = 4.5
# vertical space between panels: two lines of 7-pt text, so x-axis labels never meet the next panel letter
EDGE_TICK = 0.04
# share of a coordinate axis kept free of ticks at each end: about one tick label wide on a full-width panel, so
# no label runs past the panel or into the track names


class NotDrawnYet(NotImplementedError):
    """The overview figure of this kind of run has no layout yet; the tables and summary are unaffected."""


# ---------------------------------------------------------------- reading large tables

from .tables import iter_bed, iter_table  # noqa: E402,F401  streaming readers, used by the layouts too


def run_files(run: dict) -> dict:
    """Paths of a run's large tables (load_run's run['files']: blocks, switches, nocall, reads_evidence,
    complex_reads, markers), only those the run has."""
    return {k: v for k, v in (run.get("files") or {}).items() if v}


def planted_table(run: dict, columns: list[str], required: list[str]) -> pd.DataFrame | None:
    """The run's planted crossovers that could be found, from work/planted.tsv (run['files']['planted'] when
    given), read in chunks: `columns` (those the file has) and weight, the chance each could be found (the file's
    weight column; else 1 for detectable rows, 0 for the rest), rows of weight 0 left out; found is True only for
    a found one with an interval (start). None when the run kept none or the file lacks a `required` column."""
    path = (run.get("files") or {}).get("planted") or os.path.join(run["work"], "planted.tsv")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None
    parts = []
    for ch in iter_table(path):
        if not set(required) <= set(ch.columns) or not {"found", "start"} <= set(ch.columns):
            return None
        if "weight" in ch.columns:
            w = pd.to_numeric(ch["weight"], errors="coerce").fillna(0.0).to_numpy(float)
        elif "detectable" in ch.columns:
            w = _truth(ch["detectable"]).astype(float)
        else:
            return None
        out = ch[[c for c in columns if c in ch.columns and c != "weight"]].copy()
        out["weight"] = w
        out["found"] = _truth(ch["found"]) & pd.to_numeric(ch["start"], errors="coerce").notna().to_numpy()
        parts.append(out[w > 0])
    df = pd.concat(parts, ignore_index=True) if parts else None
    return df if df is not None and len(df) else None


def _truth(col: pd.Series) -> np.ndarray:
    """A column of True/False (or 1/0) as booleans; anything else is False."""
    if col.dtype == bool:
        return col.to_numpy(bool)
    return col.astype(str).str.strip().str.lower().isin(("true", "1")).to_numpy(bool)


def planted_widths(planted: pd.DataFrame | None, nums) -> tuple[np.ndarray | None, int]:
    """Interval widths of the found planted crossovers and the number the curve of found ones is scaled to (so
    that it ends at the share found: found weight over the weight that could be found). Registers
    planted_detectable, planted_found, planted_share (with its exact binomial interval when every weight is 1)
    and planted_median_width."""
    if planted is None:
        return None, 0
    w = planted["weight"].to_numpy(float)
    found = planted["found"].to_numpy(bool)
    w_all, w_found = float(w.sum()), float(w[found].sum())
    frac = w_found / w_all if w_all > 0 else 0.0
    whole = bool(np.all(w == 1.0))
    src = "work/planted.tsv"
    nums.add("planted_detectable", int(w_all) if whole else w_all, count(w_all), src,
             "planted crossovers that could be found" + ("" if whole else " (detectability weights summed)"))
    nums.add("planted_found", int(w_found) if whole else w_found, count(w_found), src,
             "of those found" + ("" if whole else " (weights summed)"))
    nums.add("planted_share", frac, share(frac), src, "found over could be found")
    if whole and w_all > 0:
        lo, hi = binom_ci(int(w_found), int(w_all))
        nums.add("planted_share_lo", lo, share(lo), src, f"exact binomial {CONF:.0%} interval")
        nums.add("planted_share_hi", hi, share(hi), src, f"exact binomial {CONF:.0%} interval")
    f = planted[found]
    widths = (f["end"].astype(float) - f["start"].astype(float)).to_numpy()
    if widths.size:
        m = float(np.median(widths))
        nums.add("planted_median_width", m, length(m), src, "median interval width of found ones")
    n_pl = int(round(widths.size / frac)) if frac > 0 else 0
    return widths, n_pl


def pooled_recall(power: pd.DataFrame | None) -> dict | None:
    """Recall pooled over the rows of a power table (one per sequence, or per pair and sequence): found =
    recall x n_detectable summed (rounded to whole crossovers), over n_detectable summed, rows without planted
    crossovers left out. Returns recall, lo, hi (exact binomial), k, n, rows, min, max (of the rows), coverage
    (interval_coverage weighted by found, when given) and median_width (median of the rows'); None when no row
    has planted crossovers."""
    if power is None or power.empty or not {"recall", "n_detectable"} <= set(power.columns):
        return None
    nd = pd.to_numeric(power["n_detectable"], errors="coerce").fillna(0).to_numpy(float)
    rc = pd.to_numeric(power["recall"], errors="coerce").to_numpy(float)
    ok = np.isfinite(rc) & (nd > 0)
    if not ok.any():
        return None
    h = rc * nd
    k, n = int(np.round(h[ok]).sum()), int(round(nd[ok].sum()))
    lo, hi = binom_ci(k, n)
    out = {"recall": k / n, "lo": lo, "hi": hi, "k": k, "n": n, "rows": int(ok.sum()),
           "min": float(rc[ok].min()), "max": float(rc[ok].max()), "coverage": None, "median_width": None}
    if "interval_coverage" in power.columns:
        cov = pd.to_numeric(power["interval_coverage"], errors="coerce").to_numpy(float)
        m = ok & np.isfinite(cov)
        if m.any() and h[m].sum() > 0:
            out["coverage"] = float((cov[m] * h[m]).sum() / h[m].sum())
    if "median_width" in power.columns:
        mw = pd.to_numeric(power["median_width"], errors="coerce").to_numpy(float)[ok]
        if np.isfinite(mw).any():
            out["median_width"] = float(np.nanmedian(mw))
    return out


# ---------------------------------------------------------------- style

@functools.lru_cache(maxsize=1)
def font_family() -> str:
    """The first installed face of FONTS; system fonts of the preferred faces are added to matplotlib's list
    when matplotlib does not know them yet."""
    have = {f.name for f in font_manager.fontManager.ttflist}
    if not any(n in have for n in FONTS[:-1]):
        want = {n.replace(" ", "").lower() for n in FONTS[:-1]}
        for path in font_manager.findSystemFonts():
            stem = os.path.basename(path).split("-")[0].split(".")[0].lower()
            if stem in want:
                try:
                    font_manager.fontManager.addfont(path)
                except (OSError, RuntimeError, ValueError):
                    continue
        have = {f.name for f in font_manager.fontManager.ttflist}
    return next(n for n in FONTS if n in have or n == FONTS[-1])


@functools.lru_cache(maxsize=1)
def font_list() -> list[str]:
    """The main face, then the installed faces of FALLBACK_FONTS (system fonts added to matplotlib's list when
    it does not know them yet), which matplotlib asks for any character the faces before them lack."""
    main = font_family()
    have = {f.name for f in font_manager.fontManager.ttflist}
    missing = [n for n in FALLBACK_FONTS if n not in have]
    if missing:
        want = [n.replace(" ", "").lower() for n in missing]
        for path in font_manager.findSystemFonts():
            stem = os.path.basename(path).split(".")[0].lower()
            if any(w in stem for w in ("italic", "oblique", "light", "thin", "black", "medium", "semibold")):
                continue
            stem = stem.replace("-regular", "").replace("-bold", "").replace("-", "")
            # a file holds a wanted face when its stem is the face's name or a prefix of it (one collection
            # file holds several faces: NotoSansCJK)
            if any(w == stem or w.startswith(stem) and len(stem) >= 8 for w in want):
                try:
                    font_manager.fontManager.addfont(path)
                except (OSError, RuntimeError, ValueError):
                    continue
        have = {f.name for f in font_manager.fontManager.ttflist}
    return [main] + [n for n in FALLBACK_FONTS if n in have and n != main]


def style() -> dict:
    """rcParams of every xocall figure: one sans-serif face (with fallback faces for other scripts), text kept as
    text in PDF and never read as math (names may hold '$'), thin lines."""
    return {"font.family": font_list(), "font.sans-serif": font_list(), "text.parse_math": False,
            "font.size": FONT_PT,
            "axes.labelsize": FONT_PT, "axes.titlesize": FONT_PT, "xtick.labelsize": TICK_PT,
            "ytick.labelsize": TICK_PT, "legend.fontsize": FONT_PT, "axes.linewidth": LINE_PT,
            "xtick.major.width": LINE_PT, "ytick.major.width": LINE_PT, "xtick.minor.width": THIN_PT,
            "ytick.minor.width": THIN_PT, "xtick.major.size": 2.0, "ytick.major.size": 2.0,
            "xtick.minor.size": 1.2, "ytick.minor.size": 1.2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
            "axes.labelpad": 2.0, "lines.linewidth": 0.8, "patch.linewidth": LINE_PT, "hatch.linewidth": THIN_PT,
            "hatch.color": GRAY, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
            "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False,
            "mathtext.default": "regular", "figure.dpi": 100, "savefig.dpi": PNG_DPI, "image.interpolation":
            "antialiased", "path.simplify": True}


# ---------------------------------------------------------------- numbers

def plural(n) -> str:
    """Plural ending for a count: '' for 1, else 's'."""
    return "" if round(float(n)) == 1 else "s"


def binom_ci(k: int, n: int, level: float = CONF) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval of the share k / n."""
    from scipy import stats
    a = 1 - level
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k >= n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def parent_names(meta) -> dict:
    """{'parent1': name, 'parent2': name}: the names the run was given for its parents (run.json parent_names),
    else 'parent 1' and 'parent 2'."""
    given = (getattr(meta, "extra", None) or {}).get("parent_names") or {}
    return {k: str(given.get(k) or f"parent {k[-1]}") for k in ("parent1", "parent2")}


def poisson_ci(n: float, level: float = CONF) -> tuple[float, float]:
    """Exact (Garwood) interval of a Poisson count n at the given level."""
    from scipy import stats
    a = 1 - level
    lo = 0.0 if n <= 0 else float(stats.chi2.ppf(a / 2, 2 * n) / 2)
    return lo, float(stats.chi2.ppf(1 - a / 2, 2 * n + 2) / 2)


def inner_locator(lo: float, hi: float, n: int = 6):
    """A tick locator at inner_ticks(lo, hi, n)."""
    from matplotlib.ticker import FixedLocator
    return FixedLocator(inner_ticks(lo, hi, n))


def inner_ticks(lo: float, hi: float, n: int = 6, edge: float = EDGE_TICK) -> np.ndarray:
    """Round tick positions (steps of 1, 2 or 5 x 10^k) inside [lo, hi], none within `edge` (share of the axis)
    of either end."""
    from matplotlib.ticker import MaxNLocator
    v = MaxNLocator(n, steps=[1, 2, 5, 10]).tick_values(lo, hi)
    pad = edge * (hi - lo)
    return v[(v >= lo + pad - 1e-9 * abs(hi - lo)) & (v <= hi - pad + 1e-9 * abs(hi - lo))]


def count(n) -> str:
    """3288 -> '3,288'."""
    return f"{int(round(float(n))):,}"


def share(x, digits: int | None = None) -> str:
    """0.899 -> '90%'; below 10% one decimal ('8.4%'), as a reader compares them."""
    p = 100.0 * float(x)
    if digits is None:
        digits = 0 if (p >= 10 or p == 0) else 1
    return f"{p:.{digits}f}%"


def sig(x, n: int = 2) -> str:
    """A number to n significant digits, thousands separated: 0.00449 -> '0.0045', 2.198 -> '2.2'."""
    x = float(x)
    if x == 0 or not math.isfinite(x):
        return "0" if x == 0 else str(x)
    d = max(0, n - 1 - int(math.floor(math.log10(abs(x)))))
    r = round(x, d)
    if r != 0 and math.floor(math.log10(abs(r))) > math.floor(math.log10(abs(x))):
        d = max(0, d - 1)                       # 0.000999 rounds up to 0.0010: one digit fewer after the point
    return f"{round(x, d):,.{d}f}"


def length(bp) -> str:
    """A length in bp as people write it: '752 bp', '7.5 kb', '18.6 kb', '1.3 Mb'."""
    bp = float(bp)
    if bp < 1_000:
        return f"{int(round(bp))} bp"
    unit, v = ("kb", bp / 1e3) if bp < 1_000_000 else ("Mb", bp / 1e6)
    t = f"{v:.1f}" if v < 100 else f"{int(round(v))}"
    return f"{t[:-2] if t.endswith('.0') else t} {unit}"


_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
# a number starts at a digit that follows no letter, digit, underscore or point: the digits of F2, C11 or chr1 are names


def numbers_in(text: str, names=()) -> list[str]:
    """The numbers of a text as written ('3,288', '0.0045'), for checking them against the numbers table; the
    digits of names (F2, chr1, and any of `names`, such as a line called 001) are not numbers."""
    for n in sorted({str(x) for x in names if str(x)}, key=len, reverse=True):
        text = re.sub(rf"(?<![\w.]){re.escape(n)}(?![\w])", " ", text)
    return [m.group(0).rstrip(",") for m in _NUMBER.finditer(text)]


class Numbers:
    """Every number shown on the figure or in its legend: key, value, the text shown, its source table and how
    it was taken from it. add() returns the text to show, so the drawing and the table cannot disagree."""

    def __init__(self):
        self.rows: list[dict] = []
        self._keys: dict[str, int] = {}

    def add(self, key: str, value, shown: str, source: str, how: str = "") -> str:
        row = {"key": key, "value": value, "shown": shown, "source": source, "how": how}
        if key in self._keys:
            self.rows[self._keys[key]] = row
        else:
            self._keys[key] = len(self.rows)
            self.rows.append(row)
        return shown

    def get(self, key: str):
        return self.rows[self._keys[key]]["value"]

    def shown(self, key: str) -> str:
        return self.rows[self._keys[key]]["shown"]

    def __contains__(self, key: str) -> bool:
        return key in self._keys

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["key", "value", "shown", "source", "how"])

    def write(self, path: str) -> None:
        df = self.frame()
        df["value"] = [_plain(v) for v in df["value"]]
        df.to_csv(path + ".tmp", sep="\t", index=False, lineterminator="\n")
        os.replace(path + ".tmp", path)


def _plain(v) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.10g}"
    if isinstance(v, (np.integer,)):
        return str(int(v))
    return str(v)


# ---------------------------------------------------------------- page grid

class Page:
    """A figure laid out in millimeters from its top-left corner. Boxes are placed first; figure() then makes
    a matplotlib Figure exactly as tall as the lowest box and axes() places each box on it."""

    def __init__(self, width: float = PAGE_WIDTH_MM):
        self.width = width
        self.boxes: dict[str, tuple[float, float, float, float]] = {}
        self.letters: list[tuple[str, float, float]] = []
        self.fig: Figure | None = None
        self.height = 0.0
        self.made: dict = {}                     # name -> the axes axes() made for that box
        self.gallery_where: dict = {}            # chrom -> (axes, offset in bp) of the gallery drawn
        self.end = 0.0

    @property
    def left(self) -> float:
        return LEFT_MM

    @property
    def data_width(self) -> float:
        return self.width - LEFT_MM - RIGHT_MM

    def box(self, name: str, x: float, y: float, w: float, h: float) -> None:
        self.boxes[name] = (x, y, w, h)

    def bottom(self) -> float:
        return max((y + h for _, y, _, h in self.boxes.values()), default=0.0)

    def letter(self, ch: str, y: float, x: float = 0.0) -> None:
        """A panel letter with its top-left corner at (x, y) mm."""
        self.letters.append((ch, x, y))

    def figure(self, margin: float = 1.0) -> Figure:
        """The Figure, as tall as the lowest box or the `end` mark (room for axis labels), plus margin."""
        self.height = max(self.bottom(), self.end) + margin
        if self.height > MAX_HEIGHT_MM + 1e-6:
            raise ValueError(f"figure is {self.height:.0f} mm tall, more than {MAX_HEIGHT_MM:.0f} mm")
        fig = Figure(figsize=(self.width * MM, self.height * MM))
        FigureCanvasAgg(fig)
        self.fig = fig
        for ch, x, y in self.letters:
            fig.text(x / self.width, 1 - y / self.height, ch, ha="left", va="top", fontsize=LETTER_PT,
                     fontweight="bold")
        return fig

    def axes(self, name: str, **kw):
        x, y, w, h = self.boxes[name]
        ax = self.fig.add_axes((x / self.width, 1 - (y + h) / self.height, w / self.width, h / self.height), **kw)
        self.made[name] = ax
        return ax

    def point(self, x: float, y: float) -> tuple[float, float]:
        """Figure coordinates of a point given in mm from the top-left corner."""
        return x / self.width, 1 - y / self.height


def connector(fig, ax_from, xy_from, ax_to, xy_to, **kw) -> None:
    """A thin gray line from a data point of one axes to a data point of another (zoom connectors)."""
    from matplotlib.patches import ConnectionPatch
    kw = {"color": GRAY, "lw": THIN_PT, **kw}
    fig.add_artist(ConnectionPatch(xyA=xy_from, coordsA=ax_from.transData, xyB=xy_to, coordsB=ax_to.transData,
                                   **kw))


# ---------------------------------------------------------------- legend page and outputs

@dataclass
class Drawing:
    """What a layout hands back: the figure page, the legend (headline, then (letter, text) per panel, then
    closing notes), and the numbers table."""
    page: Page
    headline: str
    panels: list[tuple[str, str]]
    numbers: Numbers
    notes: list[str] = field(default_factory=list)
    provenance: str = ""


def _wrap(text: str, width_px: float, renderer, prop) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}" if cur else w
        if cur and renderer.get_text_width_height_descent(trial, prop, ismath=False)[0] > width_px:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def legend_figure(d: Drawing) -> Figure:
    """The legend page: as wide as the figure, 10-pt text, headline first, one paragraph per panel with its
    letter in bold, the provenance line last; the height fits the text."""
    from matplotlib.font_manager import FontProperties
    width = d.page.width
    margin, indent = 4.0, 5.0
    probe = Figure(figsize=(width * MM, 1))
    renderer = FigureCanvasAgg(probe).get_renderer()
    prop = FontProperties(family=font_list(), size=LEGEND_PT)
    px_per_mm = probe.dpi * MM
    line_mm = LEGEND_PT * 1.35 / 72 * 25.4
    blocks = [(None, d.headline)] + list(d.panels) + [(None, n) for n in d.notes] + [(None, d.provenance)]
    laid, y = [], margin
    for ch, text in blocks:
        if not text:
            continue
        x0 = margin + (indent if ch else 0.0)
        lines = _wrap(text, (width - x0 - margin) * px_per_mm, renderer, prop)
        laid.append((ch, x0, y, lines))
        y += line_mm * len(lines) + line_mm * 0.45
    height = y + margin
    fig = Figure(figsize=(width * MM, height * MM))
    FigureCanvasAgg(fig)
    for ch, x0, y0, lines in laid:
        if ch:
            fig.text(margin / width, 1 - y0 / height, ch, ha="left", va="top", fontsize=LEGEND_PT,
                     fontweight="bold")
        for i, line in enumerate(lines):
            fig.text(x0 / width, 1 - (y0 + i * line_mm) / height, line, ha="left", va="top", fontsize=LEGEND_PT)
    return fig


def legend_text(d: Drawing) -> str:
    """The legend as one plain text (for checks and logs)."""
    parts = [d.headline] + [f"{c} {t}" for c, t in d.panels] + list(d.notes) + [d.provenance]
    return "\n".join(p for p in parts if p)


def write(d: Drawing, out_prefix: str) -> None:
    """<out_prefix>.pdf (figure page, legend page), .png (figure) and _numbers.tsv; each written whole or
    not at all."""
    fig = d.page.fig
    leg = legend_figure(d)
    meta = {"Creator": f"xocall {__version__}", "Title": "xocall overview figure"}
    tmp = out_prefix + ".tmp.pdf"
    with PdfPages(tmp, metadata=meta) as pdf:
        pdf.savefig(fig, dpi=RASTER_DPI)
        pdf.savefig(leg, dpi=RASTER_DPI)
    os.replace(tmp, out_prefix + ".pdf")
    fig.savefig(out_prefix + ".tmp.png", dpi=PNG_DPI, format="png", metadata={"Software": None})
    os.replace(out_prefix + ".tmp.png", out_prefix + ".png")
    d.numbers.write(out_prefix + "_numbers.tsv")


def provenance(run: dict, numbers: Numbers) -> str:
    """Last legend line: tool version, run folder name and date (never a host name or a path)."""
    v = numbers.add("version", run["meta"].version, run["meta"].version, "run.json", "version of the run")
    today = datetime.date.today().isoformat()
    numbers.add("date", today, today, "drawing date", "the day the figure was drawn")
    return f"xocall {v} · {run['label']} · {today}"


def draw(runs: list[dict], out_prefix: str) -> None:
    """Draw the overview figure of finished runs (load_run dicts) into <out_prefix>.pdf, .png and
    _numbers.tsv. Raises NotDrawnYet for a design without a layout. Several runs: each run's own figure goes
    into its own folder and their comparison into <folder of out_prefix>/xocall_compare (see draw_several)."""
    if not runs:
        raise ValueError("draw: no run given")
    if len(runs) > 1:
        return draw_several(runs, out_prefix)
    run = runs[0]
    design = run["meta"].design
    try:
        layout = importlib.import_module(f"xocall.report.layout_{design}")
    except ModuleNotFoundError as e:
        if e.name != f"xocall.report.layout_{design}":
            raise
        raise NotDrawnYet(f"the overview figure of {design} runs is not drawn yet; the tables and summary are "
                          "written") from None
    with rc_context(style()):
        d = layout.build(run)
        write(d, out_prefix)


# ---------------------------------------------------------------- checks shared by the tests of every layout

def text_boxes(fig) -> list[tuple[str, object]]:
    """(text, bounding box in display units) of every text a figure draws: tick labels only of the ticks inside
    the view (matplotlib keeps others it does not draw), other texts when visible and not empty."""
    from matplotlib.text import Text
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels, drawn = set(), []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for t in axis.get_major_ticks() + axis.get_minor_ticks():
                labels.update((id(t.label1), id(t.label2)))
            if ax.get_visible() and ax.axison:
                drawn += [lab for t in axis._update_ticks() for lab in (t.label1, t.label2)]
    texts = drawn + [t for t in fig.findobj(Text) if id(t) not in labels]
    out = []
    for t in texts:
        if not t.get_visible() or not str(t.get_text()).strip():
            continue
        ax = getattr(t, "axes", None)
        if ax is not None and not ax.get_visible():
            continue
        out.append((t.get_text(), t.get_window_extent(renderer)))
    return out


def texts_off_page(fig, tol_px: float = 0.5) -> list[str]:
    """Texts that reach past an edge of the figure by more than tol_px."""
    w, h = fig.bbox.width, fig.bbox.height
    return [t for t, b in text_boxes(fig) if b.x0 < -tol_px or b.y0 < -tol_px or b.x1 > w + tol_px
            or b.y1 > h + tol_px]


def overlapping_texts(fig, tol_px: float = 0.5) -> list[tuple[str, str]]:
    """Pairs of texts whose boxes overlap by more than tol_px in both directions."""
    boxes = text_boxes(fig)
    bad = []
    for i in range(len(boxes)):
        a, ba = boxes[i]
        for j in range(i + 1, len(boxes)):
            b, bb = boxes[j]
            ox = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)
            oy = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
            if ox > tol_px and oy > tol_px:
                bad.append((a, b))
    return bad


# ---------------------------------------------------------------- the example crossover

def choose_example(xo: pd.DataFrame, chrom_order: list[str], chrom_sizes: dict, half_width: float,
                   nocall: str | None = None, numbers: Numbers | None = None,
                   eligible: pd.Series | None = None) -> pd.Series | None:
    """The example crossover, by rule: among PASS crossovers, the one whose interval width, support on its
    weaker and its stronger side and LOD lie nearest the medians of all PASS crossovers (Euclidean distance of
    percentile ranks to 50%), whose interval touches no not-callable stretch (nocall BED) and which lies at
    least one display width (2 x half_width) from a chromosome end and from any flagged crossover. Ties go to
    the first in genome order. None when no crossover qualifies. eligible (boolean, indexed as xo): a
    further condition of a design (False: never chosen); the ranks still come from every PASS crossover."""
    if xo is None or xo.empty:
        return None
    f = xo["filter"].astype(str)
    p = xo[f == "PASS"].copy()
    if p.empty:
        return None
    p["support_min"] = np.minimum(p["support_left"], p["support_right"])
    p["support_max"] = np.maximum(p["support_left"], p["support_right"])
    ranks = np.column_stack([p[m].rank(pct=True, method="average").to_numpy() for m in EXAMPLE_METRICS])
    p["rank_distance"] = np.sqrt(((ranks - 0.5) ** 2).sum(axis=1))
    order = {c: i for i, c in enumerate(chrom_order)}
    p["_chrom"] = p["chrom"].map(order).fillna(len(order)).astype(int)
    span = 2.0 * half_width
    size = p["chrom"].map(lambda c: chrom_sizes.get(c, 0)).astype(np.int64)
    ok = (p["start"] - span >= 0) & (p["end"] + span <= size)
    if eligible is not None:
        ok &= eligible.reindex(p.index, fill_value=False).astype(bool)
    flagged = xo[f != "PASS"]
    for c, g in flagged.groupby("chrom"):
        fs = np.sort(g["start"].to_numpy())
        fe = np.sort(g["end"].to_numpy())
        m = (p["chrom"] == c).to_numpy()
        if not m.any():
            continue
        s, e = p.loc[m, "start"].to_numpy(), p.loc[m, "end"].to_numpy()
        # a flagged interval [fs, fe) is too near when it starts before e + span and ends after s - span
        n_start_before = np.searchsorted(fs, e + span, side="left")
        n_end_before = np.searchsorted(fe, s - span, side="right")
        ok.loc[m] &= (n_start_before - n_end_before) <= 0
    if nocall:
        hit = np.zeros(len(p), dtype=bool)
        idx = {c: np.flatnonzero((p["chrom"] == c).to_numpy()) for c in p["chrom"].unique()}
        for chunk in iter_bed(nocall):
            for c, g in chunk.groupby("chrom"):
                if c not in idx:
                    continue
                k = idx[c]
                s, e = p["start"].to_numpy()[k], p["end"].to_numpy()[k]
                gs, ge = g["start"].to_numpy(np.int64), g["end"].to_numpy(np.int64)
                o = np.argsort(gs)
                gs, ge = gs[o], np.maximum.accumulate(ge[o])
                j = np.searchsorted(gs, e, side="left")            # stretches starting before the interval ends
                prev_end = np.where(j > 0, ge[np.maximum(j - 1, 0)], -1)
                hit[k] |= prev_end > s
        ok &= ~hit
    q = p[ok.to_numpy()].sort_values(["rank_distance", "_chrom", "start"], kind="stable")
    if q.empty:
        return None
    ex = q.iloc[0]
    if numbers is not None:
        numbers.add("example_rule", "nearest the medians", "nearest the medians", "crossovers.tsv",
                    "PASS crossover with the smallest Euclidean distance of the percentile ranks of width, the "
                    "smaller and the larger support and LOD to 50%; interval clear of nocall.bed; at least "
                    f"{int(span):,} bp (one display width) from a chromosome end and from any flagged crossover; "
                    "ties to the first in genome order")
        numbers.add("example_candidates", int(ok.sum()), count(ok.sum()), "crossovers.tsv",
                    "PASS crossovers meeting the rule's place conditions")
        for k in ("event_id", "chrom", "start", "end", "width", "support_left", "support_right", "lod",
                  "rank_distance"):
            v = ex[k]
            numbers.add(f"example_{k}", v, str(v) if not isinstance(v, float) else sig(v, 3), "crossovers.tsv",
                        "the example crossover")
    return ex


# ---------------------------------------------------------------- painted chromosomes (gallery)

def _pack(sizes: dict, shelf: float, gap: float) -> list[list[int]]:
    """Chromosomes in their given order, left to right, a new shelf when the next one does not fit."""
    rows: list[list[int]] = []
    used = math.inf
    for i, L in enumerate(sizes.values()):
        if rows and used + gap + L <= shelf + 1e-9:
            rows[-1].append(i)
            used += gap + L
        else:
            rows.append([i])
            used = float(L)
    return rows


def shelves(sizes: dict, max_shelves: int, gap_share: float = SHELF_GAP):
    """Place chromosomes in their given (reference) order on at most max_shelves rows (shelves) of one bp scale,
    wrapping to the next shelf when one is full, each shelf as short as possible (the most detail): the
    shortest shelf length, from the longest chromosome up, that needs no more shelves. Returns (shelf length in
    bp, gap in bp, [[(chrom, offset bp), ...] per shelf])."""
    names = list(sizes)
    total = float(sum(sizes.values()))
    longest = float(max(sizes.values()))
    # grow the shelf until all fit on one: shelf >= total + (n - 1) gaps, the gaps growing with the shelf; never
    # so far that gaps take more of a shelf than the sequences do (many short ones then take more shelves)
    n_gaps = gap_share * (len(sizes) - 1)
    limit = total * (1 + gap_share) + longest
    if n_gaps <= 0.5:
        limit = max(limit, 1.03 * total / (1.0 - n_gaps))
    # the shortest shelf of the series longest x 1.02^j that needs no more shelves (or the first past the
    # limit): found by halving the range of j, as the number of shelves never grows with the shelf
    want = max(1, max_shelves)

    def fits(j):
        sh = longest * 1.02 ** j
        return len(_pack(sizes, sh, gap_share * sh)) <= want or sh >= limit

    lo_j, hi_j = 0, max(0, math.ceil(math.log(max(limit / longest, 1.0)) / math.log(1.02)))
    while not fits(hi_j):
        hi_j += 1
    while lo_j < hi_j:
        mid = (lo_j + hi_j) // 2
        if fits(mid):
            hi_j = mid
        else:
            lo_j = mid + 1
    shelf = longest * 1.02 ** hi_j
    gap = gap_share * shelf
    rows = _pack(sizes, shelf, gap)
    out = []
    for r in rows:
        x, placed = 0.0, []
        for i in r:
            placed.append((names[i], x))
            x += sizes[names[i]] + gap
        out.append(placed)
    return shelf, gap, out


def _merged(starts, ends) -> tuple[np.ndarray, np.ndarray]:
    """Overlapping or touching intervals [starts, ends) joined: sorted and disjoint."""
    s, e = np.asarray(starts, float), np.asarray(ends, float)
    if s.size < 2:
        return s, e
    o = np.argsort(s, kind="stable")
    s, e = s[o], e[o]
    ce = np.maximum.accumulate(e)
    brk = np.r_[True, s[1:] > ce[:-1]]
    idx = np.flatnonzero(brk)
    return s[idx], ce[np.r_[idx[1:] - 1, s.size - 1]]


def pixel_cover(starts: np.ndarray, ends: np.ndarray, px_bp: float, n_px: int) -> np.ndarray:
    """Share of each pixel [j px_bp, (j+1) px_bp) covered by intervals [starts, ends) (bp coordinates from 0);
    overlapping intervals count once."""
    cov = np.zeros(n_px + 2)
    if len(starts) == 0:
        return cov[:n_px]
    starts, ends = _merged(starts, ends)
    f0 = np.clip(np.asarray(starts, float) / px_bp, 0, n_px)
    f1 = np.clip(np.asarray(ends, float) / px_bp, 0, n_px)
    i0, i1 = np.floor(f0).astype(np.int64), np.floor(f1).astype(np.int64)
    same = i0 == i1
    np.add.at(cov, i0[same], (f1 - f0)[same])
    d = ~same
    np.add.at(cov, i0[d], i0[d] + 1 - f0[d])
    np.add.at(cov, i1[d], f1[d] - i1[d])
    full = np.zeros(n_px + 3)
    np.add.at(full, i0[d] + 1, 1.0)
    np.add.at(full, i1[d], -1.0)
    cov += np.cumsum(full)[: n_px + 2]
    return np.clip(cov[:n_px], 0, 1)


def runs_of(mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """[start, end) index runs where mask is True, at least min_len long."""
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.flatnonzero(np.diff(m.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(d[::2], d[1::2]) if b - a >= min_len]


def paint_codes(segments, n_codes: int, shift: float, px_bp: float, n_px: int) -> np.ndarray:
    """The code each of n_px pixels shows for stretches (starts, ends, codes) shifted by `shift` bp: the code
    covering most of the pixel, n_codes (not callable) where nothing covers most of it. Where two codes cover a
    pixel alike, the later code shows (stretches of two states may overlap: divergent over identical)."""
    cov = np.zeros((n_codes + 1, n_px))
    if segments is not None:
        s, e, c = segments
        for code in range(n_codes):
            m = c == code
            if m.any():
                cov[code] = pixel_cover(s[m] + shift, e[m] + shift, px_bp, n_px)
    cov[-1] = 1.0 - np.clip(cov[:-1].sum(axis=0), 0, 1)
    states = cov[:-1][::-1]                                   # later codes first: they win a tie
    best = n_codes - 1 - np.argmax(states, axis=0) if n_codes else np.zeros(n_px, np.int64)
    top = states.max(axis=0) if n_codes else np.zeros(n_px)
    return np.where(cov[-1] > top, n_codes, best)


@dataclass
class Track:
    """One painted row of the gallery: per chromosome (starts, ends, codes) of its stretches; codes index
    `colors`, in order of precedence (where two cover a pixel alike, the later shows); where no stretch lies the
    row is not callable (gray, hatched). called=False draws the whole row hatched."""
    label: str
    segments: dict
    colors: tuple
    called: bool = True


SHELF = {"name": 2.4, "tick": 2.3, "gap": 0.6, "strip": 5.0, "bars": 1.6, "space": 2.2, "scale": 3.4}
# heights (mm) of the parts of one gallery shelf, top to bottom (painted rows between tick and gap): one 7-pt
# line for the name, a tick row whose 6-pt name clears the first track name, a landscape strip tall enough to
# read a fourfold change, region bars one stroke high, a gap between shelves, and (one shelf only) a row for
# the scale bar and its 6-pt label
LABEL_ROW_MM = 2.2
# a painted row at least this tall carries its own 6-pt name (2.0 mm high); thinner rows are named every few
# rows


def shelf_height(n_tracks: int, row_mm: float, has_land: bool) -> float:
    h = SHELF["name"] + SHELF["tick"] + n_tracks * row_mm + SHELF["space"]
    return h + (SHELF["gap"] + SHELF["strip"] + SHELF["bars"] if has_land else 0.0)


def gallery_plan(sizes: dict, n_tracks: int, has_land: bool, budget_mm: float) -> dict:
    """Shelves and row height for a gallery that fits budget_mm: rows tall enough to carry their names when
    there are few tracks (as many shelves as then fit, each as short as possible), thinner rows down to
    MIN_ROW_MM when there are many."""
    n = max(1, n_tracks)
    fixed = shelf_height(0, 0.0, has_land)
    target = LABEL_ROW_MM if n <= 8 else MIN_ROW_MM
    max_sh = max(1, int(budget_mm // (fixed + n * target)))
    shelf, gap, rows = shelves(sizes, max_sh)
    row = (budget_mm / len(rows) - fixed) / n
    row = float(np.clip(row, MIN_ROW_MM, 2.6))
    extra = SHELF["scale"] if len(rows) == 1 else 0.0          # one shelf: the scale bar goes beneath it
    return {"shelf_len": shelf, "gap": gap, "rows": rows, "row_mm": row, "has_land": has_land,
            "height": len(rows) * shelf_height(n, row, has_land) - SHELF["space"] + extra}


def gallery(page: Page, top: float, plan: dict, sizes: dict, tracks: list[Track], ticks: dict,
            landscape: pd.DataFrame | None, hot: pd.DataFrame | None, cold: pd.DataFrame | None, numbers: Numbers,
            *, flagged: dict | None = None, tick_label: str = "crossovers", rate_label: str = "per Mb",
            mark: tuple | None = None, mark_label: str = "", key: tuple = ()) -> dict:
    """Place the painted chromosomes on the page from `top` (mm), as planned by gallery_plan(): per
    chromosome its name, a row of crossover ticks (`ticks`: chrom -> positions; `flagged` in light gray
    behind them), one painted row per track and, beneath, the landscape (rate per Mb with its 95% interval in
    green, the chromosome's expectation as a gray line, hot regions as filled and cold ones as open bars).
    mark = (chrom, start, end): a box around that stretch (the source of a zoom), mark_label its size in bold.
    key = ((name, color), ...): the colors of the painted rows, named in their hue above the track names.
    Call draw_gallery() after page.figure()."""
    geo = dict(plan)
    shelf_mm = shelf_height(len(tracks), plan["row_mm"], plan["has_land"])
    extra = SHELF["scale"] if len(plan["rows"]) == 1 else 0.0
    for k, _ in enumerate(plan["rows"]):
        page.box(f"gallery{k}", page.left, top + k * shelf_mm, page.data_width, shelf_mm - SHELF["space"] + extra)
    geo.update(top=top, shelf_mm=shelf_mm, bottom=top + plan["height"], sizes=sizes, tracks=tracks, ticks=ticks,
               flagged=flagged or {}, landscape=landscape, hot=hot, cold=cold, tick_label=tick_label,
               rate_label=rate_label, mark=mark, mark_label=mark_label, key=key)
    geo["per_bp"] = per_bp(landscape) if plan["has_land"] else float("nan")
    if plan["has_land"]:
        ev = landscape[landscape["evaluable"]]
        rate = ev["rate"].to_numpy(float)
        hi = ev["rate_hi"].to_numpy(float)
        top = float(np.nanmax(rate)) if np.isfinite(rate).any() else 0.0
        top_hi = float(np.nanmax(hi)) if np.isfinite(hi).any() else 0.0
        ymax = min(top_hi, BAND_CAP * top) if top > 0 else top_hi
        geo["ymax"] = nice_ceiling(max(ymax, top) if max(ymax, top) > 0 else 1.0)
        n_cut = int((hi > geo["ymax"] * (1 + 1e-9)).sum())
        numbers.add("landscape_scale", geo["ymax"], f"{geo['ymax']:g}", "landscape.tsv",
                    f"top of the landscape scale: the highest rate_hi, at most {BAND_CAP:g} times the highest rate, "
                    "rounded up")
        numbers.add("landscape_cut", n_cut, count(n_cut), "landscape.tsv",
                    "windows whose 95% interval reaches above the scale (marked by a caret)")
    bp_mm = plan["shelf_len"] / page.data_width
    bar = nice_floor(SCALE_MAX_MM * bp_mm)
    geo["scale_bp"] = bar
    numbers.add("scale_bar", bar, length(bar), "run.json", "scale bar of the painted chromosomes")
    return geo


def nice_floor(x: float) -> float:
    """The round number (1, 2 or 5 x 10^k) at or below x."""
    e = 10 ** math.floor(math.log10(x))
    return max(m * e for m in (1, 2, 5) if m * e <= x * (1 + 1e-9))


def text_mm(text: str, pt: float) -> float:
    """Width of a text in mm in the figure's faces (fallback faces for characters the main face lacks), every
    character taken literally ('$' is not math)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    if not text.strip():
        return 0.0
    prop = FontProperties(family=font_list())
    if "$" in text:
        with rc_context({"text.parse_math": False}):
            return TextPath((0, 0), text, size=pt, prop=prop).get_extents().width / 72 * 25.4
    return TextPath((0, 0), text, size=pt, prop=prop).get_extents().width / 72 * 25.4


def nice_ceiling(x: float) -> float:
    """The next round number at or above x (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8 x 10^k)."""
    if x <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(x))
    for m in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if m * e >= x * (1 - 1e-9):
            return m * e
    return 10 * e


def _ticks(ax, xs, y0, y1, color, lw, gid: str | None = None) -> None:
    from matplotlib.collections import LineCollection
    xs = np.asarray(xs, float)
    if not xs.size:
        return
    seg = np.stack([np.column_stack([xs, np.full_like(xs, y0)]), np.column_stack([xs, np.full_like(xs, y1)])],
                   axis=1)
    ax.add_collection(LineCollection(seg, colors=color, linewidths=lw, rasterized=xs.size > RASTER_MIN, gid=gid))


def gallery_marks(page: Page) -> pd.DataFrame:
    """The crossover ticks of the gallery read back from the drawn figure: chrom, pos (bp), kind ('pass' or
    'flagged') and color, so a check can compare the marks with the tables rather than with the layout's own
    arithmetic."""
    rows = []
    by_ax: dict = {}
    for chrom, (ax, off) in page.gallery_where.items():
        by_ax.setdefault(id(ax), (ax, []))[1].append((off, chrom))
    for ax, placed in by_ax.values():
        placed.sort()
        offs = np.array([o for o, _ in placed])
        names = [c for _, c in placed]
        for col in ax.collections:
            gid = col.get_gid() or ""
            if not gid.startswith("ticks:"):
                continue
            xs = np.array([seg[0][0] for seg in col.get_segments()])
            k = np.searchsorted(offs, xs, side="right") - 1
            color = to_hex(col.get_colors()[0])
            rows += [(names[j], x - offs[j], gid[6:], color) for x, j in zip(xs, k)]
    return pd.DataFrame(rows, columns=["chrom", "pos", "kind", "color"])


def draw_gallery(page: Page, geo: dict) -> dict:
    """Draw the shelves placed by gallery(); returns {chrom: (axes, x offset)}."""
    tracks, n = geo["tracks"], len(geo["tracks"])
    shelf_len, row_mm = geo["shelf_len"], geo["row_mm"]
    y_tick = SHELF["name"]
    y_paint = y_tick + SHELF["tick"]
    y_land = y_paint + n * row_mm + SHELF["gap"]
    strip = SHELF["strip"]
    light = np.array(to_rgb(LIGHT))
    where = {}
    land = geo["landscape"]
    for k, placed in enumerate(geo["rows"]):
        ax = page.axes(f"gallery{k}")
        _, _, w_mm, h_mm = page.boxes[f"gallery{k}"]
        ax.axis("off")
        n_px = max(1, int(round(w_mm * MM * RASTER_DPI)))
        px_bp = shelf_len / n_px
        img = np.zeros((max(1, n), n_px, 4))
        hatch = []
        tk, fl = [], []
        for chrom, off in placed:
            size = geo["sizes"][chrom]
            where[chrom] = (ax, off)
            j0, j1 = int(off / px_bp), min(n_px, int(math.ceil((off + size) / px_bp)))
            for r, t in enumerate(tracks):
                # each pixel takes the color of what covers most of it (a state, or nothing: not callable),
                # so no blend of colors appears that has no meaning
                seg = t.segments[chrom] if t.called and chrom in t.segments else None
                pick = paint_codes(seg, len(t.colors), off - j0 * px_bp, px_bp, j1 - j0)
                palette = np.array([to_rgb(col) for col in t.colors] + [light])
                img[r, j0:j1, :3] = palette[pick]
                img[r, j0:j1, 3] = 1.0
                min_px = max(1, int(HATCH_MIN_MM * MM * RASTER_DPI))
                for a, b in runs_of(pick == len(t.colors), min_px):
                    hatch.append(((j0 + a) * px_bp, y_paint + r * row_mm, (b - a) * px_bp))
            ax.text(off, SHELF["name"] * 0.85, chrom, ha="left", va="bottom", fontsize=FONT_PT)
            fl.append(np.asarray(geo["flagged"].get(chrom, []), float) + off)
            tk.append(np.asarray(geo["ticks"].get(chrom, []), float) + off)
            ax.plot([off, off + size], [y_tick + SHELF["tick"] - 0.1] * 2, color=GRAY, lw=THIN_PT)
            if geo["has_land"]:
                _landscape_strip(ax, land[land["chrom"] == chrom], off, size, y_land, strip, geo["ymax"],
                                 scale=geo["per_bp"])
                _regions(ax, geo["hot"], chrom, off, y_land + strip + 0.35, filled=True)
                _regions(ax, geo["cold"], chrom, off, y_land + strip + 0.35, filled=False)
            mk = geo["mark"]
            if mk is not None and mk[0] == chrom:
                wmin = 1.0 / w_mm * shelf_len
                mid = (mk[1] + mk[2]) / 2 + off
                half = max((mk[2] - mk[1]) / 2, wmin / 2)
                ax.add_patch(Rectangle((mid - half, y_tick - 0.25), 2 * half, SHELF["tick"] + n * row_mm + 0.5,
                                       fill=False, lw=LINE_PT, edgecolor=INK, zorder=5))
                geo["mark_xy"] = (ax, mid - half, mid + half, y_paint + n * row_mm + 0.25)
                x_mm = page.boxes[f"gallery{k}"][0]
                geo["mark_mm"] = (x_mm + (mid - half) / shelf_len * w_mm, x_mm + (mid + half) / shelf_len * w_mm,
                                  page.boxes[f"gallery{k}"][1] + y_paint + n * row_mm + 0.25, chrom, k)
                if geo.get("mark_label"):
                    xl = _mark_label_x(geo["mark_label"], chrom, off, mid - half, mid + half, placed, shelf_len,
                                       w_mm)
                    ax.text(xl, SHELF["name"] * 0.85, geo["mark_label"], ha="left", va="bottom", fontsize=FONT_PT,
                            fontweight="bold", zorder=6)
        _ticks(ax, np.concatenate(fl) if fl else [], y_tick + 0.2, y_tick + SHELF["tick"] - 0.3, LIGHT, THIN_PT,
               "ticks:flagged")
        _ticks(ax, np.concatenate(tk) if tk else [], y_tick + 0.2, y_tick + SHELF["tick"] - 0.3, INK, THIN_PT,
               "ticks:pass")
        if n:
            ax.imshow(img, extent=(0, shelf_len, y_paint + n * row_mm, y_paint), aspect="auto",
                      interpolation="nearest", zorder=1)
        for x0, y0, w in hatch:
            ax.add_patch(Rectangle((x0, y0), w, row_mm, fill=False, hatch="//////", lw=0, edgecolor=GRAY,
                                   zorder=2))
        ax.set_xlim(0, shelf_len)
        ax.set_ylim(h_mm, 0)
        if k == 0:
            _gallery_labels(page, ax, geo, tracks, y_tick, y_paint, y_land)
        _track_names(page, ax, geo, tracks, y_paint, y_land)
        if k == 1 or (k == 0 and len(geo["rows"]) == 1):
            _scale_bar(page, ax, geo, k, y_tick, beneath=len(geo["rows"]) == 1)
    page.gallery_where = dict(where)
    return where


def _scale_bar(page, ax, geo, k: int, y_tick, beneath: bool) -> None:
    """One scale bar for every shelf: in the name column of the second shelf, level with its tick row (above
    the row names every shelf carries), or beneath a lone shelf at its right end."""
    w = geo["scale_bp"] / geo["shelf_len"]                    # share of the shelf width
    tr = ax.get_yaxis_transform()
    if beneath:
        y = page.boxes["gallery0"][3] - 0.6
        x1 = 1.0
    else:
        y = y_tick + SHELF["tick"] / 2 + 0.4
        x1 = -1.2 / page.data_width
    ax.plot([x1 - w, x1], [y, y], transform=tr, color=INK, lw=1.0, solid_capstyle="butt", clip_on=False)
    ax.text(x1 - w / 2, y - 0.4, length(geo["scale_bp"]), transform=tr, ha="center", va="bottom",
            fontsize=TICK_PT)
    bx, by, _, _ = page.boxes[f"gallery{k}"]
    geo["scale_mm"] = (bx + (x1 - w) * page.data_width, by + y - 2.6, bx + x1 * page.data_width, by + y + 0.3)


def zoom_path_clear(page, geo: dict, to_y_mm: float) -> bool:
    """Whether straight lines from the bottom corners of the marked stretch to the left and right data edges at
    to_y_mm cross no chromosome of the gallery other than the marked one."""
    if "mark_mm" not in geo:
        return False
    x0, x1, y0, mark_chrom, mark_k = geo["mark_mm"]
    rects = []
    for k, placed in enumerate(geo["rows"]):
        bx, by, bw, bh = page.boxes[f"gallery{k}"]
        for chrom, off in placed:
            if chrom == mark_chrom and k == mark_k:
                continue
            size = geo["sizes"][chrom]
            rects.append((bx + off / geo["shelf_len"] * bw, by, bx + (off + size) / geo["shelf_len"] * bw, by + bh))
    if "scale_mm" in geo:
        rects.append(geo["scale_mm"])
    t = np.linspace(0, 1, 400)
    for xs, xe in ((x0, page.left), (x1, page.left + page.data_width)):
        px, py = xs + (xe - xs) * t, y0 + (to_y_mm - y0) * t
        for a, b, c, d in rects:
            if np.any((px > a) & (px < c) & (py > b) & (py < d)):
                return False
    return True


def _track_names(page, ax, geo, tracks, y_paint, y_land) -> None:
    """Track names left of a shelf (every shelf), thinned to one per LABEL_ROW_MM when rows are thin."""
    tr = ax.get_yaxis_transform()
    x = -1.2 / page.data_width
    row = geo["row_mm"]
    step = max(1, int(math.ceil(LABEL_ROW_MM / row - 1e-9)))
    geo["row_step"] = step                      # every step-th row is named (the legend says so)
    # names keep LABEL_ROW_MM from the tick row's name and from the landscape scale beneath
    first = max(0, int(math.ceil((LABEL_ROW_MM - SHELF["tick"] / 2) / row - 0.5 - 1e-9)))
    last_y = (y_land - LABEL_ROW_MM / 2) if geo["has_land"] else math.inf
    for r, t in enumerate(tracks):
        yc = y_paint + (r + 0.5) * row
        if r < first or (r - first) % step or yc > last_y:
            continue
        ax.text(x, yc, fit_name(t.label, page.left - 1.2 - EDGE_MM, TICK_PT), transform=tr, ha="right",
                va="center", fontsize=TICK_PT, color=INK if t.called else GRAY)


def _gallery_labels(page, ax, geo, tracks, y_tick, y_paint, y_land) -> None:
    """Left of the first shelf: the tick row's name, the color key and the landscape scale."""
    tr = ax.get_yaxis_transform()
    x = -1.2 / page.data_width
    ax.text(x, y_tick + SHELF["tick"] / 2, geo["tick_label"], transform=tr, ha="right", va="center",
            fontsize=TICK_PT)
    xk = x
    for name, color in reversed(geo.get("key") or ()):
        ax.text(xk, SHELF["name"] * 0.85, name, transform=tr, ha="right", va="bottom", fontsize=TICK_PT, color=color)
        xk -= (text_mm(name, TICK_PT) + 1.5) / page.data_width
    if geo["has_land"]:
        s = SHELF["strip"]
        xs = -0.9 / page.data_width
        ax.plot([xs, xs], [y_land, y_land + s], transform=tr, color=INK, lw=LINE_PT, clip_on=False)
        top = f"{geo['ymax']:g}"
        for yy, lab, va in ((y_land + s, "0", "bottom"), (y_land, top, "top")):
            ax.plot([xs, xs - 0.5 / page.data_width], [yy, yy], transform=tr, color=INK, lw=LINE_PT, clip_on=False)
            ax.text(xs - 0.8 / page.data_width, yy, lab, transform=tr, ha="right", va=va, fontsize=TICK_PT)
        ax.text(xs - (1.8 + text_mm(top, TICK_PT)) / page.data_width, y_land + s / 2, geo["rate_label"],
                transform=tr, ha="right", va="center", fontsize=TICK_PT, color=GREEN)
        yb = y_land + s + 0.35
        if (geo["hot"] is not None and len(geo["hot"])) or (geo["cold"] is not None and len(geo["cold"])):
            for x_mm, fill, lab in ((-17.0, True, "hot"), (-8.0, False, "cold")):
                x0 = x_mm / page.data_width
                ax.add_patch(Rectangle((x0, yb), 3.0 / page.data_width, 0.8, transform=tr, clip_on=False,
                                       facecolor=GREEN if fill else "white", edgecolor=GREEN, lw=THIN_PT))
                ax.text(x0 - 0.6 / page.data_width, yb + 0.4, lab, transform=tr, ha="right", va="center",
                        fontsize=TICK_PT)


def per_bp(land: pd.DataFrame) -> float:
    """The landscape's own factor from crossovers per bp of exposure to its rate unit (rate x exposure / count of
    any window with crossovers; biology.landscape.rate_scale(meta) x 1e6), so an expectation is drawn in the unit
    of the rate whatever the unit is called; NaN when no window has a crossover (every expectation is then 0)."""
    if land is None or land.empty or not {"rate", "exposure", "count"} <= set(land.columns):
        return float("nan")
    c = land["count"].to_numpy(float)
    f = land["rate"].to_numpy(float) * land["exposure"].to_numpy(float)
    ok = np.isfinite(f) & np.isfinite(c) & (c > 0)
    return float(np.median(f[ok] / c[ok])) if ok.any() else float("nan")


def _landscape_strip(ax, land: pd.DataFrame, off: float, size: float, y0: float, h: float, ymax: float,
                     rate_unit: str | None = None, scale: float | None = None) -> None:
    """Rate per window as green steps with its 95% interval, the expectation (expected count over exposure, in
    the rate's unit: per_bp() of the whole landscape, or `scale` when given) in gray; y0 is the strip's top.
    rate_unit is not needed (the unit comes from the table)."""
    if land.empty:
        return
    k = scale if scale is not None else per_bp(land)
    land = land.sort_values("start")
    base = y0 + h

    def y(v):
        return base - np.clip(np.asarray(v, float), 0, ymax) / ymax * h

    ax.plot([off, off + size], [base, base], color=GRAY, lw=THIN_PT)
    for a, b in runs_of(land["evaluable"].to_numpy(bool)):
        g = land.iloc[a:b]
        xs = np.r_[g["start"].to_numpy(float), g["end"].to_numpy(float)[-1]] + off
        lo, hi, r = g["rate_lo"].to_numpy(float), g["rate_hi"].to_numpy(float), g["rate"].to_numpy(float)
        ax.fill_between(xs, np.r_[y(lo), y(lo)[-1]], np.r_[y(hi), y(hi)[-1]], step="post", color=GREEN,
                        alpha=0.25, lw=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            e = g["expected"].to_numpy(float) / g["exposure"].to_numpy(float) * (k if np.isfinite(k) else 0.0)
        if np.isfinite(e).any():
            ax.stairs(y(np.nan_to_num(e)), xs, color=GRAY, lw=0.5, baseline=None)
        ax.stairs(y(r), xs, color=GREEN, lw=0.6, baseline=None)
        cut = hi > ymax * (1 + 1e-9)
        if cut.any():
            mids = (g["start"].to_numpy(float) + g["end"].to_numpy(float))[cut] / 2 + off
            ax.plot(mids, np.full(mids.size, y0 + 0.45), ls="none", marker="^", ms=2.2, mew=0, color=GREEN,
                    clip_on=False)


def _regions(ax, df: pd.DataFrame | None, chrom: str, off: float, y: float, filled: bool) -> None:
    if df is None or df.empty:
        return
    g = df[df["chrom"] == chrom]
    for s, e in zip(g["start"], g["end"]):
        ax.add_patch(Rectangle((s + off, y), e - s, 0.8, facecolor=GREEN if filled else "white",
                               edgecolor=GREEN, lw=THIN_PT))


# ---------------------------------------------------------------- every instance aligned at its switch

def aligned_rows(ax, mat: np.ndarray, half: float, norm, cmap, max_px_rows: int) -> None:
    """Rows of binned values (one per instance) from -half to +half, top row first; rows are averaged in
    groups when there are more than the page can show, so no row is dropped."""
    m = np.asarray(mat, float)
    if m.shape[0] > max_px_rows:
        k = int(math.ceil(m.shape[0] / max_px_rows))
        pad = (-m.shape[0]) % k
        if pad:
            m = np.vstack([m, np.full((pad, m.shape[1]), np.nan)])
        g = m.reshape(-1, k, m.shape[1])
        n_ok = np.isfinite(g).sum(axis=1)
        m = np.where(n_ok > 0, np.nansum(g, axis=1) / np.maximum(n_ok, 1), np.nan)
        extent_rows = m.shape[0] * k
    else:
        extent_rows = m.shape[0]
    ax.imshow(m, extent=(-half, half, extent_rows, 0), aspect="auto", norm=norm, cmap=cmap,
              interpolation="nearest")
    ax.set_xlim(-half, half)
    ax.set_ylim(mat.shape[0], 0)


def density_norm(lo: float, hi: float):
    return LogNorm(vmin=lo, vmax=hi, clip=True)


# ---------------------------------------------------------------- precision and recall

def _cumulative(ax, w: np.ndarray, top: float, color, lw: float) -> None:
    y = np.arange(1, w.size + 1) / w.size * top
    ax.step(np.r_[w[0], w], np.r_[0, y], where="post", color=color, lw=lw)


def precision_panel(ax, widths: np.ndarray, numbers: Numbers, *, planted_widths: np.ndarray | None = None,
                    n_planted: int = 0, unit_label: str = "interval width") -> None:
    """How finely crossovers are placed, one meaning on the y axis: the share placed within each interval width.
    Real crossovers (green) end at 100%; planted ones (pink: planted_widths, the widths of those found, out of
    n_planted that could be found) end at the share found. Fewer than MIN_CURVE crossovers are drawn as one
    tick each instead of a curve."""
    w = np.sort(np.asarray(widths, float))
    w = w[np.isfinite(w) & (w > 0)]
    pw = np.sort(np.asarray(planted_widths if planted_widths is not None else [], float))
    pw = pw[np.isfinite(pw) & (pw > 0)]
    ax.set_xscale("log")
    names = []
    if w.size >= MIN_CURVE:
        _cumulative(ax, w, 1.0, GREEN, 0.9)
        med = float(np.median(w))
        ax.plot([med, med], [0, 0.5], color=GREEN, lw=THIN_PT, ls=":")
        ax.plot([w[0] * 0.5, med], [0.5, 0.5], color=GREEN, lw=THIN_PT, ls=":")
        names.append(("crossovers", GREEN))
    elif w.size:
        ax.vlines(w, 0, 0.08, color=GREEN, lw=0.9)
        names.append(("crossovers", GREEN))
    curve = w.size >= MIN_CURVE
    if n_planted > 0 and pw.size >= MIN_CURVE:
        _cumulative(ax, pw, pw.size / n_planted, PURPLE, 0.9)
        names.append(("planted", PURPLE))
        curve = True
    both = np.r_[w, pw]
    lo_x = both.min() if both.size else 100.0
    hi_x = both.max() if both.size else 1e5
    log_axis(ax, max(lo_x * 0.8, 1.0), max(3.0 * hi_x, 10.0), tight=True)
    ax.set_ylim(0, 1.0)
    if curve:
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_yticklabels(["0", "50", "100"])
        ax.set_ylabel("placed within (%)")
    else:                                               # ticks only: the y axis has no meaning
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    ax.set_xlabel(unit_label)
    # names where no curve or guide runs: the lower right (the axis reaches past the widest interval), else
    # the upper left, else the middle right
    curves = [(w, 1.0)] if w.size >= MIN_CURVE else []
    if n_planted > 0 and pw.size >= MIN_CURVE:
        curves.append((pw, pw.size / n_planted))
    guides = [(float(np.median(w)), float(np.median(w)), 0.0, 0.5), (w[0] * 0.5, float(np.median(w)), 0.5, 0.5)] \
        if w.size >= MIN_CURVE else []
    for x, y, ha, va in ((0.97, 0.04, "right", "bottom"), (0.03, 0.96, "left", "top"), (0.97, 0.30, "right", "bottom")):
        if _names_clear(ax, names, x, y, ha, va, curves, guides):
            break
    else:
        x, y, ha, va = 0.97, 0.04, "right", "bottom"
    step = 0.11 if va == "bottom" else -0.11
    for i, (t, c) in enumerate(reversed(names) if va == "bottom" else names):
        ax.text(x, y + step * i, t, transform=ax.transAxes, color=c, fontsize=TICK_PT, ha=ha, va=va)


def _names_clear(ax, names, x, y, ha, va, curves, guides) -> bool:
    """Whether a stack of names anchored at (x, y) (axes fraction) keeps clear of the cumulative curves
    ((sorted widths, top), each rising from 0 to top) and the guide lines ((x0, x1, y0, y1) in data units)."""
    if not names:
        return True
    pos = ax.get_position()
    w_mm = pos.width * ax.figure.get_figwidth() / MM
    h_mm = pos.height * ax.figure.get_figheight() / MM
    tw = (max(text_mm(t, TICK_PT) for t, _ in names) + 0.8) / w_mm
    th = (0.11 * (len(names) - 1)) + (TICK_PT / 72 * 25.4 * 1.2 + 0.6) / h_mm
    ax0 = x - tw if ha == "right" else x
    ay0 = y if va == "bottom" else y - th
    inv = ax.transData.inverted()
    (dx0, _), (dx1, _) = inv.transform(ax.transAxes.transform([(ax0, 0.0), (ax0 + tw, 0.0)]))
    for v, top in curves:
        lo = np.searchsorted(v, dx0, side="right") / v.size * top     # the curve's height entering the box
        hi = np.searchsorted(v, dx1, side="right") / v.size * top     # and leaving it
        if hi >= ay0 and lo <= ay0 + th:
            return False
    for gx0, gx1, gy0, gy1 in guides:
        if gx1 >= dx0 and gx0 <= dx1 and gy1 >= ay0 and gy0 <= ay0 + th:
            return False
    return True


def _length_formatter():
    from matplotlib.ticker import FuncFormatter

    def f(v, _):
        if v <= 0:
            return ""
        if v >= 1e6:
            return f"{v / 1e6:g} Mb"
        if v >= 1e3:
            return f"{v / 1e3:g} kb"
        return f"{v:g} bp"
    return FuncFormatter(f)


def decade_ticks(ax, lo: float, hi: float, axis: str = "y") -> None:
    """Labeled ticks on the whole decades between lo and hi of a log axis, unlabeled minor ticks."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
    major = [10.0 ** k for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
             if lo * (1 - 1e-9) <= 10.0 ** k <= hi * (1 + 1e-9)]
    t = ax.yaxis if axis == "y" else ax.xaxis
    t.set_major_locator(FixedLocator(major))
    t.set_minor_locator(LogLocator(base=10, subs=(2.0, 5.0), numticks=40))
    t.set_minor_formatter(NullFormatter())
    t.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def log_axis(ax, lo: float, hi: float, axis: str = "x", max_labels: int = 4, fmt=None, tight: bool = False) -> None:
    """A log axis from lo to hi (whole decades around them, or exactly lo to hi when tight) with labels on whole
    decades, every second or third decade when there are more than max_labels; unlabeled minor ticks."""
    from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter
    a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    tight = tight and math.ceil(math.log10(lo)) <= math.floor(math.log10(hi))   # a whole decade inside
    if tight:
        a, b = math.ceil(math.log10(lo)), math.floor(math.log10(hi))
    step = max(1, int(math.ceil((b - a + 1) / max_labels)))
    major = [10.0 ** k for k in range(a, b + 1) if (k - a) % step == 0]
    subs = (1.0,) if step > 1 else (2.0, 5.0)
    if tight and len(major) < 2:
        # one decade inside the data: label 2 and 5 times it too, so the axis can be read
        major = [m * 10.0 ** k for k in range(a - 1, b + 1) for m in (1, 2, 5) if lo <= m * 10.0 ** k <= hi]
        subs = (1.0, 2.0, 5.0)
    target = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xlim if axis == "x" else ax.set_ylim)(*((lo, hi) if tight else (10.0 ** a, 10.0 ** b)))
    target.set_major_locator(FixedLocator(major))
    target.set_minor_locator(LogLocator(base=10, subs=subs, numticks=40))
    target.set_minor_formatter(NullFormatter())
    target.set_major_formatter(fmt or _length_formatter())

GALLERY_ALL_MAX = 40
# a gallery draws every sequence of an assembly with at most this many (karyotypes up to 2n = 80 stay whole)
GALLERY_DRAFT_SHELVES = 3
# a draft of more sequences: its longest ones on at most this many shelves, leaving the page to the other panels
NAME_SPACE_MM = 0.8
# least space after a sequence's name before the next sequence starts
NAME_WIDE = 1.1
# drawn text runs up to a tenth wider than text_mm, which measures the glyph outlines (advance widths, hinting)


def gallery_sequences(sizes: dict, width_mm: float, pt: float = FONT_PT) -> dict:
    """The sequences a gallery of width_mm draws, in their given order: all of them when there are at most
    GALLERY_ALL_MAX; else the longest ones (ties in the given order) that fit on GALLERY_DRAFT_SHELVES shelves,
    each long enough on the page to carry its name."""
    if len(sizes) <= GALLERY_ALL_MAX:
        return dict(sizes)
    names = list(sizes)
    longest = sorted(range(len(names)), key=lambda i: (-sizes[names[i]], i))
    widths = {}

    def name_mm(c):
        if c not in widths:
            widths[c] = NAME_WIDE * text_mm(c, pt) + NAME_SPACE_MM
        return widths[c]

    def fits(k):
        pick = sorted(longest[:k])
        sub = {names[i]: sizes[names[i]] for i in pick}
        shelf, gap, rows = shelves(sub, GALLERY_DRAFT_SHELVES)
        if len(rows) > GALLERY_DRAFT_SHELVES:
            return False
        room = _name_room({c: (j, x) for j, r in enumerate(rows) for c, x in r}, shelf)
        return all(name_mm(c) <= room[c] * width_mm / shelf for c in sub)

    # the most of the longest sequences that fit, adding one at a time; the step doubles while they fit and the
    # last stretch is halved, so a draft of thousands of scaffolds needs few trials (the first k that fails is
    # found as when adding them one by one, as long as fitting k means fitting fewer)
    good, step = 1, 1
    while good + step <= len(names) and fits(good + step):
        good += step
        step *= 2
    bad = min(good + step, len(names) + 1)
    while bad - good > 1:
        mid = (good + bad) // 2
        if fits(mid):
            good = mid
        else:
            bad = mid
    return {names[i]: sizes[names[i]] for i in sorted(longest[:good])}


def gallery_numbers(sizes: dict, drawn: dict, passed: pd.DataFrame, nums, what: str = "PASS crossovers",
                    flagged: pd.DataFrame | None = None) -> None:
    """How much of the assembly the gallery draws (seq_drawn of seq_all sequences, bp_drawn of bp_all), and what
    the rest holds (seq_rest sequences, bp_rest, xo_rest of `what`, flagged_rest of `flagged`)."""
    n_all, n_dr = len(sizes), len(drawn)
    bp_all, bp_dr = sum(sizes.values()), sum(drawn.values())
    rest = int((~passed["chrom"].astype(str).isin(drawn)).sum()) if len(passed) else 0
    if flagged is not None:
        k = int((~flagged["chrom"].astype(str).isin(drawn)).sum()) if len(flagged) else 0
        nums.add("flagged_rest", k, count(k), "crossovers.tsv", "flagged calls on sequences not drawn")
    nums.add("seq_drawn", n_dr, count(n_dr), "run.json", "sequences drawn in the gallery (the longest)")
    nums.add("seq_all", n_all, count(n_all), "run.json", "sequences of the run")
    nums.add("seq_rest", n_all - n_dr, count(n_all - n_dr), "run.json", "sequences not drawn")
    nums.add("bp_drawn", bp_dr, length(bp_dr), "run.json", "length of the sequences drawn")
    nums.add("bp_all", bp_all, length(bp_all), "run.json", "length of all sequences")
    nums.add("bp_rest", bp_all - bp_dr, length(bp_all - bp_dr), "run.json", "length of the sequences not drawn")
    nums.add("xo_rest", rest, count(rest), "crossovers.tsv", f"{what} on sequences not drawn")


def rest_text(nums, what: str) -> str:
    """' The other K sequences (bp) hold X <what>s[ and Y flagged ones].' after gallery_numbers() of a draft."""
    x = nums.get("xo_rest")
    t = (f" The other {nums.shown('seq_rest')} sequences ({nums.shown('bp_rest')}) hold {nums.shown('xo_rest')} "
         f"{what}{plural(x)}")
    if "flagged_rest" in nums and nums.get("flagged_rest"):
        t += f" and {nums.shown('flagged_rest')} flagged one{plural(nums.get('flagged_rest'))}"
    return t + "."


def every_nth(k: int) -> str:
    """'second', 'third', 'fourth', else '5th': how often a row is named."""
    return {2: "second", 3: "third", 4: "fourth"}.get(int(k), f"{int(k)}th")


def several_filters(counts: dict, n: int, what: str = "call") -> str:
    """'; a call may carry several filters' when the per-filter counts of n flagged calls add up to more."""
    return f"; a {what} may carry several filters" if sum(counts.values()) > n else ""


def thin_names(page: Page, geo: dict, where: dict, pt: float = FONT_PT) -> int:
    """After draw_gallery(): hide the name of each sequence too short on the page to carry it, and any name the
    bold size of the marked stretch would cover (the size then sits beside its box when its sequence goes
    unnamed). Returns how many names were hidden; geo['unnamed_short'] and geo['unnamed_mark'] name them by
    reason."""
    mm = page.data_width / geo["shelf_len"]                     # mm per bp
    room = _name_room({c: (id(ax), off) for c, (ax, off) in where.items()}, geo["shelf_len"])
    fits = {c: NAME_WIDE * text_mm(c, pt) + NAME_SPACE_MM <= room[c] * mm for c in where}
    mark = None
    if geo.get("mark_label") and "mark_xy" in geo:
        ax_m, _, m_end, _ = geo["mark_xy"]
        chrom_m = geo["mark_mm"][3]
        for t in ax_m.texts:
            if t.get_text() == geo["mark_label"] and t.get_fontweight() == "bold":
                if not fits.get(chrom_m, True):
                    t.set_x(m_end + 0.4 / mm)
                x0 = t.get_position()[0]
                mark = (ax_m, x0, x0 + 1.1 * NAME_WIDE * text_mm(t.get_text(), pt) / mm)   # bold runs wider
    hidden = 0
    geo["unnamed_short"], geo["unnamed_mark"] = [], []
    for chrom, (ax, off) in where.items():
        w = NAME_WIDE * text_mm(chrom, pt) / mm
        under = mark is not None and mark[0] is ax and off < mark[2] and off + w > mark[1]
        if fits[chrom] and not under:
            continue
        for t in ax.texts:
            if t.get_text() == chrom and abs(t.get_position()[0] - off) <= 1e-9 * geo["shelf_len"]:
                t.set_visible(False)
                hidden += 1
                geo["unnamed_short" if not fits[chrom] else "unnamed_mark"].append(chrom)
    return hidden


def unnamed_text(geo: dict, nums) -> str:
    """The legend's sentence on the sequences thin_names() left unnamed, by reason ('' when none); registers
    n_unnamed (too short) and n_unnamed_mark (under the size of the box)."""
    short, under = geo.get("unnamed_short", []), geo.get("unnamed_mark", [])
    out = []
    if short:
        k = len(short)
        nums.add("n_unnamed", k, count(k), "run.json", "sequences drawn without their name (too short on the page)")
        out.append(f"{nums.shown('n_unnamed')} sequence{plural(k)} {'is' if k == 1 else 'are'} too short on the page "
                   f"to carry {'its name' if k == 1 else 'their names'}.")
    if under:
        k = len(under)
        nums.add("n_unnamed_mark", k, count(k), "layout", "sequence names under the size of the box")
        out.append(f"The name of {', '.join(under)} lies under the size of the box and is left out.")
    return " ".join(out)


def _name_room(place: dict, shelf_len: float) -> dict:
    """bp from each sequence's start to the next sequence on its shelf, or to the shelf's end for the last one;
    place maps a sequence to (its shelf, its offset in bp)."""
    by = {}
    for c, (k, x) in place.items():
        by.setdefault(k, []).append((x, c))
    room = {}
    for row in by.values():
        row.sort()
        for (x, c), nxt in zip(row, [x for x, _ in row[1:]] + [shelf_len]):
            room[c] = nxt - x
    return room


def _mark_label_x(label: str, chrom: str, off: float, x0: float, x1: float, placed: list, shelf_len: float,
                  w_mm: float) -> float:
    """Left edge (bp on the shelf) of the bold size of a marked stretch [x0, x1] in the name row: right of the
    box if it ends before the next chromosome's name, else left of the box if it clears its own chromosome's
    name, else right of its own name (a box at the very start); never over a neighbor's name when any of these
    fits."""
    bp = shelf_len / w_mm                                           # bp per mm
    width = 1.1 * text_mm(label, FONT_PT) * bp                      # bold runs wider
    name_end = off + 1.1 * text_mm(chrom, FONT_PT) * bp
    nxt = min((o for _, o in placed if o > off), default=None)
    limit = (nxt - 0.8 * bp) if nxt is not None else shelf_len + RIGHT_MM * 0.5 * bp
    right = x1 + 0.4 * bp
    if right >= name_end + 0.5 * bp and right + width <= limit:
        return right
    left = x0 - 0.4 * bp - width
    if left >= name_end + 0.8 * bp:
        return left
    after = max(right, name_end + 1.0 * bp)
    if after + width <= limit:
        return after
    return left if left >= off else right


# ---------------------------------------------------------------- several runs

COMPARE_STEM = "xocall_compare"
# file stem of the comparison of several runs, beside the first run's own overview figure


def _remove(prefix: str) -> None:
    for ext in (".pdf", ".png", "_numbers.tsv", ".tmp.pdf", ".tmp.png"):
        if os.path.exists(prefix + ext):
            os.remove(prefix + ext)


def fit_name(text: str, mm: float, pt: float = FONT_PT) -> str:
    """The text, whole when it is at most mm wide, else shortened in the middle with an ellipsis (its start and
    its end kept: names often differ at either end) to the longest form that fits."""
    text = str(text)
    if text_mm(text, pt) <= mm:
        return text

    def cut(k):
        return text[:(k + 1) // 2] + "…" + text[len(text) - k // 2:]

    lo, hi = 1, len(text) - 1                          # characters kept: the widest that fits
    while lo < hi:
        k = (lo + hi + 1) // 2
        lo, hi = (k, hi) if text_mm(cut(k), pt) <= mm else (lo, k - 1)
    return cut(lo)


def fit_pair(x: str, y: str, mm: float, pt: float = FONT_PT, sep: str = " vs ") -> str:
    """'x vs y' at most mm wide: the longer name shortened first (fit_name), then both alike."""
    x, y = str(x), str(y)
    whole = f"{x}{sep}{y}"
    if text_mm(whole, pt) <= mm:
        return whole
    wx, wy = text_mm(x, pt), text_mm(y, pt)
    room = mm - (text_mm(f"a{sep}a", pt) - 2 * text_mm("a", pt))      # spaces at an end have no ink width
    for _ in range(8):                                                 # widths add up only nearly
        if min(wx, wy) <= room / 2:
            t = (f"{x}{sep}{fit_name(y, room - wx, pt)}" if wx <= wy else f"{fit_name(x, room - wy, pt)}{sep}{y}")
        else:
            t = f"{fit_name(x, room / 2, pt)}{sep}{fit_name(y, room / 2, pt)}"
        over = text_mm(t, pt) - mm
        if over <= 0:
            return t
        room -= max(over, 0.2)
    return fit_name(whole, mm, pt)


def example_lead(n: int, what: str, rule: str) -> str:
    """How a legend introduces the example among n of `what`: the only one, one of a few (fewer than MIN_CURVE,
    too few to call one typical), or a typical one; `rule` says how it was chosen."""
    if n <= 1:
        return f"The only {what}"
    if n < MIN_CURVE:
        return f"One of the {count(n)} {what}s, chosen by rule as {rule}"
    return f"A typical {what}, chosen by rule as {rule}"


def no_example_reason(what: str, nocall: bool, part: bool = False) -> str:
    """Why choose_example() found no example among the PASS `what`s: the placement rule, in words."""
    t = f"no {what} lies a window's width from a sequence end and from flagged ones"
    if nocall:
        t += ", outside the not-callable stretches"
    return t + (", on the sequences drawn" if part else "")


def first_line(e: BaseException) -> str:
    """The first line of an error's message (at most 200 characters), else its kind: the reason a warning gives."""
    return (str(e).strip().splitlines() or [type(e).__name__])[0][:200]


def draw_several(runs: list[dict], out_prefix: str) -> None:
    """Several runs: their comparison into <folder of out_prefix>/xocall_compare.{pdf,png,_numbers.tsv}, then each
    run's own overview figure into its own folder under the name of out_prefix. A failure of the comparison or of
    a later run's figure is logged and leaves no partial files; the first run's own figure is drawn last and
    raises as draw() does for one run."""
    import logging
    import traceback
    log = logging.getLogger("xocall")
    stem = os.path.basename(out_prefix)
    first = os.path.abspath(os.path.dirname(out_prefix))
    compare = os.path.join(first, COMPARE_STEM)
    if not set.intersection(*[set(r["meta"].chrom_sizes) for r in runs]):
        _remove(compare)                     # the report has warned already, saying what to check
        log.debug("comparison figure: the runs share no chromosome names")
    else:
        try:
            layout = importlib.import_module("xocall.report.layout_compare")
            with rc_context(style()):
                write(layout.build(runs), compare)
            log.info(f"comparison figure: {compare}.pdf and {compare}.png")
        except NotDrawnYet as e:
            _remove(compare)
            log.info(f"comparison figure: {e}")
        except Exception as e:
            _remove(compare)
            log.warning(f"comparison figure: drawing failed ({first_line(e)}), so none was written; each run's own "
                        "figure is drawn")
            log.debug("comparison figure: the error while drawing\n" + traceback.format_exc().rstrip())
    for run in runs[1:]:
        prefix = os.path.join(os.path.abspath(run["outdir"]), stem)
        try:
            draw([run], prefix)
            log.info(f"overview figure of {run['label']}: {prefix}.pdf and {prefix}.png")
        except NotDrawnYet as e:
            log.info(f"overview figure of {run['label']}: {e}")
        except Exception as e:
            _remove(prefix)
            log.warning(f"overview figure of {run['label']}: drawing failed ({first_line(e)}), so none was written")
            log.debug("overview figure: the error while drawing\n" + traceback.format_exc().rstrip())
    draw([runs[0]], out_prefix)

