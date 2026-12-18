"""Figures of a genomes run.

  crossovers  every pair of lines as a row along the chromosomes, painted where the two are identical and where
              they differ; every distinct crossover a tick above; the rate per Mb beneath
  switches    every crossover lined up at its switch, the divergent side to the left: the density of SNVs between
              the two lines compared, row by row, and its mean on top
"""
import os

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from . import figure as F

NAMED_ROWS = 30         # up to this many pairs carry their names
MAX_ROWS = 2000         # most crossovers drawn in 'switches': evenly spaced ones beyond that
BINS = 200              # bins across the 'switches' window
MIN_CALLABLE = 0.2      # a bin with less callable sequence than this share is drawn as not seen
RUG_MM = 3.5


def _pairs(run: dict) -> list[str]:
    p = run.get("pairs")
    if p is None or not len(p):
        return []
    called = p["called"].astype(str).str.lower().eq("true") if "called" in p else pd.Series(True, index=p.index)
    return [str(x) for x in p.loc[called, "pair"]]


def _blocks(path: str | None) -> dict:
    """{(chrom, pair): [(start, end, state)]} from blocks.tsv.gz (state I identical, D divergent), in chunks."""
    out: dict = {}
    want = ["chrom", "pair", "start", "end", "state"]
    if not path:
        return out
    for ch in F.iter_table(path, columns=want):
        for c, p, s, e, k in zip(ch["chrom"].astype(str), ch["pair"].astype(str), ch["start"].to_numpy(np.int64),
                                 ch["end"].to_numpy(np.int64), ch["state"].astype(str)):
            out.setdefault((c, p), []).append((int(s), int(e), k))
    return out


def _vs(run: dict, pair: str) -> str:
    x, _, y = pair.partition("|")
    return f"{F.shown(run, x)} vs {F.shown(run, y)}" if y else F.shown(run, pair)


def crossovers(run: dict) -> F.Fig | None:
    blocks = _blocks((run.get("files") or {}).get("blocks"))
    pairs = [p for p in _pairs(run) if any(k[1] == p for k in blocks)] or list(dict.fromkeys(k[1] for k in blocks))
    if not pairs:
        return None
    xo = F.passed(run)
    xo = xo.assign(chrom=xo["chrom"].astype(str))
    named = len(pairs) <= NAMED_ROWS
    names = [_vs(run, p) for p in pairs]
    names_mm = min(max(len(n) for n in names) * 1.15, 30.0) if named else 0.0
    color = {"I": np.array(F.to_rgb(F.SKY)), "D": np.array(F.to_rgb(F.ORANGE))}
    sizes = {str(c): int(n) for c, n in run["meta"].chrom_sizes.items()}

    def block_mm(k: int) -> float:
        most = (F.MAX_HEIGHT_MM - 12) / k - (5 + 1.5 + F.STRIP_MM + 9) - RUG_MM
        return RUG_MM + float(np.clip(len(pairs) * 2.2, 8, min(60, most)))

    def draw_block(cv, ax, chrom, x, y, w, first):
        h = ax.get_ylim()[0]
        F.rug(ax, xo.loc[xo["chrom"] == chrom, "mid"].to_numpy(float), 0.3, RUG_MM - 0.6)
        rows = [[(s, e, color[k]) for s, e, k in blocks.get((chrom, p), []) if k in color] for p in pairs]
        row_mm = (h - RUG_MM) / len(pairs)
        ax.imshow(F.paint(rows, sizes[chrom], F.px_of(w)), extent=(0, sizes[chrom], h, RUG_MM), aspect="auto",
                  interpolation="nearest" if row_mm >= 0.2 else "antialiased")
        ax.set_ylim(h, 0)
        if first:
            cv.text(x - 1.5, y + RUG_MM / 2 - 0.3, "crossovers", ha="right", va="center")
            if named:
                for i, n in enumerate(names):
                    cv.text(x - 1.5, y + RUG_MM + (i + 0.5) * row_mm, n if len(n) <= 26 else n[:25] + "\u2026",
                            ha="right", va="center", fontsize=min(F.TICK_PT, max(row_mm * 2.4, 3.5)))
            else:
                F.band_label(cv, x, y + RUG_MM, h - RUG_MM, F.plural(len(pairs), "pair of lines", "pairs of lines"))

    cv, pl = F.along_genome(run, block_mm, draw_block, left=F.LEFT_MM + max(names_mm - 8, 0),
                            key=[("identical", F.SKY), ("divergent", F.ORANGE)])
    cap = (f"Each row compares two lines along the chromosomes: blue where their sequences are identical, which "
           f"they inherited from a recent shared ancestor, and orange where they differ. Where a row changes "
           f"color, a crossover in some past generation joined the two kinds of ancestry. The ticks above mark the "
           f"{F.plural(len(xo), 'distinct crossover')} this gives (a crossover seen in several pairs counts once). "
           "Beneath, their density per callable Mb"
           + (f" in windows of {F.length(run['window'])}" if run.get("window") else "")
           + " with its 95% interval; windows under a green bar are hotter and windows shaded gray colder than their "
           "chromosome's average. These crossovers built up over an unknown number of generations, so the rate is "
           "relative, not in centimorgans.")
    return F.Fig("crossovers", cv, cap + pl.left_out())


def _pair_file(work: str, pair: str) -> str | None:
    from ..genomes.pipeline import _safe            # the door's own file names
    x, _, y = pair.partition("|")
    p = os.path.join(work, f"pair.{_safe(x)}__{_safe(y)}.npz")
    return p if os.path.exists(p) else None


def aligned(run: dict, xo: pd.DataFrame, half: float, bins: int = BINS) -> tuple[np.ndarray, np.ndarray]:
    """SNVs and callable bp of each crossover's pair in `bins` bins over +-half around its switch (the middle of
    its 1.5-LOD core), mirrored where needed so that the divergent side is on the left: (counts, callable), one
    row per crossover; callable is NaN for a crossover whose pair kept no SNVs (work/pair.*.npz)."""
    n = len(xo)
    cnt, cal = np.zeros((n, bins)), np.full((n, bins), np.nan)
    core = "core_start" in xo.columns and xo["core_start"].notna().all()
    mid = ((xo["core_start"].to_numpy(float) + xo["core_end"].to_numpy(float)) / 2 if core
           else xo["mid"].to_numpy(float))
    flip = xo["left_state"].astype(str).to_numpy() == "I"
    chrom, unit = xo["chrom"].astype(str).to_numpy(), xo["unit"].astype(str).to_numpy()
    for pair in dict.fromkeys(unit):
        path = _pair_file(run["work"], pair)
        if path is None:
            continue
        with np.load(path, allow_pickle=False) as z:
            for c in dict.fromkeys(chrom[unit == pair]):
                if f"{c}|pos" not in z.files:
                    continue
                pos, cs, ce = z[f"{c}|pos"], z[f"{c}|cs"], z[f"{c}|ce"]
                for i in np.flatnonzero((unit == pair) & (chrom == c)):
                    edges = mid[i] + np.linspace(-half, half, bins + 1)
                    k = np.diff(np.searchsorted(pos, edges, side="left")).astype(float)
                    cov = np.zeros(bins)
                    for a, b in zip(cs[np.searchsorted(ce, edges[0], side="right"):], ce[np.searchsorted(ce, edges[0], side="right"):]):
                        if a >= edges[-1]:
                            break
                        cov += np.clip(np.minimum(b, edges[1:]) - np.maximum(a, edges[:-1]), 0, None)
                    cnt[i], cal[i] = (k[::-1], cov[::-1]) if flip[i] else (k, cov)
    return cnt, cal


def switches(run: dict) -> F.Fig | None:
    xo = F.passed(run)
    if len(xo) < 5 or not os.path.isdir(run["work"]):
        return None
    n_all = len(xo)
    xo = xo.sort_values("width", kind="stable").reset_index(drop=True)
    if n_all > MAX_ROWS:
        xo = xo.iloc[np.linspace(0, n_all - 1, MAX_ROWS).round().astype(int)].reset_index(drop=True)
    ext = run["meta"].extra or {}
    half = float(np.clip(F.nice_ceiling(2.0 * float(ext.get("min_block") or 20_000)), 10_000, 100_000))
    cnt, cal = aligned(run, xo, half)
    have = ~np.isnan(cal).all(axis=1)
    if have.sum() < 5:
        return None
    cnt, cal = cnt[have], cal[have]
    width = 2 * half / BINS
    seen = cal >= MIN_CALLABLE * width
    dens = np.where(seen, cnt / np.maximum(cal, 1) * 1e3, np.nan)              # SNVs per kb
    cnt_s, cal_s = np.where(seen, cnt, 0), np.where(seen, cal, 0)          # only what could be compared
    prof = cnt_s.sum(axis=0) / np.maximum(cal_s.sum(axis=0), 1) * 1e3
    left = float(cnt_s[:, :BINS // 2].sum() / max(cal_s[:, :BINS // 2].sum(), 1) * 1e3)
    right = float(cnt_s[:, BINS // 2:].sum() / max(cal_s[:, BINS // 2:].sum(), 1) * 1e3)
    n = len(cnt)
    row_mm = float(np.clip(70.0 / n, 0.03, 1.0))
    w = 120.0
    cv = F.Canvas(F.LEFT_MM + w + 22, 5 + 20 + 2 + row_mm * n + 11)
    unit, div = ("kb", 1e3) if half >= 2e3 else ("bp", 1.0)
    ax = cv.ax(F.LEFT_MM, 5, w, 20)
    x = (np.arange(BINS) + 0.5) * width - half
    ax.plot(x / div, prof, color=F.INK, lw=0.9)
    ax.set_xlim(-half / div, half / div)
    ax.set_ylim(0, F.nice_ceiling(float(np.nanmax(prof)) * 1.05))
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_ylabel("SNVs per kb")
    cv.text(F.LEFT_MM + 1, 3.6, "divergent", color=F.ORANGE, ha="left", va="center")
    cv.text(F.LEFT_MM + w - 1, 3.6, "identical", color=F.SKY, ha="right", va="center")
    cmap = LinearSegmentedColormap.from_list("divergence", ["#FFFFFF", F.ORANGE, "#5A2D00"]).with_extremes(bad="#DDDDDD")
    top = float(np.nanquantile(dens[dens > 0], 0.95)) if np.any(dens > 0) else 1.0
    ax2 = cv.ax(F.LEFT_MM, 5 + 20 + 2, w, row_mm * n)
    im = ax2.imshow(np.ma.masked_invalid(dens), extent=(-half / div, half / div, n, 0), aspect="auto", cmap=cmap,
                    vmin=0, vmax=top, interpolation="nearest" if row_mm >= 0.2 else "antialiased")
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    ax2.set_xlabel(f"distance from the crossover ({unit})")
    cv.text(F.LEFT_MM - 2.5, 5 + 22 + row_mm * n / 2, F.plural(n, "crossover"), rotation=90, ha="right", va="center")
    cax = cv.ax(F.LEFT_MM + w + 4, 5 + 22, 2.5, min(25.0, row_mm * n))
    cb = cv.fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.5)
    cb.set_label("SNVs per kb")
    cap = (f"The evidence behind the calls. Each row is one crossover, lined up at its switch and turned so that "
           f"the side where the two lines differ is on the left; color is the density of SNVs between the two "
           f"lines ({F.count(n)} crossovers" + (f", evenly spaced ones of {F.count(n_all)}" if n_all > len(xo) else "")
           + f", the most finely placed on top). Left of the switch the lines differ at {F.sig(left, 2)} SNVs per "
           f"kb, right of it at {F.sig(right, 2)}: they become identical by descent. The line on top is the mean "
           "over all rows. Gray is sequence that could not be compared.")
    return F.Fig("switches", cv, cap)


FIGURES = (crossovers, switches)
