"""Recombination landscape: crossovers per window divided by how much the window was observed.

Windows are 0-based, half-open [start, end). A crossover interval that spans several windows is split
between them by the share of its interval in each, so a wide interval never counts fully in one window.
"""
import logging

import numpy as np
import pandas as pd
from scipy import stats

from ..model import Exposure, RunMeta
from . import _constants as K

LANDSCAPE_COLUMNS = ["chrom", "start", "end", "count", "exposure", "rate", "rate_lo", "rate_hi", "evaluable"]


def choose_window(n_events: int, genome_bp: int) -> int:
    """Smallest size of K.WINDOW_LADDER at which a window holds K.MIN_MEAN_COUNT crossovers on average
    (n_events * window / genome_bp); the widest size when even that holds fewer."""
    n, bp = int(n_events), int(genome_bp)
    for w in K.WINDOW_LADDER:
        if n * w >= K.MIN_MEAN_COUNT * bp and bp > 0:
            return int(w)
    return int(K.WINDOW_LADDER[-1])


def observed_bp(exposure: Exposure) -> int:
    """Bases with exposure above zero, summed over chromosomes."""
    total = 0
    for c in exposure.chrom_sizes:
        s, e, w = exposure.segments(c)
        total += int(np.sum((e - s)[w > 0]))
    return total


def pass_rows(xo: pd.DataFrame, exposure: Exposure) -> pd.DataFrame:
    """Crossovers with filter PASS on chromosomes the exposure knows (others are logged and left out)."""
    p = xo[xo["filter"].astype(str) == "PASS"]
    known = p["chrom"].astype(str).isin(set(exposure.chrom_sizes))
    if not known.all():
        lost = sorted(set(p.loc[~known, "chrom"].astype(str)))
        logging.getLogger("xocall").warning(
            f"{int((~known).sum())} crossover(s) on sequences without exposure are left out "
            f"(e.g. {', '.join(lost[:3])})")
    return p[known]


def resolve_window(xo: pd.DataFrame, exposure: Exposure, window: int | None) -> int:
    """The window given, or the default rule applied to this run's PASS crossovers and observed bases."""
    if window is not None:
        if int(window) <= 0:
            raise SystemExit(f"xocall: --window must be a positive number of bases, not {window}")
        return int(window)
    return choose_window(len(pass_rows(xo, exposure)), observed_bp(exposure))


def edges(size: int, window: int) -> np.ndarray:
    """Window edges 0, w, 2w, ..., size (the last window may be shorter)."""
    return np.r_[np.arange(0, size, window, dtype=np.int64), np.int64(size)]


def split_counts(starts, ends, e: np.ndarray) -> np.ndarray:
    """Fractional count per window [e[i], e[i+1]): each interval adds overlap / width to every window it
    touches (an empty interval counts fully in the window holding its start)."""
    nwin = e.size - 1
    out = np.zeros(nwin)
    s = np.clip(np.asarray(starts, dtype=np.int64), e[0], e[-1] - 1)
    t = np.clip(np.maximum(np.asarray(ends, dtype=np.int64), s + 1), s + 1, e[-1])
    if s.size == 0:
        return out
    i0 = np.searchsorted(e, s, side="right") - 1
    i1 = np.searchsorted(e, t - 1, side="right") - 1
    n = i1 - i0 + 1
    parent = np.repeat(np.arange(s.size), n)
    k = np.repeat(i0, n) + (np.arange(parent.size) - np.repeat(np.cumsum(n) - n, n))
    ov = np.minimum(t[parent], e[k + 1]) - np.maximum(s[parent], e[k])
    np.add.at(out, k, ov / (t - s)[parent])
    return out


def rate_scale(meta: RunMeta) -> float:
    """1 for genomes (distinct crossovers per callable Mb), 100 for every per-meiosis design (Morgans to cM)."""
    return 1.0 if meta.design == "genomes" else 100.0


def garwood(k: np.ndarray, level: float = K.CONFIDENCE) -> tuple[np.ndarray, np.ndarray]:
    """Exact (Garwood) Poisson interval for counts k (fractional counts through the gamma function)."""
    k = np.asarray(k, dtype=np.float64)
    a = (1 - level) / 2
    lo = np.where(k > 0, stats.gamma.ppf(a, np.maximum(k, 1e-300)), 0.0)
    hi = stats.gamma.ppf(1 - a, k + 1)
    return lo, hi


def compute(xo: pd.DataFrame, exposure: Exposure, meta: RunMeta, window: int | None,
            background: float = 0.0) -> pd.DataFrame:
    """Landscape table, one row per window: chrom,start,end,count,exposure,rate,rate_lo,rate_hi,evaluable.

    count: PASS crossovers (fractional, split by overlap). exposure: sum(weight * bp) in the window.
    rate = scale * count / (exposure / 1e6): cM/Mb for per-meiosis designs, crossovers per callable Mb for
    genomes. rate_lo/rate_hi: exact Poisson 95% interval on the count. evaluable: exposure per bp at least
    K.MIN_EXPOSURE_SHARE of the chromosome's median (over observed windows); other windows get no rate.
    background (false crossovers per Mb of exposure, e.g. a pool's control): background * exposure / 1e6
    is subtracted from each count (floored at 0); then count_raw and rate_raw keep the uncorrected values.
    """
    w = resolve_window(xo, exposure, window)
    p = pass_rows(xo, exposure)
    scale = rate_scale(meta)
    by_chrom = {c: g for c, g in p.groupby(p["chrom"].astype(str), sort=False)}
    parts = []
    for chrom, size in exposure.chrom_sizes.items():
        e = edges(size, w)
        g = by_chrom.get(chrom)
        count = split_counts(g["start"].to_numpy(), g["end"].to_numpy(), e) if g is not None else np.zeros(e.size - 1)
        expo = exposure.in_windows(chrom, e)
        dens = expo / np.diff(e)
        seen = dens > 0
        med = np.median(dens[seen]) if seen.any() else 0.0
        evaluable = seen & (dens >= K.MIN_EXPOSURE_SHARE * med)
        parts.append(pd.DataFrame({"chrom": chrom, "start": e[:-1], "end": e[1:], "count": count,
                                   "exposure": expo, "evaluable": evaluable}))
    land = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        {c: pd.Series(dtype=float) for c in LANDSCAPE_COLUMNS})
    raw = land["count"].to_numpy(dtype=np.float64)
    expo = land["exposure"].to_numpy(dtype=np.float64)
    ev = land["evaluable"].to_numpy(dtype=bool)
    bg = max(float(background or 0.0), 0.0) * expo / 1e6
    corr = np.maximum(raw - bg, 0.0)
    lo, hi = garwood(raw)
    per_mb = np.where(ev, expo / 1e6, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        land["count"] = corr
        land["rate"] = scale * corr / per_mb
        land["rate_lo"] = scale * np.maximum(lo - bg, 0.0) / per_mb
        land["rate_hi"] = scale * np.maximum(hi - bg, 0.0) / per_mb
        if bg.any():
            land["count_raw"] = raw
            land["rate_raw"] = scale * raw / per_mb
    land["start"] = land["start"].astype(np.int64)
    land["end"] = land["end"].astype(np.int64)
    land["evaluable"] = land["evaluable"].astype(bool)
    return land[LANDSCAPE_COLUMNS + [c for c in ("count_raw", "rate_raw") if c in land.columns]]
