"""Genetic map along each chromosome, one row per landscape window.

A centimorgan is 0.01 expected crossovers per meiosis, and crossovers are observed directly here, so the map
is the direct count: per window, 100 x the PASS crossovers in it (an interval spanning windows is split by
overlap) divided by the meioses observing it (exposure / observed bases of the window: the mean number of
observing meioses over the bases where a crossover could have been seen), summed along the chromosome. The
map covers observed bases only: a window partly observed (at a chromosome end, before the first or after the
last marker) adds the distance of its observed part, nothing is extrapolated over the rest. No mapping
function is involved: those convert recombination fractions between markers into crossover counts, and the
counts are what is observed.

Designs: f2 exposure counts two meioses per offspring and ril exposure counts meioses_per_unit per line (the
family door's convention), so the same division gives cM per meiosis. Pool exposure counts reads, so the map
is per molecule (basis 'molecules'), after subtracting the control background when there is one. f1 with
named parents gives one map per parent, each divided by that parent's own exposure when the door saved it
(work/exposure.<track>.npz), otherwise by half of the summed exposure. Parents separated per chromosome but
not named across chromosomes ('A'/'B') give one sex-averaged map.

A window with no exposure adds no distance and is flagged covered = False: it is a gap, not a stretch of
zero recombination. Its crossovers, if any, are still listed, so none is lost.
"""
import numpy as np
import pandas as pd

from ..model import Exposure, RunMeta
from . import landscape

MAP_COLUMNS = ["chrom", "start", "end", "track", "crossovers", "meioses", "observed_bp", "cM", "covered", "basis"]
HISTORICAL_COLUMNS = ["chrom", "pos", "events", "share"]
NAMED = ("parent1", "parent2")
UNNAMED = ("A", "B")


def groups(cross: str | None, tracks_here: set, all_tracks: set) -> list[tuple[str, list, float]]:
    """(map track label, crossover track values, share of the summed exposure) for one chromosome."""
    tracks = tracks_here or all_tracks
    if tracks & set(UNNAMED):
        return [("sex-averaged", sorted(tracks), 1.0)]
    if cross == "f1" and tracks <= set(NAMED):
        return [(t, [t], 0.5) for t in NAMED]
    if not tracks:
        return [("all", [], 1.0)]
    return [(t, [t], 1.0 / len(tracks)) for t in sorted(tracks)]


def observed_knots(exposure: Exposure | None, chrom: str, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Knots (x, F) of F(x) = observed bases in [0, x), linear between knots (slope 1 where the exposure is
    above zero, 0 elsewhere); no exposure: every base observed."""
    if exposure is None or chrom not in exposure.chrom_sizes:
        return np.array([0, size], dtype=np.int64), np.array([0.0, float(size)])
    s, e, w = exposure.segments(chrom)
    return np.r_[s, e[-1:]], np.r_[0.0, np.cumsum(np.where(w > 0, e - s, 0)).astype(np.float64)]


def exposure_profile(exposure: Exposure, chrom: str, e: np.ndarray,
                     finalized: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(exposure summed in each window of edges e, knots x, knots F) of one chromosome from a single read of the
    exposure: the same numbers as exposure.in_windows(chrom, e) and observed_knots(exposure, chrom, size), which
    each read it again. The chromosome must be one the exposure knows. finalized: the caller has called
    exposure.finalize() and added nothing since, so the steps are read as they are (every public query checks
    every chromosome first, a cost per call that adds up on references in thousands of scaffolds)."""
    if finalized:
        b, w, _ = exposure._steps[chrom]
        s, t = b[:-1], b[1:]
    else:
        s, t, w = exposure.segments(chrom)
        b = np.r_[s, t[-1:]]
    cum = np.r_[0.0, np.cumsum(w * np.diff(b))]
    x = np.clip(np.asarray(e, dtype=np.int64), 0, exposure.chrom_sizes[chrom])
    i = np.clip(np.searchsorted(b, x, side="right") - 1, 0, w.size - 1)
    return np.diff(cum[i] + w[i] * (x - b[i])), b, np.r_[0.0, np.cumsum(np.where(w > 0, t - s, 0)).astype(np.float64)]


def direct(g: pd.DataFrame, e: np.ndarray, expo: np.ndarray, obs_bp: np.ndarray, background: float = 0.0):
    """Per window [e[i], e[i+1]): fractional crossovers, observing meioses (exposure / observed bases) and cM
    added (100 x crossovers / meioses; 0 where nothing observed). background (false crossovers per Mb of
    exposure) is subtracted from the count before the division, floored at 0."""
    count = (landscape.split_counts(g["start"].to_numpy(np.int64), g["end"].to_numpy(np.int64), e)
             if len(g) else np.zeros(e.size - 1))
    return (count,) + direct_counts(count, expo, obs_bp, background)


def direct_counts(count: np.ndarray, expo: np.ndarray, obs_bp: np.ndarray, background: float = 0.0):
    """direct() from the fractional crossover count per window: (observing meioses, cM added, covered)."""
    covered = (obs_bp > 0) & (expo > 0)
    meioses = np.zeros(count.size)
    meioses[covered] = expo[covered] / obs_bp[covered]
    net = np.maximum(count - background * expo / 1e6, 0.0)
    inc = np.zeros(count.size)
    inc[covered] = 100.0 * net[covered] / meioses[covered]
    return meioses, inc, covered


def split_rows(keys: np.ndarray) -> dict:
    """key -> indices of the rows holding it, in row order: one pass, instead of a filter per key."""
    codes, uniq = pd.factorize(keys)
    order = np.argsort(codes, kind="stable")
    cuts = np.searchsorted(codes[order], np.arange(len(uniq) + 1))
    return {u: order[cuts[i]:cuts[i + 1]] for i, u in enumerate(uniq)}


def build(xo: pd.DataFrame, exposure: Exposure, meta: RunMeta, window: int | None = None,
          track_exposure: dict[str, Exposure] | None = None) -> pd.DataFrame:
    """Genetic map: chrom,start,end,track,crossovers,meioses,observed_bp,cM,covered,basis, one row per window
    and track. cM is the cumulative map position at the window's end (0 at the chromosome start), over
    observed bases only; crossovers, meioses (mean over observed bases) and observed_bp are per window. Window
    as in the landscape."""
    if meta.design == "genomes":
        raise ValueError("historical crossovers from genomes give no per-generation genetic map; use historical()")
    w = landscape.resolve_window(xo, exposure, window)
    p = landscape.pass_rows(xo, exposure)
    pool = meta.design == "pool"
    bg = float(meta.extra.get("control_fp_per_Mb") or 0.0) if pool else 0.0
    track_exposure = track_exposure or {}
    all_tracks = set(map(str, meta.extra.get("tracks") or [])) | set(xo["track"].astype(str))
    pairs = pd.DataFrame({"c": xo["chrom"].astype(str), "t": xo["track"].astype(str)}).drop_duplicates()
    tracks_of: dict[str, set] = {}
    for c, t in zip(pairs["c"], pairs["t"]):
        tracks_of.setdefault(c, set()).add(t)
    p_track = p["track"].astype(str).to_numpy()
    p_start, p_end = p["start"].to_numpy(np.int64), p["end"].to_numpy(np.int64)
    rows_of = split_rows(p["chrom"].astype(str).to_numpy())               # one pass, not one filter per chromosome
    exposure.finalize()
    for ex in track_exposure.values():
        ex.finalize()
    parts = []
    for chrom, size in exposure.chrom_sizes.items():
        e = landscape.edges(size, w)
        total, kx, ky = exposure_profile(exposure, chrom, e, finalized=True)
        obs_total = np.diff(np.interp(e, kx, ky))
        here = tracks_of.get(chrom, set())
        rows = rows_of.get(chrom, np.zeros(0, dtype=np.int64))
        grp = [("pool", sorted(here), 1.0)] if pool else groups(meta.cross, here, all_tracks)
        for label, members, share in grp:
            r = rows if pool else rows[np.isin(p_track[rows], members)]
            own = track_exposure.get(label)
            if own is not None and chrom in own.chrom_sizes:
                expo, ox, oy = exposure_profile(own, chrom, e, finalized=True)
                obs = np.diff(np.interp(e, ox, oy))
            else:
                expo, obs = share * total, obs_total
            count = landscape.split_counts(p_start[r], p_end[r], e) if r.size else np.zeros(e.size - 1)
            meioses, inc, covered = direct_counts(count, expo, obs, bg)
            parts.append((chrom, e, label, count, meioses, obs.round(), np.cumsum(inc), covered))
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in MAP_COLUMNS})
    n = [p_[1].size - 1 for p_ in parts]
    out = pd.DataFrame({
        "chrom": np.repeat([p_[0] for p_ in parts], n), "start": np.concatenate([p_[1][:-1] for p_ in parts]),
        "end": np.concatenate([p_[1][1:] for p_ in parts]), "track": np.repeat([p_[2] for p_ in parts], n),
        "crossovers": np.concatenate([p_[3] for p_ in parts]), "meioses": np.concatenate([p_[4] for p_ in parts]),
        "observed_bp": np.concatenate([p_[5] for p_ in parts]), "cM": np.concatenate([p_[6] for p_ in parts]),
        "covered": np.concatenate([p_[7] for p_ in parts]), "basis": "molecules" if pool else "meioses"})[MAP_COLUMNS]
    return out.astype({"start": np.int64, "end": np.int64, "observed_bp": np.int64, "covered": bool})


def historical(land: pd.DataFrame) -> pd.DataFrame:
    """Relative historical map for genomes runs: cumulative distinct crossovers along each chromosome at the
    window edges (events) and as a share of the chromosome's total (share, 0 to 1; nan without events)."""
    parts = []
    for chrom, d in land.groupby(land["chrom"].astype(str), sort=False):
        ev = np.r_[0.0, np.cumsum(d["count"].to_numpy(np.float64))]
        share = ev / ev[-1] if ev[-1] > 0 else np.full(ev.size, np.nan)
        parts.append(pd.DataFrame({"chrom": chrom, "pos": np.r_[d["start"].iloc[0], d["end"].to_numpy()],
                                   "events": ev, "share": share}))
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in HISTORICAL_COLUMNS})
    return pd.concat(parts, ignore_index=True)[HISTORICAL_COLUMNS]
