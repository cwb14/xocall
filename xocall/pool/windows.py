"""The chance that a crossover read is called, window by window, for the landscape of a pool run.

A switch is easier to see where markers are dense, so one chance for the whole genome makes marker-rich windows look
hot and marker-poor ones cold. The crossovers planted into the run's own reads (power.plant, work/planted.tsv) show the
chance in every window: c of its d detectable plantings were called. Few plantings say little, so a window borrows from
the whole run in proportion (shrinkage): its chance is taken to come from a beta distribution around the chance of the
run, whose spread is the one seen between the windows. A window with many plantings keeps its own share, one with none
gets the run's, with the spread between windows as its uncertainty. The spread itself is uncertain, so the result is
averaged over every spread, each weighted by how well it explains all windows.

local() gives the chance of each window; correct() rescales a run's exposure with it and widen() adds its uncertainty to
the window rates; compute() does all three. The test for hot and cold windows (biology/hotspots.py) allows for the
uncertainty through the column RSD."""
import os

import numpy as np
import pandas as pd
from scipy import special

from .. import model
from ..biology import landscape
from . import _constants as K

RSD = "exposure_rsd"
COLUMNS = ["n_planted", "chance", "chance_lo", "chance_hi", RSD]

_EDGES = np.r_[0.0, np.geomspace(1e-5, 1 - 1e-5, 60)]
_RHO = np.r_[_EDGES[1] / 2, np.sqrt(_EDGES[1:-1] * _EDGES[2:])]    # correlations of plantings within a window tried
_PRIOR = np.diff(_EDGES)                                           # every correlation from 0 to 1 alike
_NEGLIGIBLE = 1e-6                                                 # weight of a spread left out of the average
_HALVINGS = 40                                                     # bisection steps for a limit (to 1e-12)


def local(called, planted, mean) -> pd.DataFrame:
    """Chance per window (COLUMNS) from its detectable plantings, those of them called, and the chance of the run there
    (mean; the samples' chances weighted by their plantings). chance: posterior mean; chance_lo, chance_hi: its central
    interval at RECALL_CONFIDENCE; exposure_rsd: its standard deviation over its mean."""
    c, d = np.asarray(called, dtype=np.float64), np.asarray(planted, dtype=np.float64)
    eps = 0.5 / (d.sum() + 1)                                      # all or none called: not certain either
    m = np.clip(np.broadcast_to(np.asarray(mean, dtype=np.float64), c.shape), eps, 1 - eps)
    rows, back, times = np.unique(np.c_[c, d, m], axis=0, return_inverse=True, return_counts=True)
    c, d, m = (x[:, None] for x in rows.T)
    size = (1 - _RHO) / _RHO                                       # plantings the run as a whole counts for
    a, b = m * size, (1 - m) * size
    like = times @ (special.betaln(c + a, d - c + b) - special.betaln(a, b)) + np.log(_PRIOR)
    w = np.exp(like - special.logsumexp(like))
    use = w > _NEGLIGIBLE
    w, a, b = w[use] / w[use].sum(), (c + a)[:, use], (d - c + b)[:, use]
    each = a / (a + b)
    value = each @ w
    var = (each * (1 - each) / (a + b + 1) + (each - value[:, None]) ** 2) @ w
    tail = (1 - K.RECALL_CONFIDENCE) / 2

    def limit(q):
        lo, hi = np.zeros(len(rows)), np.ones(len(rows))
        for _ in range(_HALVINGS):
            x = (lo + hi) / 2
            up = special.betainc(a, b, x[:, None]) @ w < q
            lo, hi = np.where(up, x, lo), np.where(up, hi, x)
        return (lo + hi) / 2

    out = pd.DataFrame({"n_planted": d[:, 0].astype(np.int64), "chance": value, "chance_lo": limit(tail),
                        "chance_hi": limit(1 - tail), RSD: np.sqrt(var) / value})
    return out.iloc[back.ravel()].reset_index(drop=True)


def _plantings(work: str) -> pd.DataFrame | None:
    """The detectable plantings of work/planted.tsv (chrom, pos, called, sample); None for a run without that record."""
    path = os.path.join(work, "planted.tsv")
    if not os.path.exists(path):
        return None
    with open(path) as fh:                       # leading comment lines only: a name may hold '#' (sample#1#chr1)
        skip = 0
        while fh.readline().startswith("#"):
            skip += 1
    p = pd.read_csv(path, sep="\t", skiprows=skip, dtype={"chrom": str, "sample": str}, keep_default_na=False)
    if not {"chrom", "pos", "detectable", "called", "sample"} <= set(p.columns):
        return None
    yes = lambda c: p[c].astype(str).str.lower().eq("true")
    return p.assign(called=yes("called"))[yes("detectable")]


def correct(exposure: model.Exposure, work: str, samples: pd.DataFrame | None, window: int):
    """(exposure, chances): a run's exposure (informative span times the chance of the whole run) with the chance of each
    window in its place, and the chances (local, with chrom and start; windows as landscape.edges cuts them). work: the
    run's work folder; samples: its samples.tsv. (exposure, None) for a run whose plantings do not tell, or that was made
    before they were recorded."""
    p = _plantings(work)
    if p is None or not len(p) or samples is None or "power" not in samples.columns:
        return exposure, None
    power = pd.to_numeric(samples.set_index(samples["sample"].astype(str))["power"], errors="coerce")
    p = p.assign(power=p["sample"].map(power))
    p = p[(p["power"] > 0).to_numpy() & p["chrom"].isin(exposure.chrom_sizes).to_numpy()]
    if not len(p):
        return exposure, None
    by, parts = {c: g for c, g in p.groupby("chrom", sort=False)}, []
    for c, size in exposure.chrom_sizes.items():
        e = landscape.edges(size, window)
        g = by.get(c, p.iloc[:0])
        i = np.searchsorted(e, g["pos"].to_numpy(np.int64), side="right") - 1
        n, k, s = (np.bincount(i, weights=x, minlength=e.size - 1) for x in
                   (np.ones(len(g)), g["called"].to_numpy(float), g["power"].to_numpy(float)))
        parts.append(pd.DataFrame({"chrom": c, "start": e[:-1], "n": n, "k": k, "s": s}))
    t = pd.concat(parts, ignore_index=True)
    run = np.where(t["n"] > 0, t["s"] / t["n"].clip(lower=1), p["power"].mean())
    out = pd.concat([t[["chrom", "start"]], local(t["k"], t["n"], run)], axis=1)
    fold = out["chance"].to_numpy() / run
    new = model.Exposure(exposure.chrom_sizes)
    for c, size in exposure.chrom_sizes.items():
        s, t_, w = exposure.segments(c)
        e = landscape.edges(size, window)
        cut = np.union1d(np.r_[s, size], e)
        i = np.searchsorted(s, cut[:-1], side="right") - 1
        x = w[i] * fold[(out["chrom"] == c).to_numpy()][np.searchsorted(e, cut[:-1], side="right") - 1]
        new.add(c, cut[:-1][x > 0], cut[1:][x > 0], x[x > 0])
    new.finalize()
    return new, out


def widen(land: pd.DataFrame, chances: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """The landscape computed on a corrected exposure, with the columns COLUMNS, and its rate intervals widened by the
    uncertainty of each window's chance and of the chance of the run, taken as independent errors of a product (the
    distances from the estimate on the log scale add up in squares, as in power.rate)."""
    out = pd.concat([land.reset_index(drop=True), chances[COLUMNS].reset_index(drop=True)], axis=1)
    s = samples[(samples["role"] == "pool") & (pd.to_numeric(samples["power"], errors="coerce") > 0)]
    v, lo, hi = (pd.to_numeric(s[c], errors="coerce").to_numpy(float) for c in ("power", "power_lower", "power_upper"))
    w = pd.to_numeric(s["informative_span_bp"], errors="coerce").to_numpy(float)
    w = w * v / (w * v).sum()
    p, plo, phi = (out[c].to_numpy(float) for c in ("chance", "chance_lo", "chance_hi"))
    with np.errstate(divide="ignore", invalid="ignore"):
        rate, low, high = (out[c].to_numpy(float) for c in ("rate", "rate_lo", "rate_hi"))
        up = np.hypot(np.log(p / plo), np.log(v / lo) @ w)
        down = np.hypot(np.log(phi / p), np.log(hi / v) @ w)
        out["rate_hi"] = np.where(rate > 0, rate * np.exp(np.hypot(np.log(high / rate), up)), high * np.exp(up))
        out["rate_lo"] = np.where((rate > 0) & (low > 0), rate * np.exp(-np.hypot(np.log(rate / low), down)), low)
    return out


def _rescale(land: pd.DataFrame, exposure: model.Exposure, scale: float, background: float) -> pd.DataFrame:
    """The landscape of a run with the corrected exposure in place of its own: counts less the background, rates and
    their Poisson intervals as in landscape.compute. Which windows are evaluable stays as it was: that is a matter of
    how deeply a window was read, and one read as deeply as the others but with few markers is corrected, not left out."""
    out = land.copy()
    mb = np.concatenate([exposure.in_windows(c, np.r_[g["start"], g["end"].iloc[-1]])
                         for c, g in land.groupby("chrom", sort=False)]) / 1e6
    raw = land["count_raw" if "count_raw" in land.columns else "count"].to_numpy(np.float64)
    lo, hi = landscape.garwood(raw)
    false = max(background, 0.0) * mb
    ev = np.where(land["evaluable"].astype(bool) & (mb > 0), mb, np.nan)
    out["exposure"], out["count"] = 1e6 * mb, np.maximum(raw - false, 0.0)
    for name, n in (("rate", raw - false), ("rate_lo", lo - false), ("rate_hi", hi - false), ("rate_raw", raw)):
        if name in out.columns:
            out[name] = scale * np.maximum(n, 0.0) / ev
    return out


def compute(run: dict, window: int, background: float) -> tuple[pd.DataFrame, model.Exposure]:
    """The landscape of a pool run (landscape.compute, with the columns COLUMNS where the run recorded its plantings) and
    the exposure it rests on. run: crossovers, exposure, meta, work (folder), samples (samples.tsv or None)."""
    samples = run.get("samples")
    ex, chances = correct(run["exposure"], run["work"], samples, window)
    land = landscape.compute(run["crossovers"], run["exposure"], run["meta"], window, background=background)
    if chances is None:
        return land, ex
    return widen(_rescale(land, ex, landscape.rate_scale(run["meta"]), background), chances, samples), ex
