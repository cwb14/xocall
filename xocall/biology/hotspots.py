"""Hot and cold regions: windows whose crossover count departs from their chromosome's expectation.

Only evaluable windows are tested. Expected count = the chromosome's overall rate (over its evaluable
windows) times the window's exposure. Two-sided exact Poisson test (the smaller tail doubled; fractional
counts through the incomplete gamma function, which equals the Poisson tails at whole counts), then
Benjamini-Hochberg across every tested window of the run. Adjacent significant windows of the same sign are
merged into one region.

Where the exposure of a window is itself estimated, the landscape has a column exposure_rsd, its standard deviation over
its value (pool runs: pool/windows.py). The count of a window then spreads more than a Poisson count: its mean follows a
gamma distribution with that relative spread, so the count is negative binomial, and the tests use that.
"""
import numpy as np
import pandas as pd
from scipy import special

from . import _constants as K

RSD = "exposure_rsd"                # landscape column: relative standard deviation of the exposure
REGION_COLUMNS = ["chrom", "start", "end", "observed", "expected", "fold", "p", "q", "n_windows"]


def poisson_two_sided(obs, mu) -> np.ndarray:
    """Two-sided p of observing obs (may be fractional) given Poisson mean mu: 2 x the smaller tail."""
    obs = np.asarray(obs, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    p = np.ones(np.broadcast(obs, mu).shape)
    ok = mu > 0
    o, m = np.broadcast_to(obs, p.shape)[ok], np.broadcast_to(mu, p.shape)[ok]
    upper = np.where(o > 0, special.gammainc(np.maximum(o, 1e-300), m), 1.0)    # P(X >= obs)
    lower = special.gammaincc(o + 1, m)                                         # P(X <= obs)
    p[ok] = np.minimum(1.0, 2 * np.minimum(upper, lower))
    return p


def spread_two_sided(obs, mu, rsd) -> np.ndarray:
    """poisson_two_sided for a mean known to a relative standard deviation rsd only (gamma distributed): the tails of the
    negative binomial of size 1 / rsd^2; the Poisson tails where rsd is 0."""
    obs, mu, rsd = np.broadcast_arrays(*(np.asarray(x, dtype=np.float64) for x in (obs, mu, rsd)))
    p = np.array(poisson_two_sided(obs, mu))
    ok = (mu > 0) & (rsd > 0)
    o, size = obs[ok], rsd[ok] ** -2.0
    x = mu[ok] / (size + mu[ok])
    upper = np.where(o > 0, special.betainc(np.maximum(o, 1e-300), size, x), 1.0)
    lower = special.betaincc(o + 1, size, x)
    p[ok] = np.minimum(1.0, 2 * np.minimum(upper, lower))
    return p


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, dtype=np.float64)
    m = p.size
    if m == 0:
        return p.copy()
    o = np.argsort(p)
    q = p[o] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.minimum(q, 1.0)
    return out


def _observed(land: pd.DataFrame) -> np.ndarray:
    """Counts the test uses: raw counts when a background was subtracted (the Poisson null holds for them)."""
    col = "count_raw" if "count_raw" in land.columns else "count"
    return land[col].to_numpy(dtype=np.float64)


def window_tests(land: pd.DataFrame) -> pd.DataFrame:
    """Per window of the landscape (same row order): expected, p, q and call ('hot', 'cold', 'none' for a
    tested window that is neither, 'not tested' for a window that is not evaluable)."""
    obs = _observed(land)
    expo = land["exposure"].to_numpy(dtype=np.float64)
    tested = land["evaluable"].to_numpy(dtype=bool)
    expected = np.full(len(land), np.nan)
    chrom = land["chrom"].astype(str).to_numpy()
    for c in pd.unique(chrom):
        k = (chrom == c) & tested
        tot = expo[k].sum()
        if tot > 0:
            expected[k] = obs[k].sum() / tot * expo[k]
    p = np.full(len(land), np.nan)
    q = np.full(len(land), np.nan)
    if RSD in land.columns:
        p[tested] = spread_two_sided(obs[tested], expected[tested], land[RSD].to_numpy(dtype=np.float64)[tested])
    else:
        p[tested] = poisson_two_sided(obs[tested], expected[tested])
    q[tested] = bh(p[tested])
    call = np.where(tested, "none", "not tested").astype(object)
    sig = tested & (q < K.FDR)
    call[sig & (obs > expected)] = "hot"
    call[sig & (obs < expected)] = "cold"
    return pd.DataFrame({"expected": expected, "p": p, "q": q, "call": call}, index=land.index)


def _merge(land: pd.DataFrame, t: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Adjacent windows (same chromosome, touching) with the same call, merged. p and q of a region are those
    of its weakest window, so every window in it passes at that level."""
    obs = _observed(land)
    k = np.flatnonzero(t["call"].to_numpy() == kind)
    rows = []
    if k.size:
        chrom = land["chrom"].astype(str).to_numpy()
        start = land["start"].to_numpy()
        end = land["end"].to_numpy()
        brk = np.r_[True, (np.diff(k) != 1) | (chrom[k[1:]] != chrom[k[:-1]]) | (start[k[1:]] != end[k[:-1]])]
        group = np.cumsum(brk)
        for g in np.unique(group):
            m = k[group == g]
            o, e = obs[m].sum(), t["expected"].to_numpy()[m].sum()
            rows.append((chrom[m[0]], int(start[m[0]]), int(end[m[-1]]), o, e, o / e if e > 0 else np.nan,
                         t["p"].to_numpy()[m].max(), t["q"].to_numpy()[m].max(), int(m.size)))
    df = pd.DataFrame(rows, columns=REGION_COLUMNS)
    return df.astype({"start": np.int64, "end": np.int64, "n_windows": np.int64,
                      "observed": float, "expected": float, "fold": float, "p": float, "q": float})


def gini(count: np.ndarray, exposure: np.ndarray) -> float:
    """Exposure-weighted Gini coefficient of the rate: 0 when every window has the same rate, toward 1 when
    the crossovers sit in a small share of the observed sequence (area between the Lorenz curve of crossovers
    against exposure, with windows ordered by rate, and the diagonal)."""
    count = np.asarray(count, dtype=np.float64)
    exposure = np.asarray(exposure, dtype=np.float64)
    if count.sum() <= 0 or exposure.sum() <= 0:
        return float("nan")
    o = np.argsort(count / exposure, kind="stable")
    x = np.r_[0.0, np.cumsum(exposure[o]) / exposure.sum()]
    y = np.r_[0.0, np.cumsum(count[o]) / count.sum()]
    return float(1 - np.sum(np.diff(x) * (y[1:] + y[:-1])))


def half_share(count: np.ndarray, exposure: np.ndarray) -> float:
    """Share of the observed sequence (by exposure), hottest windows first, that holds half the crossovers
    (0.5 when the rate is even)."""
    count = np.asarray(count, dtype=np.float64)
    exposure = np.asarray(exposure, dtype=np.float64)
    if count.sum() <= 0 or exposure.sum() <= 0:
        return float("nan")
    o = np.argsort(-count / exposure, kind="stable")
    x = np.r_[0.0, np.cumsum(exposure[o]) / exposure.sum()]
    y = np.r_[0.0, np.cumsum(count[o]) / count.sum()]
    return float(np.interp(0.5, y, x))


def call(land: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(hot, cold, info). hot and cold: chrom,start,end,observed,expected,fold,p,q,n_windows (merged regions).
    info: n_windows, n_tested, median_expected (count expected in a window of median exposure),
    min_detectable_fold (smallest fold a window of median exposure is called hot at with K.POWER power,
    given the number of tests; nan when no crossover passed), cold_detectable (could an empty window of
    median exposure reach significance), min_expected_for_cold, gini and gini_uniform (the Gini expected
    from counting noise alone under each chromosome's uniform rate), half_share (share of the observed
    sequence that holds half the crossovers), n_hot, n_cold."""
    t = window_tests(land)
    hot, cold = _merge(land, t, "hot"), _merge(land, t, "cold")
    tested = land["evaluable"].to_numpy(dtype=bool)
    obs = _observed(land)[tested]
    expo = land["exposure"].to_numpy(dtype=np.float64)[tested]
    m = int(tested.sum())
    info = {"n_windows": int(len(land)), "n_tested": m, "fdr": K.FDR, "power": K.POWER,
            "median_expected": float("nan"), "min_detectable_fold": float("nan"), "cold_detectable": False,
            "min_expected_for_cold": float("nan"), "gini": float("nan"), "gini_uniform": float("nan"),
            "half_share": float("nan"),
            "n_hot": int(len(hot)), "n_cold": int(len(cold))}
    if m == 0:
        return hot, cold, info
    thr = K.FDR / m                       # a lone true signal is found by BH at rank 1, i.e. at FDR / m
    rsd = land[RSD].to_numpy(dtype=np.float64)[tested] if RSD in land.columns else np.zeros(m)
    mid = float(np.median(rsd))           # a typical window's; 0 where the exposure is known
    size = mid ** -2.0 if mid > 0 else np.inf
    info["min_expected_for_cold"] = float(np.log(2 / thr) if mid == 0 else size * ((thr / 2) ** (-1 / size) - 1))
    if obs.sum() > 0:
        mu0 = obs.sum() / expo.sum() * np.median(expo)
        info["median_expected"] = float(mu0)
        pvalue = (lambda c: spread_two_sided(c, mu0, mid)) if mid > 0 else (lambda c: poisson_two_sided(c, mu0))
        c = np.ceil(mu0)
        while pvalue(c) >= thr or c <= mu0:
            c += 1
        if mid == 0:
            info["min_detectable_fold"] = float(special.gammaincinv(c, K.POWER) / mu0)
        else:
            x = special.betaincinv(c, size, K.POWER)
            info["min_detectable_fold"] = float(size * x / (1 - x) / mu0)
        info["cold_detectable"] = bool(pvalue(0.0) < thr)
        counts = land["count"].to_numpy(dtype=np.float64)[tested]          # background-corrected if any
        info["gini"] = gini(counts, expo)
        info["half_share"] = half_share(counts, expo)
        chrom = land["chrom"].astype(str).to_numpy()[tested]
        exp_t = np.zeros(m)
        for ch in pd.unique(chrom):
            k = chrom == ch
            exp_t[k] = counts[k].sum() / expo[k].sum() * expo[k]
        rng = np.random.default_rng(K.SEED)
        mean = (lambda: exp_t) if not rsd.any() else (
            lambda: exp_t * np.where(rsd > 0, rng.gamma(np.maximum(rsd, 1e-9) ** -2.0) * rsd ** 2, 1.0))
        draws = [gini(rng.poisson(mean()), expo) for _ in range(K.GINI_NULL_DRAWS)]
        info["gini_uniform"] = float(np.nanmean(draws))
    return hot, cold, info
