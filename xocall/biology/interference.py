"""Crossover interference: how evenly crossovers of one meiosis are spaced along a chromosome.

Model: the gamma model of interference with no chromatid interference (McPeek and Speed 1995; Broman and Weber
2000, the model of Broman's xoi). Chiasmata on the four-strand bundle form a stationary renewal process whose
spacing is gamma distributed with shape nu and mean K.CHIASMA_SPACING_M (0.5 Morgan), and a chromatid receives
each chiasma independently with probability 1/2. nu = 1 is no interference; larger nu spaces crossovers more
evenly. The crossovers of one chromatid (a chain: unit x track x chromosome) are then a renewal process whose
gap is the sum of k chiasma spacings with probability 2^-k, so its density is
f(x) = sum_k 2^-k gamma(x; k nu, rate 2 nu), with mean 1 Morgan.

Positions are put on the run's own genetic scale first: the direct-count map of that track in the map's
windows (crossovers per observing meiosis, spread evenly over the observed bases of each window and flat over
unobserved ones; see geneticmap), so uneven recombination along the chromosome does not look like
interference and the chromosome runs from its first to its last observed base. The likelihood of a chain is
exact for the stationary process: the first crossover's distance from the start has the forward-recurrence
density S(x) / mean, interior gaps the density f, the last segment is right-censored (S), and a chain without
crossovers has the probability that the first event falls beyond the end. Only nu is free; it is fitted by
maximum likelihood with a 95% profile likelihood interval.

F2 offspring carry two meioses whose crossovers cannot be told apart, so their chains superimpose two
independent chains. That likelihood has no closed form: offspring are simulated (seeded) under the same model
for each nu of a grid on each chromosome's map length, and the observed number of crossovers per chain and the
binned gaps between neighbors are scored by multinomial likelihoods against the simulated frequencies. The two
parts are not independent, so the interval does not come from this score: it inverts the test on the grid
(K.F2_BOOT data sets of the observed size simulated at each grid value near the estimate and refitted; a value
is kept when the observed estimate falls between the 2.5% and 97.5% percentiles of its refits).

Resolution null. Two crossovers inside one gap between markers are invisible, which removes short gaps and
pushes nu up when crossover intervals are wide. So every fit is set beside the estimate the same data would
give with no interference: K.NU_NULL_DRAWS replicates of the run's own chains (same numbers, same map lengths)
are simulated at nu = 1 on the unshortened scale (a gap whose observed recombinant share is w is
-ln(1 - 2w) / 2 Morgans long) and seen through a random marker grid built from the run's crossover interval
widths and spanning the observed stretch from marker to marker (an odd number of crossovers in one gap shows
as one at its midpoint, an even number as none), and nu is estimated for each replicate with the same model
(likelihood tabulated per nu). Interference
is called 'yes' only when the lower limit of the interval for nu lies above the 97.5% percentile of the
replicate estimates, else 'not shown'; when the median crossover interval exceeds K.MAX_INTERFERENCE_GAP_CM
(beyond the resolution at which this call was shown calibrated) no call is made ('not estimated').

Coincidence curve (single-meiosis designs): chromosomes are cut into intervals of K.COINCIDENCE_STEP_CM; for
pairs of intervals k steps apart, observed chains with crossovers in both divided by the number expected if
the two were independent (n x p_i x p_j), summed over chromosomes, with an exact Poisson interval.
"""
import numpy as np
import pandas as pd
from scipy import interpolate, optimize, special, stats

from ..model import Exposure, RunMeta
from . import _constants as K
from . import geneticmap, landscape

COLUMNS = ["track", "n_chains", "n_pairs", "nu", "nu_lo", "nu_hi", "nu_no_interference", "nu_no_interference_lo",
           "nu_no_interference_hi", "median_interval_cM", "interference", "method", "reason", "kind",
           "distance_cM", "observed", "expected", "coincidence", "coincidence_lo", "coincidence_hi"]
NAMED = ("parent1", "parent2")
UNNAMED = ("A", "B")
_GAP_FLOOR = 1e-6           # Morgans: two crossovers mapped to the same point are kept 1e-4 cM apart
_TINY = 1e-300              # floor of probabilities that underflow double precision
_MAX_SHARE = 0.4999         # observed recombinant share of a gap at which its unshortened length is capped
_LOOKUP = 1 << 16           # steps of the table that starts the search of each marker gap draw
_TABLE_POINTS = 1000        # distances (log-spaced, 1.5% apart) at which the null's likelihood is tabulated

NOT_ESTIMATED = {
    "pool": "Each read is one molecule, far shorter than the distances over which crossovers interfere, and "
            "shows at most one crossover, so the spacing of crossovers within one meiosis is never seen.",
    "genomes": "Historical crossovers between lines accumulated over many generations, so neighboring "
               "crossovers come from different meioses and their spacing says nothing about one meiosis.",
    "ril": "Each recombinant inbred line carries breakpoints from several generations of selfing, so "
           "neighboring breakpoints mostly come from different meioses.",
}
METHOD = {"gamma": "gamma", "f2": "gamma, two meioses superimposed", "none": "not estimated"}


def sparse_reason(median_cM: float) -> str:
    """Why no call is made on an estimate whose median crossover interval is above K.MAX_INTERFERENCE_GAP_CM."""
    return (f"The median crossover interval ({median_cM:.1f} cM) is wider than {K.MAX_INTERFERENCE_GAP_CM:g} cM, "
            "the widest at which the call was checked, so the markers are too sparse to separate interference "
            "from resolution.")


def _row(track, method, reason="", n_chains=0, n_pairs=0, nu=np.nan, lo=np.nan, hi=np.nan) -> dict:
    return {"track": track, "n_chains": int(n_chains), "n_pairs": int(n_pairs), "nu": nu, "nu_lo": lo,
            "nu_hi": hi, "nu_no_interference": np.nan, "nu_no_interference_lo": np.nan,
            "nu_no_interference_hi": np.nan, "median_interval_cM": np.nan, "interference": "", "method": method,
            "reason": reason, "kind": "fit", "distance_cM": np.nan, "observed": np.nan, "expected": np.nan,
            "coincidence": np.nan, "coincidence_lo": np.nan, "coincidence_hi": np.nan}


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLUMNS)


# ---------------------------------------------------------------- chains and the genetic scale

def _groups(xo: pd.DataFrame, chroms: list[str], cross: str | None,
            extra_tracks: set) -> dict[str, dict[str, list[str]]]:
    """label -> {chrom: [track values]} of the chains that form one interference estimate. f1 tracks named
    per parent stay separate; 'A'/'B' (parents not named across chromosomes) form one sex-averaged group;
    every other track value is its own group."""
    seen = {c: set(t) for c, t in xo["track"].astype(str).groupby(xo["chrom"].astype(str), sort=False)}
    by_chrom = {c: seen.get(c, set()) for c in chroms}
    all_tracks = (set().union(*by_chrom.values()) if by_chrom else set()) | extra_tracks
    out: dict[str, dict[str, list[str]]] = {}
    for c in chroms:
        here = by_chrom[c] or all_tracks
        if here & set(UNNAMED):
            out.setdefault("sex-averaged", {})[c] = list(UNNAMED)
            continue
        tracks = list(NAMED) if cross == "f1" and here <= set(NAMED) else sorted(here)
        for t in tracks:
            out.setdefault(t, {})[c] = [t]
    return out


def _scale(p_c: pd.DataFrame, chrom: str, size: int, window: int, ex: Exposure | None, share: float,
           meioses_flat: float):
    """Genetic scale of one chromosome: G(x) in Morgans per meiosis (a function of bp positions) and the map
    length. Each window's direct-count distance is spread evenly over its observed bases; ex is this track's
    exposure (times share), or None (every base observed by meioses_flat meioses). p_c: the PASS crossovers of
    the chromosome."""
    return _scale_rows(p_c["start"].to_numpy(np.int64), p_c["end"].to_numpy(np.int64), chrom, size, window, ex,
                       share, meioses_flat)


def _scale_rows(starts: np.ndarray, ends: np.ndarray, chrom: str, size: int, window: int, ex: Exposure | None,
                share: float, meioses_flat: float, finalized: bool = False):
    """_scale from the crossover intervals; finalized as in geneticmap.exposure_profile."""
    e = landscape.edges(size, window)
    if ex is None:
        expo = meioses_flat * np.diff(e).astype(np.float64)
        kx, ky = geneticmap.observed_knots(None, chrom, size)
    else:
        expo, kx, ky = geneticmap.exposure_profile(ex, chrom, e, finalized)
        expo = share * expo
    fe = np.interp(e, kx, ky)
    obs = np.diff(fe)
    count = landscape.split_counts(starts, ends, e) if starts.size else np.zeros(e.size - 1)
    _, inc, covered = geneticmap.direct_counts(count, expo, obs)
    inc = inc / 100.0
    cum = np.r_[0.0, np.cumsum(inc)]
    per_bp = np.where(covered, inc / np.where(covered, obs, 1.0), 0.0)

    def g(x):
        x = np.asarray(x, dtype=np.float64)
        w = np.clip(np.searchsorted(e, x, side="right") - 1, 0, inc.size - 1)
        return cum[w] + per_bp[w] * (np.interp(x, kx, ky) - fe[w])

    return g, float(cum[-1])


def _chains(xo: pd.DataFrame, meta: RunMeta, chrom_sizes: dict, members: dict[str, list[str]], m: float,
            source, window: int | None) -> tuple[list[dict], int]:
    """Per chromosome: L (Morgans per meiosis), positions (Morgans) of every chain with crossovers, the number
    of chains without one, the chains used and the widths (Morgans) of the PASS crossover intervals. Chains
    carrying any crossover that did not PASS are left out whole (their true series of crossovers is unknown), and so
    are the offspring a family run left out of its rates (run.json left_out), which had no say in them.
    source(chrom) gives (exposure or None, share)."""
    n_units = int(meta.n_units or xo["unit"].nunique() or 0)
    left = [x for x in (meta.extra or {}).get("left_out", []) if x.get("flags") != "duplicate"]   # not in n_units
    if left:
        n_units = max(n_units - len(left), 0)
        xo = xo[~xo["unit"].astype(str).isin({str(x["sample"]) for x in left})]
    allowed = {c: set(t) for c, t in members.items()}
    xc, xt = xo["chrom"].astype(str), xo["track"].astype(str)
    sel = xo[np.array([c in allowed and t in allowed[c] for c, t in zip(xc, xt)], dtype=bool)]   # rows keep order
    sel = sel.assign(_mid=(sel["start"].to_numpy(np.int64) + sel["end"].to_numpy(np.int64)) / 2,
                     _chain=sel["unit"].astype(str) + "\t" + sel["track"].astype(str))
    bad = set(sel.loc[sel["filter"].astype(str) != "PASS", ["chrom", "_chain"]].astype(str).itertuples(
        index=False, name=None))
    n_bad: dict[str, int] = {}
    for cc, _ in bad:
        n_bad[cc] = n_bad.get(cc, 0) + 1
    keep = np.array([(c, h) not in bad for c, h in zip(sel["chrom"].astype(str), sel["_chain"])], dtype=bool)
    ok = sel[keep]
    passed = sel[sel["filter"].astype(str) == "PASS"]
    if window is None:
        window = landscape.choose_window(len(passed), sum(int(chrom_sizes[c]) for c in members))
    # one pass over the rows, not one filter and one groupby per chromosome
    ok_rows = geneticmap.split_rows(ok["chrom"].astype(str).to_numpy())
    pass_rows = geneticmap.split_rows(passed["chrom"].astype(str).to_numpy())
    mid, chain_of = ok["_mid"].to_numpy(np.float64), pd.factorize(ok["_chain"].to_numpy(), sort=True)[0]
    p_start, p_end = passed["start"].to_numpy(np.int64), passed["end"].to_numpy(np.int64)
    none = np.zeros(0, dtype=np.int64)
    finalized: set[int] = set()
    out, used = [], 0
    for c, tracks in members.items():
        n_chains = n_units * len(tracks)
        n_c = max(n_chains - n_bad.get(c, 0), 0)
        ex, share = source(c)
        if ex is not None and id(ex) not in finalized:
            ex.finalize()
            finalized.add(id(ex))
        r = pass_rows.get(c, none)
        g, L = _scale_rows(p_start[r], p_end[r], c, int(chrom_sizes[c]), window, ex, share, n_chains * m,
                           ex is not None)
        h = ok_rows.get(c, none)
        x, k = g(mid[h]), chain_of[h]
        o = np.lexsort((x, k))                                       # chains in key order, sorted within each
        pos = np.split(x[o], np.flatnonzero(np.diff(k[o])) + 1) if h.size else []
        widths = g(p_end[r].astype(np.float64)) - g(p_start[r].astype(np.float64))
        out.append({"chrom": c, "L": L, "pos": pos, "n_zero": max(n_c - len(pos), 0), "n": n_c,
                    "widths": widths})
        used += n_c
    return out, used


# ---------------------------------------------------------------- single-meiosis likelihood

def _log(p):
    """log of probabilities, floored where they underflow double precision."""
    return np.log(np.maximum(p, _TINY))


class _Model:
    """Thinned gamma chiasma model: log densities and survival of the crossover process of one chromatid."""

    def __init__(self, nu: float, n_terms: int):
        self.nu = nu
        self.b = nu / K.CHIASMA_SPACING_M                    # chiasma spacing: gamma(nu, rate b), mean 0.5 M
        k = np.arange(1, n_terms + 1, dtype=np.float64)
        self.a = k * nu                                      # sum of k spacings: gamma(k nu, rate b)
        self.logw = -k * np.log(2.0)                         # k chiasmata until one reaches the chromatid
        self.mean = float(np.sum(np.exp(self.logw) * self.a / self.b))     # 1 Morgan

    def log_f(self, x):
        x = np.maximum(np.asarray(x, dtype=np.float64), _GAP_FLOOR)[:, None]
        t = self.logw + (self.a - 1) * np.log(x) + self.a * np.log(self.b) - self.b * x - special.gammaln(self.a)
        return special.logsumexp(t, axis=1)

    def survival(self, x):
        x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)[:, None]
        return np.sum(np.exp(self.logw) * special.gammaincc(self.a, self.b * x), axis=1)

    def p_none(self, L):
        """P(no crossover on [0, L]) for the stationary process = integral_L^inf S(u) du / mean. Each distinct
        length is evaluated once (chromosomes of a draft often share one: all those without a crossover have 0)."""
        L, back = np.unique(np.asarray(L, dtype=np.float64), return_inverse=True)
        return self._p_none(L)[back.ravel()]

    def _p_none(self, L):
        L = L[:, None]
        z = self.b * L
        tail = (self.a / self.b) * special.gammaincc(self.a + 1, z) - L * special.gammaincc(self.a, z)
        return np.sum(np.exp(self.logw) * tail, axis=1) / self.mean


def _terms(longest: float) -> int:
    return int(K.GEOMETRIC_TERMS + 2 * np.ceil(longest / K.CHIASMA_SPACING_M))


def _segments(chains: list[dict]) -> dict:
    first, gaps, last, L0, n0 = [], [], [], [], []
    for ch in chains:
        for x in ch["pos"]:
            first.append(x[0])
            gaps.extend(np.diff(x))
            last.append(ch["L"] - x[-1])
        if ch["n_zero"]:
            L0.append(ch["L"])
            n0.append(ch["n_zero"])
    d = {k: np.asarray(v, dtype=np.float64) for k, v in
         (("first", first), ("gaps", gaps), ("last", last), ("L0", L0), ("n0", n0))}
    d["terms"] = _terms(max([ch["L"] for ch in chains] + [0.0]))
    return d


def _loglik(nu: float, d: dict) -> float:
    m = _Model(nu, d["terms"])
    ll = np.sum(_log(m.survival(d["first"]))) - d["first"].size * np.log(m.mean)
    ll += np.sum(m.log_f(d["gaps"])) if d["gaps"].size else 0.0
    ll += np.sum(_log(m.survival(d["last"])))
    if d["L0"].size:
        ll += np.sum(d["n0"] * _log(m.p_none(d["L0"])))
    return float(ll)


def _fit_gamma(chains: list[dict]) -> tuple[float, float, float]:
    """nu by maximum likelihood with its 95% profile likelihood interval (nu is the only free parameter)."""
    d = _segments(chains)
    lo_b, hi_b = np.log(K.NU_RANGE[0]), np.log(K.NU_RANGE[1])
    grid = np.linspace(lo_b, hi_b, 25)
    seen: dict[float, float] = {}

    def loglik(t):                              # each log nu is evaluated once, however often it is asked for
        t = float(t)
        if t not in seen:
            seen[t] = _loglik(np.exp(t), d)
        return seen[t]

    ll = np.array([loglik(g) for g in grid])
    j = int(np.argmax(ll))
    a, b = grid[max(j - 1, 0)], grid[min(j + 1, grid.size - 1)]
    best = optimize.minimize_scalar(lambda t: -loglik(t), bounds=(a, b), method="bounded",
                                    options={"xatol": 1e-5})
    lnu, llmax = (float(best.x), -float(best.fun)) if -best.fun >= ll[j] else (float(grid[j]), float(ll[j]))
    crit = stats.chi2.ppf(K.CONFIDENCE, 1) / 2

    def f(t):                                   # > 0 outside the interval, 0 at its edges
        return llmax - loglik(t) - crit

    lo = np.exp(optimize.brentq(f, lo_b, lnu, xtol=1e-5)) if lnu > lo_b and f(lo_b) > 0 else K.NU_RANGE[0]
    hi = np.exp(optimize.brentq(f, lnu, hi_b, xtol=1e-5)) if lnu < hi_b and f(hi_b) > 0 else K.NU_RANGE[1]
    return float(np.exp(lnu)), float(lo), float(hi)


def _spline_argmax(x: np.ndarray, ll: np.ndarray) -> np.ndarray:
    """exp of the argmax over log nu of each column of ll (grid x rows), smoothed by a cubic spline."""
    fine = np.linspace(x[0], x[-1], 4001)
    return np.exp(fine[np.argmax(interpolate.CubicSpline(x, ll, axis=0)(fine), axis=0)])


def _grid_estimates(sets: list[dict], n_sets: int, longest: float) -> np.ndarray:
    """nu estimated for many data sets at once, by the likelihood of _loglik tabulated per nu on K.NU_NULL_GRID
    (log f and log S interpolated linearly in log distance) and a spline through the grid. sets: per
    chromosome, the arrays first, gaps, last with the data set each value belongs to (rf, rg, rl), L and n0
    (zero chains per data set)."""
    x = np.log(np.geomspace(K.NU_NULL_GRID[0], K.NU_NULL_GRID[1], K.NU_NULL_GRID[2]))
    u = np.linspace(np.log(_GAP_FLOOR), np.log(max(longest, 10 * _GAP_FLOOR) * 1.001), _TABLE_POINTS)
    terms = _terms(longest)

    def weights(key: str, rkey: str) -> np.ndarray:
        """data sets x table points: the interpolation weights summed over each data set's values."""
        v = np.log(np.maximum(np.concatenate([s[key] for s in sets]), _GAP_FLOOR))
        r = np.concatenate([s[rkey] for s in sets])
        j = np.clip(np.searchsorted(u, v, side="right") - 1, 0, u.size - 2)
        f = np.clip((v - u[j]) / (u[j + 1] - u[j]), 0.0, 1.0)
        size = n_sets * u.size
        w = np.bincount(r * u.size + j, 1 - f, size) + np.bincount(r * u.size + j + 1, f, size)
        return w.reshape(n_sets, u.size)

    w_s = weights("first", "rf") + weights("last", "rl")
    w_f = weights("gaps", "rg")
    n_first = np.bincount(np.concatenate([s["rf"] for s in sets]), minlength=n_sets)
    ll = np.zeros((x.size, n_sets))
    lengths = np.array([s["L"] for s in sets], dtype=np.float64)
    n0 = np.array([s["n0"] for s in sets], dtype=np.float64).reshape(len(sets), n_sets)
    for i, lnu in enumerate(x):
        m = _Model(float(np.exp(lnu)), terms)
        v = w_s @ _log(m.survival(np.exp(u))) + w_f @ m.log_f(np.exp(u)) - n_first * np.log(m.mean)
        if sets:                                # added chromosome by chromosome, in order
            v = np.cumsum(np.vstack([v, n0 * _log(m.p_none(lengths))[:, None]]), axis=0)[-1]
        ll[i] = v
    return _spline_argmax(x, ll)


# ---------------------------------------------------------------- simulation

def _simulate(L: float, nu: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Crossover positions on [0, L] (Morgans) of n chromatids under the thinned gamma chiasma model, one row
    each, padded with inf (not sorted: kept chiasmata keep their order, dropped ones are inf)."""
    scale = K.CHIASMA_SPACING_M / nu
    k = int(np.ceil(L / K.CHIASMA_SPACING_M + 8 * np.sqrt(L / K.CHIASMA_SPACING_M / nu + 1) + 5))
    first = rng.uniform(size=n) * rng.gamma(nu + 1, scale, size=n)      # stationary start (forward recurrence)
    pos = np.empty((n, k))
    pos[:, 0] = first
    np.cumsum(rng.gamma(nu, scale, size=(n, k - 1)), axis=1, out=pos[:, 1:])
    pos[:, 1:] += first[:, None]
    while (pos[:, -1] < L).any():
        pos = np.c_[pos, pos[:, -1:] + np.cumsum(rng.gamma(nu, scale, size=(n, k)), axis=1)]
    keep = (pos < L) & (rng.random(pos.shape) < 0.5)
    return np.where(keep, pos, np.inf)


def _chain_matrix(L: float, nu: float, n: int, superposed: bool, rng) -> np.ndarray:
    """n chains on [0, L], sorted rows padded with inf; superposed: two meioses per chain."""
    x = _simulate(L, nu, n, rng)
    if superposed:
        x = np.c_[x, _simulate(L, nu, n, rng)]
    return np.sort(x, axis=1)


def _gap_law(widths: np.ndarray | None):
    """What _seen draws marker gaps from, tabulated once per run and not once per chromosome: (the positive
    widths, the cumulative distribution of the draw probabilities 1 / w, the mean gap), or None without widths."""
    widths = None if widths is None else widths[widths > 0]
    if widths is None or not widths.size:
        return None
    p = 1.0 / widths
    p /= p.sum()
    cdf = p.cumsum()
    cdf /= cdf[-1]
    table = cdf.searchsorted(np.arange(_LOOKUP + 1) / _LOOKUP, side="right")     # first guess of each draw
    return widths, cdf, table, float(np.sum(p * widths))


def _draw_gaps(law, rng, shape: tuple) -> np.ndarray:
    """Widths drawn with the probabilities of _gap_law: what rng.choice(widths, size=shape, p=p) gives, from the
    same uniform numbers, with the search of each number in the cumulative distribution started from a table of
    1 / _LOOKUP steps (exact: the table counts what lies below the step, the few entries inside it are
    counted one by one)."""
    widths, cdf, table, _ = law
    u = rng.random(shape).ravel()
    step = (u * _LOOKUP).astype(np.int64)                  # exact: _LOOKUP is a power of two
    idx, top = table[step], table[step + 1]
    live = np.flatnonzero(idx < top)
    while live.size:
        more = cdf[idx[live]] <= u[live]
        idx[live[more]] += 1
        live = live[more & (idx[live] < top[live])]
    return widths[idx].reshape(shape)


def _seen(L: float, nu: float, n: int, n_sets: int, superposed: bool, widths: np.ndarray | None, rng,
          law=None) -> np.ndarray:
    """n_sets data sets of n chains simulated at nu and seen as the run would see them, on the run's scale
    [0, L]. Sorted rows padded with inf. Without widths, the chains as simulated.

    With widths, each data set gets its own random marker grid: gaps drawn from the run's crossover interval
    widths (on the run's scale a gap's width is its observed recombinant share w, the chance that one meiosis
    shows a crossover in it, so a gap appears among the intervals in proportion to w and is drawn with weight
    1 / w). Like the run's own markers, the grid starts and ends with the observed stretch: L / (mean gap)
    gaps, rounded, scaled to fill [0, L] exactly. The run's scale is shortened by the crossovers the markers
    hid, so chains are simulated on the unshortened scale, where a gap is -ln(1 - 2w) / 2 Morgans long (exact
    with no interference), and mapped back. In each gap of a chain an odd number of crossovers shows as one, at the
    gap's midpoint, and an even number shows as none. law: _gap_law(widths) when the caller has it."""
    law = _gap_law(widths) if law is None else law
    if law is None:
        return _chain_matrix(L, nu, n * n_sets, superposed, rng)
    k = max(1, int(round(L / law[3])))
    g = _draw_gaps(law, rng, (n_sets, k))                              # one grid per row, drawn in row order
    g *= (L / g.sum(axis=1))[:, None]                                  # each grid fills [0, L] exactly
    d = -0.5 * np.log1p(-2 * np.minimum(g, _MAX_SHARE))                # unshortened gap lengths
    zero = np.zeros((n_sets, 1))
    edges, true = np.concatenate([zero, np.cumsum(g, axis=1)], axis=1), np.concatenate(
        [zero, np.cumsum(d, axis=1)], axis=1)
    lt = d.sum(axis=1)
    x = _chain_matrix(float(lt.max()), nu, n * n_sets, superposed, rng)
    x[x >= np.repeat(lt, n)[:, None]] = np.inf                             # each data set ends at its own L
    rr, cc = np.nonzero(np.isfinite(x))
    sets_of = rr // n
    tile = _tile_of(true, sets_of, x[rr, cc]) + sets_of * k
    offset = n_sets * k
    mids = ((np.maximum(edges[:, :-1], 0.0) + np.minimum(edges[:, 1:], L)) / 2).ravel()
    key, cnt = np.unique(rr * offset + tile, return_counts=True)
    keep = key[cnt % 2 == 1]
    row, t = keep // offset, keep % offset
    out = np.full(x.shape, np.inf)
    out[row, np.arange(keep.size) - np.searchsorted(row, row)] = mids[t]
    return out


def _tile_of(bounds: np.ndarray, rows: np.ndarray, values: np.ndarray) -> np.ndarray:
    """For each value, the index of the gap of its own row of bounds (sorted ascending) that holds it: what
    np.searchsorted(bounds[row], value, side='right') - 1 gives, for all rows at once."""
    lo = np.zeros(values.size, dtype=np.int64)
    hi = np.full(values.size, bounds.shape[1], dtype=np.int64)
    for _ in range(int(bounds.shape[1]).bit_length()):
        mid = (lo + hi) // 2
        live = lo < hi
        right = live & (bounds[rows, np.minimum(mid, bounds.shape[1] - 1)] <= values)
        lo = np.where(right, mid + 1, lo)
        hi = np.where(live & ~right, mid, hi)
    return lo - 1


def _row_stats(x: np.ndarray, n: int):
    """Per sorted row: crossover count, and the first, gap and last values with the data set (row // n) of
    each."""
    fin = np.isfinite(x)
    cnt = fin.sum(axis=1)
    has = np.flatnonzero(cnt > 0)
    with np.errstate(invalid="ignore"):
        gaps = np.diff(x, axis=1)
    gr = np.nonzero(fin[:, 1:])
    return cnt, has, x[has, 0], x[has, cnt[has] - 1], gaps[gr], gr[0]


# ---------------------------------------------------------------- two superimposed meioses (F2)

def _superposed_stats(L: float, nu: float, n: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two independent meioses superimposed on each of n offspring chains: the number of crossovers per chain,
    the gaps between neighboring crossovers and the chain each gap belongs to (sorted)."""
    cnt, _, _, _, gaps, row = _row_stats(_chain_matrix(L, nu, n, True, rng), n)
    return cnt, gaps, row


class _F2:
    """Simulated likelihood of nu for F2 chains on the grid K.F2_NU_GRID, and estimates for many data sets."""

    def __init__(self, chains: list[dict]):
        self.chains = [ch for ch in chains if ch["n"] > 0]
        obs_gaps = np.concatenate([np.diff(x) for ch in self.chains for x in ch["pos"]] or [np.zeros(0)])
        nb = int(np.clip(obs_gaps.size // 10, 2, 10))
        inner = np.quantile(obs_gaps, np.linspace(0, 1, nb + 1)[1:-1]) if obs_gaps.size else np.zeros(0)
        self.bins = np.r_[-np.inf, np.unique(inner), np.inf]
        self.kmax = [int(max([len(x) for x in ch["pos"]] + [0])) for ch in self.chains]
        self.grid = np.asarray(K.F2_NU_GRID, dtype=np.float64)
        rng = np.random.default_rng(K.SEED)
        lc, lg = [], []
        for nu in self.grid:
            per, gaps = [], []
            for ch, km in zip(self.chains, self.kmax):
                c, g, _ = _superposed_stats(ch["L"], nu, K.F2_SIMULATIONS, rng)
                pc = np.bincount(np.minimum(c, km), minlength=km + 1) + 0.5
                per.append(np.log(pc / pc.sum()))
                gaps.append(g)
            pb = np.histogram(np.concatenate(gaps), self.bins)[0] + 0.5
            lc.append(per)
            lg.append(np.log(pb / pb.sum()))
        self.lc = [np.array([lc[i][j] for i in range(self.grid.size)]) for j in range(len(self.chains))]
        self.lg = np.array(lg)                                     # grid x bins
        counts = [np.bincount(np.r_[[len(x) for x in ch["pos"]], np.zeros(ch["n_zero"], dtype=int)].astype(int),
                              minlength=km + 1) for ch, km in zip(self.chains, self.kmax)]
        gb = np.histogram(obs_gaps, self.bins)[0]
        self.nu = float(self.estimate([c[None, :] for c in counts], gb[None, :])[0])

    def estimate(self, counts: list[np.ndarray], gap_bins: np.ndarray) -> np.ndarray:
        """counts: per chromosome, data sets x (kmax + 1); gap_bins: data sets x bins."""
        ll = gap_bins @ self.lg.T
        for c, lc in zip(counts, self.lc):
            ll = ll + c @ lc.T
        return _spline_argmax(np.log(self.grid), ll.T)

    def sets(self, nu: float, n_sets: int, rng, widths: np.ndarray | None = None) -> np.ndarray:
        """Estimates for n_sets data sets of the observed size simulated at nu (through the run's resolution
        when widths are given)."""
        counts, gaps, sets_of_gap = [], [], []
        law = _gap_law(widths)
        for ch, km in zip(self.chains, self.kmax):
            x = _seen(ch["L"], nu, ch["n"], n_sets, True, widths, rng, law)
            cnt, _, _, _, g, row = _row_stats(x, ch["n"])
            r = np.arange(cnt.size) // ch["n"]
            counts.append(np.bincount(r * (km + 1) + np.minimum(cnt, km),
                                      minlength=n_sets * (km + 1)).reshape(n_sets, km + 1))
            gaps.append(g)
            sets_of_gap.append(row // ch["n"])
        nb = self.bins.size - 1
        k = np.clip(np.searchsorted(self.bins, np.concatenate(gaps), side="right") - 1, 0, nb - 1)
        gb = np.bincount(np.concatenate(sets_of_gap) * nb + k, minlength=n_sets * nb).reshape(n_sets, nb)
        return self.estimate(counts, gb)

    def interval(self) -> tuple[float, float]:
        """95% interval by test inversion on the grid (Neyman construction): at a grid value, K.F2_BOOT data sets
        of the observed size are simulated and fitted, and the value is kept when the observed estimate lies
        between the 2.5% and 97.5% percentiles of theirs. Edges are interpolated in log nu between the last grid
        value kept and the first rejected."""
        a = (1 - K.CONFIDENCE) / 2
        grid, nu_hat = self.grid, self.nu
        cache: dict[int, tuple[float, float]] = {}

        def band(j: int) -> tuple[float, float]:
            if j not in cache:
                est = self.sets(grid[j], K.F2_BOOT, np.random.default_rng([K.SEED, j]))
                cache[j] = tuple(np.quantile(est, [a, 1 - a]))
            return cache[j]

        def cross(j_in: int, j_out: int, k: int) -> float:
            y0, y1 = np.log(band(j_in)[k]), np.log(band(j_out)[k])
            t = 0.5 if y1 == y0 else float(np.clip((np.log(nu_hat) - y0) / (y1 - y0), 0, 1))
            return float(np.exp(np.log(grid[j_in]) + t * (np.log(grid[j_out]) - np.log(grid[j_in]))))

        j0 = int(np.argmin(np.abs(np.log(grid) - np.log(nu_hat))))
        lo = grid[0]
        for j in range(j0, -1, -1):             # lower edge: smallest nu whose upper percentile reaches nu_hat
            if band(j)[1] < nu_hat:
                lo = cross(j + 1, j, 1) if j < j0 or band(j0)[1] >= nu_hat else grid[j0]
                break
        hi = grid[-1]
        for j in range(j0, grid.size):          # upper edge: largest nu whose lower percentile stays below
            if band(j)[0] > nu_hat:
                hi = cross(j - 1, j, 0) if j > j0 or band(j0)[0] <= nu_hat else grid[j0]
                break
        return float(min(lo, nu_hat)), float(max(hi, nu_hat))


# ---------------------------------------------------------------- resolution null

def _null(chains: list[dict], widths: np.ndarray, n_sets: int, superposed: bool, f2: _F2 | None) -> np.ndarray:
    """Estimates of nu in n_sets replicates of the run's chains simulated at nu = 1 (no interference) and seen
    through the run's resolution."""
    rng = np.random.default_rng([K.SEED, 1])
    if superposed:
        return f2.sets(1.0, n_sets, rng, widths)
    sets = []
    law = _gap_law(widths)
    for ch in chains:
        if ch["n"] == 0:
            continue
        x = _seen(ch["L"], 1.0, ch["n"], n_sets, False, widths, rng, law)
        cnt, has, first, last, gaps, grow = _row_stats(x, ch["n"])
        with_xo = np.bincount(has // ch["n"], minlength=n_sets)
        sets.append({"first": first, "rf": has // ch["n"], "gaps": gaps, "rg": grow // ch["n"],
                     "last": ch["L"] - last, "rl": has // ch["n"], "L": ch["L"], "n0": ch["n"] - with_xo})
    longest = max([ch["L"] for ch in chains] + [0.0])
    return _grid_estimates(sets, n_sets, longest)


# ---------------------------------------------------------------- coincidence

def _coincidence(chains: list[dict], track: str) -> list[dict]:
    step = K.COINCIDENCE_STEP_CM / 100.0
    obs: dict[int, float] = {}
    exp: dict[int, float] = {}
    for ch in chains:
        n = ch["n"]
        k = int(np.ceil(ch["L"] / step)) if ch["L"] > 0 else 0
        if n == 0 or k < 2 or not ch["pos"]:
            continue
        pres = np.zeros((len(ch["pos"]), k))
        for r, x in enumerate(ch["pos"]):
            pres[r, np.minimum((x / step).astype(int), k - 1)] = 1
        p = pres.sum(axis=0) / n
        both = pres.T @ pres
        for dd in range(1, k):
            i = np.arange(k - dd)
            obs[dd] = obs.get(dd, 0.0) + float(both[i, i + dd].sum())
            exp[dd] = exp.get(dd, 0.0) + float(n * np.sum(p[i] * p[i + dd]))
    rows = []
    for dd in sorted(obs):
        if exp[dd] <= 0:
            continue
        lo, hi = landscape.garwood(np.array([obs[dd]]))
        r = _row(track, "", "", sum(c["n"] for c in chains))
        r.update(kind="coincidence", distance_cM=dd * K.COINCIDENCE_STEP_CM, observed=obs[dd], expected=exp[dd],
                 coincidence=obs[dd] / exp[dd], coincidence_lo=float(lo[0]) / exp[dd],
                 coincidence_hi=float(hi[0]) / exp[dd])
        rows.append(r)
    return rows


# ---------------------------------------------------------------- entry point

def fit(xo: pd.DataFrame, meta: RunMeta, chrom_sizes: dict, exposure: Exposure | None = None,
        track_exposure: dict[str, Exposure] | None = None, window: int | None = None,
        null_draws: int = K.NU_NULL_DRAWS) -> pd.DataFrame:
    """Interference table: one 'fit' row per track (track, n_chains, n_pairs, nu, nu_lo, nu_hi,
    nu_no_interference with its 95% range, median_interval_cM, interference, method, reason) followed by its
    'coincidence' rows (distance_cM, observed, expected, coincidence with interval). method: 'gamma',
    'gamma, two meioses superimposed' (f2) or 'not estimated' (with the reason: pool, genomes, ril, or fewer
    than K.MIN_INTERCO_PAIRS pairs of neighboring crossovers). interference: 'yes', 'not shown', 'not estimated'
    (median interval above K.MAX_INTERFERENCE_GAP_CM, which reason then says) or, with null_draws = 0,
    'not tested'. The genetic scale uses the map's window and a track's own exposure (track_exposure) when given,
    else its share of the summed exposure, else (no exposure) every chain observing the whole chromosome."""
    key = meta.design if meta.design in ("pool", "genomes") else meta.cross
    if key in NOT_ESTIMATED:
        return _frame([_row("all", METHOD["none"], NOT_ESTIMATED[key])])
    chroms = [str(c) for c in chrom_sizes]
    xo = xo[xo["chrom"].astype(str).isin(set(chroms))]
    superposed = meta.cross == "f2"
    m = float(meta.meioses_per_unit or 2.0) if superposed else 1.0
    track_exposure = track_exposure or {}
    if window is None and exposure is not None:
        window = landscape.resolve_window(xo, exposure, None)
    groups = _groups(xo, chroms, meta.cross, set(map(str, meta.extra.get("tracks") or [])))
    rows = []
    for track, members in groups.items():
        own = track_exposure.get(track)
        n_here = {c: sum(1 for g in groups.values() if c in g) for c in members}

        def source(c, own=own, n_here=n_here):
            if own is not None and c in own.chrom_sizes:
                return own, 1.0
            if exposure is not None and c in exposure.chrom_sizes:
                return exposure, 1.0 / n_here[c]
            return None, 1.0

        chains, used = _chains(xo, meta, chrom_sizes, members, m, source, window)
        n_pairs = sum(max(len(x) - 1, 0) for ch in chains for x in ch["pos"])
        if n_pairs < K.MIN_INTERCO_PAIRS:
            rows.append(_row(track, METHOD["none"],
                             f"Only {n_pairs} pairs of neighboring crossovers on the same chromatid were seen, and "
                             f"at least {K.MIN_INTERCO_PAIRS} are needed to tell interference from none.",
                             used, n_pairs))
            continue
        widths = np.concatenate([ch["widths"] for ch in chains])
        widths = widths[np.isfinite(widths) & (widths >= 0)]
        f2 = None
        if superposed:
            f2 = _F2(chains)
            nu = f2.nu
            lo, hi = f2.interval()
            r = _row(track, METHOD["f2"], "", used, n_pairs, nu, lo, hi)
        else:
            nu, lo, hi = _fit_gamma(chains)
            r = _row(track, METHOD["gamma"], "", used, n_pairs, nu, lo, hi)
        r["median_interval_cM"] = 100 * float(np.median(widths)) if widths.size else np.nan
        if null_draws > 0:
            est = _null(chains, widths, int(null_draws), superposed, f2)
            a = (1 - K.CONFIDENCE) / 2
            q_lo, q_med, q_hi = np.quantile(est, [a, 0.5, 1 - a])
            call = "yes" if lo > q_hi else "not shown"
            if not round(r["median_interval_cM"], 1) <= K.MAX_INTERFERENCE_GAP_CM:
                call = "not estimated"                  # beyond the resolution at which the call was calibrated
                r["reason"] = sparse_reason(r["median_interval_cM"])
            r.update(nu_no_interference=float(q_med), nu_no_interference_lo=float(q_lo),
                     nu_no_interference_hi=float(q_hi), interference=call)
        else:
            r["interference"] = "not tested"
        rows.append(r)
        if not superposed:
            rows.extend(_coincidence(chains, track))
    if not rows:
        rows.append(_row("all", METHOD["none"], "No crossover passed the filters."))
    return _frame(rows)
