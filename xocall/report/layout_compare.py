"""Overview figure of several runs on one genome (`xocall report outA outB ...`): do they recombine in the same
places?

Panels, each left out when its data are absent:
  every shared chromosome to scale: per run its crossovers as ticks and its landscape relative to its own
    chromosome mean (1x) with interval, hot and cold regions, one hue per run;
  every window of the reference run against the same window of each other run, with the rank correlation and
    a null that turns each run's windows along its chromosomes (every offset, as on a ring);
  the share of each run's crossovers in the reference run's hottest windows, against the same null;
  how finely each run places its crossovers.
Rates of different designs have different units (crossovers per Mb of compared sequence over unknown
generations; cM/Mb per meiosis or per molecule), so no rate is merged or drawn on a shared axis: every run is
drawn relative to its own chromosome mean, the quantity runs of any design share. Windows are the same for every
run: the widest of the runs' own windows.
"""
import datetime
import os

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy import stats

from ..biology import landscape as L
from ..pool import windows
from . import figure as F

MAX_RUNS = 6
# the six Okabe-Ito hues besides black stay distinguishable for color-blind readers; more runs would share one
RUN_COLORS = (F.BLUE, F.VERMILLION, F.GREEN, F.PURPLE, F.ORANGE, F.SKY)
# one hue per run, in the order the runs are given
N_DRAWS = 1000
# bootstrap and rotation replicates: a 95% range from 1,000 draws is placed to within about one percentile
SEED = 20261216
# replicates are drawn from this seed, so a redraw gives the same numbers
MIN_WINDOWS = 10
# fewer windows in common leave the rank correlation's 95% interval spanning most of -1 to 1: no comparison
BLOCK = {"name": 2.4, "tick": 1.8, "bars": 1.2, "gap": 1.0, "space": 2.2, "scale": 3.4}
# heights (mm) of a shelf's parts: one 7-pt line for the chromosome name; per run a tick row, its landscape
# strip, a row for hot and cold bars one stroke high and a gap to the next run; space between shelves; a row
# for the scale bar beneath a lone shelf
STRIP_MM = {2: 6.0, 4: 4.5, 6: 3.5}
# landscape strip height by the most runs it serves: tall enough to read a fourfold change, thinner as runs are
# added so six runs still fit on a shelf
BOTTOM_MM = 30.0
# height of the bottom row of panels: a square scatter of relative rates and two curves at the 180-mm width
AXIS_ROOM_MM = 13.0
# from a lower panel's letter to its axes: a 7-pt axis label and 6-pt tick labels of up to three digits
PANEL_GAP_MM = 12.0
# from one lower panel's axes to the next panel's letter: the x tick label at the axes corner and a clear gap
LABEL_BOTH_MM = 5.2
# a strip at least this tall holds both its scale labels (0 and the top, two 6-pt lines); a thinner one names
# only its top, its foot being 0


# ---------------------------------------------------------------- runs and chromosomes

def run_names(runs: list[dict]) -> list[str]:
    """Each run's folder name; runs whose folder names are alike also carry their parent folder's name."""
    names = [r["label"] for r in runs]
    out = []
    for r, n in zip(runs, names):
        if names.count(n) > 1:
            n = f"{os.path.basename(os.path.dirname(os.path.abspath(r['outdir'])))}/{n}"
        out.append(n)
    return out


def shared_chromosomes(runs: list[dict]) -> tuple[dict, list[int], list[int], list[str]]:
    """Chromosomes of the first run that every other run has under the same name and with the same length (in
    the first run's order); runs that share none of them with the first are set aside. Returns (sizes, kept run
    indices, set-aside run indices, chromosomes of the first run left out)."""
    first = {str(c): int(n) for c, n in runs[0]["meta"].chrom_sizes.items()}
    kept, aside = [0], []
    for i, r in enumerate(runs[1:], 1):
        own = {str(c): int(n) for c, n in r["meta"].chrom_sizes.items()}
        (kept if any(own.get(c) == n for c, n in first.items()) else aside).append(i)
    sizes = {}
    for c, n in first.items():
        if all({str(k): int(v) for k, v in runs[i]["meta"].chrom_sizes.items()}.get(c) == n for i in kept):
            sizes[c] = n
    return sizes, kept, aside, [c for c in first if c not in sizes]


def relative_landscape(run: dict, window: int) -> pd.DataFrame:
    """The run's landscape at `window` (as its own report computes it) with each window's rate relative to its
    chromosome's mean over evaluable windows: rel, rel_lo, rel_hi (95% interval), mean_rate (the chromosome mean
    in the run's own unit); NaN where a window is not evaluable or the chromosome has no crossover."""
    meta = run["meta"]
    bg = float((meta.extra or {}).get("control_fp_per_Mb") or 0.0) if meta.design == "pool" else 0.0
    if meta.design == "pool":
        land, _ = windows.compute(run, int(window), bg)
    else:
        land = L.compute(run["crossovers"], run["exposure"], meta, int(window), background=bg)
    scale = L.rate_scale(meta)
    out = []
    for c, g in land.groupby(land["chrom"].astype(str), sort=False):
        g = g.copy()
        ev = g["evaluable"].to_numpy(bool)
        cnt, exp = g["count"].to_numpy(float), g["exposure"].to_numpy(float)
        tot = float(exp[ev].sum())
        mean = scale * float(cnt[ev].sum()) / (tot / 1e6) if tot > 0 else 0.0
        g["mean_rate"] = mean
        for k, col in (("rel", "rate"), ("rel_lo", "rate_lo"), ("rel_hi", "rate_hi")):
            g[k] = np.where(ev & (mean > 0), g[col].to_numpy(float) / mean if mean > 0 else np.nan, np.nan)
        out.append(g)
    return pd.concat(out, ignore_index=True) if out else land.assign(mean_rate=[], rel=[], rel_lo=[], rel_hi=[])


def _n_pass(run: dict, sizes: dict) -> int:
    xo = run["crossovers"]
    return int(((xo["filter"].astype(str) == "PASS") & xo["chrom"].astype(str).isin(sizes)).sum())


def _same_samples(a: dict, b: dict) -> bool:
    """Two runs of one design on the same data: the same sample (unit) names and a data input in common (the
    reference, the first input, not counted)."""
    if a["meta"].design != b["meta"].design:
        return False
    ua = set(a["crossovers"]["unit"].astype(str))
    ub = set(b["crossovers"]["unit"].astype(str))
    ia, ib = set(map(str, a["meta"].inputs[1:])), set(map(str, b["meta"].inputs[1:]))
    return bool(ua) and ua == ub and bool(ia & ib)


# ---------------------------------------------------------------- agreement

def rotations(lengths, rng) -> np.ndarray:
    """Indices that turn each chromosome's run of windows by a random offset (0 included, so each of the
    group's rotations is as likely as any other): the order of windows along each chromosome is kept, only their
    place relative to the other run changes."""
    out, start = [], 0
    for n in lengths:
        s = int(rng.integers(0, n)) if n > 1 else 0
        out.append((np.arange(n) + s) % n + start)
        start += n
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def n_rotations(lengths) -> int:
    """Distinct ways to turn every chromosome's windows (the product of the windows per chromosome, the
    unturned one included), capped at 10^9."""
    k = 1
    for n in lengths:
        k = min(k * max(1, int(n)), 10 ** 9)
    return k


def rotation_draws(lengths, rng, n_draws: int = N_DRAWS) -> tuple[np.ndarray, bool]:
    """Rows of window indices, each a rotation of every chromosome: all of them, the unturned one included, when
    there are at most n_draws (exact: True); else n_draws drawn at random."""
    k = n_rotations(lengths)
    if k <= n_draws:
        rows = np.array(np.meshgrid(*[np.arange(n) for n in lengths], indexing="ij")).reshape(len(lengths), -1).T
        exact = True
    else:
        rows = np.column_stack([rng.integers(0, n, size=n_draws) for n in lengths])
        exact = False
    out, start = [], 0
    for c, n in enumerate(lengths):
        out.append((np.arange(n)[None, :] + rows[:, c:c + 1]) % n + start)
        start += n
    return np.concatenate(out, axis=1), exact


def _rho(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(stats.rankdata(x), stats.rankdata(y))[0, 1])


def _rows_rho(rx: np.ndarray, ry: np.ndarray) -> np.ndarray:
    """Pearson correlation of each row of rx with the same row of ry (ranks in, so Spearman's rho)."""
    a = rx - rx.mean(axis=1, keepdims=True)
    b = ry - ry.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(axis=1) / den, np.nan)


def _blocks(lengths, n_block: int) -> list[np.ndarray]:
    """Every run of n_block consecutive windows of one chromosome, read around the chromosome as a circle, so
    each window is in as many blocks as any other (the windows at chromosome ends, often the hottest, are not
    drawn less often); a chromosome with fewer windows is one block."""
    out, start = [], 0
    for n in lengths:
        if n >= n_block:
            out += [start + (i + np.arange(n_block)) % n for i in range(n)]
        elif n:
            out.append(np.arange(start, start + n))
        start += n
    return out


def _lag_correlation(r: np.ndarray, lengths, k: int) -> tuple[float, int]:
    """Correlation of the values k windows apart on the same chromosome (pooled over chromosomes) and the
    number of such pairs."""
    a, b, start = [], [], 0
    for n in lengths:
        if n > k:
            a.append(r[start:start + n - k])
            b.append(r[start + k:start + n])
        start += n
    if not a:
        return np.nan, 0
    a, b = np.concatenate(a), np.concatenate(b)
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan, int(a.size)
    return float(np.corrcoef(a, b)[0, 1]), int(a.size)


def block_length(x: np.ndarray, y: np.ndarray, lengths) -> int:
    """Windows per bootstrap block: n^(1/3) (the usual rate for a block bootstrap), or more when the rates are
    correlated along the chromosomes: the first lag at which neither run's ranks are correlated with their own
    any more, judged by the 95% band of uncorrelated values (1.96 / sqrt(pairs at that lag), Bartlett), so a
    block holds the windows that move together."""
    n = int(x.size)
    base = max(1, int(round(n ** (1 / 3))))
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    k = 1
    while k < max(lengths, default=0):
        rs = [_lag_correlation(r, lengths, k) for r in (rx, ry)]
        pairs = min(m for _, m in rs)
        if pairs < 3 or all(not np.isfinite(c) or c < 1.96 / np.sqrt(pairs) for c, _ in rs):
            break
        k += 1
    return max(base, k)


def _block_rows(blocks: list[np.ndarray], n: int, m: int, rng) -> np.ndarray:
    """m bootstrap rows of n windows each: blocks drawn at random and joined until the row holds n windows
    (short blocks of short chromosomes only take more draws), then cut to n."""
    flat = np.concatenate(blocks)
    blen = np.array([b.size for b in blocks])
    bstart = np.r_[0, np.cumsum(blen)[:-1]]
    step = int(np.ceil(n / blen.mean())) + 1
    out = np.empty((m, n), dtype=np.int64)
    for r in range(m):
        ids = rng.integers(0, blen.size, size=step)
        while blen[ids].sum() < n:
            ids = np.r_[ids, rng.integers(0, blen.size, size=step)]
        ln = blen[ids]
        first = np.r_[0, np.cumsum(ln)[:-1]]
        out[r] = flat[np.repeat(bstart[ids] - first, ln) + np.arange(ln.sum())][:n]
    return out


CHUNK = 200
# replicates handled at once: a matrix of 200 x windows stays small for any genome


def agreement(x: np.ndarray, y: np.ndarray, lengths, rng) -> dict:
    """Rank correlation (rho) of two runs' relative rates over the same windows (chromosome by chromosome, in
    order; lengths: windows per chromosome); its 95% interval from a circular block bootstrap (blocks of
    block_length() windows inside chromosomes, so neighboring windows stay together); its null: the same
    correlation after turning each chromosome's windows of y by an offset (rotation_test()). rho is NaN when
    either run is flat."""
    n = int(x.size)
    rho = _rho(x, y)
    n_block = block_length(x, y, lengths)
    blocks = _blocks(lengths, n_block)
    boot = []
    for k in range(0, N_DRAWS, CHUNK):
        pick = _block_rows(blocks, n, min(CHUNK, N_DRAWS - k), rng)
        boot.append(_rows_rho(stats.rankdata(x[pick], axis=1), stats.rankdata(y[pick], axis=1)))
    boot = np.concatenate(boot)
    a = (1 - F.CONF) / 2
    ok = np.isfinite(boot)
    lo, hi = np.quantile(boot[ok], [a, 1 - a]) if ok.any() else (np.nan, np.nan)
    return dict(rho=rho, lo=float(lo), hi=float(hi), **rotation_test(x, y, lengths, rng), n=n, block=n_block)


def rotation_test(x: np.ndarray, y: np.ndarray, lengths, rng) -> dict:
    """The rank correlation of x with y after turning each chromosome's windows of y by an offset: every
    rotation when there are at most N_DRAWS, else N_DRAWS random ones; its 95% range (null_lo, null_hi) and the
    one-sided p-values of the observed one, p_up (as high or higher) and p_down (as low or lower), as (1 +
    rotations as far) / (1 + rotations) with the unturned order counted once; NaN when either is flat.
    Exact when the windows of a chromosome are exchangeable. Rates correlated along a chromosome are not: a turned
    chromosome is cut once where its two ends meet, which the unturned order is not, so the null is a little
    narrower and the test a little liberal. Measured on unrelated runs (4,000 pairs each, Monte Carlo error 0.25
    points): independent rates on 5 chromosomes of 20 windows, 2.8% called together and 2.9% opposite at a
    level of 2.5%; Poisson counts of mean 2 (ties), 2.6% and 2.6%; rates following an AR(1) of 0.8 on 3
    chromosomes of 30 windows, 2.7% and 2.6% (2.8% together over 6,000 pairs with an earlier set)."""
    rho = _rho(x, y)
    n = int(x.size)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    idx, exact = rotation_draws(lengths, rng)
    null = np.concatenate([_rows_rho(np.broadcast_to(rx, (len(idx[k:k + CHUNK]), n)), ry[idx[k:k + CHUNK]])
                           for k in range(0, len(idx), CHUNK)]) if len(idx) else np.zeros(0)
    a = (1 - F.CONF) / 2
    nlo, nhi = np.quantile(null, [a, 1 - a]) if null.size and np.isfinite(null).all() else (np.nan, np.nan)
    p_up = p_down = np.nan
    if np.isfinite(rho) and null.size:
        tol = 1e-12 * max(1.0, abs(rho))
        up, down = int((null >= rho - tol).sum()), int((null <= rho + tol).sum())
        if exact:          # the unturned order is one of the rows: it counts itself once
            p_up, p_down = up / null.size, down / null.size
        else:
            p_up, p_down = (1 + up) / (1 + null.size), (1 + down) / (1 + null.size)
    return dict(null_lo=float(nlo), null_hi=float(nhi), p_up=float(p_up), p_down=float(p_down),
                rotations=n_rotations(lengths))


WEAK, STRONG = 0.3, 0.6
# words for the size of a rank correlation: weak below 0.3, moderate up to 0.6, strong above (a heuristic, as
# Cohen's conventions for r; the number is always given beside the word)
ALPHA = 0.025
# one-sided level of each verdict (alike, or high where the other is low): unrelated runs are called alike at most
# one time in forty
MIN_ROTATIONS = 40
# fewer distinct rotations than this cannot give a p-value of 1/40 (= ALPHA): no verdict is given


def strength(rho: float) -> str:
    r = abs(float(rho))
    return "weak" if r < WEAK else "moderate" if r <= STRONG else "strong"


def verdict(a: dict) -> tuple[str, str]:
    """(kind, strength word) of one comparison: flat (one run's rate is the same in every window), too_few
    (fewer than MIN_ROTATIONS rotations, or a 95% interval that holds both no and strong agreement: the windows
    cannot tell), together (rotation p-value of a higher rho at most ALPHA), opposite (of a lower rho), none."""
    rho = a["rho"]
    if not np.isfinite(rho):
        return "flat", ""
    lo, hi = a.get("lo", np.nan), a.get("hi", np.nan)
    wide = np.isfinite(lo) and np.isfinite(hi) and lo <= 0 <= hi and (hi > STRONG or lo < -STRONG)
    if a["rotations"] < MIN_ROTATIONS or wide:
        return "too_few", strength(rho)
    if a["p_up"] <= ALPHA and rho > 0:
        return "together", strength(rho)
    if a["p_down"] <= ALPHA and rho < 0:
        return "opposite", strength(rho)
    return "none", strength(rho)


def concentration(order_rel: np.ndarray, length: np.ndarray, count: np.ndarray, lengths, rng, grid: np.ndarray):
    """Windows ordered from the reference run's highest relative rate to its lowest: the share of a run's
    crossovers against the share of sequence (on grid), and the same after turning each chromosome's windows of
    the run (the rotations of agreement()): 95% range per grid point."""
    o = np.lexsort((np.arange(order_rel.size), -order_rel))
    xs = np.r_[0, np.cumsum(length[o])] / length.sum()
    t = count.sum()
    if t <= 0:
        nan = np.full(grid.size, np.nan)
        return nan, nan, nan
    obs = np.interp(grid, xs, np.r_[0, np.cumsum(count[o])] / t)
    # linear interpolation of every rotated curve at the grid points at once: the same xs for all
    j = np.clip(np.searchsorted(xs, grid, side="right") - 1, 0, xs.size - 2)
    f = np.where(xs[j + 1] > xs[j], (grid - xs[j]) / np.where(xs[j + 1] > xs[j], xs[j + 1] - xs[j], 1.0), 0.0)
    idx, _ = rotation_draws(lengths, rng)
    curves = []
    for k in range(0, len(idx), CHUNK):
        cum = np.concatenate([np.zeros((len(idx[k:k + CHUNK]), 1)), np.cumsum(count[idx[k:k + CHUNK]][:, o], axis=1)],
                             axis=1) / t
        curves.append(cum[:, j] + f * (cum[:, j + 1] - cum[:, j]))
    null = np.concatenate(curves)
    a = (1 - F.CONF) / 2
    return obs, np.quantile(null, a, axis=0), np.quantile(null, 1 - a, axis=0)


# ---------------------------------------------------------------- build

def build(runs: list[dict]) -> F.Drawing:
    names_all = run_names(runs)
    sizes, kept, aside, left_out = shared_chromosomes(runs)
    if not sizes or len(kept) < 2:
        raise F.NotDrawnYet("the runs share no chromosome of the same name and length, so no comparison figure is "
                            "drawn; each run keeps its own overview figure")
    drawn = kept[:MAX_RUNS]
    not_drawn = kept[MAX_RUNS:]
    R = [runs[i] for i in drawn]
    names = [names_all[i] for i in drawn]
    colors = RUN_COLORS[:len(R)]
    nums = F.Numbers()
    with_xo = [r for r in R if _n_pass(r, sizes)] or R        # a run without crossovers has no window of its own
    window = int(max(int(r.get("window") or 0) for r in with_xo)) or None
    if window is None:
        raise F.NotDrawnYet("the runs have no landscape window yet, so no comparison figure is drawn")
    nums.add("window", window, F.length(window), "work/report.json",
             "the widest of the landscape windows of the runs with crossovers")
    nums.add("n_runs", len(R), F.count(len(R)), "command line", "runs drawn")
    nums.add("n_chroms", len(sizes), F.count(len(sizes)), "run.json", "chromosomes shared by every run drawn")
    nums.add("conf", F.CONF, F.share(F.CONF), "layout_compare.CONF", "level of every interval and null range")
    nums.add("mean_line", 1.0, "1×", "definition", "each run's chromosome mean, the unit of the relative rates")
    nums.add("weak", WEAK, f"{WEAK:g}", "layout_compare.WEAK", "a rank correlation below this is called weak")
    nums.add("strong", STRONG, f"{STRONG:g}", "layout_compare.STRONG", "a rank correlation above this is called strong")
    nums.add("alpha", ALPHA, f"{ALPHA:g}", "layout_compare.ALPHA", "one-sided level of each verdict")
    nums.add("min_rotations", MIN_ROTATIONS, f"{MIN_ROTATIONS}", "layout_compare.MIN_ROTATIONS",
             "fewest ways to turn the windows that allow a verdict")
    rels = []
    for i, r in enumerate(R, 1):
        rel = relative_landscape(r, window)
        rel = rel[rel["chrom"].astype(str).isin(sizes)].copy()
        rank = rel["chrom"].astype(str).map({c: k for k, c in enumerate(sizes)}).to_numpy()
        rels.append(rel.iloc[np.lexsort((rel["start"].to_numpy(), rank))].reset_index(drop=True))   # shared order
        xo = r["crossovers"]
        p = xo[(xo["filter"].astype(str) == "PASS") & xo["chrom"].astype(str).isin(sizes)]
        nums.add(f"n_pass_{i}", len(p), F.count(len(p)), "crossovers.tsv", f"PASS crossovers of {names[i - 1]} on the "
                 "shared chromosomes")
        ev = rel["evaluable"].to_numpy(bool)
        tot = float(rel["exposure"].to_numpy(float)[ev].sum())
        mean = L.rate_scale(r["meta"]) * float(rel["count"].to_numpy(float)[ev].sum()) / (tot / 1e6) if tot else 0.0
        hap = (r["meta"].extra or {}).get("haplotypes") or []
        if r["meta"].design == "genomes" and hap:
            nums.add(f"n_genomes_{i}", len(hap), F.count(len(hap)), "run.json", f"genomes compared in {names[i - 1]}")
        if r["meta"].design == "family":
            nums.add(f"n_units_{i}", int(r["meta"].n_units), F.count(int(r["meta"].n_units)), "run.json",
                     f"offspring of {names[i - 1]}")
        nums.add(f"mean_rate_{i}", mean, F.sig(mean, 2), "landscape (common window)",
                 f"mean rate of {names[i - 1]} over the shared chromosomes, in its own unit ({r['meta'].rate_unit})")
    has = [nums.get(f"n_pass_{i}") > 0 for i in range(1, len(R) + 1)]
    ref = next((i for i, h in enumerate(has) if h), None)
    comp = _compare(R, names, rels, has, ref, nums)

    # layout
    page = F.Page()
    letters = iter("ABCDEFG")
    legend = []
    small = []
    if comp["pairs"]:
        small += ["scatter", "share"]
    elif comp.get("loose"):
        small.append("scatter")
    if any(has):
        small.append("widths")
    h_small = (F.GAP_MM + 4.0 + BOTTOM_MM + 9.0) if small else 0.0
    # a draft: panel A draws the longest shared sequences (as each run's own figure); B to D use every window
    shown = F.gallery_sequences(sizes, page.data_width)
    if len(shown) < len(sizes):
        nums.add("seq_drawn", len(shown), F.count(len(shown)), "run.json", "shared sequences drawn in A (the longest)")
        nums.add("seq_all", len(sizes), F.count(len(sizes)), "run.json", "sequences every run shares")
        nums.add("bp_drawn", sum(shown.values()), F.length(sum(shown.values())), "run.json",
                 "length of the shared sequences drawn")
        nums.add("bp_all", sum(sizes.values()), F.length(sum(sizes.values())), "run.json",
                 "length of the shared sequences")
    plan = _plan(shown, len(R), F.MAX_HEIGHT_MM - 2.0 - h_small)
    a_letter = next(letters)
    page.letter(a_letter, 0.0)
    for k in range(len(plan["rows"])):
        page.box(f"shelf{k}", page.left, 0.5 + k * plan["shelf_mm"], page.data_width,
                 plan["shelf_mm"] - BLOCK["space"] + (BLOCK["scale"] if len(plan["rows"]) == 1 else 0.0))
    y = 0.5 + plan["height"]
    small_letters = {}
    if small:
        y += F.GAP_MM
        right = page.width - F.RIGHT_MM - 3.0           # room for the last tick label of a log axis
        square = [n for n in small if n != "widths"]
        w_last = right - len(small) * AXIS_ROOM_MM - len(square) * BOTTOM_MM - (len(small) - 1) * PANEL_GAP_MM
        x = 0.0
        for name in small:
            # the curves of widths take the rest of the row when fewer panels share it
            w = BOTTOM_MM if name != "widths" else (min(w_last, 2 * BOTTOM_MM) if len(small) == 3 else w_last)
            small_letters[name] = next(letters)
            page.letter(small_letters[name], y, x=x)
            page.box(name, x + AXIS_ROOM_MM, y + 2.0, w, BOTTOM_MM)
            x += AXIS_ROOM_MM + w + PANEL_GAP_MM
        y += 2.0 + BOTTOM_MM + 9.0
    page.end = y
    page.figure()

    # draw
    ymax = _shelves(page, plan, shown, R, names, colors,
                    [rel[rel["chrom"].astype(str).isin(shown)] for rel in rels], nums)
    legend.append((a_letter, _legend_a(R, names, nums, left_out, ymax)))
    if "scatter" in small:
        _scatter(page.axes("scatter"), comp, names, colors, nums)
        legend.append((small_letters["scatter"], _legend_scatter(comp, names, nums)))
    if "share" in small:
        _share(page.axes("share"), comp, names, colors, nums)
        legend.append((small_letters["share"], _legend_share(comp, names, nums)))
    if "widths" in small:
        _widths(page.axes("widths"), R, names, colors, sizes, has, nums)
        legend.append((small_letters["widths"], _legend_widths(R, names, has, nums)))
    notes = _notes(runs, names_all, R, names, has, aside, not_drawn)
    return F.Drawing(page=page, headline=_headline(comp, names, has, nums), panels=legend, numbers=nums,
                     notes=notes, provenance=_provenance(R, names, nums))


def _compare(R, names, rels, has, ref, nums) -> dict:
    """Windows evaluable in every compared run (on chromosomes where each has crossovers), the reference run's
    relative rates against each other run's, and the concentration curves."""
    comp = {"pairs": [], "ref": ref}
    if ref is None:
        return comp
    others = [i for i, h in enumerate(has) if h and i != ref]
    if not others:
        return comp
    use = [ref] + others
    base = rels[ref][["chrom", "start", "end"]].reset_index(drop=True)
    keys = pd.MultiIndex.from_arrays([base["chrom"].astype(str), base["start"].astype(np.int64)])
    # every run's windows by place (chromosome, start), in the reference run's order: runs may list the
    # chromosomes in another order or hold others besides
    vals = {i: rels[i].set_index([rels[i]["chrom"].astype(str), rels[i]["start"].astype(np.int64)])
            .reindex(keys).reset_index(drop=True) for i in use}
    ok = np.ones(len(base), bool)
    for i in use:
        ok &= np.isfinite(vals[i]["rel"].to_numpy(float))
    chrom = base["chrom"].astype(str).to_numpy()[ok]
    lengths = [int(n) for n in pd.Series(chrom).value_counts(sort=False).reindex(pd.unique(chrom)).to_numpy()]
    comp.update(lengths=lengths, n_windows=int(ok.sum()))
    nums.add("n_windows", int(ok.sum()), F.count(int(ok.sum())), "landscape (common window)",
             "windows evaluable in every compared run, on chromosomes where each has crossovers")
    if ok.sum() < MIN_WINDOWS:
        comp["too_few"] = True
        if ok.sum() >= 2:
            # too few for a correlation, but the windows are drawn against each other, untested
            comp.update(x=vals[ref]["rel"].to_numpy(float)[ok], x_lo=vals[ref]["rel_lo"].to_numpy(float)[ok],
                        x_hi=vals[ref]["rel_hi"].to_numpy(float)[ok])
            comp["loose"] = [dict(i=i, y=vals[i]["rel"].to_numpy(float)[ok],
                                  y_lo=vals[i]["rel_lo"].to_numpy(float)[ok],
                                  y_hi=vals[i]["rel_hi"].to_numpy(float)[ok]) for i in others]
        return comp
    rng = np.random.default_rng(SEED)
    x = vals[ref]["rel"].to_numpy(float)[ok]
    length = (base["end"] - base["start"]).to_numpy(float)[ok]
    grid = np.linspace(0, 1, 201)
    comp.update(x=x, x_lo=vals[ref]["rel_lo"].to_numpy(float)[ok], x_hi=vals[ref]["rel_hi"].to_numpy(float)[ok],
                grid=grid)
    own, _, _ = concentration(x, length, vals[ref]["count"].to_numpy(float)[ok], lengths, rng, grid)
    comp["own"] = own
    x50 = float(np.interp(0.5, own, grid))
    comp["x50"] = x50
    nums.add("x50", x50, F.share(x50), "landscape (common window)",
             f"share of the compared sequence (windows from {names[ref]}'s highest relative rate down) holding half "
             f"of {names[ref]}'s crossovers")
    for i in others:
        k = i + 1
        y = vals[i]["rel"].to_numpy(float)[ok]
        a = agreement(x, y, lengths, rng)
        kind, word = verdict(a)
        if kind != "flat":
            p_side = a["p_down"] if a["rho"] < 0 else a["p_up"]
            every = a["rotations"] <= N_DRAWS
            nums.add(f"p_{k}", p_side, F.sig(p_side, 2), "landscape (common window)",
                     "one-sided rotation p-value: (1 + rotations giving a correlation as far from 0) / "
                     "(1 + rotations), " + (f"every one of the {F.count(a['rotations'])} rotations" if every else
                        f"{F.count(N_DRAWS)} random rotations"))
            nums.add(f"rotations_{k}", a["rotations"], F.count(a["rotations"]), "landscape (common window)",
                     "distinct ways to turn every chromosome's windows (product of the windows per chromosome)")
            turned = (f"95% range of the correlation after turning each chromosome's windows by an offset "
                      f"({'every rotation' if every else f'{N_DRAWS} random rotations'})")
            for key in ("rho", "lo", "hi", "null_lo", "null_hi"):
                name = key if key != "lo" and key != "hi" else f"rho_{key}"
                nums.add(f"{name}_{k}", a[key], F.sig(a[key], 2), "landscape (common window)",
                         {"rho": f"rank correlation of window rates, {names[ref]} against {names[i]}",
                          "lo": "95% circular block bootstrap interval (blocks of n^(1/3) windows inside chromosomes)",
                          "hi": "95% circular block bootstrap interval (blocks of n^(1/3) windows inside chromosomes)",
                          "null_lo": turned, "null_hi": turned}[key])
        obs, nlo, nhi = concentration(x, length, vals[i]["count"].to_numpy(float)[ok], lengths, rng, grid)
        sh, slo, shi = (float(np.interp(x50, grid, v)) for v in (obs, nlo, nhi))
        nums.add(f"share_{k}", sh, F.share(sh), "landscape (common window)",
                 f"share of {names[i]}'s crossovers in the windows holding half of {names[ref]}'s")
        nums.add(f"share_null_lo_{k}", slo, F.share(slo), "landscape (common window)", "95% range, windows turned")
        nums.add(f"share_null_hi_{k}", shi, F.share(shi), "landscape (common window)", "95% range, windows turned")
        comp["pairs"].append(dict(i=i, same_samples=_same_samples(R[ref], R[i]), y=y,
                                  y_lo=vals[i]["rel_lo"].to_numpy(float)[ok],
                                  y_hi=vals[i]["rel_hi"].to_numpy(float)[ok], curve=obs, null_lo=nlo, null_hi=nhi,
                                  verdict=kind, word=word, **{f"a_{k_}": v for k_, v in a.items()}))
    return comp


def _plan(sizes: dict, n_runs: int, budget: float) -> dict:
    strip = next(v for k, v in sorted(STRIP_MM.items()) if n_runs <= k)
    block = BLOCK["tick"] + strip + BLOCK["bars"] + BLOCK["gap"]
    shelf_mm = BLOCK["name"] + n_runs * block + BLOCK["space"]
    max_sh = max(1, int((budget + BLOCK["space"]) // shelf_mm))
    shelf_len, gap, rows = F.shelves(sizes, max_sh)
    extra = BLOCK["scale"] if len(rows) == 1 else 0.0
    return dict(strip=strip, block=block, shelf_mm=shelf_mm, shelf_len=shelf_len, gap=gap, rows=rows,
                height=len(rows) * shelf_mm - BLOCK["space"] + extra)


# ---------------------------------------------------------------- panel A: the chromosomes

def _ymax(rels) -> float:
    rate = np.concatenate([r["rel"].to_numpy(float) for r in rels]) if rels else np.zeros(0)
    hi = np.concatenate([r["rel_hi"].to_numpy(float) for r in rels]) if rels else np.zeros(0)
    top = float(np.nanmax(rate)) if np.isfinite(rate).any() else 1.0
    top_hi = float(np.nanmax(hi)) if np.isfinite(hi).any() else top
    return F.nice_ceiling(max(min(top_hi, F.BAND_CAP * top), top, 1.0))


def _shelves(page, plan, sizes, R, names, colors, rels, nums) -> float:
    ymax = _ymax(rels)
    nums.add("rel_scale", ymax, f"{ymax:g}", "landscape (common window)",
             f"top of the relative scale: the highest rel_hi, at most {F.BAND_CAP:g} times the highest relative "
             "rate, rounded up")
    n_cut = sum(int((r["rel_hi"].to_numpy(float) > ymax * (1 + 1e-9)).sum()) for r in rels)
    nums.add("rel_cut", n_cut, F.count(n_cut), "landscape (common window)",
             "windows whose 95% interval reaches above the scale (marked by a caret)")
    shelf_len, strip = plan["shelf_len"], plan["strip"]
    bar = F.nice_floor(F.SCALE_MAX_MM * shelf_len / page.data_width)
    nums.add("scale_bar", bar, F.length(bar), "run.json", "scale bar of the chromosomes")
    regions = [(r.get("hot"), r.get("cold")) for r in R]
    any_regions = any((h is not None and len(h)) or (c is not None and len(c)) for h, c in regions)
    for k, placed in enumerate(plan["rows"]):
        ax = page.axes(f"shelf{k}")
        _, _, w_mm, h_mm = page.boxes[f"shelf{k}"]
        ax.axis("off")
        ticks = [[] for _ in R]
        for chrom, off in placed:
            size = sizes[chrom]
            ax.text(off, BLOCK["name"] * 0.85, chrom, ha="left", va="bottom", fontsize=F.FONT_PT)
            for j, (r, rel) in enumerate(zip(R, rels)):
                y0 = BLOCK["name"] + j * plan["block"]
                xo = r["crossovers"]
                p = xo[(xo["filter"].astype(str) == "PASS") & (xo["chrom"].astype(str) == chrom)]
                ticks[j].append(p["mid"].to_numpy(float) + off)
                ax.plot([off, off + size], [y0 + BLOCK["tick"] - 0.1] * 2, color=F.GRAY, lw=F.THIN_PT)
                _strip(ax, rel[rel["chrom"].astype(str) == chrom], off, size, y0 + BLOCK["tick"], strip, ymax,
                       colors[j])
                if k == 0 and chrom == placed[0][0] and not _n_pass(r, sizes):
                    ax.text(off, y0 + BLOCK["tick"] + strip / 2, "no crossovers", ha="left", va="center",
                            fontsize=F.TICK_PT, color=F.GRAY)
                yb = y0 + BLOCK["tick"] + strip + 0.2
                for df, filled in ((regions[j][0], True), (regions[j][1], False)):
                    if df is None or df.empty:
                        continue
                    g = df[df["chrom"].astype(str) == chrom]
                    for s, e in zip(g["start"], g["end"]):
                        ax.add_patch(Rectangle((s + off, yb), e - s, 0.8, facecolor=colors[j] if filled else "white",
                                               edgecolor=colors[j], lw=F.THIN_PT))
        for j in range(len(R)):
            y0 = BLOCK["name"] + j * plan["block"]
            xs = np.concatenate(ticks[j]) if ticks[j] else np.zeros(0)
            if xs.size:
                seg = np.stack([np.column_stack([xs, np.full(xs.size, y0 + 0.2)]),
                                np.column_stack([xs, np.full(xs.size, y0 + BLOCK["tick"] - 0.3)])], axis=1)
                ax.add_collection(LineCollection(seg, colors=colors[j], linewidths=F.THIN_PT,
                                                 rasterized=xs.size > F.RASTER_MIN))
        ax.set_xlim(0, shelf_len)
        ax.set_ylim(h_mm, 0)
        if k == 0:
            _labels(page, ax, plan, names, colors, ymax, any_regions)
        if k == 1 or (k == 0 and len(plan["rows"]) == 1):
            _scale(page, ax, plan, bar, beneath=len(plan["rows"]) == 1, h_mm=h_mm)
    return ymax


def _strip(ax, g: pd.DataFrame, off: float, size: float, y0: float, h: float, ymax: float, color) -> None:
    """Relative rate per window (steps, with its 95% interval) beneath the run's ticks; gray line: 1x, the
    chromosome mean; carets where an interval reaches above the scale."""
    base = y0 + h

    def y(v):
        return base - np.clip(np.asarray(v, float), 0, ymax) / ymax * h

    ax.plot([off, off + size], [base, base], color=F.GRAY, lw=F.THIN_PT)
    g = g.sort_values("start")
    ok = np.isfinite(g["rel"].to_numpy(float))
    if not ok.any():
        return
    ax.plot([off, off + size], [y(1.0)] * 2, color=F.GRAY, lw=0.5, ls=(0, (3, 2)))
    for a, b in F.runs_of(ok):
        s = g.iloc[a:b]
        xs = np.r_[s["start"].to_numpy(float), s["end"].to_numpy(float)[-1]] + off
        lo, hi, r = s["rel_lo"].to_numpy(float), s["rel_hi"].to_numpy(float), s["rel"].to_numpy(float)
        ax.fill_between(xs, np.r_[y(lo), y(lo)[-1]], np.r_[y(hi), y(hi)[-1]], step="post", color=color, alpha=0.25,
                        lw=0)
        ax.stairs(y(r), xs, color=color, lw=0.6, baseline=None)
        cut = hi > ymax * (1 + 1e-9)
        if cut.any():
            mids = (s["start"].to_numpy(float) + s["end"].to_numpy(float))[cut] / 2 + off
            ax.plot(mids, np.full(mids.size, y0 + 0.45), ls="none", marker="^", ms=2.2, mew=0, color=color,
                    clip_on=False)


def _labels(page, ax, plan, names, colors, ymax, any_regions) -> None:
    """Left of the first shelf: per run its name in its hue beside the strip's scale (0 and the top, x mean);
    the key of hot and cold bars once."""
    tr = ax.get_yaxis_transform()
    xs = -0.9 / page.data_width
    top = f"{ymax:g}×"
    room = page.left - 0.9 - 1.8 - F.text_mm(top, F.TICK_PT) - F.EDGE_MM
    # every name at one size: the label size when all fit whole, else the tick size, shortened only past that
    pt = F.FONT_PT if all(F.text_mm(n, F.FONT_PT) <= room for n in names) else F.TICK_PT
    for j, (name, col) in enumerate(zip(names, colors)):
        y_s = BLOCK["name"] + j * plan["block"] + BLOCK["tick"]
        s = plan["strip"]
        ax.plot([xs, xs], [y_s, y_s + s], transform=tr, color=F.INK, lw=F.LINE_PT, clip_on=False)
        marks = ((y_s + s, "0", "bottom"), (y_s, top, "top")) if s >= LABEL_BOTH_MM else ((y_s, top, "top"),)
        for yy, lab, va in marks:
            ax.plot([xs, xs - 0.5 / page.data_width], [yy, yy], transform=tr, color=F.INK, lw=F.LINE_PT,
                    clip_on=False)
            ax.text(xs - 0.8 / page.data_width, yy, lab, transform=tr, ha="right", va=va, fontsize=F.TICK_PT)
        ax.text(xs - (1.8 + F.text_mm(top, F.TICK_PT)) / page.data_width, y_s + s / 2,
                F.fit_name(name, room, pt), transform=tr, ha="right", va="center", fontsize=pt, color=col)
    if any_regions:
        yb = BLOCK["name"] + (len(names) - 1) * plan["block"] + BLOCK["tick"] + plan["strip"] + 0.2
        for x_mm, fill, lab in ((-17.0, True, "hot"), (-8.0, False, "cold")):
            x0 = x_mm / page.data_width
            ax.add_patch(Rectangle((x0, yb), 3.0 / page.data_width, 0.8, transform=tr, clip_on=False,
                                   facecolor=F.INK if fill else "white", edgecolor=F.INK, lw=F.THIN_PT))
            ax.text(x0 - 0.6 / page.data_width, yb + 0.4, lab, transform=tr, ha="right", va="center",
                    fontsize=F.TICK_PT)


def _scale(page, ax, plan, bar, beneath: bool, h_mm: float) -> None:
    """The scale bar: in the empty name column of the second shelf, or beneath a lone shelf at its right end."""
    w = bar / plan["shelf_len"]
    tr = ax.get_yaxis_transform()
    if beneath:
        y, x1 = h_mm - 0.6, 1.0
    else:
        y, x1 = BLOCK["name"] + plan["block"] / 2 + 1.0, -1.2 / page.data_width
    ax.plot([x1 - w, x1], [y, y], transform=tr, color=F.INK, lw=1.0, solid_capstyle="butt", clip_on=False)
    ax.text(x1 - w / 2, y - 0.4, F.length(bar), transform=tr, ha="center", va="bottom", fontsize=F.TICK_PT)


# ---------------------------------------------------------------- panels B-D

def _rel_formatter():
    return FuncFormatter(lambda v, _: f"{v:g}")


def _scatter(ax, comp, names, colors, nums) -> None:
    """Every window: the reference run's relative rate against each other run's, with 95% intervals."""
    x, xl, xh = comp["x"], comp["x_lo"], comp["x_hi"]
    pairs = comp["pairs"] or comp.get("loose") or []
    pts = np.concatenate([x] + [p["y"] for p in pairs])
    his = np.concatenate([xh] + [p["y_hi"] for p in pairs])
    top = float(np.nanmax(pts))
    cap = F.nice_ceiling(max(min(float(np.nanmax(his)), F.BAND_CAP * top), top))
    nums.add("scatter_scale", cap, f"{cap:g}", "landscape (common window)", "axis top of the window scatter")
    for p in pairs:
        col = colors[p["i"]]
        y, yl, yh = p["y"], p["y_lo"], p["y_hi"]
        seg = [((a, b), (a, c)) for a, b, c in zip(x, np.minimum(yl, cap), np.minimum(yh, cap))]
        seg += [((b, d), (c, d)) for d, b, c in zip(y, np.minimum(xl, cap), np.minimum(xh, cap))]
        ax.add_collection(LineCollection(seg, colors=col, linewidths=0.3, alpha=0.3))
        ax.plot(x, y, ls="none", marker="o", ms=1.6, mew=0, color=col, alpha=0.85)
        cut_y, cut_x = yh > cap, xh > cap
        ax.plot(x[cut_y], np.full(int(cut_y.sum()), cap), ls="none", marker="^", ms=2.0, mew=0, color=col,
                clip_on=False)
        ax.plot(np.full(int(cut_x.sum()), cap), y[cut_x], ls="none", marker=">", ms=2.0, mew=0, color=col,
                clip_on=False)
    ax.plot([0, cap], [0, cap], color=F.GRAY, lw=0.5, ls=(0, (3, 2)))
    ax.set_xlim(0, cap)
    ax.set_ylim(0, cap)
    ax.set_aspect("equal", adjustable="box", anchor="W")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        a.set_major_formatter(_rel_formatter())
    ref = comp["ref"]
    ax.set_xlabel(f"{F.fit_name(names[ref], 22, F.FONT_PT)} (× mean)", color=colors[ref])
    if len(pairs) == 1:
        i = pairs[0]["i"]
        ax.set_ylabel(f"{F.fit_name(names[i], 22, F.FONT_PT)} (× mean)", color=colors[i])
    else:
        ax.set_ylabel("other runs (× mean)")


def _share(ax, comp, names, colors, nums) -> None:
    """Share of each run's crossovers against the share of sequence, windows from the reference run's highest
    relative rate down; gray bands: the same with each chromosome's windows turned by a random offset."""
    g = comp["grid"]
    lo = np.nanmin([p["null_lo"] for p in comp["pairs"]], axis=0)         # one band: the widest of the runs' ranges
    hi = np.nanmax([p["null_hi"] for p in comp["pairs"]], axis=0)
    ax.fill_between(g, lo, hi, color=F.GRAY, alpha=0.18, lw=0)
    ax.plot([0, 1], [0, 1], color=F.GRAY, lw=0.5, ls=(0, (3, 2)))
    ref = comp["ref"]
    ax.plot(g, comp["own"], color=colors[ref], lw=0.9)
    for p in comp["pairs"]:
        ax.plot(g, p["curve"], color=colors[p["i"]], lw=0.9)
    x50 = comp["x50"]
    ax.plot([x50, x50], [0, 1], color=F.INK, lw=F.THIN_PT, ls=":")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    pct = FuncFormatter(lambda v, _: f"{100 * v:g}")
    ax.xaxis.set_major_formatter(pct)
    ax.yaxis.set_major_formatter(pct)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("share of sequence (%)")
    ax.set_ylabel("share of crossovers (%)")
    ax.text(0.97, 0.04, "even", transform=ax.transAxes, ha="right", va="bottom", fontsize=F.TICK_PT, color=F.GRAY)


def _widths(ax, R, names, colors, sizes, has, nums) -> None:
    """Share of each run's crossovers placed within each interval width (one tick per crossover under
    MIN_CURVE)."""
    ws = []
    for j, r in enumerate(R):
        xo = r["crossovers"]
        p = xo[(xo["filter"].astype(str) == "PASS") & xo["chrom"].astype(str).isin(sizes)]
        w = np.sort((p["end"] - p["start"]).to_numpy(float))
        w = w[np.isfinite(w) & (w > 0)]
        ws.append(w)
        if w.size:
            m = float(np.median(w))
            nums.add(f"median_width_{j + 1}", m, F.length(m), "crossovers.tsv", f"median interval of {names[j]}")
    allw = np.concatenate([w for w in ws if w.size]) if any(w.size for w in ws) else np.array([100.0])
    curve = False
    for j, w in enumerate(ws):
        if w.size >= F.MIN_CURVE:
            y = np.arange(1, w.size + 1) / w.size
            ax.step(np.r_[w[0], w], np.r_[0, y], where="post", color=colors[j], lw=0.9)
            curve = True
        elif w.size:
            ax.vlines(w, 0, 0.08, color=colors[j], lw=0.9)
    ax.set_xscale("log")
    F.log_axis(ax, max(allw.min() * 0.8, 1.0), max(3.0 * allw.max(), 10.0), tight=True)
    ax.set_ylim(0, 1)
    if curve:
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_yticklabels(["0", "50", "100"])
        ax.set_ylabel("placed within (%)")
    else:
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    ax.set_xlabel("interval width")


# ---------------------------------------------------------------- legend text

def _run_text(r, i: int, name: str, nums) -> str:
    """One run in plain words: what it counts, how many and its mean rate in its own unit."""
    m, n, rate = r["meta"], nums.shown(f"n_pass_{i}"), nums.shown(f"mean_rate_{i}")
    if m.design == "genomes":
        between = f"between {nums.shown(f'n_genomes_{i}')} genomes" if f"n_genomes_{i}" in nums else "between genomes"
        return (f"{name}: {n} historical crossovers {between}, on average {rate} per Mb of compared sequence, built "
                "up over unknown generations")
    if m.design == "family":
        return (f"{name}: {n} crossovers in a family of {nums.shown(f'n_units_{i}')} offspring, on average {rate} "
                "cM/Mb per meiosis")
    if m.design == "pool":
        return f"{name}: {n} crossovers on single molecules of a gamete pool, on average {rate} cM/Mb per molecule"
    return f"{name}: {n} crossovers, on average {rate} {m.rate_unit}"


def _legend_a(R, names, nums, left_out, ymax) -> str:
    runs = ". ".join(_run_text(r, i, n, nums) for i, (r, n) in enumerate(zip(R, names), 1))
    lead = ("Every chromosome the runs share, drawn to scale" if "seq_drawn" not in nums else
            f"The {nums.shown('seq_drawn')} longest of the {nums.shown('seq_all')} sequences the runs share "
            f"({nums.shown('bp_drawn')} of {nums.shown('bp_all')}), drawn to scale; the comparison uses the windows "
            "of all of them")
    t = (f"{lead}, one hue per run. {runs}. Ticks mark each crossover; "
         f"beneath, the run's crossovers per {nums.shown('window')} window relative to its own chromosome mean "
         f"(dashed, {nums.shown('mean_line')}) with {nums.shown('conf')} interval, the quantity runs of different "
         "designs share")
    if nums.get("rel_cut") > 0:
        k = nums.get("rel_cut")
        t += (f"; a caret marks the {nums.shown('rel_cut')} interval{'' if k == 1 else 's'} that reach"
              f"{'es' if k == 1 else ''} above the scale")
    t += ". Filled bars mark the hot and open bars the cold regions each run's own report found."
    if left_out:
        t += (f" Not in every run, so left out: {', '.join(left_out[:6])}"
              f"{f' and {len(left_out) - 6} more' if len(left_out) > 6 else ''}.")
    return t


def _legend_scatter(comp, names, nums) -> str:
    ref = comp["ref"]
    pairs = comp["pairs"] or comp.get("loose") or []
    other = "each other run" if len(pairs) > 1 else names[pairs[0]["i"]]
    if not comp["pairs"]:
        nums.add("min_windows", MIN_WINDOWS, F.count(MIN_WINDOWS), "layout", "MIN_WINDOWS")
        return (f"Each of the {nums.shown('n_windows')} windows in common, its rate in {names[ref]} against its "
                f"rate in {other}, both relative to their chromosome mean, with {nums.shown('conf')} intervals; "
                f"dashed: equal. Fewer than {nums.shown('min_windows')} windows are too few for a rank correlation, "
                "so none is given.")
    t = (f"Each of the {nums.shown('n_windows')} windows compared, its rate in {names[ref]} against its rate in "
         f"{other}, both relative to their chromosome mean, with {nums.shown('conf')} intervals; dashed: equal.")
    for p in comp["pairs"]:
        k = p["i"] + 1
        if p["verdict"] == "flat":
            t += f" {names[p['i']]} or {names[ref]}: the same rate in every window, so no rank correlation."
            continue
        t += (f" {names[p['i']]}: rank correlation {nums.shown(f'rho_{k}')} ({nums.shown(f'rho_lo_{k}')} to "
              f"{nums.shown(f'rho_hi_{k}')}); windows turned along their chromosomes give "
              f"{nums.shown(f'null_lo_{k}')} to {nums.shown(f'null_hi_{k}')} (one-sided p {nums.shown(f'p_{k}')}, "
              f"{nums.shown(f'rotations_{k}')} ways to turn them).")
    t += (f" Words for the size of a correlation: weak below {nums.shown('weak')}, moderate to "
          f"{nums.shown('strong')}, strong above (a heuristic); a correlation is called only at p "
          f"{nums.shown('alpha')} or less, with at least {nums.shown('min_rotations')} ways to turn the windows and "
          "an interval that does not hold both no and strong agreement.")
    return t


def _legend_share(comp, names, nums) -> str:
    ref = names[comp["ref"]]
    t = (f"Windows ordered from the highest relative rate of {ref} to its lowest: the share of each run's "
         "crossovers against the share of sequence; gray, the same for windows turned along their chromosomes"
         f"{' (the widest range of any run)' if len(comp['pairs']) > 1 else ''}; "
         f"dashed, an even rate. The windows holding half the crossovers of {ref} ({nums.shown('x50')} of the "
         "sequence, dotted) hold")
    parts = []
    for p in comp["pairs"]:
        k = p["i"] + 1
        parts.append(f"{nums.shown(f'share_{k}')} of those of {names[p['i']]} (turned, "
                     f"{nums.shown(f'share_null_lo_{k}')} to {nums.shown(f'share_null_hi_{k}')})")
    return t + " " + "; ".join(parts) + "."


def _legend_widths(R, names, has, nums) -> str:
    parts = [f"{nums.shown(f'median_width_{j + 1}')} ({names[j]})" for j in range(len(R))
             if f"median_width_{j + 1}" in nums]
    return ("Share of each run's crossovers placed within each interval width, the precision each kind of data "
            f"gives; half are placed within {', '.join(parts)}.")


ADVERB = {"strong": "strongly", "moderate": "moderately", "weak": "but only weakly"}
# how each size word reads in the headline sentence


def _headline(comp, names, has, nums) -> str:
    if not comp["pairs"]:
        if comp.get("too_few"):
            return (f"The runs have only {nums.shown('n_windows')} windows in common where each has crossovers, too "
                    "few to say whether they recombine in the same places.")
        return "Fewer than two of the runs have crossovers on the shared chromosomes, so they cannot be compared."
    ref = names[comp["ref"]]
    groups: dict = {}
    for p in comp["pairs"]:
        key = ("repeat", "") if p["same_samples"] and p["verdict"] != "flat" else (p["verdict"], p["word"])
        groups.setdefault(key, []).append(p)

    def who(ps):
        return _and([names[p["i"]] for p in ps]), "s" if len(ps) == 1 else ""

    def rhos(ps):
        return _and([nums.shown(f"rho_{p['i'] + 1}") for p in ps])

    def ps_(ps):
        return _and([nums.shown(f"p_{p['i'] + 1}") for p in ps])

    def ivs(ps):
        return _and([nums.shown(f"rho_lo_{p['i'] + 1}") + " to " + nums.shown(f"rho_hi_{p['i'] + 1}") for p in ps])

    def bound(ps, key, pick):
        k = pick(ps, key=lambda p: p[f"a_{key}"])["i"] + 1
        return nums.shown(f"{key}_{k}")

    out = []
    order = [("together", w) for w in ("strong", "moderate", "weak")] + \
            [("opposite", w) for w in ("strong", "moderate", "weak")] + \
            [("none", w) for w in ("weak", "moderate", "strong")] + \
            [("too_few", w) for w in ("weak", "moderate", "strong")] + [("flat", ""), ("repeat", "")]
    for kind, word in order:
        ps = groups.get((kind, word))
        if not ps:
            continue
        w, v = who(ps)
        if kind == "together":
            out.append(f"Window rates of {w}, each relative to its own chromosome mean, rise and fall with those of "
                       f"{ref}, {ADVERB[word]} (rank correlation {rhos(ps)}; windows turned along the "
                       f"chromosomes reach {bound(ps, 'null_hi', max)} at most, p {ps_(ps)})"
                       + (": they recombine in the same parts of the chromosomes." if word == "strong" else "."))
        elif kind == "opposite":
            out.append(f"Window rates of {w} are high where those of {ref} are low, {ADVERB[word]} (rank correlation "
                       f"{rhos(ps)}; turned windows reach {bound(ps, 'null_lo', min)} at least, p {ps_(ps)})"
                       + (": they recombine in other parts of the chromosomes." if word == "strong" else "."))
        elif kind == "none":
            top = bound(ps, "null_hi", max)
            out.append(f"No shared pattern was found between {w} and {ref}: their rank correlation {rhos(ps)} "
                       f"(interval {ivs(ps)}) lies within what windows turned along the chromosomes give "
                       f"({bound(ps, 'null_lo', min)} to {top}); a correlation above {top} would have been seen.")
        elif kind == "too_few":
            few = [p for p in ps if p["a_rotations"] < MIN_ROTATIONS]
            rot = _and([nums.shown(f"rotations_{p['i'] + 1}") for p in few]) if few else ""
            why = (f"only {rot} ways to turn the windows, too few for a p-value of 1 in {MIN_ROTATIONS}" if few else
                   f"the {nums.shown('conf')} interval holds both no and strong agreement")
            out.append(f"There are too few windows to tell whether {w} and {ref} recombine in the same places "
                       f"(rank correlation {rhos(ps)}, interval {ivs(ps)}; {why}).")
        elif kind == "flat":
            out.append(f"{w} cannot be ranked against {ref}: one of them has the same rate in every window compared.")
        else:
            out.append(f"{w} repeat{v} {ref} on the same samples, so their agreement (rank correlation {rhos(ps)}) "
                       "shows that the analysis is reproducible, not that two data sets agree.")
    return " ".join(out)


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _notes(runs, names_all, R, names, has, aside, not_drawn) -> list[str]:
    out = []
    if not_drawn:
        out.append(f"Runs not drawn (at most {MAX_RUNS} fit): {', '.join(names_all[i] for i in not_drawn)}.")
    if aside:
        out.append(f"Runs that share no chromosome with {names_all[0]}, so not compared: "
                   f"{', '.join(names_all[i] for i in aside)}.")
    none = [n for n, h in zip(names, has) if not h]
    if none:
        out.append(f"{' and '.join(none)} {'has' if len(none) == 1 else 'have'} no crossovers on the shared "
                   "chromosomes, so drawn but not compared.")
    same = [(names[i], names[j]) for i in range(len(R)) for j in range(i + 1, len(R)) if _same_samples(R[i], R[j])]
    for a, b in same:
        out.append(f"{a} and {b} are one design on the same samples (the same input data), so their agreement is "
                   "not independent evidence.")
    if len({(r["meta"].design == "genomes", r["meta"].rate_unit) for r in R}) > 1:
        out.append("Not shown: one rate for all runs, since their units differ (per meiosis, per molecule, or built "
                   "up over unknown generations); each is drawn relative to its own chromosome means instead.")
    else:
        out.append("Each run is drawn relative to its own chromosome means, so differences in overall rate between "
                   "runs or chromosomes (the means in A) do not show.")
    return out


def _provenance(R, names, nums) -> str:
    v = nums.add("version", R[0]["meta"].version, R[0]["meta"].version, "run.json", "version of the first run")
    today = datetime.date.today().isoformat()
    nums.add("date", today, today, "drawing date", "the day the figure was drawn")
    return f"xocall {v} · {', '.join(names)} · {today}"
