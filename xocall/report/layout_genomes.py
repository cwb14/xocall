"""Overview figure of a genomes run: historical crossovers between lines.

Panels, each left out when its data are absent (the page closes up):
  painted chromosomes: every pair of haplotypes along every chromosome, identical and divergent stretches,
    every crossover as a tick, and beneath it the landscape with the chromosome's expectation;
  one typical crossover (chosen by rule) with every SNV of every pair around it, then its interval at bp scale;
  every crossover as a row of SNV density aligned at the switch, beside planted crossovers drawn the same way;
  crossovers per lineage; identical tract lengths against one exponential; precision and recall.
"""
import math
import os

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

from . import figure as F

DISPLAY_HALF_BLOCKS = 2.5
# half width of the example window and of the aligned rows, in minimum blocks: each side shows at least two
# whole minimum blocks (the shortest stretch the caller accepts as a state) beyond the switch
ALIGN_BINS = 100
# bins across the aligned window, 10 per minimum block on each side: fine enough to show where the SNV density
# steps, coarse enough that a divergent bin holds several SNVs (a minimum block holds tens of them)
PLANT_SEED = 20261216
# planted rows drawn by the figure itself (only when the run kept no table of its planted crossovers) come from
# this seed, so a redraw gives the same figure
ROW_MAX_MM = 3.0
# tallest row of the aligned rows: a single crossover is one row, not a block of the page
ZOOM_FLANK = 1.0
# the zoom shows the interval and this many interval widths on each side
ZOOM_MIN_BP = 200
# narrowest zoom flank, so an interval of a few bp still shows its neighboring SNVs
MAX_LINEAGE_BARS = 10
# lineages drawn as their own bar; the rest are pooled into one bar, so every crossover is counted
MIN_CALLABLE_SHARE = 0.5
# a bin of the aligned rows with less than half of its bases callable shows as missing, not as a density
MIN_TRACTS = 10
# fewer interior identical tracts than this give no length distribution worth drawing
CV_DRAWS = 1000
# samples of exponential tract lengths giving the range of spread one age allows; enough to place a 95% range to
# within about a percent


def _pair_label(p: str, mm: float | None = None, pt: float = F.TICK_PT) -> str:
    """'x vs y' of pair 'x|y', shortened to mm when given (F.fit_pair)."""
    x, _, y = p.partition("|")
    if mm is None:
        return f"{x} vs {y}" if y else p
    return F.fit_pair(x, y, mm, pt) if y else F.fit_name(p, mm, pt)


OPEN_PAIR_FILES = 128
# pair files kept open at once: opening one reads its whole index (three entries per sequence), so a draft of
# thousands of sequences reads each index once; 128 stays far below the 1,024 files a process may usually hold


class _Snvs:
    """SNV positions and callable intervals of each called pair, read from work/pair.<X>__<Y>.npz one
    chromosome at a time and kept while in use; each file stays open (its index read once) while in use, at
    most OPEN_PAIR_FILES at a time."""

    def __init__(self, work: str):
        self.work = work
        self._cache = {}
        self._open: dict = {}                    # pair -> (open npz, its entry names), least recently used first

    def _file(self, pair: str):
        if pair in self._open:
            self._open[pair] = self._open.pop(pair)
            return self._open[pair]
        p = self.path(pair)
        if p is None:
            return None
        while len(self._open) >= OPEN_PAIR_FILES:
            self._open.pop(next(iter(self._open)))[0].close()
        z = np.load(p, allow_pickle=False)
        self._open[pair] = (z, set(z.files))
        return self._open[pair]

    def close(self) -> None:
        for z, _ in self._open.values():
            z.close()
        self._open.clear()

    def path(self, pair: str) -> str | None:
        x, _, y = pair.partition("|")
        from ..genomes.pipeline import _safe        # the door's own file names
        p = os.path.join(self.work, f"pair.{_safe(x)}__{_safe(y)}.npz")
        return p if os.path.exists(p) else None

    def has(self, pair: str) -> bool:
        return self.path(pair) is not None

    def get(self, pair: str, chrom: str):
        key = (pair, chrom)
        if key not in self._cache:
            f = self._file(pair)
            if f is None:
                return None
            z, names = f
            if f"{chrom}|pos" not in names:
                self._cache[key] = (np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64))
            else:
                self._cache[key] = (z[f"{chrom}|pos"].astype(np.int64), z[f"{chrom}|cs"].astype(np.int64),
                                    z[f"{chrom}|ce"].astype(np.int64))
        return self._cache[key]

    def drop(self, chrom: str) -> None:
        for k in [k for k in self._cache if k[1] == chrom]:
            del self._cache[k]


def _blocks(path: str | None, pairs: list[str], chroms: list[str]) -> dict:
    """{pair: {chrom: (starts, ends, code)}} from blocks.tsv.gz read in chunks; code 0 = identical, 1 =
    divergent."""
    out = {p: {} for p in pairs}
    if not path:
        return out
    parts = {}
    for ch in F.iter_table(path, columns=["chrom", "pair", "start", "end", "state"]):
        ch = ch[ch["pair"].isin(pairs) & ch["chrom"].isin(chroms)]
        for (p, c), g in ch.groupby(["pair", "chrom"], sort=False):
            parts.setdefault((p, c), []).append((g["start"].to_numpy(np.int64), g["end"].to_numpy(np.int64),
                                                 (g["state"].astype(str) == "D").to_numpy(np.int8)))
    for (p, c), lst in parts.items():
        s = np.concatenate([a[0] for a in lst])
        e = np.concatenate([a[1] for a in lst])
        k = np.concatenate([a[2] for a in lst])
        o = np.argsort(s, kind="stable")
        out[p][c] = (s[o], e[o], k[o])
    return out


# ---------------------------------------------------------------- data

def _collect(run: dict, nums: F.Numbers) -> dict:
    meta = run["meta"]
    ext = meta.extra or {}
    sizes = {str(c): int(n) for c, n in meta.chrom_sizes.items()}
    chroms = list(sizes)
    files = F.run_files(run)
    xo = run["crossovers"]
    if xo is None:
        xo = pd.DataFrame(columns=["chrom", "start", "end", "mid", "width", "filter"])
    passed = xo[xo["filter"].astype(str) == "PASS"]
    flagged = xo[xo["filter"].astype(str) != "PASS"]
    pt = run.get("pairs")
    if pt is not None and not pt.empty:
        pairs = pt["pair"].astype(str).tolist()
        called = dict(zip(pairs, pt["called"].astype(str).str.lower().eq("true")))
    elif files.get("blocks"):
        # no pairs.tsv: the pairs are those with blocks, in the order the door wrote them, each called
        seen: dict = {}
        for ch in F.iter_table(files["blocks"], columns=["pair"]):
            seen.update(dict.fromkeys(pd.unique(ch["pair"].astype(str))))
        pairs, called = list(seen), dict.fromkeys(seen, True)
    else:
        pairs, called = [], {}
    lmin = int(ext.get("min_block") or 0)                  # 0: the run did not record it (no SNV panels then)
    half = DISPLAY_HALF_BLOCKS * lmin
    blocks = _blocks(files.get("blocks"), [p for p in pairs if called.get(p)], chroms)
    snvs = _Snvs(run["work"])
    haps = [str(h) for h in ext.get("haplotypes") or []]
    d = dict(meta=meta, ext=ext, sizes=sizes, chroms=chroms, files=files, xo=xo, passed=passed, flagged=flagged,
             pairs=pairs, called=called, lmin=lmin, half=half, blocks=blocks, snvs=snvs, haps=haps)
    n_called = sum(1 for p in pairs if called.get(p))
    nums.add("n_pass", len(passed), F.count(len(passed)), "crossovers.tsv", "rows with filter PASS")
    nums.add("n_flagged", len(flagged), F.count(len(flagged)), "crossovers.tsv", "rows with another filter")
    nums.add("n_pairs", len(pairs), F.count(len(pairs)), "pairs.tsv", "pairs of haplotypes compared")
    nums.add("n_called", n_called, F.count(n_called), "pairs.tsv", "pairs with called True")
    nums.add("n_haplotypes", len(haps), F.count(len(haps)), "run.json", "extra.haplotypes")
    nums.add("n_chroms", len(chroms), F.count(len(chroms)), "run.json", "chrom_sizes")
    nums.add("ci_level", F.CONF, F.share(F.CONF), "layout",
             "level of every interval drawn or given (landscape rate_lo/rate_hi, lineage counts, recall, clock)")
    if lmin:
        nums.add("min_block", lmin, F.length(lmin), "run.json", "extra.min_block")
    if len(passed):
        w = passed["width"].to_numpy(float)
        nums.add("median_width", float(np.median(w)), F.length(np.median(w)), "crossovers.tsv",
                 "median width of PASS crossovers")
        nums.add("p90_width", float(np.quantile(w, 0.9)), F.length(np.quantile(w, 0.9)), "crossovers.tsv",
                 "90th percentile of PASS widths")
        nums.add("p90_level", 0.9, "90%", "layout", "share of PASS crossovers within p90_width")
    return d


def _tracks(d: dict, label_mm: float) -> list[F.Track]:
    """One gallery track per pair, its name fitted to label_mm."""
    out = []
    for p in d["pairs"]:
        ok = d["called"].get(p, False) and bool(d["blocks"].get(p))
        out.append(F.Track(_pair_label(p, label_mm), d["blocks"].get(p, {}), (F.SKY, F.ORANGE), called=ok))
    return out


# ---------------------------------------------------------------- panels

def _pair_rows(ax, d: dict, chrom: str, lo: float, hi: float, rows: list[str], tick_lw: float) -> int:
    """Every SNV of each pair in [lo, hi) as a black tick over the color of its stretch (sky blue identical,
    orange divergent); bases the pair cannot compare hatched. Returns the number of SNVs drawn."""
    ax.set_xlim(lo, hi)
    ax.set_ylim(len(rows), 0)
    n_ticks = 0
    for r, p in enumerate(rows):
        y0, hgt = r + 0.1, 0.8
        got = d["snvs"].get(p, chrom) if d["called"].get(p) else None
        if got is None:
            ax.add_patch(Rectangle((lo, y0), hi - lo, hgt, facecolor=F.LIGHT, edgecolor=F.GRAY, hatch="//////",
                                   lw=0, zorder=1))
            continue
        pos, cs, ce = got
        blk = d["blocks"].get(p, {}).get(chrom)
        if blk is not None:
            s, e, k = blk
            m = (e > lo) & (s < hi)
            for a, b, kk in zip(s[m], e[m], k[m]):
                ax.add_patch(Rectangle((max(a, lo), y0), min(b, hi) - max(a, lo), hgt,
                                       facecolor=F.ORANGE if kk else F.SKY, alpha=0.5, lw=0, zorder=1))
        m = (ce > lo) & (cs < hi)
        gs, ge = np.clip(cs[m], lo, hi), np.clip(ce[m], lo, hi)
        a_ = np.r_[lo, ge]
        b_ = np.r_[gs, hi]
        for a, b in zip(a_, b_):
            if b > a:
                ax.add_patch(Rectangle((a, y0), b - a, hgt, facecolor="white", edgecolor=F.GRAY, hatch="//////",
                                       lw=0, zorder=2))
        sel = pos[(pos >= lo) & (pos < hi)]
        n_ticks += sel.size
        ax.vlines(sel + 0.5, y0 + 0.08, y0 + hgt - 0.08, color=F.INK, lw=tick_lw, zorder=3,
                  rasterized=sel.size > F.RASTER_MIN)
    ax.set_yticks([])
    return n_ticks


def _cum_callable(cs: np.ndarray, ce: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Callable bases before each position x, from sorted disjoint callable intervals [cs, ce)."""
    full = np.r_[0, np.cumsum(ce - cs)]
    k = np.searchsorted(cs, x, side="right") - 1
    inside = np.where(k >= 0, np.clip(x - cs[np.maximum(k, 0)], 0, (ce - cs)[np.maximum(k, 0)]), 0)
    return full[np.maximum(k, 0)] * (k >= 0) + inside


def _density(pos, cs, ce, origin: float, edges: np.ndarray, flip: bool = False) -> np.ndarray:
    """SNVs per kb of callable sequence in each bin of edges around origin (bins mirrored when flip); bins less
    than MIN_CALLABLE_SHARE callable are missing."""
    x = origin + edges
    a, b = np.searchsorted(pos, [x[0], x[-1]])
    cnt = np.histogram(pos[a:b], x)[0].astype(float)
    cal = np.diff(_cum_callable(cs, ce, x)).astype(float)
    if flip:
        cnt, cal = cnt[::-1], cal[::-1]
    out = np.full(cnt.size, np.nan)
    ok = cal >= MIN_CALLABLE_SHARE * (edges[1] - edges[0])
    out[ok] = cnt[ok] / cal[ok] * 1e3
    return out


def _identical_length(blk, mid: float, i_right: bool) -> float:
    """Length of the identical block met at a switch at mid (on its right when i_right, else its left)."""
    if blk is None:
        return np.nan
    st, en, k = blk
    ident = np.flatnonzero(k == 0)
    if not ident.size:
        return np.nan
    j = ident[np.argmin(np.abs((st if i_right else en)[ident] - mid))]
    return float(en[j] - st[j])


PLANTED_USED = ["pair", "chrom", "pos", "identical_side", "detectable", "found", "start", "end", "source"]
# columns of work/planted.tsv the figure reads (source only when the run writes it): the rest stay on disk


def _planted_table(run: dict) -> pd.DataFrame | None:
    """The run's detectable planted crossovers from work/planted.tsv (pair, chrom, pos: the junction,
    identical_side, found, start, end: the interval of the switch that found it; source, when the run writes
    it: the reference position joined to pos); None when the run kept none."""
    return F.planted_table(run, PLANTED_USED, required=["pair", "chrom", "detectable", "found", "start", "end"])


def _chimera(pos, cs, ce, a: int, b: int, reach: float):
    """SNVs and callable intervals of a planted junction: the pair's sequence left of a joined to its sequence
    right of b, shifted so that b lands on a (as the genomes door plants), within reach of a."""
    sh = a - b
    lp = pos[(pos >= a - reach) & (pos < a)]
    rp = pos[(pos >= b) & (pos < b + reach)] + sh
    lcs, lce = np.clip(cs, a - reach, a), np.clip(ce, a - reach, a)
    rcs, rce = np.clip(cs, b, b + reach) + sh, np.clip(ce, b, b + reach) + sh
    keep_l, keep_r = lce > lcs, rce > rcs
    return (np.r_[lp, rp], np.r_[lcs[keep_l], rcs[keep_r]], np.r_[lce[keep_l], rce[keep_r]])


def _aligned(d: dict, planted: pd.DataFrame | None, nums) -> dict | None:
    """SNV density around every PASS crossover (its narrowest pair), divergent side left, rows by interval
    width; beside them the run's planted crossovers that were found, aligned the same way at their called
    switch (from work/planted.tsv when it names the joined places), else plantings drawn here at their known
    junction. Chromosome by chromosome: each pair's SNVs of one chromosome are read once, for the real and the
    planted rows, and let go before the next."""
    p = d["passed"]
    if p.empty:
        return None
    half = d["half"]
    edges = np.linspace(-half, half, ALIGN_BINS + 1)
    mid_bin = ALIGN_BINS // 2
    p = p.assign(_o=np.arange(len(p))).sort_values(["width", "_o"], kind="stable").reset_index(drop=True)
    real = np.full((len(p), ALIGN_BINS), np.nan)
    widths = p["width"].to_numpy(float)
    short = np.full(len(p), np.nan)
    n_real = 0
    called_mode = planted is not None and {"pos", "source", "identical_side"} <= set(planted.columns)
    if called_mode:
        f = planted[planted["found"]].copy()
        f["start"], f["end"] = f["start"].astype(float), f["end"].astype(float)
        f["width"] = f["end"] - f["start"]
        f = f.assign(_o=np.arange(len(f))).sort_values(["width", "_o"], kind="stable").reset_index(drop=True)
        plant = np.full((len(f), ALIGN_BINS), np.nan)
        f_by = {c: g for c, g in f.groupby(f["chrom"].astype(str), sort=True)}
    else:
        f, f_by = None, {}
        plant = np.full((len(p), ALIGN_BINS), np.nan)
    rng = np.random.default_rng(PLANT_SEED)
    n_plant = 0
    p_by = {c: g for c, g in p.groupby(p["chrom"].astype(str), sort=True)}
    for chrom in sorted(set(p_by) | set(f_by)):
        if chrom not in d["sizes"]:
            continue
        g_c = p_by.get(chrom)
        if g_c is not None:
            for unit, g in g_c.groupby(g_c["unit"].astype(str), sort=True):
                if not d["snvs"].has(unit):
                    continue
                pos, cs, ce = d["snvs"].get(unit, chrom)
                blk = d["blocks"].get(unit, {}).get(chrom)
                flip = (g["left_state"].astype(str) == "I").to_numpy()
                for i, m, fl in zip(g.index.to_numpy(), g["mid"].to_numpy(np.int64), flip):
                    real[i] = _density(pos, cs, ce, m, edges, bool(fl))
                    short[i] = _identical_length(blk, m, i_right=not fl)
                    n_real += 1
                if not called_mode:
                    n_plant += _known_rows(d, plant, g, unit, chrom, pos, cs, ce, edges, mid_bin, rng)
        if called_mode and chrom in f_by:
            n_plant += _called_rows(d, plant, f_by[chrom], chrom, edges, half)
        d["snvs"].drop(chrom)
    if n_real == 0:
        return None
    ok = np.isfinite(short)
    if ok.any():
        sh = float(np.mean(short[ok] < half))
        nums.add("short_identical", sh, F.share(sh), "blocks.tsv.gz",
                 "PASS crossovers whose identical block (narrowest pair) is shorter than the half window, i.e. ends "
                 "at the next switch inside the aligned rows")
    if called_mode:
        pw, mode = f["width"].to_numpy(float), "called"
        if n_plant == 0:
            plant = None
        else:
            nums.add("planted_rows", n_plant, F.count(n_plant), "work/planted.tsv + work/pair.*.npz",
                     "planted crossovers found by the run, drawn at their called switch")
            nums.add("planted_missed", int(len(planted)) - int(len(f)), F.count(int(len(planted)) - int(len(f))),
                     "work/planted.tsv", "planted crossovers that could be found but were not")
    else:
        pw, mode = None, "known"
        nums.add("planted_rows", n_plant, F.count(n_plant), "blocks.tsv.gz + work/pair.*.npz",
                 f"planted crossovers drawn here (seed {PLANT_SEED}; the run kept no table of its own): a divergent "
                 "position with a minimum block of divergent sequence to its left joined to an identical position "
                 "with a minimum block to its right, same pair and chromosome as each row, aligned at the junction")
    nums.add("aligned_rows", n_real, F.count(n_real), "crossovers.tsv + work/pair.*.npz",
             "PASS crossovers drawn as rows (SNVs of the narrowest pair, per kb of callable sequence)")
    bw = float(edges[1] - edges[0])
    nums.add("aligned_bin", bw, F.length(bw), "layout", "bin width of the aligned rows")
    nums.add("half_window", half, F.length(half), "run.json", "half width of the aligned rows")
    return dict(real=real, plant=plant, widths=widths, plant_widths=pw, half=half, edges=edges, mode=mode)


def _called_rows(d, rows, f, chrom, edges, half) -> int:
    """Rows of the planted crossovers of one chromosome that the run found, aligned at their called switch: the
    pair's sequence left of the junction joined to its sequence right of the joined place."""
    n = 0
    for pair, g in f.groupby(f["pair"].astype(str), sort=True):
        if not d["snvs"].has(pair):
            continue
        pos, cs, ce = d["snvs"].get(pair, chrom)
        for i, r in zip(g.index.to_numpy(), g.itertuples()):
            a, b = int(r.pos), int(r.source)
            mid = (r.start + r.end) / 2
            cp, ccs, cce = _chimera(pos, cs, ce, a, b, abs(mid - a) + half + 1)
            o = np.argsort(ccs)
            rows[i] = _density(np.sort(cp), ccs[o], cce[o], mid, edges, flip=str(r.identical_side) == "left")
            n += 1
    return n


def _known_rows(d, rows, g, unit, chrom, pos, cs, ce, edges, mid_bin, rng) -> int:
    """Plantings drawn here for the real rows g of one pair and chromosome (the run kept no table of its own): a
    divergent place with a minimum block of divergent sequence to its left joined to an identical place with a
    minimum block to its right, aligned at the junction."""
    blk = d["blocks"].get(unit, {}).get(chrom)
    if blk is None:
        return 0
    lmin = d["lmin"]
    s, e, k = blk
    dsp = np.clip((e - s) - lmin, 0, None) * (k == 1)          # D bases with lmin of D to their left
    isp = np.clip((e - s) - lmin, 0, None) * (k == 0)          # I bases with lmin of I to their right
    if dsp.sum() <= 0 or isp.sum() <= 0:
        return 0
    n = 0
    for i in g.index.to_numpy():
        bd = rng.choice(len(s), p=dsp / dsp.sum())
        av = s[bd] + lmin + rng.integers(0, dsp[bd])
        bi = rng.choice(len(s), p=isp / isp.sum())
        bv = s[bi] + rng.integers(0, isp[bi])
        rows[i, :mid_bin] = _density(pos, cs, ce, av, edges[:mid_bin + 1])
        rows[i, mid_bin:] = _density(pos, cs, ce, bv, edges[mid_bin:])
        n += 1
    return n


def _rate_medians(d: dict) -> tuple[float, float]:
    """Median identical and divergent SNV rates of the called pairs, per kb (NaN when pairs.tsv lacks them)."""
    pt = d.get("pairs_table")
    if pt is None or not {"rate_i", "rate_d"} <= set(pt.columns):
        return np.nan, np.nan
    ri = pd.to_numeric(pt["rate_i"], errors="coerce").to_numpy(float) * 1e3
    rd = pd.to_numeric(pt["rate_d"], errors="coerce").to_numpy(float) * 1e3
    ri, rd = ri[np.isfinite(ri)], rd[np.isfinite(rd)]
    return (float(np.median(ri)) if ri.size else np.nan, float(np.median(rd)) if rd.size else np.nan)


def _rate_range(d: dict) -> tuple[float, float]:
    pt = d.get("pairs_table")
    lo, hi = 0.05, 20.0
    if pt is not None and {"rate_i", "rate_d"} <= set(pt.columns):
        ri = pd.to_numeric(pt["rate_i"], errors="coerce").to_numpy(float) * 1e3
        rd = pd.to_numeric(pt["rate_d"], errors="coerce").to_numpy(float) * 1e3
        ri, rd = ri[np.isfinite(ri) & (ri > 0)], rd[np.isfinite(rd) & (rd > 0)]
        if ri.size and rd.size:
            lo, hi = 0.5 * ri.min(), 2.0 * rd.max()
    return lo, hi


# ---------------------------------------------------------------- build

def build(run: dict) -> F.Drawing:
    nums = F.Numbers()
    d = _collect(run, nums)
    d["pairs_table"] = run.get("pairs")
    page = F.Page()
    L, DW, W = page.left, page.data_width, page.width
    letters = iter("ABCDEFGHIJ")
    legend: list[tuple[str, str]] = []
    passed = d["passed"]

    # what can be drawn
    has_snv = d["lmin"] > 0 and any(d["snvs"].has(p) for p in d["pairs"] if d["called"].get(p))
    drawn = d["drawn"] = F.gallery_sequences(d["sizes"], DW)
    F.gallery_numbers(d["sizes"], drawn, passed, nums, flagged=d["flagged"])
    ex = F.choose_example(d["xo"], [c for c in d["chroms"] if c in drawn], drawn, d["half"],
                          d["files"].get("nocall"), nums) if has_snv else None
    can_snv = ex is not None
    planted = _planted_table(run)
    aligned = _aligned(d, planted, nums) if has_snv else None
    lineage = _lineage_counts(passed, nums)
    tracts = _interior_tracts(run.get("tracts"), d["lmin"]) if d["lmin"] else None
    power = run.get("power")
    _power_numbers(run, nums)
    _coverage_numbers(run, nums)
    showing = set(str(ex["pairs"]).split(",")) if (ex is not None and "pairs" in ex.index) else set()
    region_rows = ([p for p in d["pairs"] if p in showing] + [p for p in d["pairs"] if p not in showing]
                   if can_snv else [])
    zoom_rows = [p for p in region_rows if p in showing and d["called"].get(p)] or region_rows[:1]
    reg_h = float(np.clip(3.0 * len(region_rows), 3.0, 24.0))
    zoom_h = float(np.clip(3.0 * len(zoom_rows), 3.0, 12.0))
    small = [k for k, v in (("lineage", lineage), ("tracts", tracts), ("precision", len(passed) or None))
             if v is not None]
    al_h = prof_h = lab_h = key_h = 0.0
    heat_h = {}
    if aligned is not None:
        n_rows = {k: (0 if aligned[k] is None else aligned[k].shape[0]) for k in ("real", "plant")}
        n_al = max(n_rows.values())
        lab_len = F.text_mm(f"{F.count(n_al)} crossovers", F.FONT_PT) + 3.0
        al_h = min(max(float(np.clip(6.0 + 0.012 * n_al, 8.0, 34.0)), lab_len), ROW_MAX_MM * n_al)
        heat_h = {k: min(al_h, ROW_MAX_MM * n) for k, n in n_rows.items()}
        aligned["rotated"] = {k: h >= lab_len for k, h in heat_h.items()}
        lab_h = F.LABEL_ROW_MM + 0.4 if not all(aligned["rotated"][k] for k in n_rows if n_rows[k]) else 0.0
        if n_rows["real"] >= F.MIN_CURVE:
            prof_h = max(9.0, F.text_mm("SNVs per kb", F.TICK_PT) + 1.0)
        elif not lab_h:
            lab_h = F.LABEL_ROW_MM + 0.4                 # the divergent and identical names need a row
        key_h = max(8.0, al_h * 0.7)
    h_region = 7.0 + reg_h + F.GAP_MM + zoom_h + 8.0 if can_snv else 0.0
    h_aligned = 3.0 + (prof_h + 1.0 if prof_h else 0.0) + lab_h + max(al_h, key_h) + 8.0 if aligned is not None \
        else 0.0
    h_small = 26.0 + 9.0 if small else 0.0
    others = sum(F.GAP_MM + h for h in (h_region, h_aligned, h_small) if h)
    tracks = _tracks(d, page.left - 1.2 - F.EDGE_MM)
    land = run.get("landscape")
    if land is not None and not land.empty:
        land = land[land["chrom"].astype(str).isin(drawn)]
    has_land = land is not None and not land.empty and bool(land["evaluable"].any())
    budget = F.MAX_HEIGHT_MM - 2.0 - others
    if len(drawn) < len(d["sizes"]):
        # a draft: the shelves gallery_sequences fitted them to, with rows that carry their names when they can
        row = F.LABEL_ROW_MM if len(tracks) <= 8 else F.MIN_ROW_MM
        budget = min(budget, F.GALLERY_DRAFT_SHELVES * F.shelf_height(max(1, len(tracks)), row, has_land) + 0.01)
    plan = F.gallery_plan(drawn, len(tracks), has_land, budget)

    # place
    y = 0.0
    g_letter = next(letters)
    page.letter(g_letter, y)
    ticks = {c: g["mid"].to_numpy() for c, g in passed.groupby("chrom")}
    fl = {c: g["mid"].to_numpy() for c, g in d["flagged"].groupby("chrom")}
    mark = (ex["chrom"], ex["mid"] - d["half"], ex["mid"] + d["half"]) if can_snv else None
    geo = F.gallery(page, y + 0.5, plan, drawn, tracks, ticks, land, run.get("hot"), run.get("cold"), nums,
                    flagged=fl, mark=mark,
                    mark_label=nums.add("region_span", 2 * d["half"], F.length(2 * d["half"]), "run.json",
                                        "width of the region panel: 2.5 minimum blocks each side of the example")
                    if can_snv else "",
                    key=(("identical", F.SKY), ("divergent", F.ORANGE)) if tracks else ())
    y = geo["bottom"]
    if can_snv:
        y += F.GAP_MM
        b_letter = next(letters)
        page.letter(b_letter, y)
        page.box("region", L, y + 7.0, DW, reg_h)
        y += 7.0 + reg_h + F.GAP_MM
        c_letter = next(letters)
        page.letter(c_letter, y)
        page.box("zoom", L, y + 1.0, DW, zoom_h)
        y += 1.0 + zoom_h + 7.0
    if aligned is not None:
        y += F.GAP_MM
        d_letter = next(letters)
        page.letter(d_letter, y)
        gap, key_w = 8.0, 11.0
        cw = (DW - gap - key_w) / 2
        if prof_h:
            page.box("prof_real", L, y + 3.0, cw, prof_h)
            page.box("prof_plant", L + cw + gap, y + 3.0, cw, prof_h)
        ht = y + 3.0 + (prof_h + 1.0 if prof_h else 0.0) + lab_h
        for k, x0 in (("real", L), ("plant", L + cw + gap)):
            if heat_h.get(k):
                page.box(f"heat_{k}", x0, ht, cw, heat_h[k])
        page.box("key", L + 2 * cw + gap + 1.5, ht + max(0.0, (al_h - key_h) / 2), 1.4, key_h)
        y = ht + max(al_h, key_h) + 8.0
    small_letters = {}
    if small:
        y += F.GAP_MM
        k = 3                                         # slots of the bottom row: panels keep one width
        off, gapx = 12.0, 13.0
        w = (W - 5.0 - off * k - gapx * (k - 1)) / k
        for i, name in enumerate(small):
            x0 = i * (off + w + gapx)
            small_letters[name] = next(letters)
            page.letter(small_letters[name], y, x=x0)
            extra = 10.0 if name == "lineage" else 0.0
            page.box(name, x0 + off + extra, y + 2.0, w - extra, 24.0)
        y += 2.0 + 24.0 + 9.0
    page.end = y
    page.figure()

    # draw
    F.thin_names(page, geo, F.draw_gallery(page, geo))
    d["unnamed"] = F.unnamed_text(geo, nums)
    legend.append((g_letter, _legend_gallery(run, d, nums, tracks, geo)))
    if can_snv:
        _draw_region_and_zoom(page, d, ex, region_rows, zoom_rows, geo, nums)
        legend.append((b_letter, _legend_region(d, ex, showing, nums)))
        legend.append((c_letter, _legend_zoom(ex, nums)))
    if aligned is not None:
        _draw_aligned(page, d, aligned, nums)
        legend.append((d_letter, _legend_aligned(d, aligned, nums)))
    d["snvs"].close()                                   # the SNVs are drawn: no pair file is read after this
    for name in small:
        ax = page.axes(name)
        if name == "lineage":
            _draw_lineage(ax, lineage, page.boxes[name][0] - 3.5 / 72 * 25.4 - F.EDGE_MM)   # tick and pad: 3.5 pt
            legend.append((small_letters[name], _legend_lineage(nums)))
        elif name == "tracts":
            _draw_tracts(ax, tracts, d["lmin"], nums)
            legend.append((small_letters[name], _legend_tracts(run, nums)))
        else:
            pw, n_pl = F.planted_widths(planted, nums)
            own = _run_recall(run)
            if own is not None and pw is not None and pw.size and own[0] > 0:
                # the curve ends at the run's share found, as power.tsv weighs it (each sequence by its span)
                nums.add("planted_share_raw", nums.get("planted_share"), nums.shown("planted_share"),
                         "work/planted.tsv", "found over could be found, unweighted (checks the run row)")
                src, how = "power.tsv (run row)", "95% interval of that share, as power.tsv gives it"
                nums.add("planted_share", own[0], F.share(own[0]), src, "share found, each sequence weighted by "
                         "its callable span: where the pink curve ends")
                nums.add("planted_share_lo", own[1], F.share(own[1]), src, how)
                nums.add("planted_share_hi", own[2], F.share(own[2]), src, how)
                nums.add("planted_weighted", 1, "1", src, "1: the share found is the run row's, weighted by span")
                n_pl = int(round(pw.size / own[0]))
            F.precision_panel(ax, (passed["end"] - passed["start"]).to_numpy(float), nums, planted_widths=pw,
                              n_planted=n_pl, unit_label="interval width")
            legend.append((small_letters[name], _legend_precision(nums, len(passed))))
    headline = _headline(run, d, nums)
    notes = _not_shown(run, d, has_snv, can_snv, lineage, tracts, power, planted, nums)
    return F.Drawing(page=page, headline=headline, panels=legend, numbers=nums, notes=notes,
                     provenance=F.provenance(run, nums))


def _interior_tracts(tr: pd.DataFrame | None, lmin: int) -> np.ndarray | None:
    """Lengths of interior identical tracts (both ends at a switch) longer than the minimum block."""
    if tr is None or tr.empty or "interior" not in tr:
        return None
    it = tr[tr["interior"].astype(str).str.lower().eq("true")]
    x = pd.to_numeric(it["extent"], errors="coerce").to_numpy(float)
    x = x[np.isfinite(x) & (x > lmin)]
    return x if x.size >= MIN_TRACTS else None


# ---------------------------------------------------------------- drawing helpers

def _mb_axis(ax, lo: float, hi: float) -> None:
    """Positions in Mb with as many decimals as the tick step needs."""
    loc = F.inner_locator(lo, hi)
    ax.xaxis.set_major_locator(loc)
    locs = np.asarray(loc.locs, float)
    step = float(np.min(np.diff(locs))) if locs.size > 1 else (hi - lo)
    digits = max(0, -math.floor(math.log10(step / 1e6) + 1e-9))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:.{digits}f}"))


def _interval_mark(ax, s: float, e: float, n_rows: int, lines: bool, core=None) -> None:
    """The crossover interval: a black bar just above the rows (thin, with its core thick, when the run gives a
    core), and dotted edges through them."""
    if core is None:
        ax.plot([s, e], [-0.12, -0.12], color=F.INK, lw=1.6, solid_capstyle="butt", clip_on=False, zorder=6)
    else:
        ax.plot([s, e], [-0.12, -0.12], color=F.INK, lw=0.7, solid_capstyle="butt", clip_on=False, zorder=6)
        ax.plot(core, [-0.12, -0.12], color=F.INK, lw=2.2, solid_capstyle="butt", clip_on=False, zorder=6)
    if lines:
        for x in (s, e):
            ax.plot([x, x], [0, n_rows], color=F.INK, lw=F.THIN_PT, ls=(0, (1.5, 1.5)), zorder=6)


def _core(ex):
    """(core_start, core_end) of a crossover when the run gives them, else None."""
    if "core_start" not in ex.index or "core_end" not in ex.index:
        return None
    a, b = pd.to_numeric(pd.Series([ex["core_start"], ex["core_end"]]), errors="coerce")
    narrower = b - a < float(ex["end"]) - float(ex["start"])     # a core as wide as the interval adds nothing
    return (float(a), float(b)) if np.isfinite(a) and np.isfinite(b) and b > a and narrower else None


def _draw_region_and_zoom(page, d, ex, rows, zoom_rows, geo, nums) -> None:
    fig = page.fig
    half = d["half"]
    chrom = ex["chrom"]
    lo, hi = float(ex["mid"] - half), float(ex["mid"] + half)
    ax = page.axes("region")
    n = len(rows)
    shown = _pair_rows(ax, d, chrom, lo, hi, rows, F.THIN_PT)
    nums.add("example_snvs_shown", shown, F.count(shown), "work/pair.*.npz", "SNV differences drawn in panel B")
    ax.spines[["bottom", "left", "right"]].set_visible(False)
    ax.xaxis.tick_top()
    _mb_axis(ax, lo, hi)
    lab_x = -1.2 / page.data_width
    if "mark_xy" in geo and F.zoom_path_clear(page, geo, page.boxes["region"][1] - 4.2):
        gax, gx0, gx1, gy = geo["mark_xy"]
        top = -4.2 / (page.boxes["region"][3] / max(1, n))       # above the tick labels, 4.2 mm over the rows
        F.connector(fig, gax, (gx0, gy), ax, (lo, top))
        F.connector(fig, gax, (gx1, gy), ax, (hi, top))
    room = page.left - 1.2 - F.EDGE_MM
    ax.text(lab_x, 1.0, F.fit_name(chrom, room - F.text_mm(" (Mb)", F.FONT_PT), F.FONT_PT) + " (Mb)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=F.FONT_PT)
    row_mm = page.boxes["region"][3] / max(1, n)
    step = max(1, int(math.ceil(F.LABEL_ROW_MM / row_mm - 1e-9)))
    pt = F.FONT_PT if row_mm >= 2.8 else F.TICK_PT
    for r, p in enumerate(rows):
        if r % step:
            continue
        tail = "" if d["called"].get(p) else ", not called"
        lab = _pair_label(p, room - F.text_mm(tail, pt), pt) + tail
        ax.text(lab_x, r + 0.5, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=pt)
    s, e = float(ex["start"]), float(ex["end"])
    w = e - s
    flank = max(ZOOM_FLANK * w, ZOOM_MIN_BP)
    z0, z1 = s - flank, e + flank
    core = _core(ex)
    _interval_mark(ax, s, e, n, lines=False, core=core)
    ax.add_patch(Rectangle((z0, -0.02), z1 - z0, n + 0.04, fill=False, lw=F.LINE_PT, ls=(0, (2, 1)),
                           edgecolor=F.INK, zorder=7, clip_on=False))
    size_txt = nums.add("zoom_span", z1 - z0, F.length(z1 - z0), "crossovers.tsv",
                        "width of the zoomed stretch: the interval and one interval width on each side")
    ax.text(z1 + (hi - lo) * 0.004, n + 0.05, size_txt, ha="left", va="top", fontsize=F.FONT_PT,
            fontweight="bold")
    zx = page.axes("zoom")
    nz = len(zoom_rows)
    _pair_rows(zx, d, chrom, z0, z1, zoom_rows, 0.6)
    _interval_mark(zx, s, e, nz, lines=True, core=core)
    zrow = page.boxes["zoom"][3] / max(1, nz)
    zpt = F.FONT_PT if zrow >= 2.8 else F.TICK_PT
    for r, p in enumerate(zoom_rows):
        zx.text(lab_x, r + 0.5, _pair_label(p, room, zpt), transform=zx.get_yaxis_transform(), ha="right",
                va="center", fontsize=zpt)
    zx.spines[["top", "left", "right"]].set_visible(False)
    zx.xaxis.set_major_locator(F.inner_locator(z0, z1))
    zx.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v)):,}"))
    zx.set_xlabel(f"{chrom} (bp)")
    F.connector(fig, ax, (z0, n), zx, (z0, -0.4))
    F.connector(fig, ax, (z1, n), zx, (z1, -0.4))


def _draw_aligned(page, d, al, nums) -> None:
    """Both sets of rows drawn the same way: heatmap rows (narrowest interval on top, interval edges white when the
    switch was called), mean profiles above when there are at least MIN_CURVE rows, a color key at the right."""
    import matplotlib
    half = al["half"]
    lo, hi = _rate_range(d)
    nums.add("density_lo", lo, F.sig(lo), "pairs.tsv", "color scale bottom: half the lowest identical rate per kb")
    nums.add("density_hi", hi, F.sig(hi), "pairs.tsv", "color scale top: twice the highest divergent rate per kb")
    base = matplotlib.colormaps["magma_r"]
    cmap = base.with_extremes(bad=F.LIGHT, under=base(0.0))
    norm = F.density_norm(lo, hi)
    centers = (al["edges"][:-1] + al["edges"][1:]) / 2
    kb = FuncFormatter(lambda v, _: f"{v / 1e3:g}")
    sets = {"real": (al["real"], al["widths"], F.GREEN, "crossover", "aligned_rows"),
            "plant": (al["plant"], al["plant_widths"] if al["mode"] == "called" else None, F.PURPLE, "planted",
                      "planted_rows")}
    means = {}
    for key, (mat, *_rest) in sets.items():
        if mat is not None and mat.shape[0] >= F.MIN_CURVE:
            n_ok = np.isfinite(mat).sum(axis=0)
            means[key] = np.where(n_ok > 0, np.nansum(mat, axis=0) / np.maximum(n_ok, 1), np.nan)
    has_prof = "prof_real" in page.boxes
    for key, (mat, widths, col, name, num) in sets.items():
        if mat is None or f"heat_{key}" not in page.boxes:
            continue
        n = mat.shape[0]
        hx = page.axes(f"heat_{key}")
        max_rows = int(page.boxes[f"heat_{key}"][3] * F.MM * F.RASTER_DPI)
        m = np.where(np.isfinite(mat), np.maximum(mat, lo * 1.0001), np.nan)
        F.aligned_rows(hx, m, half, norm, cmap, max_rows)
        if widths is not None:
            w = np.clip(np.asarray(widths, float) / 2, 0, half)
            yy = np.arange(n) + 0.5
            hx.plot(-w, yy, color="white", lw=0.4)
            hx.plot(w, yy, color="white", lw=0.4)
        hx.set_yticks([])
        hx.spines[["left", "top", "right"]].set_visible(False)
        hx.xaxis.set_major_formatter(kb)
        hx.set_xlabel("distance from the switch (kb)")
        word = name if key == "plant" or n == 1 else name + "s"
        lab = f"{nums.shown(num)} {word}"
        if al["rotated"][key]:
            hx.text(-0.015, 0.5, lab, transform=hx.transAxes, ha="right", va="center", rotation=90,
                    fontsize=F.FONT_PT, color=col)
        else:
            hx.text(0.5, 1.0 + 0.4 / page.boxes[f"heat_{key}"][3], lab, transform=hx.transAxes, ha="center",
                    va="bottom", fontsize=F.FONT_PT, color=col)
        if has_prof:
            top_ax, y_names = page.axes(f"prof_{key}"), 1.0
            px = top_ax
            other = means.get("plant" if key == "real" else "real")
            if other is not None:
                px.plot(centers, other, color=F.GRAY, lw=0.5)
            if key in means:
                px.plot(centers, means[key], color=col, lw=0.9)
            px.set_yscale("log")
            px.set_ylim(lo, hi)
            px.set_xlim(-half, half)
            px.set_xticks([])
            px.spines[["top", "right", "bottom"]].set_visible(False)
            if key == "real":
                px.set_ylabel("SNVs per kb", fontsize=F.TICK_PT)
            F.decade_ticks(px, lo, hi)
        else:
            top_ax, y_names = hx, 1.0 + 0.4 / page.boxes[f"heat_{key}"][3]
        top_ax.text(0.01, y_names, "divergent", transform=top_ax.transAxes, ha="left", va="bottom",
                    fontsize=F.TICK_PT, color=F.ORANGE)
        top_ax.text(0.99, y_names, "identical", transform=top_ax.transAxes, ha="right", va="bottom",
                    fontsize=F.TICK_PT, color=F.SKY)
    kx = page.axes("key")
    kx.imshow(np.geomspace(hi, lo, 256)[:, None], aspect="auto", cmap=cmap, norm=norm, extent=(0, 1, lo, hi))
    kx.set_yscale("log")
    kx.set_ylim(lo, hi)
    kx.set_xticks([])
    kx.yaxis.tick_right()
    kx.yaxis.set_label_position("right")
    kx.spines[["top", "left", "bottom"]].set_visible(False)
    F.decade_ticks(kx, lo, hi)
    kx.set_ylabel("SNVs per kb", fontsize=F.TICK_PT)


def _lineage_counts(passed: pd.DataFrame, nums) -> pd.DataFrame | None:
    if passed.empty or "lineage" not in passed.columns:
        return None
    lin = passed["lineage"].fillna("unresolved").astype(str)
    assigned = lin[lin != "unresolved"]
    if assigned.empty:
        return None
    vc = assigned.value_counts()
    top = vc.iloc[:MAX_LINEAGE_BARS]
    rows = [(k, int(v)) for k, v in top.items()]
    rest = int(vc.iloc[MAX_LINEAGE_BARS:].sum())
    if rest:
        rows.append((f"{len(vc) - MAX_LINEAGE_BARS} other groups", rest))
    n_un = int((lin == "unresolved").sum())
    rows.append(("unresolved", n_un))
    df = pd.DataFrame(rows, columns=["lineage", "n"])
    ci = np.array([F.poisson_ci(n) for n in df["n"]])
    df["lo"], df["hi"] = ci[:, 0], ci[:, 1]
    nums.add("n_assigned", int(assigned.size), F.count(assigned.size), "crossovers.tsv",
             "PASS crossovers with one lineage")
    nums.add("n_unresolved", n_un, F.count(n_un), "crossovers.tsv", "PASS crossovers with lineage unresolved")
    nums.add("share_assigned", assigned.size / len(passed), F.share(assigned.size / len(passed)), "crossovers.tsv",
             "share of PASS crossovers with one lineage")
    for k, v in rows:
        nums.add(f"lineage_{k}", v, F.count(v), "crossovers.tsv", f"PASS crossovers of lineage {k}")
    return df


def _draw_lineage(ax, df: pd.DataFrame, room_mm: float) -> None:
    """Crossovers per lineage with their intervals; lineage names fitted into room_mm left of the axis."""
    n = len(df)
    yy = np.arange(n)
    cols = [F.GRAY if lab == "unresolved" else F.GREEN for lab in df["lineage"]]
    ax.barh(yy, df["n"], color=cols, height=0.7, lw=0)
    ax.errorbar(df["n"], yy, xerr=[df["n"] - df["lo"], df["hi"] - df["n"]], fmt="none", ecolor=F.INK,
                elinewidth=F.THIN_PT, capsize=1.0, capthick=F.THIN_PT)
    ax.set_yticks(yy)
    pt = F.TICK_PT if n > 6 else F.FONT_PT
    ax.set_yticklabels([F.fit_name(x, room_mm, pt) for x in df["lineage"]], fontsize=pt)
    ax.set_ylim(n - 0.5, -0.6)
    ax.set_xlim(0, float(df["hi"].max()) * 1.05)
    ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_xlabel("crossovers")
    ax.tick_params(axis="y", length=0)


def _draw_tracts(ax, x: np.ndarray, lmin: int, nums) -> None:
    """Share of interior identical tracts longer than each length, log-log, against one exponential of the same
    mean beyond the minimum block (one age of common ancestry; shorter tracts are not called)."""
    x = np.sort(x)
    n = x.size
    surv = 1 - np.arange(n) / n
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.step(x, surv, where="post", color=F.SKY, lw=0.9)
    mean = float((x - lmin).mean())
    lo_x, hi_x = x[0] * 0.9, x[-1] * 1.25
    grid = np.geomspace(x[0], hi_x, 300)
    ymin = 0.5 / n
    ex = np.exp(-(grid - lmin) / mean)
    k = ex >= ymin
    ax.plot(grid[k], ex[k], color=F.GRAY, lw=0.7)
    F.log_axis(ax, lo_x, hi_x, "x", max_labels=3, tight=True)
    F.log_axis(ax, ymin, 1.0, "y", max_labels=4, fmt=FuncFormatter(lambda v, _: f"{100 * v:g}"))
    ax.set_ylim(ymin, 1.15)
    ax.set_ylabel("share longer (%)")
    ax.set_xlabel("identical tract length")
    j = int(np.searchsorted(grid, lmin + mean * 2.5))
    if j < grid.size and ex[j] >= ymin:
        ax.text(grid[j] * 0.85, ex[j], "one age", color=F.GRAY, fontsize=F.TICK_PT, ha="right", va="top")
    tshown = nums.add("n_tracts", n, F.count(n), "tracts.tsv", "interior identical tracts (interior True)")
    ax.text(0.03, 0.04, f"{tshown} tracts", transform=ax.transAxes, color=F.SKY, fontsize=F.TICK_PT, ha="left",
            va="bottom")
    nums.add("tract_mean", mean, F.length(mean), "tracts.tsv", "mean of extent less the minimum block")
    cv = float((x - lmin).std() / mean) if n > 1 else float("nan")
    nums.add("tract_cv", cv, F.sig(cv), "tracts.tsv", "coefficient of variation of extent less the minimum block")
    # the spread one age gives for this many tracts: CVs of samples of n exponential lengths
    rng = np.random.default_rng(PLANT_SEED)
    step = max(1, 1_000_000 // n)                        # about 8 MB of draws at a time
    null = []
    for i in range(0, CV_DRAWS, step):
        m = rng.exponential(1.0, (min(step, CV_DRAWS - i), n))
        null.append(m.std(axis=1) / m.mean(axis=1))
    null = np.concatenate(null)
    lo, hi = np.quantile(null, [(1 - F.CONF) / 2, (1 + F.CONF) / 2])
    nums.add("tract_cv_lo", float(lo), F.sig(lo), "layout", f"{F.CONF:.0%} range of the CV of n exponential lengths")
    nums.add("tract_cv_hi", float(hi), F.sig(hi), "layout", f"{F.CONF:.0%} range of the CV of n exponential lengths")


def _run_recall(run: dict) -> tuple[float, float, float, int] | None:
    """The run's recall from power.tsv's run row (scope run: weighted by callable span, with its interval) as
    (recall, lo, hi, n_detectable); None in older tables without it."""
    row = run.get("power_all") or {}
    if str(row.get("scope", "")).strip() != "run":
        return None
    v = [pd.to_numeric(pd.Series([row.get(k)]), errors="coerce").iloc[0]
         for k in ("recall", "recall_lo", "recall_hi", "n_detectable")]
    return (float(v[0]), float(v[1]), float(v[2]), int(v[3])) if np.isfinite(v).all() else None


def _power_numbers(run: dict, nums) -> None:
    """Recall of the planted crossovers: the run row's when power.tsv has one, else pooled over the rows; the
    range over pairs and single sequences (a pair's other sequences pooled are no chromosome)."""
    power = run.get("power")
    if power is not None and "scope" in power.columns:
        power = power[power["scope"].astype(str).str.strip().eq("sequence")]
    r = F.pooled_recall(power)
    own = _run_recall(run)
    if r is None and own is None:
        return
    lv = f"{F.CONF:.0%}"
    if own is not None:
        src = "power.tsv (run row)"
        nums.add("recall", own[0], F.share(own[0]), src, "share found, each sequence weighted by its callable span")
        nums.add("recall_lo", own[1], F.share(own[1]), src, f"{lv} interval, as power.tsv gives it")
        nums.add("recall_hi", own[2], F.share(own[2]), src, f"{lv} interval, as power.tsv gives it")
        nums.add("n_detectable", own[3], F.count(own[3]), src, "planted crossovers that change a pair's state")
    else:
        nums.add("recall", r["recall"], F.share(r["recall"]), "power.tsv",
                 "sum of recall x n_detectable over sum of n_detectable")
        nums.add("recall_lo", r["lo"], F.share(r["lo"]), "power.tsv",
                 f"exact binomial {lv} interval of the pooled share")
        nums.add("recall_hi", r["hi"], F.share(r["hi"]), "power.tsv",
                 f"exact binomial {lv} interval of the pooled share")
        nums.add("n_detectable", r["n"], F.count(r["n"]), "power.tsv", "planted crossovers that change a pair's state")
    if r is not None:
        nums.add("recall_rows", r["rows"], F.count(r["rows"]), "power.tsv",
                 "pairs x single sequences with planted crossovers")
        nums.add("recall_min", r["min"], F.share(r["min"]), "power.tsv", "lowest pair-sequence share")
        nums.add("recall_max", r["max"], F.share(r["max"]), "power.tsv", "highest pair-sequence share")


def interval_coverage(run: dict) -> dict | None:
    """How often the crossovers' (calibrated) intervals hold the true switch, from planted junctions not used
    to calibrate them: run.json calibration_run (over all pairs) when the run gives it, else the called pairs'
    pairs.tsv coverage (weighted by their measured junctions when run.json lists them). Keys coverage, lo, hi
    (from the count when only the count is given; None without either), n (junctions, None when unknown),
    target, short (the interval's upper end below the target; False without an interval), source. None when
    the run measured none. power.tsv interval_coverage is the 1.5-LOD core's, not the interval's, so it is not
    read here."""
    ext = run["meta"].extra or {}
    target = ext.get("interval_coverage_target")
    out = None
    cr = ext.get("calibration_run") or {}
    if cr.get("coverage") is not None and np.isfinite(float(cr["coverage"])):
        lo, hi = cr.get("coverage_lo"), cr.get("coverage_hi")
        out = {"coverage": float(cr["coverage"]), "lo": None if lo is None else float(lo),
               "hi": None if hi is None else float(hi), "n": cr.get("n_measure"), "source": "run.json"}
    else:
        pt = run.get("pairs")
        if pt is not None and not pt.empty and "coverage" in pt.columns:
            cov = pd.to_numeric(pt["coverage"], errors="coerce").to_numpy(float)
            ok = pt["called"].astype(str).str.lower().eq("true").to_numpy() & np.isfinite(cov)
            if ok.any():
                per = ext.get("calibration") or {}
                n = np.array([float((per.get(p) or {}).get("n_measure") or 0) for p in pt["pair"].astype(str)])
                w = n[ok] if (n[ok] > 0).all() else np.ones(int(ok.sum()))
                out = {"coverage": float((cov[ok] * w).sum() / w.sum()), "lo": None, "hi": None,
                       "n": int(n[ok].sum()) if (n[ok] > 0).all() else None, "source": "pairs.tsv"}
    if out is None:
        return None
    if out["hi"] is None and out["n"]:
        # an older run gives the count only: the exact binomial interval of the share, as for the others
        out["lo"], out["hi"] = F.binom_ci(int(round(out["coverage"] * out["n"])), int(out["n"]))
    out["target"] = None if target is None else float(target)
    # short only when the interval lies below the target; without an interval nothing is said about it
    out["short"] = out["target"] is not None and out["hi"] is not None and out["hi"] < out["target"]
    return out


def _coverage_numbers(run: dict, nums) -> None:
    c = interval_coverage(run)
    if c is None:
        return
    src = "run.json calibration_run" if c["source"] == "run.json" else "pairs.tsv coverage"
    # one decimal: whole percents would show 94.5% as the 95% it falls short of
    nums.add("coverage", c["coverage"], F.share(c["coverage"], 1), src,
             "planted junctions (not used to calibrate the intervals) that the crossover intervals hold")
    if c["lo"] is not None and c["hi"] is not None:
        nums.add("coverage_lo", c["lo"], F.share(c["lo"], 1), src, "95% interval of that share")
        nums.add("coverage_hi", c["hi"], F.share(c["hi"], 1), src, "95% interval of that share")
    if c["n"]:
        nums.add("coverage_n", c["n"], F.count(c["n"]), src, "planted junctions the share is measured on")
    if c["target"] is not None:
        nums.add("coverage_target", c["target"], F.share(c["target"]), "run.json interval_coverage_target",
                 "share the intervals were calibrated to hold")
    nums.add("coverage_short", bool(c["short"]), "short" if c["short"] else "met", src,
             "upper end of the share's interval (or the share) below the target")


def _coverage_text(nums) -> str:
    """' Their intervals hold X (lo to hi) of N planted junctions not used to set them[, short of the T target].'"""
    if "coverage" not in nums:
        return ""
    t = f" The crossover intervals hold {nums.shown('coverage')}"
    if "coverage_lo" in nums:
        t += f" ({nums.shown('coverage_lo')} to {nums.shown('coverage_hi')})"
    t += (f" of {nums.shown('coverage_n')} planted junctions not used to set them" if "coverage_n" in nums else
          " of the planted junctions not used to set them")
    if nums.get("coverage_short"):
        t += f", short of the {nums.shown('coverage_target')} target"
    return t + "."


# ---------------------------------------------------------------- legend text

def _haps_text(d) -> str:
    h = d["haps"]
    if not h:
        return "the lines"
    if len(h) <= 4:
        return ", ".join(h[:-1]) + " and " + h[-1] if len(h) > 1 else h[0]
    return f"{F.count(len(h))} haplotypes"


def _filter_counts(flagged: pd.DataFrame, nums) -> str:
    """'12 near gap, 6 short block': flagged crossovers by each filter they carry, most first, with a note when
    the counts add up to more than the switches (a switch may carry several filters)."""
    import re
    from collections import Counter
    c = Counter(f for v in flagged["filter"].astype(str) for f in re.split(r"[;,]", v) if f and f != "PASS")
    parts = []
    for name, k in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])):
        nums.add(f"flagged_{name}", k, F.count(k), "crossovers.tsv", f"flagged crossovers carrying the filter {name}")
        parts.append(f"{nums.shown(f'flagged_{name}')} {name.replace('_', ' ')}")
    return ", ".join(parts) + F.several_filters(c, len(flagged), "switch")


def _headline(run, d, nums) -> str:
    n = len(d["passed"])
    haps = _haps_text(d)
    if n == 0 and len(d["flagged"]):
        k = len(d["flagged"])
        by = _filter_counts(d["flagged"], nums)
        return (f"No historical crossover passed the filters between {haps}: the {nums.shown('n_flagged')} "
                f"switch{'' if k == 1 else 'es'} found {'was' if k == 1 else 'were all'} flagged ({by}), so none is "
                "counted; the flagged ones " + ("on the drawn sequences " if len(d["drawn"]) < len(d["sizes"]) else "")
                + "are drawn in gray.")
    if n == 0:
        why = ("no pair of them is a mosaic of identical and divergent stretches"
               if nums.get("n_called") == 0 else "no pair switches between identical and divergent stretches")
        return (f"No historical crossover was found between {haps}: {why}, so no ancestor's crossover is written "
                "where these genomes can be compared.")
    head = (f"Where two lines switch between sharing a recent ancestor and not, a crossover in an ancestor is "
            f"written in their genomes: {nums.shown('n_pass')} "
            f"such crossover{F.plural(n)} between {haps}")
    if "median_width" in nums:
        head += f", half placed to within {nums.shown('median_width')}"
    head += "."
    info = run.get("info") or {}
    if info.get("half_share") is not None and n >= 20:
        hs = nums.add("half_share", float(info["half_share"]), F.share(float(info["half_share"])), "work/report.json",
                      "share of the observed sequence holding half of the crossovers")
        head += f" Half of them fall in {hs} of the sequence."
    return head


def _legend_gallery(run, d, nums, tracks, geo) -> str:
    txt = []
    part = nums.get("seq_drawn") < nums.get("seq_all")
    where = (f"the {nums.shown('seq_drawn')} longest of {nums.shown('seq_all')} sequences ({nums.shown('bp_drawn')} "
             f"of {nums.shown('bp_all')})" if part else "every chromosome")
    if tracks:
        k = nums.shown("n_pairs")
        txt.append(f"{'The ' + k + ' pairs' if len(tracks) > 1 else 'The pair'} of genomes along {where} to "
                   "scale: sky blue where the two are nearly identical (a recent common ancestor), orange where "
                   "they diverge, gray (hatched where wide) where they cannot be compared")
        n_not = len(tracks) - int(nums.get("n_called"))
        if n_not > 0:
            txt[-1] += f" or the pair was not called ({F.count(n_not)}, gray name)"
        if geo.get("row_step", 1) > 1:
            txt[-1] += f"; one row per pair, every {F.every_nth(geo['row_step'])} named"
        txt[-1] += "."
    elif part:
        txt.append(f"{where[0].upper()}{where[1:]}, to scale.")
    n = len(d["passed"]) - (nums.get("xo_rest") if part else 0)
    key = "n_pass"
    if part:
        key = "xo_drawn"
        nums.add("xo_drawn", n, F.count(n), "crossovers.tsv", "PASS crossovers on the sequences drawn")
    t = f"Black ticks: the {nums.shown(key)} crossover{F.plural(n)}" if n else "No crossover to mark"
    fl = d["flagged"]
    k = int(fl["chrom"].astype(str).isin(d["drawn"]).sum()) if part and len(fl) else len(fl)
    if k:
        t += ", gray: " + (nums.add("flagged_drawn", k, F.count(k), "crossovers.tsv", "flagged on the sequences drawn")
                           if part else nums.shown("n_flagged")) + " flagged"
    txt.append(t + ".")
    if part:
        txt.append(F.rest_text(nums, "counted crossover").lstrip())
    if d.get("unnamed"):
        txt.append(d["unnamed"])
    land = run.get("landscape")
    if land is not None and not land.empty and land["evaluable"].any():
        win = run.get("window")
        wtxt = (nums.add("window", win, F.length(win), "work/report.json", "landscape window") + " windows"
                if win else "windows")
        nh, nc = (0 if df is None or df.empty else int(df["chrom"].astype(str).isin(d["drawn"]).sum())
                  for df in (run.get("hot"), run.get("cold")))
        hs = nums.add("n_hot", nh, F.count(nh), "hotspots.bed", "hot regions")
        cs = nums.add("n_cold", nc, F.count(nc), "coldspots.bed", "cold regions")
        lv = nums.shown("ci_level")
        t = f"Beneath: crossovers per Mb in {wtxt} with {lv} interval, against the chromosome's mean (gray)"
        if "landscape_cut" in nums and nums.get("landscape_cut") > 0:
            k = nums.get("landscape_cut")
            t += (f"; a caret marks the {nums.shown('landscape_cut')} interval{F.plural(k)} that "
                  f"reach{'es' if k == 1 else ''} above the scale")
        if nh or nc:
            t += f"; {hs} hot and {cs} cold regions"
        txt.append(t + ".")
    return " ".join(txt)


def _legend_region(d, ex, showing, nums) -> str:
    k = len(showing)
    other = len(d["pairs"]) - k
    lin = str(ex["lineage"]) if "lineage" in ex.index else ""
    sw = nums.add("example_pairs_switching", k, F.count(k), "crossovers.tsv", "pairs drawn that switch at the example")
    lead = F.example_lead(len(d["passed"]), "crossover", "nearest the median width, evidence and LOD")
    t = (f"{lead} ({ex['event_id']}): every SNV difference of each pair as a tick on the color of its stretch. {sw} "
         f"pair{'s' if k != 1 else ''} switch{'' if k != 1 else 'es'} here")
    if other:
        n = nums.add("example_pairs_not", other, F.count(other), "pairs.tsv", "pairs drawn that do not switch there")
        t += f", {n} do{'es' if other == 1 else ''} not"
    if lin and lin not in ("unresolved", "nan"):
        t += f": the crossover lies in {lin}'s ancestry"
    t += ". Black bar: its interval; dashed box: the zoom in the next panel."
    return t


def _legend_zoom(ex, nums) -> str:
    w = nums.add("example_width_text", float(ex["end"] - ex["start"]), F.length(ex["end"] - ex["start"]),
                 "crossovers.tsv", "width of the example's interval (end - start)")
    t = (f"The same crossover at base scale: the SNVs place the switch within the {w} black bar (dotted "
         "edges), where the identical stretch of each pair meets its divergent one")
    core = _core(ex)
    if core is not None:
        c = nums.add("example_core", core[1] - core[0], F.length(core[1] - core[0]), "crossovers.tsv",
                     "width of the example's core (core_end - core_start)")
        t += f"; its thick part, {c}, is the most likely place"
    return t + "."


def _legend_aligned(d, al, nums) -> str:
    n = nums.shown("aligned_rows")
    one = nums.get("aligned_rows") == 1
    t = ("The crossover as a row (its interval's edges white), aligned at the middle of its interval"
         if one else
         f"All {n} crossovers, one row each (narrowest interval on top, its edges white), aligned at the middle "
         "of their interval")
    t += " with the divergent side left, colored by SNVs per kb of comparable sequence"
    if al["plant"] is not None:
        m = nums.shown("planted_rows")
        t += "; beside " + ("it" if one else "them")
        if al["mode"] == "called":
            t += (f" the {m} planted crossover{F.plural(nums.get('planted_rows'))} the run found (a divergent "
                  "and an identical stretch of "
                  "one pair joined), drawn the same way at the switch the run called")
            if "planted_missed" in nums and nums.get("planted_missed") > 0:
                t += f", while {nums.shown('planted_missed')} that could be found were missed"
        else:
            t += (f" {m} planted crossover{F.plural(nums.get('planted_rows'))} (a divergent and an identical "
                  "stretch of one pair joined) "
                  "aligned at the junction itself, so the edge of the planted rows is sharp by construction")
    t += ". Gray: no sequence to compare."
    ri, rd = _rate_medians(d)
    if "short_identical" in nums and np.isfinite(ri) and nums.get("short_identical") * rd >= ri:
        t += (f" SNVs rise again at the right because {nums.shown('short_identical')} of the identical stretches "
              f"are shorter than {nums.shown('half_window')} and end there at the next switch.")
    if nums.get("aligned_rows") >= F.MIN_CURVE:
        t += " Top: mean SNVs per kb (gray line: the other set)."
    return t


def _legend_lineage(nums) -> str:
    return (f"Crossovers per lineage, the line or group of lines whose ancestor carried it, with "
            f"{nums.shown('ci_level')} intervals: "
            f"{nums.shown('n_assigned')} ({nums.shown('share_assigned')}) could be assigned to one, "
            f"{nums.shown('n_unresolved')} could not.")


def _legend_tracts(run, nums) -> str:
    t = (f"Lengths of {nums.shown('n_tracts')} identical tracts between two crossovers (sky blue; none is shorter "
         f"than the {nums.shown('min_block')} minimum block) against one exponential of the same mean beyond it "
         f"(gray, one age of common ancestry). Their spread beyond the minimum is {nums.shown('tract_cv')} times "
         f"the mean, where one age gives {nums.shown('tract_cv_lo')} to {nums.shown('tract_cv_hi')} for this many "
         "tracts")
    cv, lo, hi = nums.get("tract_cv"), nums.get("tract_cv_lo"), nums.get("tract_cv_hi")
    t += (": the tracts are of many ages." if cv > hi else
          ": the tracts are more alike in length than one age gives." if cv < lo else
          ", as one age gives.")
    ck = run.get("clock")
    if ck is not None and not ck.empty and "breakpoints_per_snv" in ck.columns:
        row = ck[ck["pair"].astype(str) == "all"]
        if len(row):
            v = pd.to_numeric(row["breakpoints_per_snv"], errors="coerce").iloc[0]
            if np.isfinite(v):
                vs = nums.add("clock", float(v), F.sig(v), "clock.tsv", "breakpoints_per_snv of row all")
                t += (f" They hold {vs} crossovers per new mutation (crossovers per SNV difference, the ratio of "
                      "crossover to mutation rate, r/μ")
                if {"breakpoints_per_snv_lo", "breakpoints_per_snv_hi"} <= set(row.columns):
                    lo = pd.to_numeric(row["breakpoints_per_snv_lo"], errors="coerce").iloc[0]
                    hi = pd.to_numeric(row["breakpoints_per_snv_hi"], errors="coerce").iloc[0]
                    if np.isfinite(lo) and np.isfinite(hi):
                        a = nums.add("clock_lo", float(lo), F.sig(lo), "clock.tsv", "95% interval, row all")
                        b = nums.add("clock_hi", float(hi), F.sig(hi), "clock.tsv", "95% interval, row all")
                        t += f", {nums.shown('ci_level')} interval {a} to {b}"
                t += ")."
    return t


def _legend_precision(nums, n_pass: int) -> str:
    if n_pass >= F.MIN_CURVE:
        t = (f"Share of the crossovers placed within each interval width (green): half within "
             f"{nums.shown('median_width')}, {nums.shown('p90_level')} within {nums.shown('p90_width')}.")
    else:
        t = f"Interval width of each crossover (green ticks; too few for a curve): half within " \
            f"{nums.shown('median_width')}."
    if "planted_share" in nums:
        sh = f"{nums.shown('planted_share')} ({nums.shown('planted_share_lo')} to {nums.shown('planted_share_hi')})"
        each = ", each sequence weighted by its callable length" if "planted_weighted" in nums else ""
        if nums.get("planted_found") >= F.MIN_CURVE:
            t += (f" Pink: the {nums.shown('planted_detectable')} planted crossovers that could be found, placed "
                  f"within each width; the curve ends at the share found{each}, {sh}.")
        else:
            t += (f" Of {nums.shown('planted_detectable')} planted crossovers that could be found, {sh} were "
                  f"found{each}.")
    elif "recall" in nums:
        t += (f" Of {nums.shown('n_detectable')} planted crossovers that could be found, {nums.shown('recall')} "
              f"({nums.shown('recall_lo')} to {nums.shown('recall_hi')}) were found")
        t += "."
    return t + _coverage_text(nums)


def _not_shown(run, d, has_snv, can_snv, lineage, tracts, power, planted, nums) -> list[str]:
    out = []
    if (run.get("meta").design == "genomes"):
        out.append("Not shown: rates per generation, since historical crossovers built up over an unknown number of "
                   "generations")
    extra = []
    if run.get("pairs") is None and d["pairs"]:
        extra.append("which pairs were called (no pairs.tsv: every pair with blocks is drawn as called)")
    if len(d["passed"]) and not can_snv:
        why = ("the run did not record its minimum block" if d["lmin"] <= 0 else "pair files absent" if not has_snv
               else F.no_example_reason("crossover", bool(d["files"].get("nocall")),
                                        len(d["drawn"]) < len(d["sizes"])))
        extra.append(f"the SNVs of single crossovers ({why})")
    if len(d["passed"]) and planted is None and (power is None or power.empty):
        extra.append("planted crossovers (no power.tsv)")
    if len(d["passed"]) and lineage is None and d["haps"]:
        extra.append("lineages (no crossover could be assigned to one)")
    if tracts is None and len(d["passed"]):
        why = ("no tracts.tsv" if run.get("tracts") is None else
               "the run did not record its minimum block" if d["lmin"] <= 0 else
               f"fewer than {nums.add('min_tracts', MIN_TRACTS, F.count(MIN_TRACTS), 'layout', 'MIN_TRACTS')} "
               "identical tracts between two crossovers")
        extra.append(f"tract lengths ({why})")
    if extra:
        out[-1] += "; nor " + ", ".join(extra)
    if out:
        out[-1] += "."
    return out
