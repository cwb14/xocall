"""Detection power of the family caller, measured by planting crossovers into the data itself.

A planted crossover joins the observations of one offspring left of a point x to those of another offspring
of the same track right of x; x lies inside the exposure of both (and in one phased segment), so every
place a real crossover would be counted can be planted. Where the two carry different haplotypes at x the
join is a crossover with known position; it is detectable. The joined offspring is decoded exactly as the
real ones (same emissions, fitted rate and filters).
Whether two donors differ at x is read from their decoded blocks of LOD_MIN or more at the loci next to x.
Where one of them has none there (x inside its own crossover interval, or a weak stretch: the hard places),
the join counts with the chance that two offspring differ, differ_chance (1/2 for two haplotypes, 5/8 for
f2 dosages), in n_detectable and, when a PASS call holds x, in the recalled ones.
n_detectable = the expected number of detectable joins (joins known to differ plus those weights; not a
whole number); recall = the recalled ones over n_detectable; recall_lo, recall_hi = its exact binomial 95%
interval (on the rounded counts); false_hit = share of joins known to be between the same haplotype
(nothing to find) that still get a PASS call holding x; median_width = median interval width of the
recalled ones; real_median_width = that of the chromosome's PASS calls (here before the flags of qc; the
pipeline puts in the final ones). Planting is uniform in bp over the exposure, so planted crossovers fall more
often in wide marker gaps than real ones. The real data keep their marker density, depth, errors and allele
balance. One crossover is planted at a time: pairs whose block is too short for two crossovers (call.py) are
not part of the recall.
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import call

COLUMNS = ["chrom", "n_planted", "n_detectable", "recall", "recall_lo", "recall_hi", "median_width",
           "real_median_width", "false_hit"]
PLANTED_COLUMNS = ["chrom", "track", "unit_left", "unit_right", "pos", "weight", "found", "start", "end"]
PLANTED_HEADER = (
    "# planted crossovers behind power.tsv, one row each: the observations of unit_left before pos joined to those",
    "# of unit_right from pos on (0-based), along one track",
    "# weight: 1 = the two carry different haplotypes at pos, 0 = the same one (nothing to find), else the chance",
    "# that two offspring differ (one of them is not decoded there). In power.tsv n_detectable = sum of weight,",
    "# recall = sum of weight where found over it, false_hit = share found where weight is 0",
    "# found: a PASS crossover holds pos; start, end: its interval (0-based, half-open), NA when not found",
)
_TRIES = 50            # draws per planted crossover before giving up on finding two offspring seen at one place


def empty_row(chrom: str) -> tuple:
    """A power row for a chromosome where nothing could be planted."""
    return (chrom, 0, 0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)


def differ_chance(cross: str, het: float | None = None) -> float:
    """Chance that two offspring of the family are in different states at one place: 1 - sum of the squared
    state shares. Two equally likely haplotypes 1/2; f2 dosages 1/4, 1/2, 1/4: 5/8; ril lines homozygous
    either way with a heterozygous share het: 1 - 2 ((1 - het) / 2)^2 - het^2."""
    if cross == "f2":
        share = np.array([0.25, 0.5, 0.25])
    elif cross == "ril":
        h = call.fc.RIL_HET_START if het is None else float(het)
        share = np.array([(1 - h) / 2, h, (1 - h) / 2])
    else:
        share = np.array([0.5, 0.5])
    return float(1.0 - (share ** 2).sum())


def _state_at(blocks: tuple, pos: int):
    """Decoded state (index) of a unit's blocks of LOD_MIN or more (starts, ends, states) at a position, or None."""
    start, end, state = blocks
    at = np.flatnonzero((start <= pos) & (end > pos))
    return int(state[at[0]]) if at.size == 1 else None


def planted(m, tracks: list, tc, cross: str, em: dict, n: int, seed: int = 0,
            joins: list | None = None) -> pd.DataFrame:
    """One row (COLUMNS) for the chromosome of m: n crossovers planted between pairs of its offspring.
    tc: the TrackCalls of this chromosome (fitted rates, blocks and observed spans are reused). joins: a list to
    which every planted crossover is added, as a tuple of PLANTED_COLUMNS."""
    chrom = m.chrom
    rng = np.random.default_rng(seed)
    spans: dict[str, list] = {}
    for u, name, s0, e0, _ in tc.observable:
        spans.setdefault(name, []).append((u, int(s0), int(e0)))
    names = sorted(spans)
    reach = {k: np.cumsum([e - s for _, s, e in v]) for k, v in spans.items()}     # bp of exposure before each end
    real = tc.crossovers.loc[tc.crossovers["filter"] == "PASS", "width"] if len(tc.crossovers) else pd.Series([])
    real_w = float(real.median()) if len(real) else np.nan
    if not names or n <= 0:
        return pd.DataFrame([empty_row(chrom)[:7] + (real_w, np.nan)], columns=COLUMNS)
    units = list(m.samples)
    code = {s: i for i, s in enumerate(call.labels(cross))}
    by_name = {}
    for t in tracks:
        L, first, last, seg, _, _ = call.track_loglik(m, t, em, cross)
        for a0, a1 in call._stretches(seg):
            lbl = call.segment_label(cross, t.name, seg[a0], tc.params.get("segment_names"))
            by_name.setdefault(lbl, []).append((L[a0:a1], first[a0:a1], last[a0:a1]))
    good = tc.blocks[tc.blocks["lod"] >= call.fc.LOD_MIN]
    blocks = {k: (g["start"].to_numpy(), g["end"].to_numpy(), np.array([code[str(x)] for x in g["state"]]))
              for k, g in good.groupby(["unit", "track"], sort=False)}
    n_planted = same = false = 0
    n_det = hits = 0.0
    widths = []
    for _ in range(n):
        for _ in range(_TRIES):
            name = names[int(rng.integers(len(names)))]
            lst = spans[name]
            at = int(rng.integers(reach[name][-1]))            # a base of the exposure, then another offspring there
            k = int(np.searchsorted(reach[name], at, side="right"))
            a = lst[k]
            x = a[2] - int(reach[name][k] - at)
            others = [b for b in lst if b[0] != a[0] and b[1] <= x < b[2]]
            if others:
                b = others[int(rng.integers(len(others)))]
                break
        else:
            continue
        piece = next(((L, f, la) for L, f, la in by_name.get(name, []) if f.size and f[0] < x <= la[-1]), None)
        if piece is None:
            continue
        L, first, last = piece
        i, j = units.index(a[0]), units.index(b[0])
        left = first < x
        if not left.any() or left.all():
            continue
        chim = np.where(left[:, None], L[:, i], L[:, j])
        inf = np.flatnonzero(np.ptp(chim, axis=1) > call._NO_INFO)
        label = name
        prm = tc.params[label]
        r = prm.get("rate_per_bp_line", prm["rate_per_bp"])
        n_planted += 1
        bi, bj = blocks.get((a[0], label)), blocks.get((b[0], label))
        lpos, rpos = int(last[left][-1]), int(first[~left][0])
        si = _state_at(bi, lpos) if bi is not None else None
        sj = _state_at(bj, rpos) if bj is not None else None
        bl, _, kept = call.call_unit(chim[inf], first[inf], last[inf], r, cross, prm.get("het_share"))
        found = None
        if bl:
            rows, _, _ = call.crossovers_of(bl, chim[inf], first[inf], last[inf], kept, r, cross)
            for rs, re_, *_rest, filt, _copies in rows:
                if filt == "PASS" and rs <= x <= re_:
                    found = re_ - rs
                    where = (rs, re_)
                    break
        if si is None or sj is None:
            wt = differ_chance(cross, prm.get("het_share"))
            n_det += wt
            if found is not None:
                hits += wt
                widths.append(found)
        elif si != sj:
            wt = 1
            n_det += 1
            if found is not None:
                hits += 1
                widths.append(found)
        else:
            wt = 0
            same += 1
            false += found is not None
        if joins is not None:
            joins.append((chrom, name, a[0], b[0], x, wt, found is not None,
                          *(where if found is not None else (None, None))))
    recall = min(hits / n_det, 1.0) if n_det else np.nan
    if n_det:
        k, m = int(round(hits)), max(int(round(n_det)), 1)
        ci = stats.binomtest(min(k, m), m).proportion_ci(confidence_level=0.95, method="exact")
        lo, hi = float(ci.low), float(ci.high)
    else:
        lo = hi = np.nan
    return pd.DataFrame([(chrom, n_planted, n_det, recall, lo, hi, float(np.median(widths)) if widths else np.nan,
                          real_w, false / same if same else np.nan)], columns=COLUMNS)
