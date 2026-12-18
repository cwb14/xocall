"""Overview figure of a family run: the crossovers of each meiosis.

Panels, each left out when its data are absent (the page closes up):
  painted chromosomes: every offspring's chromosomes painted by the parental haplotype it received (graphical
    genotypes), one block of rows per parent (one block of plants where a plant holds both meioses), every
    crossover a tick in its row, flagged offspring pale and last; the landscape in cM/Mb beneath;
  one typical crossover (chosen by rule): the evidence at every locus of that offspring and of its sibs from the
    same parent, over its interval and the loci around it;
  crossovers per chromosome in one meiosis against chance (Poisson with each chromosome's own mean);
  the genetic map against the physical one, every crossover a step, with the line of even recombination;
  coincidence of crossovers against their distance, where the run measured it;
  the share of crossovers placed within each interval width, and of planted ones where the run kept them.
"""
import math
import os

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from scipy import stats

from ..biology import summary
from ..family import _constants as FC
from . import figure as F

DISPLAY_LOCI = 25
# loci of the crossover's track shown on each side of the example's interval (at the track's mean spacing): enough
# that the haplotype on each side reads as a run of like evidence over the odd wrong call
ROW_MAX_MM = 2.4
# tallest painted row: a 7-pt name and a little air; a family of a few offspring is not drawn as wide bands
ROW_MIN_MM = 0.05
# shelves are added for chromosome width only while rows stay this tall (about one pixel of the 600-dpi raster);
# rows sorted by haplotype path change little from one to the next, so averaging two into a pixel loses little,
# and rows are never dropped
CHROM_MIN_MM = 25.0
# narrowest chromosome on a shelf: wide enough that its ends and its middle are told apart at a glance
BLOCK_GAP_MM = 1.0
# space between the blocks of rows of the two parents
VEIL = 0.35
# share of the ink kept in the rows of flagged offspring: visible, clearly set aside
TICK_MM = 0.12
# narrowest crossover tick in a painted row: the 0.3-pt line of the thinnest marks
EX_ROW_MM = 2.4
# height of the example offspring's row: one 7-pt name
SIB_ROWS_MM = 44.0
# most height given to the sibs' rows under the example (a family of 18 keeps named rows)
PALE = 0.3
# ink of the decoded haplotype behind the evidence ticks of the example panel
FILTER_WORDS = {
    "shared_breakpoint": "shared by more offspring at one place than recombination allows",
    "ambiguous_parent": "where the parent it came from cannot be told",
    "close_pair": "in pairs less than {close} apart, usually one gene read wrongly",
    "low_support": "with too few loci on a side",
    "near_end": "near a chromosome end",
    "too_little_data": "in an offspring with too few reads to show most crossovers",
    "mixed_sample": "in a sample mixed with a second genome",
    "not_inbred": "in a line less inbred than its family",
    "outlier_count": "in an offspring with more or fewer crossovers than the family's rate allows",
}
# the family door's filter values in plain words for the legend ({close}: the door's CLOSE_PAIR_BP); any other
# value is flagged all the same and named as written (underscores read as spaces)
NAME_MIN_CHARS = 7
# a name shortened in the middle keeps at least this many characters (three at each end around the ellipsis), or
# it is not shown: fewer rarely tell two names apart
LABEL_X_MM = 4.0
# block names (when rows carry offspring names) start this far from the page edge, clear of the panel letter
PLANTED_COLUMNS = ["chrom", "track", "unit_left", "unit_right", "pos", "weight", "found", "start", "end"]
# work/planted.tsv as the figure reads it: one row per planted join; weight = 1 when the two donors differ at pos,
# their chance to differ when one of them is undecided there, 0 when they are alike (nothing to find); found: a
# PASS call holds pos; start, end: that call's interval (0-based, half-open)
STATE_CODE = {"a": 0, "0": 0, "het": 1, "1": 1, "b": 2, "2": 2}
# decoded states of blocks.tsv.gz: haplotype a / dosage 0 (both copies from parent 1 of an inbred cross), het /
# dosage 1, b / dosage 2
COINC_MIN_EXPECTED = 5
# coincidence is drawn only at distances where chance expects at least 5 pairs, the usual floor for a ratio of
# observed to expected counts
COINC_CAP = 3.0
# top of the coincidence axis: three times chance is far beyond any interference question; higher intervals get a caret
PATH_GRID = 200
# switch positions are compared in cells of 1/PATH_GRID of the chromosome (half a percent, under a millimeter as
# drawn): switches that look aligned count as aligned, and the next switch sorts the rows
TWO_MEIOSES = ("f2", "ril")
# crosses whose one track holds both meioses of a plant (dosage states)

HET = "#F4EB7A"
# heterozygous stretches (F2, inbred lines): a category of its own, flat at every row height so it never reads as
# a mixture of neighbors; the Okabe-Ito yellow (#F0E442, neither gray, the scaffold, nor green, the measures) at
# 75%, since at full strength it covers half of an F2 and outshouts the homozygous blocks (tried: #F0E442, this,
# #F7F0A6, which in panel B fades toward white, the color of nothing decoded)
PALE_HET = 0.6
# ink of the heterozygous background in the example panel: yellow at PALE would be all but white (not decoded)
PHASE_BREAK = ("parents_alike", "segment_boundary")
# nocall.bed reasons across which the two sides could not be linked (colors may swap there)
WIDTH_TEST_P = 0.05
# two-sided rank-sum level at which real and planted crossovers differ in width, and in the marker gap around
# them: the conventional 5%


# ---------------------------------------------------------------- reading

def _left_out(flags) -> bool:
    """Whether a samples.tsv flags value leaves the offspring out of the counts: any flag but 'none', unless the
    flags hold 'kept' (named with --keep-sample: counted, its flags shown for the record)."""
    words = {w.strip() for w in str(flags if isinstance(flags, str) else "none").split(",")} - {"", "none"}
    return bool(words) and "kept" not in words


def _phase_break_bed(d: dict) -> pd.DataFrame:
    """Stretches of nocall.bed whose reason is in PHASE_BREAK (chrom, start, end; 0-based half-open)."""
    path = d["files"].get("nocall")
    parts = []
    if path:
        for ch in F.iter_bed(path, names=["chrom", "start", "end", "reason"]):
            parts.append(ch[ch["reason"].astype(str).isin(PHASE_BREAK)][["chrom", "start", "end"]])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["chrom", "start", "end"])


def _eligible(d: dict, half: float, nums) -> pd.Series:
    """Which crossovers may be the example in a family: of an offspring counted; the only crossover of its own
    chromosome (offspring and parent, counted or flagged) within the display window, so that its row switches
    once; and at least one display width (its interval plus half on each side) from a stretch whose two sides
    could not be linked. Sibs may switch at the same place: whether too many do for recombination is the run's
    shared_breakpoint test, and those are flagged, never chosen."""
    xo = d["xo"]
    counted = ((xo["filter"] == "PASS") & ~xo["unit"].isin(d["flagged"])).to_numpy()
    ok = pd.Series(~xo["unit"].isin(d["flagged"]).to_numpy(), index=xo.index)
    out = {"chromatid": 0, "phase": 0}
    breaks = _phase_break_bed(d)
    for c, g in xo.groupby(xo["chrom"].astype(str)):
        s, e = g["start"].to_numpy(np.int64), g["end"].to_numpy(np.int64)
        # another crossover of this offspring and parent within the display window (sorted by offspring, parent
        # and start: the next one starts after this one, the ends of all before it are in their running maximum)
        key = (g["unit"].astype(str) + "\t" + g["track"].astype(str)).to_numpy()
        o = np.lexsort((s, key))
        ks, so, eo = key[o], s[o], e[o]
        same_next = np.r_[ks[1:] == ks[:-1], False]
        same_prev = np.r_[False, ks[1:] == ks[:-1]]
        nxt = np.r_[so[1:], 0]
        prv = np.r_[0, pd.Series(eo).groupby(ks).cummax().to_numpy()[:-1]]
        alone = np.empty(len(g), bool)
        alone[o] = ~(same_next & (nxt < eo + half)) & ~(same_prev & (prv > so - half))
        far = np.ones(len(g), bool)
        b = breaks[breaks["chrom"].astype(str) == c]
        for bs, be in zip(b["start"].to_numpy(np.int64), b["end"].to_numpy(np.int64)):
            far &= np.maximum(np.maximum(bs - e, s - be), 0) >= 2 * half + (e - s)
        cand = counted[xo.index.get_indexer(g.index)]
        out["chromatid"] += int((cand & ~alone).sum())
        out["phase"] += int((cand & alone & ~far).sum())
        ok.loc[g.index] &= alone & far
    n_out = sum(out.values())
    rule = "alone on its chromatid in the window, away from phase breaks"
    nums.add("example_family_rule", rule, rule, "layout",
             "family examples also: offspring counted; no other crossover of the same offspring and parent within "
             "the display window; at least one display width (interval + 2 x display_half) from a nocall stretch "
             "whose reason is parents_alike or segment_boundary")
    nums.add("example_family_excluded", n_out, F.count(n_out), "crossovers.tsv + nocall.bed",
             "counted crossovers this family rule leaves out")
    for k, why in (("chromatid", "another crossover of the same offspring and parent in the window"),
                   ("phase", "within a display width of a phase break")):
        nums.add(f"example_out_{k}", out[k], F.count(out[k]), "crossovers.tsv + nocall.bed", why)
    return ok


def _blocks(path: str | None, chroms: list[str]) -> dict:
    """{(chrom, track): {unit: (starts, ends, codes)}} from blocks.tsv.gz read in chunks (codes: STATE_CODE)."""
    out: dict = {}
    if not path:
        return out
    parts: dict = {}
    want = ["chrom", "unit", "track", "start", "end", "state"]
    if not set(want) <= set(pd.read_csv(path, sep="\t", nrows=0, comment=None).columns):
        return out                                      # not a family blocks table: drawn as absent
    for ch in F.iter_table(path, columns=want):
        ch = ch[ch["chrom"].isin(chroms)]
        code = ch["state"].astype(str).map(STATE_CODE)
        ch = ch.assign(code=code)[code.notna()]
        for (c, t, u), g in ch.groupby([ch["chrom"], ch["track"].astype(str), ch["unit"].astype(str)], sort=False):
            parts.setdefault((c, t), {}).setdefault(u, []).append(
                (g["start"].to_numpy(np.int64), g["end"].to_numpy(np.int64), g["code"].to_numpy(np.int8)))
    for key, units in parts.items():
        d = {}
        for u, lst in units.items():
            s = np.concatenate([a[0] for a in lst])
            e = np.concatenate([a[1] for a in lst])
            k = np.concatenate([a[2] for a in lst])
            o = np.argsort(s, kind="stable")
            d[u] = (s[o], e[o], k[o])
        out[key] = d
    return out


def _phased_path(run: dict, chrom: str) -> str | None:
    p = os.path.join(run["work"], f"phased.{chrom}.npz")
    return p if os.path.exists(p) else None


def _loci_spacing(run: dict, chroms: list[str], sizes: dict) -> float | None:
    """Mean distance between loci of one track: the median over chromosomes and tracks of length / loci."""
    sp = []
    for c in chroms:
        p = _phased_path(run, c)
        if p is None:
            continue
        with np.load(p, allow_pickle=False) as z:
            tr = z["track"]
        sp += [sizes[c] / n for n in np.unique(tr, return_counts=True)[1] if n]
    return float(np.median(sp)) if sp else None


# ---------------------------------------------------------------- rows

def _path_key(blk, cell: float = 1.0) -> tuple:
    """Sort key of one row on one chromosome: the haplotype at the left end, then each switch (its cell of `cell`
    bp) and the haplotype after it, left to right; math.inf closes it (a row that switches sorts before one that
    does not)."""
    if blk is None or not len(blk[0]):
        return (math.inf,)
    s, e, k = blk
    key = [int(k[0])]
    for j in range(1, len(k)):
        if k[j] != k[j - 1]:
            key += [int((int(e[j - 1]) + int(s[j])) / 2 // cell), int(k[j])]
    return tuple(key) + (math.inf,)


def _cell(blk: dict) -> float:
    """Size of the cells in which switch positions are compared: the decoded length over PATH_GRID."""
    ends = [int(v[1][-1]) for v in blk.values() if len(v[1])]
    return max(1.0, max(ends) / PATH_GRID) if ends else 1.0


def row_order(blk: dict, units: list[str], flagged=frozenset(), keys: dict | None = None) -> list[str]:
    """Units sorted by their haplotype path (_path_key of blk[unit], or keys[unit] when given), flagged units last;
    ties keep the given order."""
    pos = {u: i for i, u in enumerate(units)}
    cell = _cell(blk)

    def key(u):
        k = keys[u] if keys is not None else _path_key(blk.get(u), cell)
        return (u in flagged, k, pos[u])
    return sorted(units, key=key)


def _cover2d(rows: np.ndarray, starts: np.ndarray, ends: np.ndarray, n_rows: int, px_bp: float,
             n_px: int) -> np.ndarray:
    """(n_rows, n_px) share of each pixel [j px_bp, (j+1) px_bp) covered by the intervals of each row
    (intervals of one row do not overlap)."""
    cov = np.zeros((n_rows, n_px + 2))
    if not len(starts):
        return cov[:, :n_px]
    f0 = np.clip(starts / px_bp, 0, n_px)
    f1 = np.clip(ends / px_bp, 0, n_px)
    i0, i1 = np.floor(f0).astype(np.int64), np.floor(f1).astype(np.int64)
    same = i0 == i1
    np.add.at(cov, (rows[same], i0[same]), (f1 - f0)[same])
    d = ~same
    np.add.at(cov, (rows[d], i0[d]), i0[d] + 1 - f0[d])
    np.add.at(cov, (rows[d], i1[d]), f1[d] - i1[d])
    full = np.zeros((n_rows, n_px + 3))
    np.add.at(full, (rows[d], i0[d] + 1), 1.0)
    np.add.at(full, (rows[d], i1[d]), -1.0)
    cov += np.cumsum(full, axis=1)[:, : n_px + 2]
    return np.clip(cov[:, :n_px], 0, 1)


def _rgb(color) -> np.ndarray:
    return np.array(to_rgb(color), dtype=np.float32)


# ---------------------------------------------------------------- data

def _collect(run: dict, nums: F.Numbers) -> dict:
    meta = run["meta"]
    ext = meta.extra or {}
    cross = str(meta.cross or "")
    sizes = {str(c): int(n) for c, n in meta.chrom_sizes.items()}
    chroms = list(sizes)
    files = F.run_files(run)
    xo = run["crossovers"]
    if xo is None:
        xo = pd.DataFrame(columns=["chrom", "start", "end", "mid", "width", "unit", "track", "filter"])
    xo = xo.assign(unit=xo["unit"].astype(str) if "unit" in xo else "",
                   track=xo["track"].astype(str) if "track" in xo else "",
                   filter=xo["filter"].astype(str) if "filter" in xo else "PASS")
    smp = run.get("samples")
    units, flagged = [], set()
    dropped = {str(u) for u in ext.get("dropped_duplicates") or []}      # merged into their twin: not offspring
    if smp is not None and len(smp):
        role = smp["role"].astype(str) if "role" in smp else pd.Series("offspring", index=smp.index)
        s = smp[role.isin(["offspring", "gametes"])]
        if "duplicate_of" in s:
            dof = s["duplicate_of"]
            dropped |= set(s.loc[dof.notna() & (dof.astype(str).str.strip() != ""), "sample"].astype(str))
        units = [u for u in s["sample"].astype(str) if u not in dropped]
        if "left_out" not in ext and "flags" in s:                         # a run.json from before left_out
            flagged = set(s.loc[s["flags"].map(_left_out), "sample"].astype(str))
    if "left_out" in ext:          # the run's own verdict: without samples kept on request, with merged duplicates
        flagged = {str(x.get("sample")) for x in ext["left_out"] or [] if isinstance(x, dict)}
    else:
        flagged |= {str(u) for u in ext.get("flagged_samples") or []}
        flagged -= {str(x.get("sample")) for x in ext.get("kept_samples") or [] if isinstance(x, dict)}
    flagged -= dropped
    blocks = _blocks(files.get("blocks"), chroms)
    seen = list(dict.fromkeys([u for d in blocks.values() for u in d] + xo["unit"].tolist()))
    units = units + [u for u in seen if u not in units]
    flagged &= set(units)
    track_names = [str(t) for t in ext.get("tracks") or []]
    present = list(dict.fromkeys([t for (_, t) in blocks] + xo["track"].tolist()))
    tracks = [t for t in track_names if t in present] + sorted(t for t in present if t not in track_names)
    if not tracks:
        tracks = track_names[:1] or ["cross"]
    passed = xo[(xo["filter"] == "PASS") & ~xo["unit"].isin(flagged)]
    n_units, n_fl = len(units), len(flagged)
    # the offspring counted, as summary.md counts them (run.json n_units minus left_out), else as drawn
    n_c = summary._counted(meta) if "left_out" in ext and meta.n_units else n_units - n_fl
    per = float(meta.meioses_per_unit or (2 if cross in ("f1", "f2", "ril") else 1))
    n_mei = per * n_c
    d = dict(meta=meta, ext=ext, cross=cross, sizes=sizes, chroms=chroms, files=files, xo=xo, passed=passed,
             flagged_xo=xo[xo["filter"] != "PASS"], units=units, flagged=flagged, blocks=blocks, tracks=tracks,
             per=per, two=cross in TWO_MEIOSES, pn=F.parent_names(meta))
    nums.add("n_units", n_units, F.count(n_units), "samples.tsv", "offspring (or gametes) of the family")
    nums.add("n_flagged_units", n_fl, F.count(n_fl), "run.json left_out (else samples.tsv flags)",
             "offspring left out of the counts; drawn pale")
    nums.add("n_counted_units", n_c, F.count(n_c), "run.json n_units - left_out (as summary.md)",
             "offspring counted")
    nums.add("n_meioses", n_mei, F.count(n_mei), "run.json", "meioses_per_unit x offspring counted")
    nums.add("n_pass", int((xo["filter"] == "PASS").sum()), F.count((xo["filter"] == "PASS").sum()),
             "crossovers.tsv", "rows with filter PASS")
    nums.add("n_flagged", int((xo["filter"] != "PASS").sum()), F.count((xo["filter"] != "PASS").sum()),
             "crossovers.tsv", "rows with another filter (drawn gray, not counted)")
    nums.add("n_chroms", len(chroms), F.count(len(chroms)), "run.json", "chrom_sizes")
    nums.add("ci_level", F.CONF, F.share(F.CONF), "layout", "level of every interval drawn or given")
    if len(passed):
        w = passed["width"].to_numpy(float)
        nums.add("median_width", float(np.median(w)), F.length(np.median(w)), "crossovers.tsv",
                 "median width of PASS crossovers")
        nums.add("p90_width", float(np.quantile(w, 0.9)), F.length(np.quantile(w, 0.9)), "crossovers.tsv",
                 "90th percentile of PASS widths")
        nums.add("p90_level", 0.9, "90%", "layout", "share of PASS crossovers within p90_width")
    return d


def _group_label(d: dict, track: str) -> tuple[str, str]:
    """Name of a block of rows and its size line ('parent A', '19 meioses')."""
    n = len(d["units"])
    cross = d["cross"]
    if cross == "f1":
        name = d["pn"].get(track, f"parent {track}")
        return name, f"{F.count(n)} {'meiosis' if n == 1 else 'meioses'}"
    noun = {"f2": ("F2 plant", "F2 plants"), "ril": ("line", "lines"), "bc": ("plant", "plants"),
            "dh": ("doubled haploid", "doubled haploids"), "gametes": ("gamete", "gametes")}.get(
        cross, ("offspring", "offspring"))
    return f"{F.count(n)} {noun[0] if n == 1 else noun[1]}", ""


# ---------------------------------------------------------------- the painted chromosomes: plan

SH = {"name": 2.4, "gap": 0.6, "strip": 5.0, "bars": 1.6, "space": 2.2, "axis": 8.0}
# heights (mm) of the parts of a shelf, as in the genomes figure: chromosome name row, gap above the landscape strip,
# the strip, hot and cold bars, space between shelves, and the Mb ruler above a lone chromosome
KEY_STEP_MM = 2.6
# line spacing of the block names and color key in the name column (one 6-pt line and a little air)


def _fixed_mm(n_groups: int, has_land: bool) -> float:
    return SH["name"] + (n_groups - 1) * BLOCK_GAP_MM + (SH["gap"] + SH["strip"] + SH["bars"] if has_land else 0.0)


def _plan(d: dict, sizes: dict, has_land: bool, budget: float) -> dict:
    """Shelves and row height of the painted chromosomes (sizes: those drawn) within budget_mm: as few shelves as
    keep every chromosome at least CHROM_MIN_MM wide, fewer when rows would be thinner than ROW_MIN_MM or a block
    of rows shorter than one line of its name (KEY_STEP_MM); a draft keeps the GALLERY_DRAFT_SHELVES shelves its
    longest sequences were chosen to fill."""
    n_rows = len(d["units"]) * len(d["tracks"])
    one = len(sizes) == 1
    fixed = _fixed_mm(len(d["tracks"]), has_land)
    extra = SH["axis"] if one else 0.0

    def layout(s):
        shelf, gap, rows = F.shelves(sizes, s)
        k = len(rows)
        row = ((budget - extra + SH["space"]) / k - SH["space"] - fixed) / max(n_rows, 1)
        width = min(sizes[c] for r in rows for c, _ in r) / shelf * F.Page().data_width
        return shelf, gap, rows, row, width
    s = 1
    if d.get("part"):
        s = F.GALLERY_DRAFT_SHELVES
    else:
        while s < len(sizes) and layout(s)[4] < CHROM_MIN_MM:
            s += 1
    row_min = max(ROW_MIN_MM, KEY_STEP_MM / max(len(d["units"]), 1))
    while s > 1 and layout(s)[3] < row_min:
        s -= 1
    shelf, gap, rows, row, _ = layout(s)
    row = float(min(ROW_MAX_MM, max(row, 0.02)))
    k = len(rows)
    shelf_mm = fixed + n_rows * row + SH["space"]
    return dict(shelf_len=shelf, gap=gap, rows=rows, row_mm=row, has_land=has_land, shelf_mm=shelf_mm,
                extra=extra, height=k * shelf_mm - SH["space"] + extra, one=one)


# ---------------------------------------------------------------- build

def build(run: dict) -> F.Drawing:
    nums = F.Numbers()
    d = _collect(run, nums)
    page = F.Page()
    L, DW, W = page.left, page.data_width, page.width
    letters = iter("ABCDEFGHIJ")
    legend: list[tuple[str, str]] = []
    passed = d["passed"]

    # a draft assembly: its longest sequences, as many as carry their names on a few shelves
    drawn = d["drawn"] = F.gallery_sequences(d["sizes"], DW)
    d["part"] = len(drawn) < len(d["sizes"])
    gray = d["xo"][(d["xo"]["filter"] != "PASS") | d["xo"]["unit"].isin(d["flagged"])]
    F.gallery_numbers(d["sizes"], drawn, passed, nums, "counted crossovers", flagged=gray)
    can_paint = bool(d["blocks"]) and bool(d["units"])
    spacing = _loci_spacing(run, list(drawn), d["sizes"])
    half = DISPLAY_LOCI * spacing if spacing else None
    d["has_evidence"] = half is not None
    ex = None
    if can_paint and half:
        ex = F.choose_example(d["xo"], [c for c in d["chroms"] if c in drawn], drawn, half,
                              d["files"].get("nocall"), nums, eligible=_eligible(d, half, nums))
        if ex is not None and (_phased_path(run, str(ex["chrom"])) is None
                               or (str(ex["chrom"]), str(ex["track"])) not in d["blocks"]):
            ex = None
    if half:
        nums.add("display_half", half, F.length(half), "work/phased.*.npz",
                 f"{DISPLAY_LOCI} loci at the mean spacing of one track's loci (median over chromosomes and tracks)")
    counts = _count_table(d, nums)
    gmap = _map_steps(run, d, nums)
    coinc = _coincidence(run, nums)
    planted = F.planted_table(run, PLANTED_COLUMNS, ["chrom", "track", "pos"])
    small = [k for k, v in (("counts", counts), ("map", gmap), ("coincidence", coinc),
                            ("precision", len(passed) or None)) if v is not None]
    land = run.get("landscape")
    d["land_scale"] = F.per_bp(land) if land is not None else float("nan")     # expectation in the rate's unit
    if land is not None and not land.empty:
        land = land[land["chrom"].astype(str).isin(drawn)]
    has_land = land is not None and not land.empty and bool(land["evaluable"].any())

    # heights of what follows the painted chromosomes
    h_ex = 0.0
    if ex is not None:
        n_sib = len(d["units"]) - 1
        sib_row = min(ROW_MAX_MM, SIB_ROWS_MM / n_sib) if n_sib else 0.0
        h_ex = 4.0 + EX_ROW_MM + (1.0 + n_sib * sib_row if n_sib else 0.0) + 8.0
    h_small = 26.0 + 9.0 if small else 0.0
    others = sum(F.GAP_MM + h for h in (h_ex, h_small) if h)
    budget = F.MAX_HEIGHT_MM - 2.0 - others
    plan = _plan(d, drawn, has_land, budget) if can_paint else None

    # place
    y = 0.0
    geo = None
    if can_paint:
        a_letter = next(letters)
        page.letter(a_letter, y)
        geo = _place_gallery(page, y + 1.0, plan, d, run, nums, land if has_land else None, ex, half)   # tall glyphs
        y = geo["bottom"]
    if ex is not None:
        y += F.GAP_MM if can_paint else 0.0
        b_letter = next(letters)
        page.letter(b_letter, y)
        page.box("ex_row", L, y + 4.0, DW, EX_ROW_MM)
        if n_sib:
            page.box("sibs", L, y + 4.0 + EX_ROW_MM + 1.0, DW, n_sib * sib_row)
        y += h_ex
    small_letters = {}
    if small:
        y += F.GAP_MM if y > 0 else 0.0
        k = max(3, len(small))
        off, gapx = 12.0, 11.0 if k > 3 else 13.0
        w = (W - 5.0 - off * k - gapx * (k - 1)) / k
        for i, name in enumerate(small):
            x0 = i * (off + w + gapx)
            small_letters[name] = next(letters)
            page.letter(small_letters[name], y, x=x0)
            page.box(name, x0 + off, y + 2.0, w, 24.0)
        y += 2.0 + 24.0 + 9.0
    page.end = y
    page.figure()

    # draw
    if can_paint:
        _draw_gallery(page, geo, d, run)
        legend.append((a_letter, _legend_gallery(run, d, geo, nums)))
    if ex is not None:
        _draw_example(page, d, run, ex, half, geo, nums, sib_row)
        legend.append((b_letter, _legend_example(d, ex, nums)))
    for name in small:
        ax = page.axes(name)
        if name == "counts":
            _draw_counts(ax, counts, d)
            fit = "" if coinc is not None else _fit_text(run, nums)
            legend.append((small_letters[name], _legend_counts(d, nums) + (" " + fit if fit else "")))
        elif name == "map":
            _draw_map(ax, gmap, d, nums)
            legend.append((small_letters[name], _legend_map(run, d, gmap, nums)))
        elif name == "coincidence":
            _draw_coincidence(ax, coinc)
            fit = _fit_text(run, nums)
            legend.append((small_letters[name], _legend_coincidence(coinc, nums) + (" " + fit if fit else "")))
        else:
            pw, n_pl = F.planted_widths(planted, nums)
            F.precision_panel(ax, (passed["end"] - passed["start"]).to_numpy(float), nums, planted_widths=pw,
                              n_planted=n_pl, unit_label="interval width")
            side = _real_vs_planted(run, d["chroms"], passed, planted, nums)
            legend.append((small_letters[name], _legend_precision(run, nums, len(passed), planted, side)))
    headline = _headline(d, nums)
    notes = _not_shown(run, d, nums, can_paint, ex, coinc, planted)
    return F.Drawing(page=page, headline=headline, panels=legend, numbers=nums, notes=notes,
                     provenance=F.provenance(run, nums))


# ---------------------------------------------------------------- A: painted chromosomes

def _orders(d: dict, named: bool) -> dict:
    """{(chrom, track): [unit per row]}: per chromosome, or along the genome when rows carry names."""
    out = {}
    chroms = [c for c in d["chroms"] if c in d["drawn"]]
    for t in d["tracks"]:
        if named:
            cells = {c: _cell(d["blocks"].get((c, t), {})) for c in chroms}
            keys = {u: sum((_path_key(d["blocks"].get((c, t), {}).get(u), cells[c]) for c in chroms), ())
                    for u in d["units"]}
            o = row_order({}, d["units"], d["flagged"], keys=keys)
            for c in chroms:
                out[(c, t)] = o
        else:
            for c in chroms:
                out[(c, t)] = row_order(d["blocks"].get((c, t), {}), d["units"], d["flagged"])
    return out


def _row_names(d: dict, row_mm: float) -> dict:
    """The offspring's names as their rows carry them (whole, or shortened in the middle to the room beside the
    block labels), or {} when rows are too thin, or a shortened name keeps fewer than NAME_MIN_CHARS characters or
    stops telling two offspring apart."""
    if row_mm < F.LABEL_ROW_MM - 1e-9 or not d["units"]:
        return {}
    lab_w = max(max(F.text_mm(_group_label(d, t)[0], F.FONT_PT) for t in d["tracks"]),
                max(F.text_mm(k[0], F.TICK_PT) * (F.NAME_WIDE if k[1] == HET else 1.0) + (2.6 if k[1] == HET else 0.0)
                    for k in _key(d)))
    room = F.LEFT_MM - LABEL_X_MM - lab_w - 2.5
    names = {u: F.fit_name(u, room, F.TICK_PT) for u in d["units"]}
    if any(v != u and len(v) < NAME_MIN_CHARS for u, v in names.items()) or len(set(names.values())) < len(names):
        return {}
    return names


def _key(d: dict) -> list[tuple[str, str]]:
    """(name, color) of each painted state, taught once in the name column."""
    if d["cross"] == "f1":
        return [("haplotype 1", F.BLUE), ("haplotype 2", F.VERMILLION)]
    out = [(d["pn"]["parent1"], F.BLUE), (d["pn"]["parent2"], F.VERMILLION)]
    return out + [("heterozygous", HET)] if d["two"] else out


def _place_gallery(page, top, plan, d, run, nums, land, ex, half) -> dict:
    geo = dict(plan)
    named = _row_names(d, plan["row_mm"])
    geo.update(top=top + plan["extra"], named=named, orders=_orders(d, named), sizes=d["drawn"], land=land,
               hot=run.get("hot"), cold=run.get("cold"))
    for k, _ in enumerate(plan["rows"]):
        page.box(f"gallery{k}", page.left, geo["top"] + k * plan["shelf_mm"], page.data_width,
                 plan["shelf_mm"] - SH["space"])
    geo["bottom"] = top + plan["height"]
    nums.add("rows_per_chrom", len(d["units"]) * len(d["tracks"]),
             F.count(len(d["units"]) * len(d["tracks"])), "samples.tsv + blocks.tsv.gz",
             "painted rows per chromosome: every offspring in every block, flagged ones too")
    nums.add("row_mm", plan["row_mm"], f"{plan['row_mm']:.2f}", "layout", "height of a painted row (mm)")
    if land is not None:
        ev = land[land["evaluable"]]
        rate, hi = ev["rate"].to_numpy(float), ev["rate_hi"].to_numpy(float)
        top_r = float(np.nanmax(rate)) if np.isfinite(rate).any() else 0.0
        top_hi = float(np.nanmax(hi)) if np.isfinite(hi).any() else 0.0
        ymax = min(top_hi, F.BAND_CAP * top_r) if top_r > 0 else top_hi
        geo["ymax"] = F.nice_ceiling(max(ymax, top_r) if max(ymax, top_r) > 0 else 1.0)
        n_cut = int((hi > geo["ymax"] * (1 + 1e-9)).sum())
        nums.add("landscape_scale", geo["ymax"], f"{geo['ymax']:g}", "landscape.tsv",
                 f"top of the landscape scale (cM/Mb): the highest rate_hi, at most {F.BAND_CAP:g} times the highest "
                 "rate, rounded up")
        nums.add("landscape_cut", n_cut, F.count(n_cut), "landscape.tsv",
                 "windows whose 95% interval reaches above the scale (marked by a caret)")
        nums.add("landscape_window", int(run.get("window") or 0), F.length(int(run.get("window") or 0)),
                 "work/report.json", "landscape window")
    if not plan["one"]:
        bar = F.nice_floor(F.SCALE_MAX_MM * plan["shelf_len"] / page.data_width)
        geo["scale_bp"] = bar
        nums.add("scale_bar", bar, F.length(bar), "run.json", "scale bar of the painted chromosomes")
    if ex is not None:
        c, t = str(ex["chrom"]), str(ex["track"])
        lo, hi = max(0, int(ex["start"] - half)), min(d["sizes"][c], int(ex["end"] + half))
        geo["mark"] = (c, t, lo, hi, str(ex["unit"]))
        nums.add("example_window", hi - lo, F.length(hi - lo), "crossovers.tsv + layout",
                 f"the example's interval and {DISPLAY_LOCI} mean loci spacings on each side")
    return geo


def _group_y(geo: dict, d: dict) -> list[tuple[str, float]]:
    """(track, top y in mm within a shelf) of each block of rows."""
    out, y = [], SH["name"]
    n = len(d["units"])
    for t in d["tracks"]:
        out.append((t, y))
        y += n * geo["row_mm"] + BLOCK_GAP_MM
    return out


def _paint_rows(d: dict, chrom: str, track: str, order: list[str], px_bp: float, n_px: int,
                off_px: float) -> np.ndarray:
    """(rows, n_px, 3) colors of every row on one chromosome from its decoded blocks: each pixel takes the state
    that covers most of it (blue: haplotype a, yellow: heterozygous, vermillion: b, light gray: nothing decoded),
    so no blend appears that has no meaning; flagged rows pale."""
    n = len(order)
    idx = {u: i for i, u in enumerate(order)}
    blk = d["blocks"].get((chrom, track), {})
    r, s, e, k = [], [], [], []
    for u, (bs, be, bk) in blk.items():
        if u in idx:
            r.append(np.full(bs.size, idx[u]))
            s.append(bs)
            e.append(be)
            k.append(bk)
    palette = np.stack([_rgb(F.BLUE), _rgb(HET), _rgb(F.VERMILLION), _rgb(F.LIGHT)])
    img = np.empty((n, n_px, 3), np.float32)
    img[:] = palette[-1]
    if r:
        r, s, e, k = (np.concatenate(x) for x in (r, s, e, k))
        s = s + off_px * px_bp
        e = e + off_px * px_bp
        cov = [_cover2d(r[k == code], s[k == code], e[k == code], n, px_bp, n_px) for code in (0, 1, 2)]
        cov.append(1.0 - np.clip(cov[0] + cov[1] + cov[2], 0, 1))
        img[:] = palette[np.argmax(np.stack(cov), axis=0)]
    fl = [idx[u] for u in d["flagged"] if u in idx]
    if fl:
        img[fl] = 1.0 - VEIL * (1.0 - img[fl])
    return img


def _to_image(img: np.ndarray, max_rows: int) -> np.ndarray:
    """Rows to image rows: (rows, n_px, 3) one image row per row, (rows, n_px, 2, 3) two (upper and lower
    half); rows averaged in groups when there are more than max_rows (pixels), never dropped."""
    n, n_px = img.shape[:2]
    m = img.transpose(0, 2, 1, 3).reshape(n * 2, n_px, 3) if img.ndim == 4 else img
    if m.shape[0] > max_rows:
        kk = int(math.ceil(m.shape[0] / max_rows))
        pad = (-m.shape[0]) % kk
        if pad:
            m = np.concatenate([m, np.repeat(m[-1:], pad, axis=0)], axis=0)
        m = m.reshape(-1, kk, n_px, 3).mean(axis=1)
    return m


def _xo_marks(ax, d, placed, orders, t, gy, row, min_bp) -> None:
    """Every crossover a dark mark over its interval in its row (at least min_bp wide): black when counted, gray
    when flagged or of a flagged offspring."""
    from matplotlib.collections import PolyCollection
    xo = d["xo"]
    hgt = row if row < 1.2 else 0.45 * row
    for counted in (False, True):
        polys = []
        for chrom, off in placed:
            idx = {u: i for i, u in enumerate(orders[(chrom, t)])}
            g = xo[(xo["chrom"].astype(str) == chrom) & (xo["track"] == t) & xo["unit"].isin(idx)]
            ok = (g["filter"] == "PASS") & ~g["unit"].isin(d["flagged"])
            g = g[ok == counted]
            if g.empty:
                continue
            s, e = g["start"].to_numpy(float) + off, g["end"].to_numpy(float) + off
            narrow = e - s < min_bp
            mid = (s + e) / 2
            s = np.where(narrow, mid - min_bp / 2, s)
            e = np.where(narrow, mid + min_bp / 2, e)
            y0 = gy + g["unit"].map(idx).to_numpy(float) * row + (row - hgt) / 2
            polys += [[(a, b), (c, b), (c, b + hgt), (a, b + hgt)] for a, c, b in zip(s, e, y0)]
        if polys:
            ax.add_collection(PolyCollection(polys, facecolors=F.INK if counted else F.GRAY, edgecolors="none",
                                             linewidths=0, zorder=4, gid=f"xo:{'pass' if counted else 'flagged'}:{t}"))


def _draw_gallery(page, geo, d, run) -> None:
    rows_mm = geo["row_mm"]
    n = len(d["units"])
    groups = _group_y(geo, d)
    y_land = groups[-1][1] + n * rows_mm + SH["gap"]
    geo["content_bottom"] = (y_land + SH["strip"] + SH["bars"]) if geo["land"] is not None else \
        groups[-1][1] + n * rows_mm
    land = geo["land"]
    last = len(geo["rows"]) - 1
    where = {}
    room = F._name_room({c: (k, off) for k, placed in enumerate(geo["rows"]) for c, off in placed}, geo["shelf_len"])
    for k, placed in enumerate(geo["rows"]):
        ax = page.axes(f"gallery{k}")
        _, by, w_mm, h_mm = page.boxes[f"gallery{k}"]
        n_px = max(1, int(round(w_mm * F.MM * F.RASTER_DPI)))
        px_bp = geo["shelf_len"] / n_px
        max_rows = max(1, int(round(n * rows_mm * F.MM * F.RASTER_DPI)))
        min_bp = TICK_MM / w_mm * geo["shelf_len"]
        for t, gy in groups:
            img = np.ones((n, n_px, 3), np.float32)
            alpha = np.zeros(n_px, bool)
            for chrom, off in placed:
                j0 = int(off / px_bp)
                j1 = min(n_px, int(math.ceil((off + d["sizes"][chrom]) / px_bp)))
                img[:, j0:j1] = _paint_rows(d, chrom, t, geo["orders"][(chrom, t)], px_bp, j1 - j0, off / px_bp - j0)
                alpha[j0:j1] = True
            m = _to_image(img, max_rows)
            rgba = np.concatenate([m, np.broadcast_to(alpha[None, :, None], m.shape[:2] + (1,)).astype(np.float32)],
                                  axis=2)
            ax.imshow(rgba, extent=(0, geo["shelf_len"], gy + n * rows_mm, gy), aspect="auto",
                      interpolation="nearest", zorder=1)
            if rows_mm >= 1.0 and n > 1:
                for chrom, off in placed:
                    ax.hlines(gy + rows_mm * np.arange(1, n), off, off + d["sizes"][chrom], color="white",
                              lw=F.THIN_PT, zorder=2)
            _hatch_nocall(ax, d, placed, gy, n * rows_mm, w_mm, geo["shelf_len"])
            _xo_marks(ax, d, placed, geo["orders"], t, gy, rows_mm, min_bp)
        for chrom, off in placed:
            size = d["sizes"][chrom]
            where[chrom] = (ax, off)
            if not geo["one"]:
                ax.text(off, SH["name"] * 0.85, _chrom_name(chrom, room[chrom] / geo["shelf_len"] * w_mm), ha="left",
                        va="bottom", fontsize=F.FONT_PT)
            if land is not None:
                F._landscape_strip(ax, land[land["chrom"] == chrom], off, size, y_land, SH["strip"], geo["ymax"],
                                   scale=d["land_scale"])
                F._regions(ax, geo["hot"], chrom, off, y_land + SH["strip"] + 0.35, filled=True)
                F._regions(ax, geo["cold"], chrom, off, y_land + SH["strip"] + 0.35, filled=False)
        mk = geo.get("mark")
        if mk is not None and mk[0] in dict(placed):
            _mark(page, ax, geo, d, k, dict(placed)[mk[0]], w_mm, zoom=k == last)
        ax.set_xlim(0, geo["shelf_len"])
        ax.set_ylim(h_mm, 0)
        if geo["one"]:
            _ruler_on_top(ax, d["chroms"][0], d["sizes"][d["chroms"][0]])
        else:
            ax.axis("off")
        if k == 0:
            _gallery_labels(page, ax, geo, d, groups, y_land)
            if not geo["one"]:
                _scale_bar(page, ax, geo)
        else:
            _shelf_names(page, ax, geo, d, groups, placed[0][0])
    page.gallery_where = where
    if not geo["one"]:
        # names too long for their room even when shortened are hidden, and so is any under the bold size of the box
        thin = {"shelf_len": geo["shelf_len"]}
        if geo.get("label_in_names"):
            ax_m, x0, x1, chrom_m = geo["label_in_names"]
            thin.update(mark_label=F.length(geo["mark"][3] - geo["mark"][2]), mark_xy=(ax_m, x0, x1, 0.0),
                        mark_mm=(0.0, 0.0, 0.0, chrom_m))
        F.thin_names(page, thin, where)
        geo["unnamed_short"], geo["unnamed_mark"] = thin["unnamed_short"], thin["unnamed_mark"]


def _chrom_name(chrom: str, room_mm: float) -> str:
    """A chromosome's name in the room before the next one on its shelf: whole when it fits, shortened in the
    middle when the shortened form keeps a few characters at each end, else whole (thin_names then hides it)."""
    fit = F.fit_name(chrom, max(room_mm / F.NAME_WIDE - F.NAME_SPACE_MM, 0.0), F.FONT_PT)
    return fit if fit == chrom or len(fit) >= NAME_MIN_CHARS else chrom


def _hatch_nocall(ax, d, placed, gy, h, w_mm, shelf_len) -> None:
    """Hatch every stretch of nocall.bed over a block of rows, at least HATCH_MIN_MM wide (around its middle)."""
    path = d["files"].get("nocall")
    if not path:
        return
    on = dict(placed)
    min_bp = F.HATCH_MIN_MM / w_mm * shelf_len
    for ch in F.iter_bed(path):
        ch = ch[ch["chrom"].isin(on)]
        for c, s, e in zip(ch["chrom"], ch["start"], ch["end"]):
            if e - s < min_bp:
                s, e = (s + e) / 2 - min_bp / 2, (s + e) / 2 + min_bp / 2
            s, e = max(s, 0), min(e, d["sizes"][c])
            ax.add_patch(Rectangle((s + on[c], gy), e - s, h, facecolor="white", hatch="//////", lw=0,
                                   edgecolor=F.GRAY, zorder=3))


def _mark(page, ax, geo, d, k, off, w_mm, zoom: bool) -> None:
    """Box around the example's window over every block and the landscape, with the window's width in bold:
    under the box when the zoom lines start there, else beside it in the name row."""
    c, _, lo, hi, _ = geo["mark"]
    wmin = 1.0 / w_mm * geo["shelf_len"]
    mid = (lo + hi) / 2 + off
    hw = max((hi - lo) / 2, wmin / 2)
    y0, y1 = SH["name"] - 0.3, geo["content_bottom"] + 0.2
    ax.add_patch(Rectangle((mid - hw, y0), 2 * hw, y1 - y0, fill=False, lw=F.LINE_PT, edgecolor=F.INK, zorder=6))
    x0_mm, x1_mm = (mid - hw) / geo["shelf_len"] * w_mm, (mid + hw) / geo["shelf_len"] * w_mm
    by = page.boxes[f"gallery{k}"][1]
    label = F.length(hi - lo)
    tw = F.text_mm(label, F.FONT_PT) * 1.08
    geo["mark_xy"] = (ax, mid - hw, mid + hw, y1) if zoom else None
    if zoom:
        H = F.GAP_MM + 4.0 - 1.6 + (geo["bottom"] - (by + y1))       # depth from the box to the zoom's top corners
        if x0_mm + x1_mm < w_mm:                                   # text right of the box's left edge
            dy = (x0_mm + tw + 0.4 - x1_mm) * H / max(w_mm - x1_mm, 1e-9)
            x, ha = mid - hw, "left"
        else:                                                      # text left of the box's right edge
            dy = H * (1 - (x1_mm - tw - 0.4) / max(x0_mm, 1e-9))
            x, ha = mid + hw, "right"
        dy = max(0.5, dy)
        if dy + 2.6 <= H - 0.8:
            ax.text(x, y1 + dy, label, ha=ha, va="top", fontsize=F.FONT_PT, fontweight="bold", zorder=6,
                    clip_on=False)
            return
    name_end = (off + F.text_mm(c, F.FONT_PT) / w_mm * geo["shelf_len"]) if not geo["one"] else off
    xl = mid + hw + 0.4 / w_mm * geo["shelf_len"]
    if mid - hw < name_end + 0.5 / w_mm * geo["shelf_len"]:
        xl = max(xl, name_end + 1.0 / w_mm * geo["shelf_len"])
    ax.text(xl, SH["name"] * 0.85, label, ha="left", va="bottom", fontsize=F.FONT_PT, fontweight="bold", zorder=6)
    geo["label_in_names"] = (ax, mid - hw, mid + hw, c)


def _ruler_on_top(ax, chrom: str, size: int) -> None:
    """A Mb ruler along the top of a lone chromosome's shelf."""
    for s in ("bottom", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_yticks([])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ticks = F.inner_ticks(0, size)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t / 1e6:g}" for t in ticks])
    ax.set_xlabel(f"{F.fit_name(chrom, 0.8 * ax.get_position().width * ax.figure.get_figwidth() * 25.4)} (Mb)",
                  labelpad=3.0)
    ax.patch.set_visible(False)


def _wrap(text: str, pt: float, width_mm: float) -> list[str]:
    """The words of text on as few lines as keep each within width_mm (a word longer than that shortened in the
    middle)."""
    lines: list[str] = []
    for w in (F.fit_name(w, width_mm, pt) for w in text.split()):
        if lines and F.text_mm(lines[-1] + " " + w, pt) <= width_mm:
            lines[-1] += " " + w
        else:
            lines.append(w)
    return lines or [text]


def _gallery_labels(page, ax, geo, d, groups, y_land) -> None:
    """Block names, the color key (and offspring names when rows carry them) left of the first shelf, and the
    landscape scale."""
    tr = ax.get_yaxis_transform()
    mm = 1.0 / page.data_width
    xr = -1.2 * mm
    n, row = len(d["units"]), geo["row_mm"]
    first_chrom = geo["rows"][0][0][0]
    key = _key(d)
    keyed = False
    for t, gy in groups:
        name, size = _group_label(d, t)
        h = n * row
        avail = (F.LEFT_MM - LABEL_X_MM - 2.5 - max(F.text_mm(u, F.TICK_PT) for u in geo["named"].values())) \
            if geo["named"] \
            else F.LEFT_MM - 2.2
        lines = [(w, F.FONT_PT, F.INK) for w in _wrap(name, F.FONT_PT, avail)]
        lines += [(size, F.TICK_PT, F.INK)] if size else []
        with_key = not keyed and (len(lines) + len(key)) * KEY_STEP_MM <= h + 0.4
        if with_key:
            lines += [(k, F.TICK_PT, c) for k, c in key]
            keyed = True
        if geo["named"]:
            x, ha, y = -(page.left - LABEL_X_MM) * mm, "left", gy
            for i, u in enumerate(geo["orders"][(first_chrom, t)]):
                ax.text(xr, gy + (i + 0.5) * row, geo["named"][u], transform=tr, ha="right", va="center",
                        fontsize=F.TICK_PT, color=F.GRAY if u in d["flagged"] else F.INK)
        else:
            x, ha = xr, "right"
            y = gy + max(0.0, (h - len(lines) * KEY_STEP_MM) / 2)
        if len(lines) * KEY_STEP_MM > h + 0.4 and len(lines) > 1:
            lines = lines[:1] if F.text_mm(name, F.FONT_PT) <= avail else [(name, F.TICK_PT, F.INK)]
            y = gy + h / 2 - KEY_STEP_MM / 2 if not geo["named"] else gy
        for i, (txt, pt, col) in enumerate(lines):
            yy = y + i * KEY_STEP_MM
            if col == HET:
                sw = 2.0
                if ha == "left":
                    ax.text(x + (sw + 0.6) * mm, yy, txt, transform=tr, ha="left", va="top", fontsize=pt)
                    sx = x
                else:                       # the word starts a fixed gap after the swatch, as in the hot/cold key
                    sx = x - (F.NAME_WIDE * F.text_mm(txt, pt) + 0.6 + sw) * mm
                    ax.text(sx + (sw + 0.6) * mm, yy, txt, transform=tr, ha="left", va="top", fontsize=pt)
                ax.add_patch(Rectangle((sx, yy + 0.45), sw * mm, 1.5, transform=tr, clip_on=False, facecolor=HET,
                                       lw=0))
            else:
                ax.text(x, yy, txt, transform=tr, ha=ha, va="top", fontsize=pt, color=col,
                        fontweight="normal")
        xb = -0.6 * mm
        ax.plot([xb, xb], [gy, gy + h], transform=tr, color=F.INK, lw=F.LINE_PT, clip_on=False)
    if geo["land"] is not None:
        s = SH["strip"]
        xs = -0.9 * mm
        ax.plot([xs, xs], [y_land, y_land + s], transform=tr, color=F.INK, lw=F.LINE_PT, clip_on=False)
        top = f"{geo['ymax']:g}"
        for yy, lab, va in ((y_land + s, "0", "bottom"), (y_land, top, "top")):
            ax.plot([xs, xs - 0.5 * mm], [yy, yy], transform=tr, color=F.INK, lw=F.LINE_PT, clip_on=False)
            ax.text(xs - 0.8 * mm, yy, lab, transform=tr, ha="right", va=va, fontsize=F.TICK_PT)
        ax.text(xs - (1.8 + F.text_mm(top, F.TICK_PT)) * mm, y_land + s / 2, "cM/Mb", transform=tr,
                ha="right", va="center", fontsize=F.TICK_PT, color=F.GREEN)
        yb = y_land + s + 0.35
        hot, cold = geo["hot"], geo["cold"]
        if (hot is not None and len(hot)) or (cold is not None and len(cold)):
            for x_mm, fill, lab in ((-17.0, True, "hot"), (-8.0, False, "cold")):
                ax.add_patch(Rectangle((x_mm * mm, yb), 3.0 * mm, 0.8, transform=tr, clip_on=False,
                                       facecolor=F.GREEN if fill else "white", edgecolor=F.GREEN, lw=F.THIN_PT))
                ax.text((x_mm - 0.6) * mm, yb + 0.4, lab, transform=tr, ha="right", va="center", fontsize=F.TICK_PT)


def _shelf_names(page, ax, geo, d, groups, chrom0: str) -> None:
    """Left of each later shelf: every block's name, and the offspring names when rows carry them (in the shelf's
    own row order), so a row is read on any shelf without going back to the first."""
    tr = ax.get_yaxis_transform()
    mm = 1.0 / page.data_width
    xr = -1.2 * mm
    n, row = len(d["units"]), geo["row_mm"]
    for t, gy in groups:
        name = _group_label(d, t)[0]
        h = n * row
        if geo["named"]:
            avail = F.LEFT_MM - LABEL_X_MM - 2.5 - max(F.text_mm(u, F.TICK_PT) for u in geo["named"].values())
            for i, u in enumerate(geo["orders"][(chrom0, t)]):
                ax.text(xr, gy + (i + 0.5) * row, geo["named"][u], transform=tr, ha="right", va="center",
                        fontsize=F.TICK_PT, color=F.GRAY if u in d["flagged"] else F.INK)
            x, ha, y = -(page.left - LABEL_X_MM) * mm, "left", gy
        else:
            avail = F.LEFT_MM - 2.2
            x, ha, y = xr, "right", gy + max(0.0, (h - KEY_STEP_MM) / 2)
        if avail > 0 and KEY_STEP_MM <= h + 0.4:
            pt = F.FONT_PT if F.text_mm(name, F.FONT_PT) <= avail else F.TICK_PT
            ax.text(x, y, F.fit_name(name, avail, pt), transform=tr, ha=ha, va="top", fontsize=pt, color=F.INK)
        xb = -0.6 * mm
        ax.plot([xb, xb], [gy, gy + h], transform=tr, color=F.INK, lw=F.LINE_PT, clip_on=False)


def _scale_bar(page, ax, geo) -> None:
    """One scale bar for every shelf, in the name row of the first shelf, left of the data."""
    w = geo["scale_bp"] / geo["shelf_len"]
    tr = ax.get_yaxis_transform()
    x1 = -1.2 / page.data_width
    y = SH["name"] - 0.3
    ax.plot([x1 - w, x1], [y, y], transform=tr, color=F.INK, lw=1.0, solid_capstyle="butt", clip_on=False)
    ax.text(x1 - w / 2, y - 0.4, F.length(geo["scale_bp"]), transform=tr, ha="center", va="bottom",
            fontsize=F.TICK_PT)


# ---------------------------------------------------------------- B: the example crossover

def _evidence_rows(calls: np.ndarray, pos: np.ndarray, blk_rows: list, lo: int, hi: int, n_px: int, two: bool,
                   tick_px: int) -> np.ndarray:
    """(rows, n_px, 2, 3), or (rows, n_px, 3) when no locus can show both alleles: the decoded state pale behind
    (heterozygous in its own hue; white where nothing was decoded), the evidence of every locus as a tick in its
    allele's hue (both alleles: blue above vermillion)."""
    n = calls.shape[1]
    px_bp = (hi - lo) / n_px
    blue, verm = _rgb(F.BLUE), _rgb(F.VERMILLION)
    pale = lambda c, ink=PALE: 1.0 - ink * (1.0 - c)            # noqa: E731
    het = pale(_rgb(HET), PALE_HET)
    img = np.ones((n, n_px, 2, 3), np.float32)                  # white where nothing was decoded
    for r, blk in enumerate(blk_rows):
        if blk is None:
            continue
        s, e, k = blk
        m = (e > lo) & (s < hi)
        for a, b, kk in zip(s[m], e[m], k[m]):
            j0 = int(max(0, (a - lo) / px_bp))
            j1 = int(min(n_px, math.ceil((b - lo) / px_bp)))
            img[r, j0:j1] = pale(blue) if kk == 0 else pale(verm) if kk == 2 else het
    col = np.floor((pos - lo) / px_bp).astype(np.int64)
    for r in range(n):
        v = calls[:, r]
        for val, up, dn in ((-1, blue, blue), (1, verm, verm), (2, blue, verm)):
            for j in col[v == val]:
                a, b = max(0, j - tick_px // 2), min(n_px, j - tick_px // 2 + tick_px)
                img[r, a:b, 0] = up
                img[r, a:b, 1] = dn
    return img if two else img[:, :, 0]


def _draw_example(page, d, run, ex, half, geo, nums, sib_row) -> None:
    chrom, track, unit = str(ex["chrom"]), str(ex["track"]), str(ex["unit"])
    lo, hi = max(0, int(ex["start"] - half)), min(d["sizes"][chrom], int(ex["end"] + half))
    with np.load(_phased_path(run, chrom), allow_pickle=False) as z:
        pos, trk, units = z["pos"], z["track"].astype(str), z["units"].astype(str)
        sel = (trk == track) & (pos >= lo) & (pos < hi)
        calls_all = z["call"][sel]
    pos = pos[sel]
    col = {u: i for i, u in enumerate(units)}
    order = geo["orders"][(chrom, track)] if geo else d["units"]
    sibs = [u for u in order if u != unit]
    blk = d["blocks"].get((chrom, track), {})
    tick_px = max(1, int(round(TICK_MM * F.MM * F.RASTER_DPI)))
    n_loci = int(pos.size)
    nums.add("example_loci", n_loci, F.count(n_loci), "work/phased.<chrom>.npz",
             "loci of the example's track in the window")
    ex_ev = calls_all[:, col[unit]] if unit in col else np.zeros(n_loci, np.int8)
    nums.add("example_informative", int((ex_ev != 0).sum()), F.count((ex_ev != 0).sum()), "work/phased.<chrom>.npz",
             "loci with evidence in the example offspring")
    boxes = [("ex_row", [unit])] + ([("sibs", sibs)] if sibs else [])
    axes = {}
    for name, us in boxes:
        ax = axes[name] = page.axes(name)
        _, _, w_mm, h_mm = page.boxes[name]
        n_px = max(1, int(round(w_mm * F.MM * F.RASTER_DPI)))
        cols = np.array([col.get(u, -1) for u in us])
        calls = np.where(cols[None, :] >= 0, calls_all[:, np.maximum(cols, 0)], 0).astype(np.int8)
        img = _evidence_rows(calls, pos, [blk.get(u) for u in us], lo, hi, n_px, d["two"], tick_px)
        fl = [i for i, u in enumerate(us) if u in d["flagged"]]
        if fl:
            img[fl] = 1.0 - VEIL * (1.0 - img[fl])
        m = _to_image(img, max(1, int(round(h_mm * F.MM * F.RASTER_DPI))))
        ax.imshow(m, extent=(lo, hi, len(us), 0), aspect="auto", interpolation="nearest", zorder=1)
        if h_mm / len(us) >= 1.0 and len(us) > 1:
            ax.hlines(np.arange(1, len(us)), lo, hi, color="white", lw=F.THIN_PT, zorder=2)
        ax.set_xlim(lo, hi)
        ax.set_ylim(len(us), 0)
        ax.set_yticks([])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        for x in (ex["start"], ex["end"]):
            ax.axvline(x, color=F.INK, lw=F.THIN_PT, ls=(0, (1, 1.5)), zorder=3)
        _hatch_window(ax, d, chrom, lo, hi, len(us))
        if name == "sibs":
            _window_marks(ax, d, chrom, track, us, lo, hi, h_mm / len(us), (hi - lo) * TICK_MM / w_mm)
        tr = ax.get_yaxis_transform()
        xr = -1.2 / page.data_width
        if name == "ex_row":
            ax.text(xr, 0.5, F.fit_name(unit, (F.LEFT_MM - 2.5) / F.NAME_WIDE, F.FONT_PT), transform=tr, ha="right",
                    va="center", fontsize=F.FONT_PT, fontweight="bold")
            if len(d["tracks"]) > 1:
                ax.text(xr, -2.4 / h_mm, _group_label(d, track)[0], transform=tr, ha="right", va="center",
                        fontsize=F.FONT_PT)
            bar_y = -1.0 / h_mm                                  # 1 mm above the row, in rows
            ax.plot([ex["start"], ex["end"]], [bar_y, bar_y], color=F.INK, lw=1.6, solid_capstyle="butt",
                    clip_on=False, zorder=4)
        else:
            row = h_mm / len(us)
            if row >= F.LABEL_ROW_MM - 1e-9:
                for i, u in enumerate(us):
                    ax.text(xr, i + 0.5, F.fit_name(u, F.LEFT_MM - 2.5, F.TICK_PT), transform=tr, ha="right",
                            va="center", fontsize=F.TICK_PT, color=F.GRAY if u in d["flagged"] else F.INK)
            else:
                ax.text(xr, len(us) / 2, f"{F.count(len(us))} {'sib' if len(us) == 1 else 'sibs'}", transform=tr,
                        ha="right", va="center", fontsize=F.FONT_PT)
                xb = -0.6 / page.data_width
                ax.plot([xb, xb], [0, len(us)], transform=tr, color=F.INK, lw=F.LINE_PT, clip_on=False)
        if name == boxes[-1][0]:
            ticks = F.inner_ticks(lo, hi, 6)
            ax.set_xticks(ticks)
            unit_bp = 1e6 if hi - lo >= 2e5 else 1e3
            step = (ticks[1] - ticks[0]) / unit_bp if len(ticks) > 1 else 1.0
            dec = max(0, -int(math.floor(math.log10(step) + 1e-9)))
            ax.set_xticklabels([f"{t / unit_bp:,.{dec}f}" for t in ticks])
            ax.set_xlabel(f"{F.fit_name(chrom, 0.8 * page.data_width)} ({'Mb' if unit_bp == 1e6 else 'kb'})",
                          labelpad=1.0)
        else:
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
    if geo is not None and geo.get("mark_xy") is not None:
        ax0, x0, x1, yb = geo["mark_xy"]
        y_rows = -1.6 / EX_ROW_MM
        F.connector(page.fig, ax0, (x0, yb), axes["ex_row"], (lo, y_rows))
        F.connector(page.fig, ax0, (x1, yb), axes["ex_row"], (hi, y_rows))


def _window_marks(ax, d, chrom, track, us, lo, hi, row_mm, min_bp) -> None:
    """The sibs' crossovers in the window, marked as in the painted chromosomes (rows in units of one row)."""
    from matplotlib.collections import PolyCollection
    xo = d["xo"]
    idx = {u: i for i, u in enumerate(us)}
    g = xo[(xo["chrom"].astype(str) == chrom) & (xo["track"] == track) & xo["unit"].isin(idx)
           & (xo["end"] > lo) & (xo["start"] < hi)]
    hgt = 1.0 if row_mm < 1.2 else 0.3                         # thinner than above: the evidence is the point here
    for counted in (False, True):
        gg = g[((g["filter"] == "PASS") & ~g["unit"].isin(d["flagged"])) == counted]
        polys = []
        for u, a, b in zip(gg["unit"], gg["start"].astype(float), gg["end"].astype(float)):
            if b - a < min_bp:
                a, b = (a + b) / 2 - min_bp / 2, (a + b) / 2 + min_bp / 2
            y = idx[u] + (1 - hgt) / 2
            polys.append([(a, y), (b, y), (b, y + hgt), (a, y + hgt)])
        if polys:
            ax.add_collection(PolyCollection(polys, facecolors=F.INK if counted else F.GRAY, edgecolors="none",
                                             linewidths=0, zorder=4, gid=f"sib_xo:{'pass' if counted else 'flagged'}"))


def _hatch_window(ax, d, chrom, lo, hi, n_rows) -> None:
    path = d["files"].get("nocall")
    if not path:
        return
    for ch in F.iter_bed(path):
        g = ch[(ch["chrom"] == chrom) & (ch["end"] > lo) & (ch["start"] < hi)]
        for s, e in zip(g["start"], g["end"]):
            ax.add_patch(Rectangle((max(s, lo), 0), min(e, hi) - max(s, lo), n_rows, fill=False, hatch="//////",
                                   lw=0, edgecolor=F.GRAY, zorder=2))


# ---------------------------------------------------------------- C: crossovers per chromosome against chance

def _count_table(d: dict, nums) -> pd.DataFrame | None:
    """Crossovers (PASS) per chromosome of each meiosis (or plant) of offspring not flagged: one row per instance
    (chrom, track, unit, k), instances from the decoded blocks (or every unit, track and chromosome without
    them)."""
    units = [u for u in d["units"] if u not in d["flagged"]]
    if not units:
        return None
    inst = []
    for c in d["chroms"]:
        for t in d["tracks"]:
            blk = d["blocks"].get((c, t))
            us = [u for u in units if u in blk] if blk is not None else (units if not d["blocks"] else [])
            inst += [(c, t, u) for u in us]
    if not inst:
        return None
    df = pd.DataFrame(inst, columns=["chrom", "track", "unit"])
    p = d["passed"]
    k = p.groupby([p["chrom"].astype(str), p["track"], p["unit"]]).size()
    df["k"] = [int(k.get((c, t, u), 0)) for c, t, u in inst]
    n_inst, n_xo = len(df), int(df["k"].sum())
    nums.add("count_instances", n_inst, F.count(n_inst), "blocks.tsv.gz + crossovers.tsv",
             "chromosomes of the meioses counted (offspring x block x chromosome, flagged offspring left out)")
    nums.add("count_crossovers", n_xo, F.count(n_xo), "crossovers.tsv", "PASS crossovers of those")
    mean = n_xo / n_inst
    nums.add("count_mean", mean, F.sig(mean, 2), "crossovers.tsv", "crossovers per chromosome per meiosis (mean)")
    # chance: Poisson with each chromosome's (and block's) own mean
    kmax = int(max(df["k"].max(), 1)) + 1
    ks = np.arange(kmax + 1)
    exp = np.zeros(ks.size)
    for _, g in df.groupby(["chrom", "track"]):
        lam = g["k"].mean()
        exp += len(g) * stats.poisson.pmf(ks, lam)
    obs = np.bincount(df["k"].to_numpy(), minlength=ks.size)[: ks.size]
    zero_o, zero_e = obs[0] / n_inst, exp[0] / n_inst
    nums.add("zero_observed", zero_o, F.share(zero_o), "crossovers.tsv", "share of chromosomes with no crossover")
    nums.add("zero_expected", zero_e, F.share(zero_e), "layout",
             "share with none under Poisson with each chromosome's own mean (no interference, no obligate crossover)")
    var = float(df["k"].var(ddof=0))
    disp = var / mean if mean > 0 else float("nan")
    if np.isfinite(disp):
        nums.add("dispersion", disp, F.sig(disp, 2), "crossovers.tsv",
                 "variance over mean of crossovers per chromosome per meiosis (Poisson: 1)")
    return pd.DataFrame({"k": ks, "observed": obs, "expected": exp})


def _draw_counts(ax, tab: pd.DataFrame, d: dict) -> None:
    ks = tab["k"].to_numpy()
    ax.bar(ks, tab["observed"], width=0.7, color=F.GREEN, lw=0)
    ax.plot(ks, tab["expected"], color=F.GRAY, lw=0.6, marker="o", ms=2.2, mew=0, zorder=3)
    top = max(tab["observed"].max(), tab["expected"].max())
    ax.set_xlim(-0.6, ks[-1] + 0.6)
    step = max(1, int(math.ceil((ks[-1] + 1) / 8)))
    ax.set_xticks(ks[::step])
    # the line's name in a one-entry key at the top right, above every bar (the axis reaches 1.25 times the tallest)
    ax.set_ylim(0, top * 1.25 if top > 0 else 1)
    ax.plot([0.62, 0.70], [0.93, 0.93], transform=ax.transAxes, color=F.GRAY, lw=0.6)
    ax.plot([0.66], [0.93], transform=ax.transAxes, color=F.GRAY, marker="o", ms=2.2, mew=0)
    ax.text(0.73, 0.93, "Poisson", transform=ax.transAxes, color=F.GRAY, fontsize=F.TICK_PT, ha="left",
            va="center")
    ax.set_xlabel("crossovers on a chromosome" + (" pair" if d["two"] else ""))
    ax.set_ylabel("chromosome pairs" if d["two"] else "chromosomes")
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: F.count(v)))


# ---------------------------------------------------------------- D: genetic against physical map

def _map_tracks(gm: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(gm["track"].astype(str)))


def _map_steps(run: dict, d: dict, nums) -> dict | None:
    """Per map track and chromosome drawn, the cumulative map as steps at every counted crossover: each window's cM
    (map.tsv) shared equally among the PASS crossovers in it (a window with cM and no crossover rises evenly
    across it); the totals sum every chromosome."""
    gm = run.get("map")
    if gm is None or gm.empty or not len(d["passed"]):
        return None
    gm = gm.assign(track=gm["track"].astype(str), chrom=gm["chrom"].astype(str))
    out = {}
    totals = {}
    last = gm.sort_values("start").groupby(["track", "chrom"])["cM"].last()
    for t in _map_tracks(gm):
        p = d["passed"] if t in ("sex-averaged", "all") or t not in set(d["passed"]["track"]) else \
            d["passed"][d["passed"]["track"] == t]
        totals[t] = float(last.loc[t].sum()) if t in last.index.get_level_values(0) else 0.0
        for c in [c for c in d["chroms"] if c in d["drawn"]]:
            g = gm[(gm["track"] == t) & (gm["chrom"] == c)].sort_values("start")
            if g.empty:
                continue
            cm = g["cM"].to_numpy(float)
            inc = np.diff(np.r_[0.0, cm])
            xs, ys = [0.0], [0.0]
            mids = np.sort(p.loc[p["chrom"].astype(str) == c, "mid"].to_numpy(float))
            y0 = 0.0
            for (s, e), a in zip(g[["start", "end"]].to_numpy(float), inc):
                m = mids[(mids >= s) & (mids < e)]
                if m.size and a > 0:
                    for x in m:
                        xs += [x, x]
                        ys += [y0, y0 + a / m.size]
                        y0 += a / m.size
                elif a > 0:
                    xs += [s, e]
                    ys += [y0, y0 + a]
                    y0 += a
                xs.append(e)
                ys.append(y0)
            out[(t, c)] = (np.array(xs), np.array(ys))
    if not out:
        return None
    tracks = list(dict.fromkeys(t for t, _ in out))
    for i, t in enumerate(tracks):
        key = "map_total" if i == 0 else f"map_total_{t}"
        nums.add(key, totals[t], F.sig(totals[t], 3) if totals[t] < 100 else F.count(totals[t]), "map.tsv",
                 f"genetic length over all chromosomes, track {t} (cM, the last window's cM summed)")
    nums.add("map_tracks", ",".join(tracks), ",".join(tracks), "map.tsv", "map tracks drawn")
    return {"steps": out, "tracks": tracks, "totals": totals}


def _draw_map(ax, gmap: dict, d: dict, nums) -> None:
    tracks = gmap["tracks"]
    styles = ["-", (0, (2.5, 1.5))]
    ymax = 0.0
    for (t, c), (xs, ys) in gmap["steps"].items():
        ls = styles[tracks.index(t) % 2]
        ax.plot(np.r_[0, d["sizes"][c]] / 1e6, [0, ys[-1]], color=F.GRAY, lw=F.THIN_PT, ls=(0, (1.5, 1.5)), zorder=1)
        ax.plot(xs / 1e6, ys, color=F.GREEN, lw=0.7, ls=ls, zorder=2, drawstyle="default")
        ymax = max(ymax, ys[-1])
    xmax = max(d["sizes"][c] for (_, c) in gmap["steps"]) / 1e6
    ax.set_xlim(0, xmax)
    # headroom over the longest map for a name above its end
    pos = ax.get_position()
    room = 1 - (F.TICK_PT / 72 * 25.4 * 1.2 + 1.0) / (pos.height * ax.figure.get_figheight() / F.MM)
    ax.set_ylim(0, F.nice_ceiling(ymax / max(room, 0.5)) if ymax > 0 else 1)
    ax.set_xlabel("position (Mb)")
    ax.set_ylabel("genetic map (cM)")
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.text(0.97, 0.04, "even", transform=ax.transAxes, color=F.GRAY, fontsize=F.TICK_PT, ha="right", va="bottom")
    if len(tracks) > 1:
        for i, t in enumerate(tracks[:2]):
            name = d["pn"].get(t, t)
            yy = 0.93 - 0.12 * i
            ax.plot([0.04, 0.14], [yy, yy], transform=ax.transAxes, color=F.GREEN, lw=0.7, ls=styles[i])
            ax.text(0.17, yy, name, transform=ax.transAxes, fontsize=F.TICK_PT, va="center", ha="left")
    gmap["named"] = _map_names(ax, gmap, d)


def _map_names(ax, gmap: dict, d: dict) -> bool:
    """Name each chromosome's line at its end (right of it, else above it), when every name has room: clear of the
    other names, the lines, the key and the axes. Returns False, and names none, when one has no room."""
    pos = ax.get_position()
    w_mm, h_mm = pos.width * ax.figure.get_figwidth() / F.MM, pos.height * ax.figure.get_figheight() / F.MM
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    sx, sy = w_mm / (x1 - x0), h_mm / (y1 - y0)
    th, pad = F.TICK_PT / 72 * 25.4 * 1.2, 0.6
    taken = [(0.97 * w_mm - F.text_mm("even", F.TICK_PT), 0.04 * h_mm, 0.97 * w_mm, 0.04 * h_mm + th)]
    if len(gmap["tracks"]) > 1:
        wide = max(F.text_mm(d["pn"].get(t, t), F.TICK_PT) for t in gmap["tracks"][:2])
        taken.append((0.04 * w_mm, 0.81 * h_mm - th / 2, 0.17 * w_mm + wide, 0.93 * h_mm + th / 2))
    lines = [((xs / 1e6 - x0) * sx, (ys - y0) * sy) for xs, ys in gmap["steps"].values()]
    ends = {}
    for (_, c), (xs, ys) in gmap["steps"].items():
        ends[c] = max(ends.get(c, 0.0), float(ys[-1]))

    def clear(b) -> bool:
        if b[0] < 0 or b[2] > w_mm or b[1] < 0 or b[3] > h_mm:
            return False
        if any(b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3] for o in taken):
            return False
        for lx, ly in lines:            # a line crosses the box when it is inside it anywhere along the box
            inside = (lx >= b[0]) & (lx <= b[2])
            lo, hi = np.interp([b[0], b[2]], lx, ly, left=np.nan, right=np.nan)
            ys = np.r_[ly[inside], [v for v in (lo, hi) if np.isfinite(v)]]
            if ys.size and ys.min() < b[3] and ys.max() > b[1]:
                return False
        return True

    place = []
    for c, top in ends.items():
        xe, ye, tw = (d["sizes"][c] / 1e6 - x0) * sx, (top - y0) * sy, F.text_mm(c, F.TICK_PT)
        for b, anchor in (((xe + pad, ye - th / 2, xe + pad + tw, ye + th / 2), ("left", "center")),
                          ((xe - tw, ye + pad, xe, ye + pad + th), ("right", "bottom"))):
            if clear(b):
                taken.append(b)
                place.append((c, b[0] if anchor[0] == "left" else b[2], ye if anchor[1] == "center" else b[1],
                              anchor))
                break
        else:
            return False
    for c, x, y, (ha, va) in place:
        ax.text(x / w_mm, y / h_mm, c, transform=ax.transAxes, fontsize=F.TICK_PT, ha=ha, va=va, color=F.GREEN)
    return True


# ---------------------------------------------------------------- E: interference

def _coincidence(run: dict, nums=None) -> pd.DataFrame | None:
    """The coincidence rows of interference.tsv at distances where chance expects at least COINC_MIN_EXPECTED
    pairs; None when fewer than 3 such distances."""
    it = run.get("interference")
    if it is None or it.empty or "kind" not in it:
        return None
    c = it[it["kind"].astype(str) == "coincidence"].copy()
    for k in ("distance_cM", "coincidence", "coincidence_lo", "coincidence_hi", "expected"):
        if k in c:
            c[k] = pd.to_numeric(c[k], errors="coerce")
    c = c[np.isfinite(c["coincidence"]) & np.isfinite(c["distance_cM"])]
    n_all = len(c)
    if "expected" in c:
        c = c[c["expected"] >= COINC_MIN_EXPECTED]
    if len(c) < 3:
        return None
    if nums is not None:
        nums.add("coinc_min_expected", COINC_MIN_EXPECTED, F.count(COINC_MIN_EXPECTED), "layout",
                 "distances drawn: chance expects at least this many pairs there")
        nums.add("coinc_left_out", n_all - len(c), F.count(n_all - len(c)), "interference.tsv",
                 "distances left out for fewer expected pairs")
    return c


def _draw_coincidence(ax, c: pd.DataFrame) -> None:
    tracks = list(dict.fromkeys(c["track"].astype(str)))
    styles = ["-", (0, (2.5, 1.5))]
    top = max(1.5, float(np.nanmax(c["coincidence_hi"].to_numpy(float))))
    cap = min(F.nice_ceiling(top), COINC_CAP)
    for i, t in enumerate(tracks):
        g = c[c["track"].astype(str) == t].sort_values("distance_cM")
        x = g["distance_cM"].to_numpy(float)
        hi = g["coincidence_hi"].to_numpy(float)
        ax.fill_between(x, g["coincidence_lo"].to_numpy(float), np.minimum(hi, cap), color=F.GREEN, alpha=0.25, lw=0)
        ax.plot(x, g["coincidence"], color=F.GREEN, lw=0.8, ls=styles[i % 2])
        cut = hi > cap
        if cut.any():                                   # an interval reaching above the axis: a caret at the top
            ax.plot(x[cut], np.full(cut.sum(), cap), ls="none", marker="^", ms=2.5, mew=0, color=F.GREEN,
                    clip_on=False)
    ax.axhline(1.0, color=F.GRAY, lw=0.6, ls=(0, (2, 1.5)), zorder=1)
    ax.set_ylim(0, cap * 1.18)                          # room above the band for the line's name
    ax.set_xlim(0, float(c["distance_cM"].max()) * 1.02)
    ax.plot([0.05, 0.15], [0.93, 0.93], transform=ax.transAxes, color=F.GRAY, lw=0.6, ls=(0, (2, 1.5)))
    ax.text(0.18, 0.93, "no interference", transform=ax.transAxes, color=F.GRAY, fontsize=F.TICK_PT, ha="left",
            va="center")
    ax.set_xlabel("distance between intervals (cM)")
    ax.set_ylabel("coincidence")
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))


# ---------------------------------------------------------------- F: precision and recall

def _marker_gaps(run: dict, chroms: list[str], rows: pd.DataFrame) -> np.ndarray:
    """Distance between the two loci of each row's track (work/phased.<chrom>.npz) that flank its position x
    (rows: chrom, track, x; a locus at exactly x counts as the right flank); NaN where a side has no locus."""
    out = np.full(len(rows), np.nan)
    ch, tr, x = rows["chrom"].astype(str).to_numpy(), rows["track"].astype(str).to_numpy(), rows["x"].to_numpy(float)
    for c in chroms:
        sel = np.flatnonzero(ch == c)
        p = _phased_path(run, c) if sel.size else None
        if p is None:
            continue
        with np.load(p, allow_pickle=False) as z:
            pos, ptr = z["pos"].astype(np.int64), z["track"].astype(str)
        for t in np.unique(tr[sel]):
            j = sel[tr[sel] == t]
            loc = np.sort(pos[ptr == t])
            k = np.searchsorted(loc, x[j], side="left")
            ok = (k > 0) & (k < loc.size)
            out[j[ok]] = loc[k[ok]] - loc[k[ok] - 1]
    return out


def _real_vs_planted(run: dict, chroms: list[str], passed: pd.DataFrame, planted, nums) -> str | None:
    """'finer' or 'coarser' when the counted crossovers are placed more or less finely than the found planted
    ones (rank-sum test of widths at WIDTH_TEST_P) and the marker gaps around them differ the same way (same
    test): planted ones sit at random places, real ones where crossovers fall. None otherwise."""
    if planted is None or len(passed) < F.MIN_CURVE:
        return None
    f = planted[planted["found"]]
    if len(f) < F.MIN_CURVE:
        return None
    rw = (passed["end"] - passed["start"]).to_numpy(float)
    pw = (f["end"].astype(float) - f["start"].astype(float)).to_numpy()
    p_w = float(stats.mannwhitneyu(rw, pw, alternative="two-sided").pvalue)
    nums.add("width_real_vs_planted_p", p_w, F.sig(p_w), "crossovers.tsv + work/planted.tsv",
             "two-sided rank-sum test of the widths of counted real and found planted crossovers")
    real = pd.DataFrame({"chrom": passed["chrom"], "track": passed["track"],
                         "x": (passed["start"] + passed["end"]) / 2})
    plan = pd.DataFrame({"chrom": f["chrom"], "track": f["track"], "x": f["pos"].astype(float)})
    rg, pg = _marker_gaps(run, chroms, real), _marker_gaps(run, chroms, plan)
    rg, pg = rg[np.isfinite(rg)], pg[np.isfinite(pg)]
    if p_w >= WIDTH_TEST_P or rg.size < F.MIN_CURVE or pg.size < F.MIN_CURVE:
        return None
    p_g = float(stats.mannwhitneyu(rg, pg, alternative="two-sided").pvalue)
    nums.add("gap_real", float(np.median(rg)), F.length(np.median(rg)), "work/phased.<chrom>.npz",
             "median gap between the loci flanking a counted crossover (its track)")
    nums.add("gap_planted", float(np.median(pg)), F.length(np.median(pg)), "work/phased.<chrom>.npz",
             "median gap between the loci flanking a found planted crossover (its track)")
    nums.add("gap_real_vs_planted_p", p_g, F.sig(p_g), "work/phased.<chrom>.npz", "two-sided rank-sum test")
    finer = np.median(rw) < np.median(pw)
    if p_g >= WIDTH_TEST_P or (np.median(rg) < np.median(pg)) != finer:
        return None
    return "finer" if finer else "coarser"


# ---------------------------------------------------------------- legend

def _headline(d, nums) -> str:
    n_mei = nums.get("n_meioses")
    if nums.get("n_pass") == 0:
        return ("No crossover passed in this family: the painted chromosomes show what each offspring received, but "
                "no switch between a parent's two haplotypes was certain enough to count.")
    n_c = nums.get("n_counted_units")
    noun = {"f2": ("F2 plant", "F2 plants"), "ril": ("line", "lines"), "gametes": ("gamete", "gametes"),
            "dh": ("doubled haploid", "doubled haploids"), "bc": ("plant", "plants")}.get(d["cross"],
                                                                                    ("offspring", "offspring"))
    who = f"{nums.shown('n_counted_units')} {noun[0] if n_c == 1 else noun[1]}"
    if nums.get("n_flagged_units"):
        k = nums.get("n_flagged_units")
        who += f" (and {nums.shown('n_flagged_units')} flagged {noun[0] if k == 1 else noun[1]}, not counted)"
    per = nums.shown("count_mean") if "count_mean" in nums else None
    txt = (f"Every offspring carries a record of where its parents' chromosomes crossed over: "
           f"{nums.shown('n_pass')} crossover{F.plural(nums.get('n_pass'))} in {F.count(n_mei)} meios"
           f"{'i' if n_mei == 1 else 'e'}s of {who}")
    if per is not None:
        txt += f", {per} per chromosome {'pair in one plant' if d['two'] else 'in one meiosis'}"
    if "median_width" in nums:
        txt += f", half placed to within {nums.shown('median_width')}"
    return txt + "."


def _phase_breaks(d: dict) -> int:
    """Stretches of nocall.bed across which the two sides could not be linked (reason in PHASE_BREAK)."""
    return len(_phase_break_bed(d))


def _legend_gallery(run, d, geo, nums) -> str:
    cross = d["cross"]
    who = {"gametes": "gamete", "dh": "doubled haploid", "ril": "line"}.get(cross, "plant" if d["two"] else
                                                                           "offspring")
    if d["part"]:
        lead = (f"The {nums.shown('seq_drawn')} longest of {nums.shown('seq_all')} sequences ({nums.shown('bp_drawn')} "
                f"of {nums.shown('bp_all')}), to scale. ")
    else:
        lead = ""
    if cross == "f1":
        txt = ("Each offspring's chromosome painted by the haplotype it received, one row per meiosis and one block "
               "per parent (blue and vermillion: that parent's two haplotypes")
    elif d["two"]:
        txt = (f"Each {who}'s chromosomes painted by what it carries (blue: both copies from {d['pn']['parent1']}; "
               f"vermillion: both from {d['pn']['parent2']}; yellow: heterozygous")
    else:
        txt = (f"Each {who}'s chromosomes painted by the haplotype it received from the hybrid parent (blue: from "
               f"{d['pn']['parent1']}; vermillion: from {d['pn']['parent2']}")
    txt += "; light gray: not decoded; hatched: no crossover can be seen there"
    n_br = _phase_breaks(d)
    if n_br:
        nums.add("phase_breaks", n_br, F.count(n_br), "nocall.bed",
                 "stretches whose reason is parents_alike or segment_boundary")
        txt += ", and colors may swap across it where the two sides could not be linked"
    txt += "). Black marks: each crossover's interval"
    why = _flag_words(d, nums)
    if why:
        txt += f"; gray: flagged, not counted ({why})"
    fl = sorted(d["flagged"])
    if fl:
        names = nums.add("flagged_names", ", ".join(fl), ", ".join(fl), "samples.tsv", "flagged offspring")
        txt += (f"; pale rows: {names}, flagged and not counted" if len(fl) <= 3 else
                f"; pale rows: the {nums.shown('n_flagged_units')} flagged offspring, not counted")
    txt += ". Rows are sorted by the haplotype at the left end, then by where each switch falls" + (
        " along the genome" if geo["named"] and len(d["chroms"]) > 1 else
        ", anew on each chromosome" if len(d["chroms"]) > 1 else "") + ("; flagged rows last." if fl else ".")
    if geo.get("land") is not None:
        txt += (f" Beneath: cM per Mb in {nums.shown('landscape_window')} windows with {nums.shown('ci_level')} "
                "interval, gray the chromosome's mean")
        n_hot = len(geo["hot"]) if geo["hot"] is not None else 0
        n_cold = len(geo["cold"]) if geo["cold"] is not None else 0
        if n_hot or n_cold:
            nums.add("n_hot", n_hot, F.count(n_hot), "hotspots.bed", "hot regions")
            nums.add("n_cold", n_cold, F.count(n_cold), "coldspots.bed", "cold regions")
            txt += f"; {nums.shown('n_hot')} hot and {nums.shown('n_cold')} cold regions"
        if nums.get("landscape_cut"):
            cut = nums.get("landscape_cut")
            txt += f"; {nums.shown('landscape_cut')} interval{F.plural(cut)} cut at the top (caret)"
        txt += "."
    if geo.get("mark"):
        txt += " Box: the region of the next panel."
    if d["part"]:
        txt += F.rest_text(nums, "counted crossover")
    unnamed = F.unnamed_text(geo, nums)
    return lead + txt + (" " + unnamed if unnamed else "")


def _flag_words(d: dict, nums) -> str:
    """Why the gray marks drawn are not counted: '5 shared by more offspring at one place than recombination
    allows; 1 near a chromosome end', each filter value in plain words (FILTER_WORDS, else as written), most first;
    crossovers that passed in an offspring left out last. A crossover carrying several filters counts under each."""
    import re
    from collections import Counter
    xo = d["xo"][d["xo"]["chrom"].astype(str).isin(d["drawn"])]
    gray = xo[(xo["filter"] != "PASS") | xo["unit"].isin(d["flagged"])]
    c = Counter(f for v in gray["filter"].astype(str) for f in re.split(r"[;,]", v) if f.strip() and f != "PASS")
    parts = []
    for name, k in sorted(c.items(), key=lambda kv: (-kv[1], kv[0])):
        nums.add(f"flagged_{name}", k, F.count(k), "crossovers.tsv",
                 f"flagged crossovers drawn carrying the filter {name}")
        words = FILTER_WORDS.get(name, name.replace("_", " "))
        if "{close}" in words:
            close = nums.add("close_pair_bp", FC.CLOSE_PAIR_BP, F.length(FC.CLOSE_PAIR_BP), "family door",
                             "CLOSE_PAIR_BP: crossovers of one offspring closer than this are a close pair")
            words = words.replace("{close}", close)
        parts.append(f"{nums.shown(f'flagged_{name}')} {words}")
    k = int((gray["filter"] == "PASS").sum())
    if k:
        nums.add("flagged_unit_xo", k, F.count(k), "crossovers.tsv + run.json",
                 "crossovers drawn that passed, in offspring left out")
        parts.append(f"{nums.shown('flagged_unit_xo')} in offspring left out")
    note = F.several_filters(c, int((gray["filter"] != "PASS").sum()), "crossover")
    return "; ".join(parts) + note


def _legend_example(d, ex, nums) -> str:
    unit = str(ex["unit"])
    nums.add("example_unit", unit, unit, "crossovers.tsv", "offspring of the example crossover")
    w = nums.add("example_width_text", float(ex["width"]), F.length(ex["width"]), "crossovers.tsv",
                 "width of the example's interval")
    who = "from the same parent" if d["cross"] == "f1" else "of the same cross"
    both = " (blue above vermillion: both seen)" if d["two"] else ""
    het = "yellow: heterozygous; " if d["two"] else ""
    away = " and away from stretches whose two sides could not be linked" if _phase_breaks(d) else ""
    rule = ("the most typical in width and support among those that are the only crossover of their offspring's "
            f"chromosome in the window{away}")
    lead = F.example_lead(len(d["passed"]), "crossover", rule)
    return (f"{lead}, in {unit} (top) with its sibs {who} beneath: every locus a tick in the hue of the "
            f"allele it shows{both}, over the state decoded there (pale; {het}white: not decoded). The switch lies "
            f"within the {w} black bar (dotted edges); the sibs' own crossovers are marked as in the panel above.")


def _legend_counts(d, nums) -> str:
    unit, chrom = ("pair in one plant (two meioses)", "chromosome pairs") if d["two"] else ("in one meiosis",
                                                                                         "chromosomes")
    txt = (f"Crossovers per chromosome {unit}, over {nums.shown('count_instances')} {chrom}, against chance (gray: "
           f"Poisson with each chromosome's own mean, {nums.shown('count_mean')} overall). "
           f"{nums.shown('zero_observed')} of {chrom} had none, where chance gives {nums.shown('zero_expected')}")
    if "dispersion" in nums:
        txt += f"; the counts vary {nums.shown('dispersion')} times as much as their mean (chance: 1)"
    return txt + "."


def _legend_map(run, d, gmap, nums) -> str:
    tracks = gmap["tracks"]
    if len(tracks) > 1:
        names = [d["pn"].get(t, t) for t in tracks]
        lens = " and ".join(f"{nums.shown('map_total' if i == 0 else f'map_total_{t}')} cM ({n})"
                            for i, (t, n) in enumerate(zip(tracks, names)))
        who = f"each parent (solid {names[0]}, dashed {names[1]}): {lens}"
    else:
        who = f"{'both parents together' if tracks[0] == 'sex-averaged' else 'the family'}: " \
              f"{nums.shown('map_total')} cM over {nums.shown('n_chroms')} chromosome{F.plural(nums.get('n_chroms'))}"
    drawn = (f" Lines for the {nums.shown('seq_drawn')} sequences drawn above; the length sums all "
             f"{nums.shown('seq_all')}.") if d["part"] else ""
    per = "one line per chromosome" + (" and parent" if len(tracks) > 1 else "")
    per += ", named at its end" if gmap.get("named") else ""
    return (f"The genetic map against the physical one, {per}, every counted crossover a step, for {who}. Gray: "
            f"the straight line of even recombination along each chromosome.{drawn}")


def _legend_coincidence(c, nums) -> str:
    txt = ("How often two crossovers fall in the same meiosis at a given distance, relative to chance (coincidence, "
           f"with {nums.shown('ci_level')} interval); below the gray line at 1, one crossover keeps others away "
           "(interference)")
    if nums.get("coinc_left_out"):
        txt += (f"; {nums.shown('coinc_left_out')} longer distance{F.plural(nums.get('coinc_left_out'))}, where chance "
                f"expects fewer than {nums.shown('coinc_min_expected')} pairs, left out")
    return txt + "."


def _fit_text(run, nums) -> str:
    it = run.get("interference")
    if it is None or it.empty or "kind" not in it:
        return ""
    f = it[(it["kind"].astype(str) == "fit")]
    f = f[pd.to_numeric(f["nu"], errors="coerce").notna()]
    if f.empty:
        return ""
    r = f.iloc[0]
    nu, lo, hi = (float(r[k]) for k in ("nu", "nu_lo", "nu_hi"))
    nums.add("nu", nu, F.sig(nu, 2), "interference.tsv", "gamma model shape (1: no interference)")
    nums.add("nu_lo", lo, F.sig(lo, 2), "interference.tsv", "95% interval")
    nums.add("nu_hi", hi, F.sig(hi, 2), "interference.tsv", "95% interval")
    txt = (f"Crossovers are spaced more evenly than chance: interference strength {nums.shown('nu')} "
           f"({nums.shown('nu_lo')} to {nums.shown('nu_hi')})")
    if "nu_no_interference" in r.index and np.isfinite(pd.to_numeric(r["nu_no_interference"], errors="coerce")):
        v = float(r["nu_no_interference"])
        nums.add("nu_null", v, F.sig(v, 2), "interference.tsv", "the same estimate on data without interference")
        txt += f", where the same data without interference give {nums.shown('nu_null')}"
    if str(r.get("interference", "")) not in ("yes",):
        txt = txt.replace("Crossovers are spaced more evenly than chance: interference",
                          "Interference not shown:")
    return txt + "."


def _legend_precision(run, nums, n_pass: int, planted, side: str | None = None) -> str:
    txt = "Share of the crossovers placed within each interval width (green)"
    if n_pass >= F.MIN_CURVE:
        txt += f": half within {nums.shown('median_width')}, 90% within {nums.shown('p90_width')}"
    else:
        txt += ": one tick per crossover, too few for a curve"
    rec = F.pooled_recall(run.get("power"))
    if rec is not None:
        nums.add("recall", rec["recall"], F.share(rec["recall"]), "power.tsv",
                 "found over could be found, pooled over chromosomes (recall x n_detectable summed)")
        nums.add("n_detectable", rec["n"], F.count(rec["n"]), "power.tsv",
                 "planted crossovers that could be found (n_detectable summed)")
    has_recall = rec is not None
    if planted is not None and "planted_share" in nums:
        txt += (f". Pink: crossovers planted into the data by joining two offspring, out of the "
                f"{nums.shown('planted_detectable')} that could be found; {nums.shown('planted_share')} were found")
        if side is not None:                    # the two curves differ with the marker density where each falls
            txt += (". Planted crossovers are spread evenly along the sequence and show the precision of an average "
                    f"place; real ones fall where markers are {'denser' if side == 'finer' else 'sparser'}")
    elif has_recall:
        txt += (f". Of {nums.shown('n_detectable')} crossovers planted into the data by joining two offspring, "
                f"{nums.shown('recall')} were found")
    return txt + "."


def _interference_reason(it, d, nums) -> str:
    """Why interference.tsv has no coincidence curve, in a legend clause ('' when it gives no reason); the reasons
    of several tracks that differ only in their counts are given once, with each track's count."""
    import re
    if it is None or it.empty or "reason" not in it:
        return ""
    g = it[it["reason"].notna() & (it["reason"].astype(str).str.len() > 0)]
    if g.empty:
        return ""
    reasons = [str(r).rstrip(".") for r in g["reason"]]
    tracks = [str(t) for t in g["track"]] if "track" in g else [""] * len(reasons)
    pat = re.compile(r"^Only (\d[\d,]*) pairs (.*), and at least (\d[\d,]*) are needed (.*)$")
    m = [pat.match(r) for r in reasons]
    if len(reasons) > 1 and all(m) and len({(x.group(2), x.group(3), x.group(4)) for x in m}) == 1:
        names = [d["pn"].get(t, t) for t in tracks]
        counts = " and ".join(f"{x.group(1)} ({n})" for x, n in zip(m, names))
        text = f"only {counts} pairs {m[0].group(2)}, and at least {m[0].group(3)} are needed {m[0].group(4)}"
    else:
        text = reasons[0][0].lower() + reasons[0][1:]
    nums.add("interference_reason", text, text, "interference.tsv", "reason column")
    return text


def _not_shown(run, d, nums, can_paint, ex, coinc, planted) -> list[str]:
    nums_free = []
    if not can_paint:
        nums_free.append("the painted chromosomes and the example, since the run kept no decoded blocks")
    elif ex is None:
        if not len(d["passed"]):
            why = "no crossover was counted"
        elif not d.get("has_evidence"):
            why = "the run kept no evidence per locus"
        else:
            why = (F.no_example_reason("crossover", bool(d["files"].get("nocall")), d["part"])
                   + ", the only one of its offspring's chromosome in the window and away from phase breaks")
        nums_free.append("an example crossover, since " + why)
    it = run.get("interference")
    if coinc is None:
        reason = _interference_reason(it, d, nums)
        if reason:
            nums_free.append("interference against distance, since " + reason)
        elif it is not None and not it.empty and _fit_text(run, F.Numbers()) == "":
            nums_free.append("interference against distance, which needs crossovers of single meioses")
    if planted is None:
        nums_free.append("the widths of planted crossovers, since the run kept no table of them")
    if not nums_free:
        return []
    return ["Not shown: " + "; ".join(nums_free) + "."]
