"""Overview figure of a pool run: crossovers on single molecules.

Panels, each left out when its data are absent (the page closes up):
  one typical crossover read (chosen by rule) among the parental reads of the same place, every marker allele a
    tick in its parent's hue, in genome coordinates;
  every crossover read as a row aligned at its switch, beside as many parental reads drawn the same way, with the
    share of parent-2 alleles along them on top;
  every chromosome with its crossover reads as ticks and the landscape beneath;
  the rate per Mb of read of each sample, against the control sample when there is one;
  precision: the share of crossovers placed within each interval width, real and planted.
"""
import math
import os
import zlib

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator

from . import figure as F

EVIDENCE_COLUMNS = ["sample", "read", "chrom", "kind", "pos", "allele"]
# columns of reads_evidence.tsv.gz: every marker locus of each crossover read and of its parental neighbors
EVIDENCE_TYPES = {"sample": str, "read": str, "chrom": str, "kind": str, "pos": "int64", "allele": "int8"}
# their types, given so the file is read once (iter_table finds the types of untyped columns in a first pass)
ROWS_MIN_MM, ROWS_MAX_MM = 16.0, 40.0
# height of each block of aligned reads: 14 mm plus 0.05 mm a read (a 600-dpi pixel row and more), within these
# bounds, so the panel with the most data gets the most room and a page of 240 mm keeps the other panels
ROW_MAX_MM = 3.0
# tallest row of the aligned reads: one crossover read is one row, not a block of the page
TICK_MM = 0.25
# width on the page of one bin of the aligned reads: a marker allele shows as a tick a quarter millimeter wide
PALE = 0.3
# ink of a parent's hue painted along a read between two of its markers (as the family figure's decoded haplotypes)
PROFILE_BINS = 80
# most bins of the share of parent-2 alleles above the aligned reads (half a kb each at a 20-kb half window)
PROFILE_MARKERS = 2.0
# a profile bin is at least this many median marker spacings wide, so it holds alleles of most reads crossing it
EXAMPLE_ROWS_MAX = 40
# parental reads drawn around the example at most (those covering the most of its window): the door keeps about
# 20 per crossover read, and a hotspot can gather more from its neighbors' picks
SLOT_OFF, SLOT_GAP, SLOTS = 12.0, 13.0, 3
# bottom row: three slots of one width (as the genomes figure), panel letter 12 mm left of each axis
# ---------------------------------------------------------------- reading the evidence in one pass

def _read_starts(df: pd.DataFrame) -> np.ndarray:
    """Row indices where a new read begins (rows of one read are written together)."""
    if df.empty:
        return np.zeros(0, np.int64)
    s, r, k = (df[c].astype(str).to_numpy() for c in ("sample", "read", "kind"))
    new = np.r_[True, (s[1:] != s[:-1]) | (r[1:] != r[:-1]) | (k[1:] != k[:-1])]
    return np.flatnonzero(new)


def read_evidence(path: str, passed: pd.DataFrame, ex, half: float, chunksize: int | None = None) -> dict:
    """One streamed pass over reads_evidence.tsv.gz. Returns crossover[i] = (pos, allele) of the i-th row of
    passed (None when the file lacks it); partner[i] = (pos, allele) of its parental neighbor: a parental read of
    the same sample and chromosome whose markers span its whole interval, each used once, given out from the
    narrowest interval up, each time the free one covering the most of the window of +-half around the switch
    (ties to the lowest hash of the read name, so neither parent nor file order is favored); example =
    {read: (pos, allele)} of the parental reads whose markers overlap the interval of ex; n_rows read."""
    n = len(passed)
    sample = (passed["sample"].astype(str) if "sample" in passed.columns else pd.Series([""] * n)).to_numpy()
    unit = passed["unit"].astype(str).to_numpy()
    keys = {(s, u): i for i, (s, u) in enumerate(zip(sample, unit))}
    cross, partner = [None] * n, [None] * n
    # every parental read that spans some crossover read's interval, kept as flat arrays (no object per read):
    # its markers, its offset and length in them, its name; and the pairs (crossover row, score, hash, candidate)
    cand, c_pos, c_al, c_off, c_len, c_name = [], [], [], [], [], []
    n_cand = n_kept = 0
    groups = {}
    chrom_x = passed["chrom"].astype(str).to_numpy()
    for (s, c) in set(zip(sample, chrom_x)):
        idx = np.flatnonzero((sample == s) & (chrom_x == c))
        st = passed["start"].to_numpy(np.int64)[idx]
        o = np.argsort(st, kind="stable")
        idx = idx[o]
        groups[(s, c)] = (idx, passed["start"].to_numpy(np.int64)[idx], passed["end"].to_numpy(np.int64)[idx],
                          passed["mid"].to_numpy(float)[idx])
    want = None
    if ex is not None:
        want = (str(ex.get("sample", "")), str(ex["chrom"]), int(ex["start"]), int(ex["end"]))
    example = {}
    n_rows = 0

    def take(df):
        st = _read_starts(df)
        if not st.size:
            return
        en = np.r_[st[1:], len(df)]
        pos = df["pos"].to_numpy(np.int64)
        al = df["allele"].to_numpy(np.int8)
        kind = df["kind"].astype(str).to_numpy()[st]
        samp = df["sample"].astype(str).to_numpy()[st]
        read = df["read"].astype(str).to_numpy()[st]
        chrom = df["chrom"].astype(str).to_numpy()[st]
        first = np.minimum.reduceat(pos, st)
        last = np.maximum.reduceat(pos, st)
        for j in np.flatnonzero(kind == "crossover"):
            i = keys.get((samp[j], read[j]))
            if i is not None:
                cross[i] = (pos[st[j]:en[j]].copy(), al[st[j]:en[j]].copy())
        par = np.flatnonzero(kind == "parental")
        if not par.size:
            return
        if want is not None:
            m = par[(samp[par] == want[0]) & (chrom[par] == want[1]) & (first[par] < want[3]) & (last[par] >= want[2])]
            for j in m:
                example[read[j]] = (pos[st[j]:en[j]].copy(), al[st[j]:en[j]].copy())
        sc_key = pd.DataFrame({"s": samp[par], "c": chrom[par]})
        for (s, c), g in sc_key.groupby(["s", "c"], sort=False):
            grp = groups.get((s, c))
            if grp is None:
                continue
            idx, S, E, M = grp
            jj = par[g.index.to_numpy()]
            f, la = first[jj], last[jj]
            lo = np.searchsorted(S, f, side="left")             # intervals starting at or after the first marker
            hi = np.searchsorted(S, la, side="right")           # ... and before the last one
            cnt = hi - lo
            tot = int(cnt.sum())
            if not tot:
                continue
            rr = np.repeat(np.arange(jj.size), cnt)
            xx = np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt) + np.repeat(lo, cnt)
            ok = E[xx] - 1 <= la[rr]                             # the whole interval inside the read's markers
            rr, xx = rr[ok], xx[ok]
            if not rr.size:
                continue
            sc = np.minimum(la[rr], M[xx] + half) - np.maximum(f[rr], M[xx] - half)
            nonlocal n_cand, n_kept
            ru = np.unique(rr)
            js = jj[ru]
            ln = en[js] - st[js]
            rows_ = np.repeat(st[js] - (np.cumsum(ln) - ln), ln) + np.arange(int(ln.sum()))
            pp = pos[rows_]
            c_pos.append(pp.astype(np.int32) if pp.size and pp.max() < 2 ** 31 else pp)   # half the memory
            c_al.append(al[rows_])
            c_off.append(n_kept + np.cumsum(ln) - ln)
            c_len.append(ln)
            c_name.append(np.char.add(np.char.add(samp[js].astype(str), "\t"), read[js].astype(str)))
            hj = np.array([zlib.crc32(read[j].encode()) for j in js], np.int64)
            k_ = np.searchsorted(ru, rr)
            cand.append(np.column_stack([idx[xx], sc, hj[k_], n_cand + k_]))
            n_cand += ru.size
            n_kept += int(ln.sum())

    carry = None
    for chunk in F.iter_table(path, columns=EVIDENCE_COLUMNS, chunksize=chunksize, dtype=EVIDENCE_TYPES):
        n_rows += len(chunk)
        if carry is not None and len(carry):
            chunk = pd.concat([carry, chunk], ignore_index=True)
        else:
            chunk = chunk.reset_index(drop=True)
        st = _read_starts(chunk)
        if not st.size:
            carry = None
            continue
        carry = chunk.iloc[st[-1]:].reset_index(drop=True)     # the last read may go on in the next chunk
        take(chunk.iloc[:st[-1]].reset_index(drop=True))
    if carry is not None and len(carry):
        take(carry)
    if cand:
        c = np.concatenate(cand)
        cand.clear()
        names = np.concatenate(c_name)
        c_name.clear()
        same = pd.factorize(names)[0]                           # a read written twice (two stretches) is one read
        del names
        P = np.concatenate(c_pos)
        c_pos.clear()
        A = np.concatenate(c_al)
        c_al.clear()
        off, ln = np.concatenate(c_off), np.concatenate(c_len)
        rank = np.empty(n, np.int64)
        w = (passed["end"] - passed["start"]).to_numpy(float)
        rank[np.lexsort((np.arange(n), w))] = np.arange(n)      # narrowest interval first, as the rows are drawn
        o = np.lexsort((c[:, 2], -c[:, 1], rank[c[:, 0].astype(np.int64)]))
        c = c[o]
        used = set()
        row = c[:, 0].astype(np.int64)
        gid = c[:, 3].astype(np.int64)
        uid = same[gid]
        starts = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
        for a_, b_ in zip(starts, np.r_[starts[1:], len(c)]):
            for k in range(a_, b_):
                if uid[k] not in used:
                    used.add(uid[k])
                    g = gid[k]
                    partner[row[a_]] = (P[off[g]:off[g] + ln[g]].astype(np.int64), A[off[g]:off[g] + ln[g]].copy())
                    break
    return dict(crossover=cross, partner=partner, example=example, n_rows=n_rows)


# ---------------------------------------------------------------- data

def _collect(run: dict, nums: F.Numbers) -> dict:
    meta = run["meta"]
    ext = meta.extra or {}
    sizes = {str(c): int(n) for c, n in meta.chrom_sizes.items()}
    files = F.run_files(run)
    xo = run["crossovers"]
    if xo is None:
        xo = pd.DataFrame(columns=["chrom", "start", "end", "mid", "width", "filter", "unit", "sample"])
    f = xo["filter"].astype(str)
    passed = xo[f == "PASS"].reset_index(drop=True)
    flagged = xo[f != "PASS"].reset_index(drop=True)
    samples = run.get("samples")
    roles = {}
    if samples is not None and not samples.empty and {"sample", "role"} <= set(samples.columns):
        roles = dict(zip(samples["sample"].astype(str), samples["role"].astype(str)))
    pools = [s for s, r in roles.items() if r == "pool"]
    controls = [s for s, r in roles.items() if r == "control"]
    nums.add("n_pass", len(passed), F.count(len(passed)), "crossovers.tsv", "crossover reads with filter PASS")
    nums.add("n_flagged", len(flagged), F.count(len(flagged)), "crossovers.tsv",
             "crossover reads with another filter (recurrent_switch)")
    breaks = ext.get("phase_breaks") or []
    nums.add("n_sites", len(breaks), F.count(len(breaks)), "run.json", "extra.phase_breaks: recurrent switch sites")
    nums.add("n_chroms", len(sizes), F.count(len(sizes)), "run.json", "chrom_sizes")
    nums.add("ci_level", F.CONF, F.share(F.CONF), "layout", "level of every interval drawn or given")
    nums.add("parents", "1, 2", "1, 2", "crossovers.tsv", "parents numbered as in the run (parent1, parent2)")
    if len(passed):
        w = (passed["end"] - passed["start"]).to_numpy(float)
        nums.add("median_width", float(np.median(w)), F.length(np.median(w)), "crossovers.tsv",
                 "median interval width (end - start) of PASS crossover reads")
        nums.add("p90_width", float(np.quantile(w, 0.9)), F.length(np.quantile(w, 0.9)), "crossovers.tsv",
                 "90th percentile of PASS widths")
        nums.add("p90_level", 0.9, "90%", "layout", "share of PASS crossover reads within p90_width")
    if samples is not None and pools and "informative_reads" in samples.columns:
        inf = int(pd.to_numeric(samples.loc[samples["role"] == "pool", "informative_reads"], errors="coerce").sum())
        nums.add("informative_reads", inf, F.count(inf), "samples.tsv", "informative reads of the pool samples")
    return dict(meta=meta, ext=ext, sizes=sizes, chroms=list(sizes), files=files, xo=xo, passed=passed,
                flagged=flagged, samples=samples, pools=pools, controls=controls)


def _complex(d: dict, nums) -> dict | None:
    """Complex reads of the pool samples by reason, counted chunk by chunk."""
    path = d["files"].get("complex_reads")
    if not path:
        return None
    pools = set(d["pools"])
    counts: dict[str, int] = {}
    for ch in F.iter_table(path, columns=["sample", "reason"]):
        if pools:
            ch = ch[ch["sample"].astype(str).isin(pools)]
        for k, v in ch["reason"].astype(str).value_counts().items():
            counts[k] = counts.get(k, 0) + int(v)
    multi = counts.get("multiple_switches", 0)
    split = counts.get("supplementary", 0)
    alien = counts.get("fits_neither", 0)
    other = sum(counts.values()) - multi - split - alien
    nums.add("complex_multi", multi, F.count(multi), "complex_reads.tsv",
             "pool reads with reason multiple_switches (two or more switches)")
    nums.add("complex_split", split, F.count(split), "complex_reads.tsv",
             "pool reads with reason supplementary (aligned to two places: chimeric molecules)")
    nums.add("complex_neither", alien, F.count(alien), "complex_reads.tsv",
             "pool reads with reason fits_neither (a part fits neither parent)")
    nums.add("complex_other", other, F.count(other), "complex_reads.tsv", "pool reads with any other reason")
    return dict(multi=multi, split=split, neither=alien, other=other)


def _half(d: dict, nums) -> float | None:
    """Half width of the windows of the example and of the aligned reads: the read length N50 (half the read
    bases lie in reads at least this long, so most reads fit whole on either side of their switch), rounded up."""
    n50 = d["ext"].get("read_n50") or d["ext"].get("median_informative_span")
    if not n50:
        return None
    half = F.nice_ceiling(float(n50))
    nums.add("half_window", half, F.length(half), "run.json",
             "half width of panels A and B: the read length N50 (extra.read_n50), rounded up")
    return half


def _markers(path: str | None, chrom: str, lo: float, hi: float) -> np.ndarray:
    """Marker positions in [lo, hi) of one chromosome, by the tabix index when there is one, else streamed."""
    if not path:
        return np.zeros(0, np.int64)
    if os.path.exists(path + ".tbi"):
        import pysam
        with pysam.TabixFile(path) as tb:
            if chrom not in tb.contigs:
                return np.zeros(0, np.int64)
            return np.array([int(r.split("\t")[1]) for r in tb.fetch(chrom, max(0, int(lo)), int(hi))], np.int64)
    out = []
    for ch in F.iter_bed(path):
        ch = ch[(ch["chrom"] == chrom) & (ch["start"] >= lo) & (ch["start"] < hi)]
        out.append(ch["start"].to_numpy(np.int64))
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def _orient(passed: pd.DataFrame) -> np.ndarray:
    """True where a crossover read goes from parent 2 to parent 1: drawn mirrored, so parent 1 is always left."""
    return (passed["left_state"].astype(str) == "parent2").to_numpy() if "left_state" in passed.columns \
        else np.zeros(len(passed), bool)


def _aligned(d: dict, ev: dict, half: float, nums) -> dict | None:
    """Every PASS crossover read with its evidence as a row (narrowest interval first), its partner beside it."""
    p = d["passed"]
    have = np.array([c is not None for c in ev["crossover"]], bool)
    if not have.any():
        return None
    w = (p["end"] - p["start"]).to_numpy(float)
    order = np.lexsort((np.arange(len(p)), w))
    order = order[have[order]]
    flip = _orient(p)
    mids = p["mid"].to_numpy(float)
    rows = dict(order=order, xo=[ev["crossover"][i] for i in order], par=[ev["partner"][i] for i in order],
                mid=mids[order], flip=flip[order],
                left=np.where(flip, mids - p["end"].to_numpy(float), p["start"].to_numpy(float) - mids)[order],
                right=np.where(flip, mids - p["start"].to_numpy(float), p["end"].to_numpy(float) - mids)[order])
    n = len(order)
    # the parental block by parent (parent 1, parent 2, as many of each, none found), each in the crossover
    # reads' order (narrowest interval first), so the two parents read as two blocks, not as alternating rows
    kind = np.array([3 if r is None else 0 if (r[1] == 1).sum() > (r[1] == 2).sum() else
                     1 if (r[1] == 2).sum() > (r[1] == 1).sum() else 2 for r in rows["par"]])
    po = np.argsort(kind, kind="stable")
    rows.update(par=[rows["par"][i] for i in po], par_mid=rows["mid"][po], par_flip=rows["flip"][po])
    nums.add("rows_parental_p1", int((kind == 0).sum()), F.count(int((kind == 0).sum())), "reads_evidence.tsv.gz",
             "parental reads drawn with most alleles of parent 1 (top of their block)")
    nums.add("rows_parental_p2", int((kind == 1).sum()), F.count(int((kind == 1).sum())), "reads_evidence.tsv.gz",
             "parental reads drawn with most alleles of parent 2 (beneath those of parent 1)")
    n_par = sum(1 for r in rows["par"] if r is not None)
    nums.add("rows_crossover", n, F.count(n), "crossovers.tsv + reads_evidence.tsv.gz",
             "PASS crossover reads drawn as rows (every marker locus of each)")
    nums.add("rows_parental", n_par, F.count(n_par), "reads_evidence.tsv.gz",
             "crossover reads with a parental neighbor spanning their whole interval (drawn beneath)")
    # share of parent-2 alleles left and right of the interval (parent-1 side left), and of the neighbors
    a1 = a2 = b1 = b2 = q1 = q2 = 0
    for r, m, fl, lft, rgt in zip(rows["xo"], rows["mid"], rows["flip"], rows["left"], rows["right"]):
        x = (r[0] - m) * (-1 if fl else 1)
        a = r[1]
        a1 += int(((x < lft) & (a == 1)).sum())
        a2 += int(((x < lft) & (a == 2)).sum())
        b1 += int(((x > rgt) & (a == 1)).sum())
        b2 += int(((x > rgt) & (a == 2)).sum())
    for r in rows["par"]:
        if r is not None:
            q1 += int((r[1] == 1).sum())
            q2 += int((r[1] == 2).sum())
    if a1 + a2:
        nums.add("profile_left", a2 / (a1 + a2), F.share(a2 / (a1 + a2)), "reads_evidence.tsv.gz",
                 "share of parent-2 alleles of crossover reads on the parent-1 side of their interval")
    if b1 + b2:
        nums.add("profile_right", b2 / (b1 + b2), F.share(b2 / (b1 + b2)), "reads_evidence.tsv.gz",
                 "share of parent-2 alleles of crossover reads on the parent-2 side of their interval")
    if q1 + q2:
        nums.add("profile_parental", q2 / (q1 + q2), F.share(q2 / (q1 + q2)), "reads_evidence.tsv.gz",
                 "share of parent-2 alleles of the parental neighbors")
    return rows


def _counts(reads, mids, flips, half: float, n_bins: int, group: int):
    """Per row group of `group` reads, across -half..half in n_bins bins (reads mirrored where flips): the
    alleles of parent 1 and of parent 2 in each bin, and how many reads cover the bin between two neighboring
    markers of parent 1, of parent 2, or of the two parents (fill[0], fill[1], fill[2])."""
    n_g = int(math.ceil(len(reads) / group))
    c1 = np.zeros((n_g, n_bins))
    c2 = np.zeros((n_g, n_bins))
    diff = np.zeros((3, n_g, n_bins + 1))
    bw = 2 * half / n_bins
    for k, (r, m, fl) in enumerate(zip(reads, mids, flips)):
        if r is None or not r[0].size:
            continue
        x = (r[0].astype(float) + 0.5 - m) * (-1 if fl else 1)
        o = np.argsort(x, kind="stable")
        x, a = x[o], r[1][o]
        b = np.floor((x + half) / bw).astype(np.int64)
        ok = (b >= 0) & (b < n_bins)
        g = k // group
        np.add.at(c1[g], b[ok & (a == 1)], 1)
        np.add.at(c2[g], b[ok & (a == 2)], 1)
        if b.size > 1:
            state = np.where(a[:-1] != a[1:], 2, a[:-1] - 1)
            lo = np.clip(b[:-1], 0, n_bins)
            hi = np.clip(b[1:] + 1, 0, n_bins)
            keep = hi > lo
            np.add.at(diff, (state[keep], g, lo[keep]), 1)
            np.add.at(diff, (state[keep], g, hi[keep]), -1)
    fill = np.cumsum(diff, axis=2)[:, :, :n_bins]
    return c1, c2, fill


def _pale(color, ink: float = PALE) -> np.ndarray:
    return 1.0 - ink * (1.0 - np.array(to_rgb(color)))


def _image(c1, c2, fill, sub: int) -> np.ndarray:
    """RGBA rows: a bin with alleles in the full hue of the parent of most of them; else, where the reads run
    between two markers, the pale hue of their parent (light gray where the parent changes, or where a group
    holds as many of each); nothing elsewhere. Never a blend of the two hues, which would mean nothing. Each row
    is `sub` pixels tall, with a pixel of space above and below when there is room."""
    n_g, n_b = c1.shape
    tot = c1 + c2
    blue, verm, gray, light = (np.array(to_rgb(c)) for c in (F.BLUE, F.VERMILLION, F.GRAY, F.LIGHT))
    tick = np.where((c2 > c1)[..., None], verm, np.where((c1 > c2)[..., None], blue, gray))
    f1, f2, fx = fill
    back = np.where(((f1 > f2) & (f1 > fx))[..., None], _pale(F.BLUE),
                    np.where(((f2 > f1) & (f2 > fx))[..., None], _pale(F.VERMILLION), light))
    covered = (f1 + f2 + fx) > 0
    img = np.zeros((n_g * sub, n_b, 4))
    pad = 1 if sub >= 4 else 0
    for r in range(pad, sub - pad):
        rows = img[r::sub]
        rows[covered, :3] = back[covered]
        rows[covered, 3] = 1.0
        rows[tot > 0, :3] = tick[tot > 0]
        rows[tot > 0, 3] = 1.0
    return img


def _rate_ci(n: float, span_bp: float) -> tuple[float, float]:
    """Exact (Garwood) Poisson interval of a count, as cM per Mb of span."""
    lo, hi = F.poisson_ci(n)
    return 100 * lo / span_bp * 1e6, 100 * hi / span_bp * 1e6


def _by_calls(st: pd.DataFrame | None) -> bool:
    """Whether the rates are the called reads over the span and the chance of a call (samples.tsv gives that chance,
    power); in older runs they sum every read's crossover probability."""
    return st is not None and "power" in st.columns


def _called_share(st: pd.DataFrame | None) -> float | None:
    """Called crossover reads of the pool samples over the crossovers that the overall rate of older runs sums
    (samples.tsv)."""
    if st is None or not {"role", "crossover_reads", "expected_crossovers"} <= set(st.columns):
        return None
    rows = st[st["role"].astype(str) == "pool"]
    n, e = (pd.to_numeric(rows[c], errors="coerce").sum() for c in ("crossover_reads", "expected_crossovers"))
    return min(1.0, float(n / e)) if e > 0 else None


def _rates(d: dict, nums) -> pd.DataFrame | None:
    """Rate per Mb of read (cM/Mb) of every pool and control sample, with its 95% interval."""
    st = d["samples"]
    need = {"sample", "role", "crossovers_per_mb", "informative_span_bp", "expected_crossovers"}
    if st is None or st.empty or not need <= set(st.columns):
        return None
    rows = []
    for _, r in st.iterrows():
        if str(r["role"]) not in ("pool", "control"):
            continue
        span = float(r["informative_span_bp"])
        rate = pd.to_numeric(pd.Series([r["crossovers_per_mb"]]), errors="coerce").iloc[0]
        if not span or not np.isfinite(rate):
            continue
        num = lambda k, r=r: pd.to_numeric(pd.Series([r.get(k)]), errors="coerce").iloc[0]
        by_calls = _by_calls(st)
        if by_calls:
            lo, hi = (100 * float(num(f"crossovers_per_mb_{k}")) for k in ("lower", "upper"))
            how = "crossovers_per_mb_{} x 100: 95% interval from the called reads and the planted crossovers"
        else:
            lo, hi = _rate_ci(float(r["expected_crossovers"]), span)
            how = "exact Poisson 95% interval of expected_crossovers over informative_span_bp"
        name = str(r["sample"])
        v = 100 * float(rate)
        up = pd.to_numeric(pd.Series([r.get("crossovers_per_mb_upper")]), errors="coerce").iloc[0]
        n_xo = pd.to_numeric(pd.Series([r.get("crossover_reads")]), errors="coerce").iloc[0]
        # a sample with no crossover read: its rate is shown as the door's upper limit, not as a bar
        limit = 100 * float(up) if np.isfinite(up) and n_xo == 0 else np.nan
        if np.isfinite(limit):
            nums.add(f"rate_{name}_upper", limit, F.sig(limit, 3), "samples.tsv",
                     "crossovers_per_mb_upper x 100: " + ("upper end of the 95% interval" if by_calls else
                                                          "one-sided 95% upper limit") + " of the rate (no crossover read)")
        nums.add(f"rate_{name}", v, F.sig(v, 3), "samples.tsv", "crossovers_per_mb x 100 (cM/Mb)")
        nums.add(f"rate_{name}_lo", lo, F.sig(lo, 2), "samples.tsv", how.format("lower"))
        nums.add(f"rate_{name}_hi", hi, F.sig(hi, 2), "samples.tsv", how.format("upper"))
        rows.append((name, str(r["role"]), v, lo, hi, limit))
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["sample", "role", "rate", "lo", "hi", "limit"])
    return pd.concat([df[df["role"] == "pool"], df[df["role"] == "control"]], ignore_index=True)


def _power(run: dict, nums) -> bool:
    """Recall of the planted crossovers: the pool door's row over all sequences, else pooled from the rows."""
    allrow = run.get("power_all")
    pw = run.get("power")
    if allrow and np.isfinite(float(allrow.get("recall", np.nan))):
        r, lo, hi = float(allrow["recall"]), float(allrow["recall_lo"]), float(allrow["recall_hi"])
        n = int(allrow["n_detectable"])
        mw = pd.to_numeric(pd.Series([allrow.get("median_width")]), errors="coerce").iloc[0]
        src = "power.tsv (row all)"
        span_weighted = str(allrow.get("scope", "")) == "run"     # the door's span-weighted run row
    elif (pooled := F.pooled_recall(pw)) is not None:
        r, lo, hi, n = pooled["recall"], pooled["lo"], pooled["hi"], pooled["n"]
        mw = pooled["median_width"] if pooled["median_width"] is not None else np.nan
        src = "power.tsv (pooled over the rows)"
        span_weighted = False
    else:
        return False
    if span_weighted:
        how = ("share of the planted crossovers found, were they spread evenly over the informative read span (each "
               "sequence by its share of that span; power.tsv header)")
        ci = "95% interval of that share, as power.tsv gives it"
    else:
        how, ci = "planted crossovers found over those that could be found", "exact binomial 95% interval"
    nums.add("recall", r, F.share(r), src, how)
    nums.add("recall_lo", lo, F.share(lo), src, ci)
    nums.add("recall_hi", hi, F.share(hi), src, ci)
    nums.add("recall_span_weighted", int(span_weighted), str(int(span_weighted)), src,
             "1: planted only inside the informative span and weighted by it (scope column of power.tsv)")
    k_seq = 0 if pw is None else len(pw)
    nums.add("recall_sequences", k_seq, F.count(k_seq), "power.tsv", "rows of single sequences")
    nums.add("n_detectable", n, F.count(n), src, "planted crossovers that join reads of the two parents")
    if np.isfinite(mw) and r > 0:
        nums.add("planted_median_width", float(mw), F.length(mw), src, "median interval width of those found")
    return True


def _seq_span(run: dict, chroms) -> dict:
    """Informative read span of each sequence: the pool samples' read exposure (exposure.npz) summed over it."""
    ex = run.get("exposure")
    out = {}
    for c in chroms:
        try:
            lo, hi, w = ex.segments(c)
        except (AttributeError, KeyError):
            return {}
        out[c] = float(((hi - lo) * w).sum())
    return out


def _planted(run: dict, nums) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    """The found planted crossovers of work/planted.tsv (chrom, pos, detectable, found, start, end; read in
    chunks; of several pool samples the first, the one power.tsv describes): their interval widths, their weights and the height their curve ends at. With the door's
    span-weighted run row in power.tsv, each sequence counts by its share of the informative read span (its found
    plantings weighted by that share over its detectable plantings) and the curve ends at the run row's recall;
    otherwise every planting counts once and the curve ends at found over detectable."""
    path = os.path.join(run["work"], "planted.tsv")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None, None, 0.0
    w, cw, det, first = [], [], {}, None
    for ch in F.iter_table(path):
        if "sample" in ch.columns and len(ch):
            first = first or str(ch["sample"].iloc[0])
            ch = ch[ch["sample"].astype(str) == first]
        if not {"chrom", "detectable", "found", "start", "end"} <= set(ch.columns):
            return None, None, 0.0
        dt = ch["detectable"].astype(str).str.lower().isin(("true", "1"))
        fnd = ch["found"].astype(str).str.lower().isin(("true", "1")) & dt
        s, e = pd.to_numeric(ch["start"], errors="coerce"), pd.to_numeric(ch["end"], errors="coerce")
        fnd &= s.notna() & e.notna()
        for c, k in ch.loc[dt, "chrom"].astype(str).value_counts().items():
            det[c] = det.get(c, 0) + int(k)
        w.append((e[fnd] - s[fnd]).to_numpy(float))
        cw.append(ch.loc[fnd, "chrom"].astype(str).to_numpy())
    n = sum(det.values())
    if not n:
        return None, None, 0.0
    w = np.concatenate(w) if w else np.zeros(0)
    cw = np.concatenate(cw) if cw else np.zeros(0, str)
    k = int(w.size)
    nums.add("planted_detectable", n, F.count(n), "work/planted.tsv", "planted crossovers that could be found")
    nums.add("planted_found", k, F.count(k), "work/planted.tsv", "planted crossovers found")
    nums.add("planted_sequences", len(det), F.count(len(det)), "work/planted.tsv",
             "sequences with planted crossovers that could be found")
    allrow = run.get("power_all") or {}
    rec = pd.to_numeric(pd.Series([allrow.get("recall")]), errors="coerce").iloc[0]
    span = _seq_span(run, list(det)) if str(allrow.get("scope", "")) == "run" and np.isfinite(rec) else {}
    tot = sum(v for c, v in span.items() if det.get(c))
    if tot > 0:
        # each found planting stands for its sequence's share of the span over the sequence's detectable plantings
        wt = np.array([span.get(c, 0.0) / det[c] / tot for c in cw])
        nums.add("planted_share_span", float(wt.sum()), F.share(float(wt.sum())), "work/planted.tsv + exposure.npz",
                 "share found, each sequence by its share of the informative read span (checks the run row)")
        top = float(rec)
        lo, hi = float(allrow["recall_lo"]), float(allrow["recall_hi"])
        src, how = "power.tsv (run row)", "95% interval of that share, as power.tsv gives it"
    else:
        wt = np.ones(k)
        top = k / n
        lo, hi = F.binom_ci(k, n)
        src, how = "work/planted.tsv", "exact binomial 95% interval"
    nums.add("planted_share", top, F.share(top), src, "share found: where the pink curve ends")
    nums.add("planted_share_lo", lo, F.share(lo), src, how)
    nums.add("planted_share_hi", hi, F.share(hi), src, how)
    return w, wt, top


def _weigh_planted(ax, w: np.ndarray, wt: np.ndarray, top: float) -> None:
    """Redraw the planted (pink) curve of figure.precision_panel with each found planting at its weight, ending at
    the same height."""
    line = next((ln for ln in ax.lines if to_rgb(ln.get_color()) == to_rgb(F.PURPLE)), None)
    ok = np.isfinite(w) & (w > 0)
    w, wt = w[ok], wt[ok]
    if line is None or not w.size or np.allclose(wt, wt[0]):
        return
    o = np.argsort(w, kind="stable")
    y = np.cumsum(wt[o]) / wt.sum() * top
    line.set_data(np.r_[w[o][0], w[o]], np.r_[0, y])


# ---------------------------------------------------------------- drawing helpers

def _pos_axis(ax, lo: float, hi: float) -> str:
    """Genome positions on the top axis in kb (Mb on chromosomes past 1 Mb), as many decimals as the step needs;
    returns the unit."""
    loc = F.inner_locator(lo, hi)
    ax.xaxis.set_major_locator(loc)
    locs = np.asarray(loc.locs, float)
    step = float(np.min(np.diff(locs))) if locs.size > 1 else (hi - lo)
    unit, div = ("Mb", 1e6) if hi >= 1e6 else ("kb", 1e3)
    digits = max(0, -math.floor(math.log10(step / div) + 1e-9))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / div:,.{digits}f}"))
    return unit


def _name(page, ax, y: float, text: str, color, size: float) -> None:
    """A row name in the name column left of a panel, at data y."""
    ax.text(-1.2 / page.data_width, y, text, transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=size, color=color)


def _read_row(ax, pos, al, y: float, h: float, tick_lw: float, lo, hi) -> None:
    """One molecule: painted between each two neighboring markers in the pale hue of their parent (light gray
    where the parent changes), each allele a tick in its parent's full hue."""
    if not pos.size:
        return
    o = np.argsort(pos, kind="stable")
    x, a = pos[o].astype(float) + 0.5, al[o]
    if x.size > 1:
        cols = [F.LIGHT if a0 != a1 else (_pale(F.BLUE) if a0 == 1 else _pale(F.VERMILLION))
                for a0, a1 in zip(a[:-1], a[1:])]
        ax.broken_barh(list(zip(x[:-1], np.diff(x))), (y - h / 2, h), facecolors=cols, lw=0, zorder=2)
    m = (x >= lo) & (x <= hi)
    seg = np.stack([np.column_stack([x[m], np.full(m.sum(), y - h / 2)]),
                    np.column_stack([x[m], np.full(m.sum(), y + h / 2)])], axis=1)
    ax.add_collection(LineCollection(seg, colors=list(np.where(a[m] == 2, F.VERMILLION, F.BLUE)),
                                     linewidths=tick_lw, zorder=3))


# ---------------------------------------------------------------- build

def build(run: dict) -> F.Drawing:
    nums = F.Numbers()
    d = _collect(run, nums)
    page = F.Page()
    L, DW, W = page.left, page.data_width, page.width
    letters = iter("ABCDEFGH")
    legend: list[tuple[str, str]] = []
    passed = d["passed"]
    cx = _complex(d, nums)
    half = _half(d, nums)
    ev_path = d["files"].get("reads_evidence")
    can_ev = bool(ev_path) and half is not None and len(passed) > 0
    drawn = d["drawn"] = F.gallery_sequences(d["sizes"], DW)
    ex = F.choose_example(d["xo"], [c for c in d["chroms"] if c in drawn], drawn, half, d["files"].get("nocall"),
                          nums) if can_ev else None
    ev = read_evidence(ev_path, passed, ex, half) if can_ev else None
    rows = _aligned(d, ev, half, nums) if ev is not None else None
    mol = None
    if ex is not None and ev is not None:
        i = int(np.flatnonzero((passed["event_id"].astype(str) == str(ex["event_id"])).to_numpy())[0])
        if ev["crossover"][i] is not None:
            mol = _molecule_data(ex, ev["crossover"][i], ev["example"], half, nums)
            if mol is not None:
                mol["meta"] = run["meta"]
    rates = _rates(d, nums)
    has_power = _power(run, nums)
    pw, p_wt, p_top = _planted(run, nums)
    land = run.get("landscape")
    has_land = land is not None and not land.empty and bool(land["evaluable"].any())

    # heights
    mol_h = mol["height"] if mol is not None else 0.0
    n_rows = len(rows["order"]) if rows is not None else 0
    prof = n_rows >= F.MIN_CURVE
    rows_h = min(float(np.clip(14.0 + 0.05 * n_rows, ROWS_MIN_MM, ROWS_MAX_MM)), ROW_MAX_MM * n_rows) if rows else 0.0
    h_mol = 6.0 + mol_h if mol is not None else 0.0
    h_rows = (3.0 + (11.0 if prof else 0.0) + 2 * rows_h + 1.5 + 8.0) if rows is not None else 0.0
    small = [k for k, v in (("rates", rates), ("precision", len(passed) or None)) if v is not None]
    h_small = 2.0 + 24.0 + 9.0 if small else 0.0
    others = sum(F.GAP_MM + h for h in (h_mol, h_rows, h_small) if h)
    F.gallery_numbers(d["sizes"], drawn, d["passed"], nums, "PASS crossover reads", flagged=d["flagged"])
    if has_land:
        land = land[land["chrom"].astype(str).isin(drawn)]
        has_land = bool(land["evaluable"].any())
    budget = F.MAX_HEIGHT_MM - 2.0 - others
    if len(drawn) < len(d["sizes"]):
        # a draft: the shelves gallery_sequences fitted them to (gallery_plan fills the budget otherwise)
        budget = min(budget, F.GALLERY_DRAFT_SHELVES * F.shelf_height(1, F.LABEL_ROW_MM, has_land) + 0.01)
    plan = F.gallery_plan(drawn, 0, has_land, budget)

    # place
    y = 0.0
    if mol is not None:
        a_letter = next(letters)
        page.letter(a_letter, y)
        page.box("molecule", L, y + 6.0, DW, mol_h)
        y += h_mol + F.GAP_MM
    if rows is not None:
        b_letter = next(letters)
        page.letter(b_letter, y)
        yy = y + 3.0
        if prof:
            page.box("profile", L, yy, DW, 9.5)
            yy += 11.0
        page.box("rows_crossover", L, yy, DW, rows_h)
        yy += rows_h + 1.5
        page.box("rows_parental", L, yy, DW, rows_h)
        y = yy + rows_h + 8.0 + F.GAP_MM
    g_letter = next(letters)
    page.letter(g_letter, y)
    ticks = {c: g["mid"].to_numpy() for c, g in passed.groupby("chrom")}
    fl = {c: g["mid"].to_numpy() for c, g in d["flagged"].groupby("chrom")}
    mark = (ex["chrom"], ex["mid"] - half, ex["mid"] + half) if mol is not None and str(ex["chrom"]) in drawn \
        else None
    geo = F.gallery(page, y + 0.5, plan, drawn, [], ticks, land if has_land else None, run.get("hot"),
                    run.get("cold"), nums,
                    flagged=fl, tick_label="crossover reads", rate_label="cM/Mb", mark=mark,
                    mark_label=nums.add("window_span", 2 * half, F.length(2 * half), "run.json",
                                        "width of the windows of A and B: twice the half window")
                    if mark is not None else "")
    # the shelves as placed (gallery_plan reserves a painted row even when there is none)
    y = max(page.boxes[f"gallery{k}"][1] + page.boxes[f"gallery{k}"][3] for k in range(len(geo["rows"])))
    small_letters = {}
    if small:
        y += F.GAP_MM + 2.0
        w = (W - 5.0 - SLOT_OFF * SLOTS - SLOT_GAP * (SLOTS - 1)) / SLOTS
        x0 = 0.0
        for name in small:
            small_letters[name] = next(letters)
            page.letter(small_letters[name], y, x=x0)
            wn = _rates_width(rates, d) if name == "rates" else w
            page.box(name, x0 + SLOT_OFF, y + 2.0, wn, 24.0)
            x0 += SLOT_OFF + wn + SLOT_GAP
        y += 2.0 + 24.0 + 9.0
    page.end = y
    page.figure()

    # draw
    if mol is not None:
        _draw_molecule(page, mol, ex, half, d, nums)
        legend.append((a_letter, _legend_molecule(ex, mol, nums, d)))
    if rows is not None:
        pn = F.parent_names(d["meta"])
        _draw_rows(page, rows, half, prof, d["ext"].get("median_marker_spacing"), nums, pn)
        legend.append((b_letter, _legend_rows(rows, prof, nums, a_letter if mol is not None else None, pn)))
    F.thin_names(page, geo, F.draw_gallery(page, geo))
    d["unnamed"] = F.unnamed_text(geo, nums)
    legend.append((g_letter, _legend_gallery(run, d, nums, mark is not None, small_letters.get("rates"), has_land)))
    for name in small:
        ax = page.axes(name)
        if name == "rates":
            _draw_rates(ax, rates, d)
            legend.append((small_letters[name], _legend_rates(rates, d, nums)))
        else:
            # the planted curve ends at the share found: pw.size / n_planted
            n_pl = pw.size / p_top if pw is not None and p_top > 0 else nums.get("planted_detectable") \
                if pw is not None else 0
            F.precision_panel(ax, (passed["end"] - passed["start"]).to_numpy(float), nums, planted_widths=pw,
                              n_planted=n_pl, unit_label="interval width")
            if pw is not None:
                _weigh_planted(ax, pw, p_wt, p_top)
            legend.append((small_letters[name], _legend_precision(d, nums, len(passed), pw is not None)))
    headline = _headline(d, nums)
    notes = _notes(run, d, cx, ev_path, half, ex, mol, rows, rates, has_power and "precision" not in small, nums)
    return F.Drawing(page=page, headline=headline, panels=legend, numbers=nums, notes=notes,
                     provenance=F.provenance(run, nums))


# ---------------------------------------------------------------- panel A: one molecule

def _molecule_data(ex, xread, example: dict, half: float, nums) -> dict:
    """The example crossover read and the parental reads of the same place, split by the parent whose alleles
    they carry (most of their markers), each group by start; at most EXAMPLE_ROWS_MAX, those covering the most
    of the window first. Rows are laid out in mm (y down): the marker sites, the interval, parent-1 reads, the
    crossover read, parent-2 reads."""
    mid = float(ex["mid"])
    lo, hi = mid - half, mid + half
    reads = []
    for name, (pos, al) in example.items():
        if not pos.size:
            continue
        cover = min(pos.max(), hi) - max(pos.min(), lo)
        reads.append((name, pos, al, float((al == 2).mean()), float(cover)))
    reads.sort(key=lambda r: (-r[4], r[0]))
    n_all = len(reads)
    reads = reads[:EXAMPLE_ROWS_MAX]
    p1 = sorted([r for r in reads if r[3] < 0.5], key=lambda r: (r[1].min(), r[0]))
    p2 = sorted([r for r in reads if r[3] >= 0.5], key=lambda r: (r[1].min(), r[0]))
    nums.add("example_parental", n_all, F.count(n_all), "reads_evidence.tsv.gz",
             "parental reads whose markers overlap the example's interval")
    nums.add("example_parent1", len(p1), F.count(len(p1)), "reads_evidence.tsv.gz",
             "of them drawn, most alleles of parent 1")
    nums.add("example_parent2", len(p2), F.count(len(p2)), "reads_evidence.tsv.gz",
             "of them drawn, most alleles of parent 2")
    nums.add("example_loci", int(xread[0].size), F.count(xread[0].size), "reads_evidence.tsv.gz",
             "marker loci of the example crossover read")
    n = len(p1) + len(p2)
    row = float(np.clip((A_READS_MM - A_XO_MM) / max(n, 1), A_ROW_MIN, A_ROW_MAX))
    # the name of each group sits at its middle and keeps LABEL_MM from the crossover read's name
    g1 = max(0.6, LABEL_MM - len(p1) * row / 2 - A_XO_MM / 2) if p1 else 0.6
    g2 = max(0.6, LABEL_MM - len(p2) * row / 2 - A_XO_MM / 2) if p2 else 0.6
    y = A_TOP_MM
    y1 = [y + (k + 0.5) * row for k in range(len(p1))]
    y += len(p1) * row + g1
    y_xo = y + A_XO_MM / 2
    y += A_XO_MM + g2
    y2 = [y + (k + 0.5) * row for k in range(len(p2))]
    y += len(p2) * row + 0.3
    return dict(xread=xread, p1=p1, p2=p2, n_all=n_all, row=row, y1=y1, y_xo=y_xo, y2=y2, height=y)


A_TOP_MM = 3.8
# panel A: marker row (2.4 mm, room for its 6-pt name) and the interval bar above the first read
A_READS_MM = 26.0
# height the reads of panel A share: 40 parental reads at 0.6 mm, so A stays the size of a lead panel
A_XO_MM = 1.8
# the crossover read's row, taller than a parental read's so the eye finds it
A_ROW_MIN, A_ROW_MAX = 0.55, 1.6
# a parental read's row: never thinner than a hairline gap between ticks, never taller than the crossover read
LABEL_MM = 2.6
# least distance between the centers of two names in the name column (6-7 pt text is 2.1-2.5 mm tall)


def _draw_molecule(page, mol: dict, ex, half: float, d: dict, nums) -> None:
    from matplotlib import rcParams
    ax = page.axes("molecule")
    mid = float(ex["mid"])
    lo, hi = mid - half, mid + half
    chrom = str(ex["chrom"])
    ax.set_xlim(lo, hi)
    ax.set_ylim(mol["height"], 0)
    ax.spines[["bottom", "left", "right"]].set_visible(False)
    ax.set_yticks([])
    ax.xaxis.tick_top()
    unit = _pos_axis(ax, lo, hi)
    # the sequence name and unit in the name column, on the line of the tick labels
    ax.annotate(f"{chrom} ({unit})", (-1.2 / page.data_width, 1.0), xycoords="axes fraction",
                xytext=(0, rcParams["xtick.major.size"] + rcParams["xtick.major.pad"]), textcoords="offset points",
                ha="right", va="bottom", fontsize=F.FONT_PT)
    row = mol["row"]
    tick_lw = 0.6 if row >= 0.9 else 0.45
    # markers: every site where the parents differ
    mk = _markers(d["files"].get("markers"), chrom, lo, hi)
    nums.add("example_markers", int(mk.size), F.count(mk.size), "markers.bed.gz", "marker sites in panel A")
    F._ticks(ax, mk + 0.5, 0.5, 2.0, F.GRAY, F.THIN_PT)
    _name(page, ax, 1.25, "markers", F.GRAY, F.TICK_PT)
    s, e = float(ex["start"]), float(ex["end"])
    for (_, pos, al, _, _), yy in zip(mol["p1"] + mol["p2"], mol["y1"] + mol["y2"]):
        _read_row(ax, pos, al, yy, 0.8 * row, tick_lw, lo, hi)
    pos, al = mol["xread"]
    _read_row(ax, pos, al, mol["y_xo"], 0.8 * A_XO_MM, tick_lw + 0.15, lo, hi)
    ax.add_patch(Rectangle((s, A_TOP_MM - 0.3), e - s, mol["height"] - A_TOP_MM + 0.2, facecolor=F.LIGHT,
                           alpha=0.6, lw=0, zorder=0))
    ax.plot([s, e], [2.9, 2.9], color=F.INK, lw=1.6, solid_capstyle="butt", zorder=4)
    ys1, ys2 = mol["y1"], mol["y2"]
    pn = F.parent_names(mol.get("meta"))
    for ys, who, col in ((ys1, pn["parent1"], F.BLUE), (ys2, pn["parent2"], F.VERMILLION)):
        if ys:       # the parental reads of one parent beside the example, counted in words
            _name(page, ax, (ys[0] + ys[-1]) / 2, f"{who}: {F.count(len(ys))} read{F.plural(len(ys))}", col,
                  F.FONT_PT if len(ys) * row >= 2.4 else F.TICK_PT)
    _name(page, ax, mol["y_xo"], "crossover read", F.INK, F.FONT_PT)


# ---------------------------------------------------------------- panel B: every molecule

def _draw_rows(page, rows: dict, half: float, prof: bool, spacing, nums, pn: dict) -> None:
    n = len(rows["order"])
    box = page.boxes["rows_crossover"]
    n_bins = max(50, int(round(box[2] / TICK_MM)))
    px = max(1, int(box[3] * F.MM * F.RASTER_DPI))
    group = max(1, int(math.ceil(n / px)))
    sub = max(1, min(24, px // n)) if group == 1 else 1
    nums.add("row_group", group, F.count(group), "layout",
             "crossover reads grouped into one printed row (1: every read its own row)")
    nums.add("row_bin", 2 * half / n_bins, F.length(2 * half / n_bins), "layout", "bin width of the aligned reads")
    kb = FuncFormatter(lambda v, _: f"{v / 1e3:g}")
    sets = (("rows_crossover", rows["xo"], rows["mid"], rows["flip"], F.GREEN),
            ("rows_parental", rows["par"], rows["par_mid"], rows["par_flip"], F.INK))
    n_prof = PROFILE_BINS
    if spacing:
        n_prof = int(np.clip(2 * half / (PROFILE_MARKERS * spacing), 10, PROFILE_BINS))
    nums.add("profile_bin", 2 * half / n_prof, F.length(2 * half / n_prof), "run.json",
             "bin width of the profile: two median marker spacings (extra.median_marker_spacing), at least "
             "1/80 of the window")
    prof_bins = np.linspace(-half, half, n_prof + 1)
    means, axs = {}, {}
    for key, reads, mids, flips, col in sets:
        ax = axs[key] = page.axes(key)
        c1, c2, fill = _counts(reads, mids, flips, half, n_bins, group)
        img = _image(c1, c2, fill, sub)
        ax.imshow(img, extent=(-half, half, c1.shape[0] * group, 0), aspect="auto", interpolation="nearest",
                  zorder=1)
        ax.set_xlim(-half, half)
        ax.set_ylim(n, 0)
        ax.set_yticks([])
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.axvline(0, color=F.GRAY, lw=F.THIN_PT, ls=(0, (1, 2)), zorder=0)
        if key == "rows_parental":
            ax.xaxis.set_major_formatter(kb)
            ax.set_xlabel("distance from the switch (kb)")
        else:
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
        cnt = nums.shown("rows_crossover" if key == "rows_crossover" else "rows_parental")
        word = "crossover read" if key == "rows_crossover" else "parental read"
        k = nums.get(key)
        lines = [cnt, word + F.plural(k)]
        if page.boxes[key][3] >= 6.0:
            _name(page, ax, n * 0.5 - n * 1.6 / page.boxes[key][3], lines[0], col, F.FONT_PT)
            _name(page, ax, n * 0.5 + n * 1.6 / page.boxes[key][3], lines[1], col, F.FONT_PT)
        else:
            _name(page, ax, n * 0.5, " ".join(lines), col, F.TICK_PT)
        if prof:
            c1p, c2p, _ = _counts(reads, mids, flips, half, n_prof, len(reads))
            nr = np.zeros(n_prof)
            bw = 2 * half / n_prof
            for r, m, fl in zip(reads, mids, flips):
                if r is None:
                    continue
                b = np.unique(np.floor(((r[0] - m) * (-1 if fl else 1) + half) / bw).astype(np.int64))
                b = b[(b >= 0) & (b < n_prof)]
                nr[b] += 1
            tot = c1p[0] + c2p[0]
            means[key] = np.where((nr >= F.MIN_CURVE) & (tot > 0), c2p[0] / np.maximum(tot, 1), np.nan)
    top = page.axes("profile") if prof else axs["rows_crossover"]
    if prof:
        centers = (prof_bins[:-1] + prof_bins[1:]) / 2
        top.plot(centers, 100 * means["rows_parental"], color=F.GRAY, lw=0.8)
        top.plot(centers, 100 * means["rows_crossover"], color=F.GREEN, lw=0.9)
        top.set_xlim(-half, half)
        top.set_ylim(0, 100)
        top.set_yticks([0, 50, 100])
        top.set_xticks([])
        top.spines[["top", "right", "bottom"]].set_visible(False)
        top.set_ylabel(f"{pn['parent2']} (%)", fontsize=F.TICK_PT)
        y_names = 1.0 + 0.6 / page.boxes["profile"][3]
    else:
        y_names = 1.0 + 0.4 / page.boxes["rows_crossover"][3]
    top.text(0.01, y_names, pn["parent1"], transform=top.transAxes, ha="left", va="bottom", fontsize=F.TICK_PT,
             color=F.BLUE)
    top.text(0.99, y_names, pn["parent2"], transform=top.transAxes, ha="right", va="bottom", fontsize=F.TICK_PT,
             color=F.VERMILLION)


# ---------------------------------------------------------------- panel D: rate per sample

BAR_MM = 9.0
# room per bar of the rate panel: a 6-mm bar and the space to the next, a sample name of about 8 characters

def _rates_width(df: pd.DataFrame, d: dict) -> float:
    """Width of the rate panel: BAR_MM per bar (and one for the empty control slot), at least two bars."""
    n = len(df) + (0 if d["controls"] else 1)
    return max(2, n) * BAR_MM


def _draw_rates(ax, df: pd.DataFrame, d: dict) -> None:
    labels = list(df["sample"])
    x = np.arange(len(df))
    cols = [F.GREEN if r == "pool" else F.GRAY for r in df["role"]]
    bar = df["limit"].isna().to_numpy()
    ax.bar(x[bar], df["rate"][bar], color=[c for c, b in zip(cols, bar) if b], width=0.65, lw=0)
    ax.errorbar(x[bar], df["rate"][bar], yerr=[(df["rate"] - df["lo"])[bar], (df["hi"] - df["rate"])[bar]],
                fmt="none", ecolor=F.INK, elinewidth=F.THIN_PT, capsize=1.0, capthick=F.THIN_PT)
    vals = np.r_[df["hi"][bar].to_numpy(float), df["limit"][~bar].to_numpy(float)]
    top = float(np.nanmax(vals)) if np.isfinite(vals).any() else 1.0
    for xi, lim, c in zip(x[~bar], df["limit"][~bar], [c for c, b in zip(cols, bar) if not b]):
        # no crossover read: the rate lies below the upper limit, a line with an arrow down from it
        ax.plot([xi - 0.325, xi + 0.325], [lim, lim], color=c, lw=1.0, solid_capstyle="butt")
        ax.annotate("", xy=(xi, 0.35 * lim), xytext=(xi, lim),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=5))
    if not d["controls"]:
        x = np.r_[x, len(df)]
        labels.append("")
        ax.text(len(df), 0.03 * top * 1.1, "no control", rotation=90, ha="center", va="bottom", fontsize=F.TICK_PT,
                color=F.GRAY)
    ax.set_xticks(x)
    wide = max(F.text_mm(t, F.FONT_PT) for t in labels if t) > BAR_MM - 1.0     # names wider than a bar's room
    ax.set_xticklabels(labels, fontsize=F.TICK_PT if wide else F.FONT_PT, rotation=90 if wide else 0)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_ylim(0, F.nice_ceiling(top * 1.05))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_ylabel("cM/Mb")
    ax.tick_params(axis="x", length=0)


# ---------------------------------------------------------------- legend text

def _samples_text(d: dict) -> str:
    p = d["pools"]
    if not p:
        return "the pool"
    if len(p) <= 3:
        return ", ".join(p[:-1]) + " and " + p[-1] if len(p) > 1 else p[0]
    return f"{F.count(len(p))} pools"


def _headline(d: dict, nums) -> str:
    n = len(d["passed"])
    inf = f" among {nums.shown('informative_reads')} informative reads" if "informative_reads" in nums else ""
    if n == 0:
        return (f"No crossover read was found{inf} of {_samples_text(d)}: no molecule changes parent partway with "
                "evidence enough to call it.")
    t = (f"A read that changes parent partway is one crossover caught on one gamete's DNA: {nums.shown('n_pass')} "
         f"such read{F.plural(n)}{inf} of {_samples_text(d)}")
    if "median_width" in nums:
        t += f", {'half ' if n > 1 else ''}placed to within {nums.shown('median_width')}"
    return t + ". Crossovers are thus counted and placed in the gametes themselves, with no offspring to raise."


def _legend_molecule(ex, mol, nums, d) -> str:
    n1, n2 = nums.get("example_parent1"), nums.get("example_parent2")
    pn = F.parent_names(d["meta"])
    lead = F.example_lead(nums.get("n_pass"), "crossover read", "nearest the median in interval width and evidence")
    t = (f"{lead} ({ex['event_id']}) "
         f"between the parental reads of the same place ({nums.shown('example_parent1')} of "
         f"{pn['parent1']}, {nums.shown('example_parent2')} of {pn['parent2']}): each marker allele a tick in its "
         f"parent's hue (blue {pn['parent1']}, vermillion {pn['parent2']}), each read painted pale between two markers "
         "of one parent and light gray where the parent changes. Gray ticks on "
         f"top: the marker sites, where the parents differ. Gray band and black bar: the {nums.shown('ci_level')} "
         "interval of the switch.")
    if n1 + n2:
        side = d["ext"].get("min_side_bp")
        near = "at a read's end"
        if side:
            near = "within " + nums.add("min_side_bp", side, F.length(side), "run.json",
                                        "extra.min_side_bp: no switch is called this near the end of a read's markers")
            near += " of a read's end"
        t += (" A parental read can carry the other parent's alleles: single ones are read errors, and a run of "
              f"them {near} is a switch too near the end to be called.")
    if nums.get("example_parental") > n1 + n2:
        t += f" Drawn: the {F.count(n1 + n2)} of {nums.shown('example_parental')} that cover most of the window."
    return t


def _legend_rows(rows: dict, prof: bool, nums, a_letter: str | None, pn: dict) -> str:
    p1, p2 = pn["parent1"], pn["parent2"]
    n = nums.get("rows_crossover")
    t = ("The crossover read as a row" if n == 1 else
         f"All {nums.shown('rows_crossover')} crossover reads, one row each (narrowest interval on top)")
    t += (f", painted as in {a_letter}" if a_letter else
          f", every marker allele a tick in its parent's hue (blue {p1}, vermillion {p2}), painted pale "
          "between two markers of one parent and light gray where the parent changes")
    t += (f", aligned at the switch with the {p1} side left; beneath, " +
          ("a parental read of the same place" if n == 1 else "as many parental reads of the same places, each "
           f"used once, {p1}'s on top ({nums.shown('rows_parental_p1')}), then {p2}'s "
           f"({nums.shown('rows_parental_p2')}), each by interval width") + ", drawn the same way")
    if nums.get("rows_parental") < n:
        t += f" ({nums.shown('rows_parental')} found that span the interval)"
    t += "."
    if nums.get("row_group") > 1:
        t += (f" Reads are grouped {nums.shown('row_group')} to a printed line, each tick in the hue of most of "
              "its alleles (gray: as many of each).")
    if "profile_left" in nums and "profile_right" in nums:
        t += (f" Left of the interval {nums.shown('profile_left')} of the alleles are {p2}'s, right of it "
              f"{nums.shown('profile_right')}")
        if "profile_parental" in nums:
            t += f"; of the parental reads, {nums.shown('profile_parental')}"
        t += "."
    if prof:
        t += f" Top: share of {p2} alleles (green crossover reads, gray parental reads)."
    return t


def _legend_gallery(run, d, nums, marked: bool, rates_letter: str | None, has_land: bool) -> str:
    part = nums.get("seq_drawn") < nums.get("seq_all")
    n = len(d["passed"]) - (nums.get("xo_rest") if part else 0)
    key = "xo_drawn" if part else "n_pass"
    if part:
        nums.add("xo_drawn", n, F.count(n), "crossovers.tsv", "PASS crossover reads on the sequences drawn")
    t = (f"The {nums.shown('seq_drawn')} longest of {nums.shown('seq_all')} sequences ({nums.shown('bp_drawn')} of "
         f"{nums.shown('bp_all')}) to scale" if part else "Every chromosome to scale")
    t += (", " + (f"the {nums.shown(key)} crossover reads as black ticks" if n > 1 else
                  "the crossover read as a black tick") + " at the switch" if n else "; no crossover read to mark")
    fl = d["flagged"]
    k = int(fl["chrom"].astype(str).isin(d["drawn"]).sum()) if part and len(fl) else len(fl)
    if k:
        t += " (gray: " + (nums.add("flagged_drawn", k, F.count(k), "crossovers.tsv", "flagged on the sequences drawn")
                           if part else nums.shown("n_flagged")) + " flagged)"
    t += "."
    if part:
        t += F.rest_text(nums, "crossover read")
    if has_land:
        win = run.get("window")
        wtxt = (nums.add("window", win, F.length(win), "work/report.json", "landscape window") + " windows"
                if win else "windows")
        if win and max((run["meta"].chrom_sizes or {"": win + 1}).values()) <= win:
            wtxt = "windows of a whole chromosome"
        drawn = set(d["drawn"])
        nh, nc = (0 if df is None or df.empty or "chrom" not in df.columns
                  else int(df["chrom"].astype(str).isin(drawn).sum()) for df in (run.get("hot"), run.get("cold")))
        hs = nums.add("n_hot", nh, F.count(nh), "hotspots.bed", "hot regions")
        cs = nums.add("n_cold", nc, F.count(nc), "coldspots.bed", "cold regions")
        t += (f" Beneath: the crossover rate in {wtxt} with {nums.shown('ci_level')} interval, against the "
              "chromosome's mean (gray)")
        if "landscape_cut" in nums and nums.get("landscape_cut") > 0:
            k = nums.get("landscape_cut")
            t += (f"; a caret marks the {nums.shown('landscape_cut')} interval{F.plural(k)} that "
                  f"reach{'es' if k == 1 else ''} above the scale")
        if nh or nc:
            parts = ([f"{hs} hot"] if nh else []) + ([f"{cs} cold"] if nc else [])
            t += "; " + " and ".join(parts) + f" region{'s' if max(nh, nc) > 1 else ''}"
        share = _called_share(d["samples"])
        if run.get("landscape") is not None and "chance" in run["landscape"].columns:
            t += ". Windows are corrected, each by its own chance of a call, for the crossovers that were not called."
        elif _by_calls(d["samples"]):
            t += ". Windows are corrected, as the overall rate is, for the crossovers that were not called."
        elif share is None or F.share(share) != "100%":
            t += ". Windows count the called reads only, so they run below the overall rate"
            t += f" in {rates_letter}." if rates_letter else "."
        else:
            t += "."
    if d.get("unnamed"):
        t += " " + d["unnamed"]
    if marked:
        t += " Box: the window of A and B."
    return t


def _legend_rates(df: pd.DataFrame, d: dict, nums) -> str:
    by_calls = _by_calls(d["samples"])

    def one(name):
        if f"rate_{name}_upper" in nums:
            limit = (f"the upper end of the {nums.shown('ci_level')} interval" if by_calls else
                     f"the one-sided {nums.shown('ci_level')} upper limit")
            return (f"{name} at most {nums.shown('rate_' + name + '_upper')} cM/Mb (no crossover read: {limit}, line and "
                    "arrow)")
        return (f"{name} {nums.shown('rate_' + name)} ({nums.shown('rate_' + name + '_lo')} to "
                f"{nums.shown('rate_' + name + '_hi')}) cM/Mb")
    pools = [one(r["sample"]) for _, r in df.iterrows() if r["role"] == "pool"]
    ctrl = [one(r["sample"]) for _, r in df.iterrows() if r["role"] == "control"]
    bars = not df["limit"].notna().all()
    t = ("Crossover rate per Mb of read" + (" from the called reads, corrected for crossovers that were not called" if by_calls
                                            else "") + (f", with {nums.shown('ci_level')} intervals" if bars else "") + ": " +
         "; ".join(pools) + ".")
    if ctrl:
        t += (" Gray: the control, which went through no meiosis, so its rate counts false switches: " +
              "; ".join(ctrl))
        v = d["ext"].get("cm_per_mb_minus_control")
        if d["ext"].get("control_fp_per_Mb") == 0:
            t += ", so nothing was subtracted"
        elif v is not None and np.isfinite(float(v)):
            t += ("; less it, " + nums.add("rate_minus_control", float(v), F.sig(float(v), 3), "run.json",
                                         "extra.cm_per_mb_minus_control") + " cM/Mb")
        t += "."
    else:
        t += (" No control sample was given, so the rate includes chimeric molecules joined in library preparation and may be "
              "too high: only a control of somatic tissue shows whether a rate of a few cM/Mb is above zero.")
    return t


def _legend_precision(d: dict, nums, n_pass: int, table: bool) -> str:
    if n_pass >= F.MIN_CURVE:
        t = (f"Share of the crossover reads placed within each interval width (green): half within "
             f"{nums.shown('median_width')}, {nums.shown('p90_level')} within {nums.shown('p90_width')}.")
    elif n_pass > 1:
        t = (f"Interval width of each crossover read (green ticks; too few for a curve): half within "
             f"{nums.shown('median_width')}.")
    else:
        t = f"Interval width of the crossover read (green tick): {nums.shown('median_width')}."
    sp = d["ext"].get("median_marker_spacing")
    if sp:
        t += (" Markers lie a median " + nums.add("marker_spacing", float(sp), F.length(sp), "run.json",
                                                  "extra.median_marker_spacing") + " apart, which sets this limit.")
    if table:
        sh = f"{nums.shown('planted_share')} ({nums.shown('planted_share_lo')} to {nums.shown('planted_share_hi')})"
        span = "planted_share_span" in nums
        if nums.get("planted_found") >= F.MIN_CURVE:
            t += (" Pink: crossovers planted inside the span the rate rests on (" if span else " Pink: the planted "
                  "crossovers (") + f"{nums.shown('planted_detectable')} could be found), placed within each width"
            t += (", each sequence weighted by its share of that span" if span and
                  nums.get("planted_sequences") > 1 else "") + \
                f"; the curve ends at the share found, {sh}."
        else:
            t += (" Of the crossovers planted inside the span the rate rests on (" if span else
                  " Of the planted crossovers (")
            t += f"{nums.shown('planted_detectable')} could be found), {sh} were found."
    elif "recall" in nums:
        t += " " + _recall_sentence(nums)
    return t


def _recall_sentence(nums) -> str:
    sh = f"{nums.shown('recall')} ({nums.shown('recall_lo')} to {nums.shown('recall_hi')})"
    if nums.get("recall_span_weighted"):
        return (f"Of the crossovers planted inside the span the rate rests on ({nums.shown('n_detectable')} could be "
                f"found), {sh} were found" + (", each sequence counted by its share of that span"
                                              if nums.get("recall_sequences") > 1 else "") + ".")
    return (f"Of {nums.shown('n_detectable')} crossovers planted by joining parental reads of the two parents, {sh} "
            "were found.")


def _notes(run, d, cx, ev_path, half, ex, mol, rows, rates, power_note: bool, nums) -> list[str]:
    out = []
    if power_note:
        # no precision panel to carry it: the planted crossovers say whether the run could have found any
        out.append(_recall_sentence(nums))
    set_aside = []
    if cx is not None:
        kinds = [(cx[k], key, text) for k, key, text in (
            ("multi", "complex_multi", "with two or more switches (conversion tracts or two events)"),
            ("split", "complex_split", "split between two places of the genome (chimeric molecules)"),
            ("neither", "complex_neither", "with a part that fits neither parent (from another place or copy, or a very noisy "
                                           "read)"),
            ("other", "complex_other", "set aside for another reason")) if cx[k]]
        n_cx = sum(cx.values())
        if len(kinds) == 1:
            k, key, text = kinds[0]
            set_aside.append(f"{nums.shown(key)} complex read{F.plural(k)} {text}")
        elif n_cx:
            set_aside.append(f"{F.count(n_cx)} complex reads of the pool, " +
                             ", ".join(f"{nums.shown(key)} {text}" for _, key, text in kinds))
        if n_cx:
            nums.add("complex_all", n_cx, F.count(n_cx), "complex_reads.tsv", "pool reads set aside as complex")
    if len(d["flagged"]):
        k = nums.get("n_sites")
        site = (f" at {nums.shown('n_sites')} recurrent site{F.plural(k)}" if k else " at recurrent sites")
        set_aside.append(f"{nums.shown('n_flagged')} crossover read{F.plural(len(d['flagged']))} switching{site}, more "
                         "than a hotspot can carry (a likely phase or assembly fault)")
    if set_aside:
        out.append("Set aside from every count: " + "; ".join(set_aside) + ".")
    t = "Not shown: crossover interference, since one molecule shows at most one crossover"
    extra = []
    if len(d["passed"]) and not ev_path:
        extra.append("single molecules (no reads_evidence.tsv.gz)")
    elif len(d["passed"]) and half is None:
        extra.append("single molecules (the run gives no read length)")
    elif len(d["passed"]) and rows is None:
        extra.append("single molecules (no crossover read is in reads_evidence.tsv.gz)")
    elif len(d["passed"]) and mol is None:
        part = nums.get("seq_drawn") < nums.get("seq_all")
        why = ("its read is not in reads_evidence.tsv.gz" if ex is not None else
               F.no_example_reason("crossover read", bool(d["files"].get("nocall")), part))
        extra.append(f"a single example ({why})")
    if rates is None:
        extra.append("the rate per sample (no samples.tsv)")
    if not power_note and "recall" not in nums:
        extra.append("planted crossovers (no power.tsv)")
    if extra:
        t += "; nor " + ", ".join(extra)
    out.append(t + ".")
    return out
