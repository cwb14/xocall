"""Figures of a pool run.

  crossovers  every crossover read as a tick along the chromosomes, the rate in cM per Mb beneath
  reads       every crossover read lined up at its switch, its markers colored by parent, above as many reads
              without a crossover
  control     the rate in each pool beside its control library (drawn when the run has a control)
"""
import zlib

import numpy as np
import pandas as pd

from . import figure as F

MAX_READS = 2000        # most crossover reads drawn in 'reads': evenly spaced ones beyond that
EVIDENCE = {"sample": str, "read": str, "chrom": str, "kind": str, "pos": "int64", "allele": "int8"}
# reads_evidence.tsv.gz: every marker (pos, 0-based; allele 1 or 2 = parent) of each crossover read and of the
# reads without a crossover that span a crossover read's interval


def _pool_xo(run: dict) -> pd.DataFrame:
    xo = F.passed(run)
    if "sample" not in xo.columns:
        xo = xo.assign(sample="")
    return xo.assign(chrom=xo["chrom"].astype(str), unit=xo["unit"].astype(str), sample=xo["sample"].astype(str))


def crossovers(run: dict) -> F.Fig | None:
    xo = _pool_xo(run)
    if not len(xo):
        return None
    samples = list(dict.fromkeys(xo["sample"]))
    rows = samples if 1 < len(samples) <= 4 else [None]
    row_mm = 5.0

    def draw_block(cv, ax, chrom, x, y, w, first):
        g = xo[xo["chrom"] == chrom]
        for i, s in enumerate(rows):
            m = g if s is None else g[g["sample"] == s]
            F.rug(ax, m["mid"].to_numpy(float), i * (row_mm + 1) + 0.4, i * (row_mm + 1) + row_mm)
            if first:
                name = "crossover reads" if s is None else F.shown(run, s)
                cv.text(x - 2.0, y + i * (row_mm + 1) + row_mm / 2, name if len(name) <= 15 else name[:14] + "\u2026",
                        ha="right", va="center")

    cv, pl = F.along_genome(run, lambda k: len(rows) * (row_mm + 1), draw_block)
    cap = (f"Each tick is one long read that carries a crossover ({F.count(len(xo))} reads"
           + (f" of {len(samples)} pools" if len(samples) > 1 else "") + "), at its place on the chromosomes. "
           "Beneath, the recombination rate in windows" + (f" of {F.length(run['window'])}" if run.get("window") else "")
           + ", corrected for the crossovers the reads could not show, with its 95% interval; windows under a green "
           "bar are hotter and windows shaded gray colder than their chromosome's average (hotspots.bed, coldspots.bed).")
    return F.Fig("crossovers", cv, cap + pl.left_out())


def read_evidence(path: str, xo: pd.DataFrame) -> tuple[dict, dict]:
    """One streamed pass over reads_evidence.tsv.gz: {(sample, read): (pos, allele)} of the crossover reads in xo,
    and for as many of them as have one a read without a crossover from the same sample whose markers span the
    crossover's interval, each used once ({index of the crossover in xo: (pos, allele)}; among several the one
    with the lowest hash of its name, so neither parent nor file order is favored)."""
    want = {(s, u): i for i, (s, u) in enumerate(zip(xo["sample"], xo["unit"]))}
    by = {}
    for (s, c), g in xo.reset_index(drop=True).groupby(["sample", "chrom"]):
        o = np.argsort(g["start"].to_numpy(), kind="stable")
        by[(s, c)] = (g.index.to_numpy()[o], g["start"].to_numpy(np.int64)[o], g["end"].to_numpy(np.int64)[o])
    cross, cand = {}, {}

    def take(ch: pd.DataFrame) -> None:
        key = (ch["sample"].astype(str) + "\t" + ch["read"].astype(str) + "\t" + ch["kind"].astype(str)).to_numpy()
        st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        en = np.r_[st[1:], len(ch)]
        pos, al = ch["pos"].to_numpy(np.int64), ch["allele"].to_numpy(np.int8)
        samp, read, chrom, kind = (ch[c].astype(str).to_numpy()[st] for c in ("sample", "read", "chrom", "kind"))
        for j in range(st.size):
            p, a = pos[st[j]:en[j]], al[st[j]:en[j]]
            if kind[j] == "crossover":
                if (samp[j], read[j]) in want:
                    cross[(samp[j], read[j])] = (p.copy(), a.copy())
                continue
            grp = by.get((samp[j], chrom[j]))
            if grp is None:
                continue
            idx, s0, e0 = grp
            h = zlib.crc32(read[j].encode())
            for i in idx[(s0 >= p.min()) & (e0 <= p.max() + 1)]:
                if i not in cand or h < cand[i][0]:
                    cand[i] = (h, read[j], p.copy(), a.copy())

    tail = None                                   # the last read of a chunk may go on in the next one
    for ch in F.iter_table(path, columns=list(EVIDENCE), dtype=EVIDENCE):
        if tail is not None:
            ch = pd.concat([tail, ch], ignore_index=True)
        if ch.empty:
            continue
        last = (ch["sample"].astype(str) + "\t" + ch["read"].astype(str) + "\t" + ch["kind"].astype(str)).to_numpy()
        cut = int(np.flatnonzero(np.r_[True, last[1:] != last[:-1]])[-1])
        tail = ch.iloc[cut:]
        if cut:
            take(ch.iloc[:cut])
    if tail is not None and len(tail):
        take(tail)
    used, partner = set(), {}
    for i in sorted(cand, key=lambda i: cand[i][0]):
        if cand[i][1] not in used:
            used.add(cand[i][1])
            partner[i] = cand[i][2:]
    return cross, partner


def _rows(reads: list[tuple[np.ndarray, np.ndarray]], half: float, n_px: int) -> np.ndarray:
    """Reads as image rows over [-half, half): the stretch between two neighboring markers of one parent in that
    parent's pale color, each marker in its full color; white where the read has no marker."""
    strong = {1: np.array(F.to_rgb(F.BLUE)), 2: np.array(F.to_rgb(F.VERMILLION))}
    faint = {k: F.pale(v, 0.3) for k, v in strong.items()}
    img = np.ones((max(len(reads), 1), n_px, 3))
    f = n_px / (2 * half)
    for i, (x, a) in enumerate(reads):
        px = np.clip(((x + half) * f).astype(int), 0, n_px - 1)
        for k in range(len(px) - 1):
            if a[k] == a[k + 1] and a[k] in faint:
                img[i, px[k]:px[k + 1] + 1] = faint[int(a[k])]
        for k in (1, 2):
            img[i, px[a == k]] = strong[k]
    return img


def reads(run: dict) -> F.Fig | None:
    xo = _pool_xo(run).reset_index(drop=True)
    path = (run.get("files") or {}).get("reads_evidence")
    if not len(xo) or not path:
        return None
    n_all = len(xo)
    if n_all > MAX_READS:
        xo = xo.iloc[np.linspace(0, n_all - 1, MAX_READS).round().astype(int)].reset_index(drop=True)
    cross, partner = read_evidence(path, xo)
    sign = np.where(xo["left_state"].astype(str).to_numpy() == "parent2", -1.0, 1.0)     # parent 1 to the left
    mid = xo["mid"].to_numpy(float)

    def aligned(i, pa):
        x = (pa[0] - mid[i]) * sign[i]
        o = np.argsort(x, kind="stable")
        return x[o], pa[1][o]

    top = [aligned(i, cross[k]) for i, k in enumerate(zip(xo["sample"], xo["unit"])) if k in cross]
    if len(top) < 3:
        return None
    low = [aligned(i, pa) for i, pa in partner.items()]
    half = F.nice_ceiling(float(np.quantile([max(abs(x[0]), abs(x[-1])) for x, _ in top], 0.9)))
    top.sort(key=lambda r: r[0][0])
    low.sort(key=lambda r: (int(np.median(r[1])), r[0][0]))
    n_px = F.px_of(F.PAGE_MM - F.LEFT_MM - F.RIGHT_MM)
    row_mm = float(np.clip(70.0 / (len(top) + len(low)), 0.03, 1.2))
    h_top, h_low, gap = row_mm * len(top), row_mm * len(low), 3.0 if low else 0.0
    cv = F.Canvas(F.PAGE_MM, 7 + h_top + gap + h_low + 11)
    w = F.PAGE_MM - F.LEFT_MM - F.RIGHT_MM
    unit, div = ("kb", 1e3) if half >= 2e3 else ("bp", 1.0)
    for y, hh, rr, label, last in ((7, h_top, top, f"{F.count(len(top))}\ncrossover reads", not low),
                                   (7 + h_top + gap, h_low, low, f"{F.count(len(low))} reads\nwithout one", True)):
        if not rr:
            continue
        ax = cv.ax(F.LEFT_MM, y, w, hh)
        ax.imshow(_rows(rr, half, n_px), extent=(-half / div, half / div, len(rr), 0), aspect="auto",
                  interpolation="nearest" if row_mm >= 0.2 else "antialiased")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        if last:
            ax.set_xlabel(f"distance from the crossover ({unit})")
        else:
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
        cv.text(F.LEFT_MM - 2, y + hh / 2, label, ha="right", va="center")
    pn = F.parent_names(run)
    cv.key([(pn["parent1"], F.BLUE), (pn["parent2"], F.VERMILLION)], F.LEFT_MM, 3.5)
    cap = (f"Each row is one long read from one gamete; each mark is a marker, colored by the parent whose allele "
           f"the read carries there. The {F.count(len(top))} crossover reads"
           + (f" (evenly spaced ones of {F.count(n_all)})" if n_all > len(xo) else "")
           + " are lined up at their switch, the side that reads as " + pn["parent1"] + " turned to the left: each "
           "switches parent once and stays switched.")
    if low:
        cap += (f" Below them, {F.count(len(low))} reads without a crossover that cover the same places stay one "
                "color from end to end.")
    return F.Fig("reads", cv, cap + " A stray mark of the other color is a read error or a wrong marker.")


def control(run: dict) -> F.Fig | None:
    s = run.get("samples")
    if s is None or "role" not in s or not (s["role"].astype(str) == "control").any():
        return None
    need = ["crossovers_per_mb", "crossovers_per_mb_lower", "crossovers_per_mb_upper"]
    if not set(need) <= set(s.columns):
        return None
    s = s[s["role"].astype(str).isin(["pool", "control"])].reset_index(drop=True)
    v, lo, hi = (100 * pd.to_numeric(s[c], errors="coerce").to_numpy(float) for c in need)       # per Mb -> cM/Mb
    cv = F.Canvas(max(40 + 14 * len(s), 60), 62)
    ax = cv.ax(15, 4, cv.w - 19, 49)
    is_pool = (s["role"].astype(str) == "pool").to_numpy()
    col = [F.GREEN if p else F.GRAY for p in is_pool]
    x = np.arange(len(s))
    ax.bar(x, v, width=0.6, color=col, lw=0)
    ax.vlines(x, lo, hi, color=F.INK, lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([F.shown(run, n) for n in s["sample"].astype(str)])
    ax.set_xlim(-0.6, len(s) - 0.4)
    ax.set_ylim(0, F.nice_ceiling(float(np.nanmax(hi)) * 1.02))
    ax.set_ylabel("cM per Mb")
    pools, ctrls = s[is_pool], s[~is_pool]
    cap = ("The crossover rate read from each library, with its 95% interval. A control library ("
           + ", ".join(F.shown(run, n) for n in ctrls["sample"].astype(str)) + ") is DNA of a tissue without "
           "meiosis, sequenced the same way, so every crossover read in it is false: its bar is the rate of false "
           "calls, and the pool (" + ", ".join(F.shown(run, n) for n in pools["sample"].astype(str))
           + ") should stand clear of it. The control's rate is subtracted from the pool's in every table.")
    return F.Fig("control", cv, cap)


FIGURES = (crossovers, reads, control)
