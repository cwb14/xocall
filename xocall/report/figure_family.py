"""Figures of a family run.

  crossovers    every offspring's chromosomes painted by the parental haplotype it received (graphical genotypes),
                one row per offspring in the same order on every chromosome, offspring left out of the counts pale
                and last; the rate in cM per Mb beneath
  map           genetic against physical position, one small panel per chromosome
  interference  crossovers per chromosome against the count chance alone would give
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import figure as F

STATE_CODE = {"a": 0, "0": 0, "het": 1, "1": 1, "b": 2, "2": 2}
# decoded states of blocks.tsv.gz: haplotype a / dosage 0 (both copies from parent 1 of an inbred cross), het /
# dosage 1, b / dosage 2
TWO_MEIOSES = ("f2", "ril")         # crosses whose one track holds both meioses of an offspring (dosage states)
NOUN = {"f2": ("F2 offspring", "F2 offspring"), "ril": ("inbred line", "inbred lines"),
        "bc": ("backcross offspring", "backcross offspring"), "dh": ("doubled haploid", "doubled haploids"),
        "gametes": ("gamete", "gametes"), "f1": ("offspring", "offspring")}       # of plants and animals alike
NAMED_ROWS = 30                     # up to this many rows carry the offspring's names
NAMED_ROW_MM = 2.2                  # height of a named row; names are left off rows lower than MIN_NAMED_MM
MIN_NAMED_MM = 1.8
BAND_GAP_MM = 1.2
PALE = 0.35                         # ink of offspring left out of the counts


def _left_out(flags) -> bool:
    """Whether a samples.tsv flags value leaves the offspring out of the counts: any flag but 'none', unless the
    flags hold 'kept' (named with --keep-sample)."""
    words = {w.strip() for w in str(flags if isinstance(flags, str) else "none").split(",")} - {"", "none"}
    return bool(words) and "kept" not in words


def _blocks(path: str | None, chroms: list[str]) -> dict:
    """{(chrom, track): {unit: [(start, end, code)]}} from blocks.tsv.gz, read in chunks."""
    out: dict = {}
    want = ["chrom", "unit", "track", "start", "end", "state"]
    if not path or not set(want) <= set(pd.read_csv(path, sep="\t", nrows=0, comment="#").columns):
        return out
    for ch in F.iter_table(path, columns=want):
        ch = ch[ch["chrom"].astype(str).isin(chroms)]
        code = ch["state"].astype(str).map(STATE_CODE)
        ch = ch.assign(code=code)[code.notna()]
        for c, t, u, s, e, k in zip(ch["chrom"].astype(str), ch["track"].astype(str), ch["unit"].astype(str),
                                    ch["start"].to_numpy(np.int64), ch["end"].to_numpy(np.int64),
                                    ch["code"].to_numpy(int)):
            out.setdefault((c, t), {}).setdefault(u, []).append((int(s), int(e), int(k)))
    return out


def collect(run: dict) -> dict:
    """What every family figure needs: the offspring in the order of samples.tsv, those left out of the counts,
    the tracks (one per parent of an outcross, else one), the decoded blocks and the crossovers that count."""
    meta = run["meta"]
    ext = meta.extra or {}
    cross = str(meta.cross or "")
    chroms = [str(c) for c in meta.chrom_sizes]
    xo = run["crossovers"]
    xo = xo.assign(unit=xo["unit"].astype(str), track=xo["track"].astype(str), filter=xo["filter"].astype(str),
                   chrom=xo["chrom"].astype(str))
    smp = run.get("samples")
    units, flagged = [], set()
    dropped = {str(u) for u in ext.get("dropped_duplicates") or []}          # merged into their twin
    if smp is not None and len(smp):
        role = smp["role"].astype(str) if "role" in smp else pd.Series("offspring", index=smp.index)
        s = smp[role.isin(["offspring", "gametes"])]
        if "duplicate_of" in s:
            dof = s["duplicate_of"]
            dropped |= set(s.loc[dof.notna() & (dof.astype(str).str.strip() != ""), "sample"].astype(str))
        units = [u for u in s["sample"].astype(str) if u not in dropped]
        if "left_out" not in ext and "flags" in s:                             # a run.json from before left_out
            flagged = set(s.loc[s["flags"].map(_left_out), "sample"].astype(str))
    if "left_out" in ext:
        flagged = {str(x.get("sample")) for x in ext["left_out"] or [] if isinstance(x, dict)}
    blocks = _blocks((run.get("files") or {}).get("blocks"), chroms)
    seen = list(dict.fromkeys([u for d in blocks.values() for u in d] + xo["unit"].tolist()))
    units += [u for u in seen if u not in set(units)]
    flagged = (flagged - dropped) & set(units)
    named = [str(t) for t in ext.get("tracks") or []]
    present = list(dict.fromkeys([t for (_, t) in blocks] + xo["track"].tolist()))
    tracks = [t for t in named if t in present] + sorted(t for t in present if t not in named) or named[:1] or ["cross"]
    counted = [u for u in units if u not in flagged]
    ok = xo[(xo["filter"] == "PASS") & xo["unit"].isin(counted)]
    return dict(cross=cross, chroms=chroms, units=units, counted=counted, flagged=[u for u in units if u in flagged],
                blocks=blocks, tracks=tracks, passed=ok, two=cross in TWO_MEIOSES, pn=F.parent_names(run),
                n_dup=len(dropped))


def _noun(d: dict, n: int) -> str:
    one, many = NOUN.get(d["cross"], ("offspring", "offspring"))
    return F.plural(n, one, many)


def _key(d: dict) -> list[tuple[str, str]]:
    if d["cross"] == "f1":
        return [("haplotype 1", F.BLUE), ("haplotype 2", F.VERMILLION)]
    if d["two"]:
        return [(d["pn"]["parent1"], F.BLUE), ("heterozygous", F.YELLOW_TEXT), (d["pn"]["parent2"], F.VERMILLION)]
    return [(d["pn"]["parent1"], F.BLUE), (d["pn"]["parent2"], F.VERMILLION)]


def crossovers(run: dict) -> F.Fig | None:
    d = collect(run)
    if not d["units"] or not d["blocks"]:
        return None
    several = len(d["tracks"]) > 1
    bands = []                              # (label, track, units, left out)
    for t in d["tracks"]:
        who = (d["pn"].get(t) or f"parent {F.shown(run, t)}") if several else ""
        bands.append((f"{who}\n{_noun(d, len(d['counted']))}" if who else _noun(d, len(d["counted"])), t,
                      d["counted"], False))
    for t in d["tracks"]:
        if d["flagged"]:
            bands.append((f"{F.count(len(d['flagged']))} left out", t, d["flagged"], True))
    bands = [b for b in bands if b[2]]
    n_rows = sum(len(b[2]) for b in bands)
    named = n_rows <= NAMED_ROWS
    names_mm = min(max(len(F.shown(run, u)) for u in d["units"]) * 1.15, 26.0) if named else 0.0
    left = F.LEFT_MM + names_mm
    gaps = BAND_GAP_MM
    sizes = {str(c): int(n) for c, n in run["meta"].chrom_sizes.items()}

    def block_mm(k: int) -> float:
        most = (F.MAX_HEIGHT_MM - 12) / k - (5 + 1.5 + F.STRIP_MM + 9)
        return float(np.clip(n_rows * (NAMED_ROW_MM if named else 0.45), 12, min(75, most))) + gaps * (len(bands) - 1)

    color = {0: np.array(F.to_rgb(F.BLUE)), 1: np.array(F.to_rgb(F.YELLOW)), 2: np.array(F.to_rgb(F.VERMILLION))}
    faint = {k: F.pale(v, PALE) for k, v in color.items()}

    def draw_block(cv, ax, chrom, x, y, w, first):
        h = ax.get_ylim()[0]
        row_mm = (h - gaps * (len(bands) - 1)) / n_rows
        y0 = 0.0
        for label, t, units, out in bands:
            blk = d["blocks"].get((chrom, t), {})
            cols = faint if out else color
            rows = [[(s, e, cols[k]) for s, e, k in blk.get(u, [])] for u in units]
            hb = row_mm * len(units)
            ax.imshow(F.paint(rows, sizes[chrom], F.px_of(w)), extent=(0, sizes[chrom], y0 + hb, y0), aspect="auto",
                      interpolation="nearest" if row_mm >= 0.2 else "antialiased")
            if first:
                F.band_label(cv, x - names_mm, y + y0, hb, label, F.GRAY if out else F.INK)
                if named and row_mm >= MIN_NAMED_MM:
                    for i, u in enumerate(units):
                        name = F.shown(run, u)
                        cv.text(x - 1.2, y + y0 + (i + 0.5) * row_mm, name if len(name) <= 22 else name[:21] + "\u2026",
                                ha="right", va="center", fontsize=min(F.TICK_PT, row_mm * 2.4),
                                color=F.GRAY if out else F.INK)
            y0 += hb + gaps
        ax.set_ylim(h, 0)

    cv, pl = F.along_genome(run, block_mm, draw_block, left=left, key=_key(d))
    n_xo, n_c = len(d["passed"]), len(d["counted"])
    what = {"f1": "which of the parent's two haplotypes it inherited", "f2": "the parent each stretch came from",
            "ril": "the parent each stretch came from"}.get(d["cross"], "the parent each stretch came from")
    cap = (f"Each row is one {NOUN.get(d['cross'], ('offspring',))[0]}, painted along its chromosomes by {what}"
           + (" (yellow: one copy from each parent)" if d["two"] else "")
           + f". Every change of color along a row is a crossover: {F.count(n_xo)} in {_noun(d, n_c)}.")
    if several:
        cap += " The two blocks of rows are the meioses of the two parents."
    if d["flagged"]:
        n_out = len(d["flagged"])
        cap += (" The pale row was" if n_out == 1 else f" The {F.count(n_out)} pale rows were") + (
            " left out of every count (samples.tsv says why).")
    if d["n_dup"]:
        cap += (" A sample sequenced twice has one row." if d["n_dup"] == 1 else
                f" The {F.count(d['n_dup'])} samples that repeat another individual have no row of their own.")
    cap += (f" Beneath, the recombination rate in windows of {F.length(run['window'])}" if run.get("window") else
            " Beneath, the recombination rate in windows") + (" with its 95% interval; windows under a green bar "
            "are hotter and windows shaded gray colder than their chromosome's average (hotspots.bed, coldspots.bed).")
    return F.Fig("crossovers", cv, cap + pl.left_out())


def map_(run: dict) -> F.Fig | None:
    gm = run.get("map")
    if gm is None or not len(gm):
        return None
    d = {"pn": F.parent_names(run)}
    gm = gm.assign(chrom=gm["chrom"].astype(str), track=gm["track"].astype(str))
    chroms = [c for c in map(str, run["meta"].chrom_sizes) if c in set(gm["chrom"])][:F.MAX_SEQUENCES]
    tracks = list(dict.fromkeys(gm["track"]))
    n = len(chroms)
    ncol = min(n, 6)
    nrow = int(np.ceil(n / ncol))
    pw, ph, gx, gy = (F.PAGE_MM - 16 - 4) / ncol - 3, 30.0, 3.0, 10.0
    pw = min(pw, 45.0)
    top = 10.0 if len(tracks) > 1 else 6.0                   # room for the key of the two parents
    cv = F.Canvas(16 + ncol * (pw + gx) + 1, top + nrow * (ph + gy))
    xmax = max(run["meta"].chrom_sizes[c] for c in chroms)
    ymax = F.nice_ceiling(float(gm["cM"].max()) * 1.02)
    unit, div = ("Mb", 1e6) if xmax >= 2e6 else ("kb", 1e3)
    hue = {t: (F.GREEN if len(tracks) == 1 else F.RUN_HUES[i % len(F.RUN_HUES)]) for i, t in enumerate(tracks)}
    step = F.nice_step(xmax / div, 4)
    for i, c in enumerate(chroms):
        r, k = divmod(i, ncol)
        ax = cv.ax(16 + k * (pw + gx), top + r * (ph + gy), pw, ph)
        for t in tracks:
            g = gm[(gm["chrom"] == c) & (gm["track"] == t)]
            if len(g):
                ax.plot(np.r_[g["start"].iloc[0], g["end"].to_numpy(float)] / div, np.r_[0, g["cM"].to_numpy(float)],
                        color=hue[t], lw=1.1)
        ax.set_xlim(0, xmax / div)
        ax.set_ylim(0, ymax)
        ax.set_xticks(np.arange(0, xmax / div + 1e-9, step))
        cv.text(16 + k * (pw + gx) + 1.0, top + r * (ph + gy) - 0.8, F.shown(run, c), ha="left", va="bottom")
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("genetic map (cM)")
        if r == nrow - 1 or i + ncol >= n:
            ax.set_xlabel(f"position ({unit})")
    if len(tracks) > 1:
        cv.key([(d["pn"].get(t) or F.shown(run, t), hue[t]) for t in tracks], 16 + ncol * (pw + gx), 2.5, right=True)
    tot = {t: float(gm[gm["track"] == t].groupby("chrom")["cM"].max().sum()) for t in tracks}
    cap = ("The genetic map against the physical one. The line climbs where crossovers are frequent and runs flat "
           "where they are rare, as around a centromere. ")
    cap += (f"The whole map is {F.sig(tot[tracks[0]], 3)} cM." if len(tracks) == 1 else
            "Whole maps: " + ", ".join(f"{d['pn'].get(t) or F.shown(run, t)} {F.sig(v, 3)} cM" for t, v in tot.items()) + ".")
    cap += " No mapping function is applied: crossovers are counted directly (map.tsv)."
    return F.Fig("map", cv, cap)


def count_table(d: dict) -> pd.DataFrame | None:
    """Crossovers per chromosome of each offspring and track that counts (rows k, observed, expected); expected is
    the Poisson count with each chromosome's own mean: what crossovers placed independently would give."""
    inst = [(c, t, u) for c in d["chroms"] for t in d["tracks"] for u in d["counted"]
            if not d["blocks"] or u in d["blocks"].get((c, t), {})]
    if not inst:
        return None
    p = d["passed"]
    k = p.groupby(["chrom", "track", "unit"]).size()
    df = pd.DataFrame(inst, columns=["chrom", "track", "unit"])
    df["k"] = [int(k.get(i, 0)) for i in inst]
    ks = np.arange(int(max(df["k"].max(), 1)) + 2)
    exp = np.zeros(ks.size)
    for _, g in df.groupby(["chrom", "track"]):
        exp += len(g) * stats.poisson.pmf(ks, g["k"].mean())
    return pd.DataFrame({"k": ks, "observed": np.bincount(df["k"].to_numpy(), minlength=ks.size), "expected": exp})


def interference(run: dict) -> F.Fig | None:
    d = collect(run)
    tab = count_table(d)
    if tab is None or tab["observed"].sum() < 20 or not len(d["passed"]):
        return None
    cv = F.Canvas(85, 62)
    ax = cv.ax(14, 4, 67, 47)
    ax.bar(tab["k"], tab["observed"], width=0.7, color=F.GREEN, lw=0)
    ax.plot(tab["k"], tab["expected"], "-o", color=F.GRAY, ms=2.5, lw=0.9)
    ax.annotate("by chance", (tab["k"].iloc[-1], float(tab["expected"].iloc[-1])), xytext=(0, 14),
                textcoords="offset points", color=F.GRAY, ha="right", va="bottom")
    ax.set_xticks(tab["k"])
    what = "chromosome pair" if d["two"] else "chromosome"
    ax.set_xlabel(f"crossovers on a {what}")
    ax.set_ylabel(f"{what}s")
    ax.set_ylim(0, max(tab["observed"].max(), tab["expected"].max()) * 1.08)
    n = int(tab["observed"].sum())
    z_o, z_e = tab["observed"].iloc[0] / n, tab["expected"].iloc[0] / n
    cap = (f"Crossovers on each {what} of each {NOUN.get(d['cross'], ('offspring',))[0]} (bars; {F.count(n)} "
           f"{what}s), against the counts that crossovers placed independently of each other would give (gray: "
           f"Poisson with each chromosome's own mean). {z_o:.0%} have no crossover where chance gives {z_e:.0%}.")
    it = run.get("interference")
    fit = None
    if it is not None and len(it) and "nu" in it:
        fit = it[pd.to_numeric(it["nu"], errors="coerce").notna()]
        fit = fit.iloc[0] if len(fit) else None
    verdict = str(fit.get("interference", "")).lower() if fit is not None else ""
    if verdict == "yes":
        cap += (" Fewer empty and fewer crowded chromosomes than chance is what crossover interference and the "
                "obligate crossover produce.")
    elif verdict in ("no", "not shown"):
        cap += " The spacing of neighboring crossovers does not show interference in this run."
    else:
        cap += (" Crossover interference and the obligate crossover would give fewer empty and fewer crowded "
                "chromosomes than chance.")
    if fit is not None:
        cap += (f" The fitted gamma shape is {F.sig(fit['nu'], 2)} (95% interval {F.sig(fit['nu_lo'], 2)} to "
                f"{F.sig(fit['nu_hi'], 2)}; 1 means no interference; interference.tsv).")
    return F.Fig("interference", cv, cap)


FIGURES = (crossovers, map_, interference)
