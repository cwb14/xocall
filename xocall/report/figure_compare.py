"""Several runs of one species side by side: each run's recombination rate along the chromosomes they share,
as a multiple of its own chromosome average, because the runs measure different things (historical crossovers
per Mb, centimorgans per Mb in meioses or in molecules)."""
import numpy as np
import pandas as pd

from . import figure as F

STRIP_MM = 24.0


def relative_landscape(run: dict) -> pd.DataFrame:
    """The run's landscape (its own windows) with each window's rate relative to its chromosome's mean over
    evaluable windows: rel, rel_lo, rel_hi (95% interval); NaN where a window is not evaluable or the chromosome
    has no crossover."""
    land = run["landscape"].copy()
    land["chrom"] = land["chrom"].astype(str)
    scale = 1.0 if run["meta"].design == "genomes" else 100.0            # Morgans to cM
    for k in ("rel", "rel_lo", "rel_hi"):
        land[k] = np.nan
    for _, g in land.groupby("chrom", sort=False):
        ev = g["evaluable"].to_numpy(bool)
        tot = float(g["exposure"].to_numpy(float)[ev].sum())
        mean = scale * float(g["count"].to_numpy(float)[ev].sum()) / (tot / 1e6) if tot > 0 else 0.0
        if mean > 0:
            for k, col in (("rel", "rate"), ("rel_lo", "rate_lo"), ("rel_hi", "rate_hi")):
                land.loc[g.index, k] = np.where(ev, g[col].to_numpy(float) / mean, np.nan)
    return land


def compare(runs: list[dict]) -> F.Fig | None:
    shared = set.intersection(*[set(map(str, r["meta"].chrom_sizes)) for r in runs])
    sizes = {str(c): int(n) for c, n in runs[0]["meta"].chrom_sizes.items() if str(c) in shared}
    lands = [relative_landscape(r) for r in runs]
    if not sizes or all(l["rel"].isna().all() for l in lands):
        return None
    pl = F.plan(sizes)
    k = len(pl.shelves)
    shelf_h = 5.0 + STRIP_MM + 8.0
    cv = F.Canvas(F.PAGE_MM, 7.0 + k * shelf_h + 3.0)
    tops = [7.0 + i * shelf_h + 5.0 for i in range(k)]
    F.chrom_names(cv, pl, runs[0], tops)
    hi = max(float(l.loc[l["chrom"].isin(sizes), "rel"].max()) for l in lands if not l["rel"].isna().all())
    top = F.nice_ceiling(hi * 1.05)
    unit, div = ("Mb", 1e6) if max(sizes.values()) >= 2e6 else ("kb", 1e3)
    step = F.tick_step(pl, div)
    hues = [F.RUN_HUES[i % len(F.RUN_HUES)] for i in range(len(runs))]
    for i, shelf in enumerate(pl.shelves):
        for j, (c, x, w) in enumerate(shelf):
            ax = cv.ax(x, tops[i], w, STRIP_MM)
            ax.axhline(1, color=F.GRAY, lw=0.6, ls=(0, (3, 2)))
            for land, hue in zip(lands, hues):
                g = land[land["chrom"] == c]
                if not len(g):
                    continue
                xs = np.r_[g["start"].to_numpy(float), g["end"].to_numpy(float)[-1]]
                lo, up, r = (np.r_[g[col].to_numpy(float), g[col].to_numpy(float)[-1]] for col in ("rel_lo", "rel_hi", "rel"))
                ax.fill_between(xs, lo, np.minimum(up, top), step="post", color=hue, alpha=0.13, lw=0)
                ax.step(xs, r, where="post", color=hue, lw=1.0)
            ax.set_xlim(0, sizes[c])
            ax.set_ylim(0, top)
            ticks = [t for t in np.arange(0, sizes[c], step) if sizes[c] - t > 0.12 * step or t == 0]
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t / div:g}" for t in ticks])
            ax.set_yticks([0, 1, top] if top > 1.5 else [0, 1])
            ax.set_yticklabels([f"{t:g}\u00d7" for t in ax.get_yticks()])
            if j:
                ax.set_yticklabels([])
        if i == k - 1:
            last = shelf[-1]
            cv.text((shelf[0][1] + last[1] + last[2]) / 2, tops[i] + STRIP_MM + 5.0, f"position ({unit})", ha="center",
                    va="top")
    cv.text(F.LEFT_MM - 9.0, tops[0] + STRIP_MM / 2, "rate /\naverage", ha="right", va="center")
    cv.key([(F.shown(runs[0], r["label"]), h) for r, h in zip(runs, hues)], F.LEFT_MM, 3.5)
    kinds = {"genomes": "historical crossovers between lines", "family": "crossovers in the meioses of a family",
             "pool": "crossovers on single molecules of pooled gametes"}
    cap = ("The recombination rate along the chromosomes in " + F.plural(len(runs), "run") + " of one species: "
           + "; ".join(f"{r['label']}, {kinds.get(r['meta'].design, r['meta'].design)}" for r in runs)
           + ". Each line is one run's rate in its own windows as a multiple of that chromosome's average (dashed "
           "line), with its 95% interval as a band, because the runs measure different things and only their "
           "shapes can be compared. Lines that rise and fall together show the same hot and cold regions in "
           "independent data; where the bands overlap the data cannot tell the runs apart." + pl.left_out())
    return F.Fig(F.COMPARE_STEM, cv, cap)
