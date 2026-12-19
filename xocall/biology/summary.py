"""summary.md (what this run found, what it could not show and why, which data would add what) and
methods.md (one paragraph for a manuscript: versions, parameters and this run's numbers)."""
import math
import os
import sys

import numpy as np
import pandas as pd
import scipy
from scipy import stats

from .. import layout
from ..family import _constants as FK
from ..genomes import _constants as GK
from ..pool import _constants as PK
from . import _constants as K
from . import features, hotspots, interference, landscape

CROSS_TEXT = {"f1": "F1 offspring of an outcross", "bc": "backcross offspring", "f2": "F2 offspring",
              "ril": "recombinant inbred lines", "dh": "doubled haploid lines", "gametes": "single gametes"}
UNIT_NOUN = {"ril": "lines", "dh": "lines", "gametes": "gametes"}

# Which data would add which output, by design. Rows that depend on this run's numbers are added in _next().
NEXT_DATA = {
    "genomes": [
        ("A family (offspring of a cross, or single gametes) or long reads of pooled gametes (pollen, sperm) "
         "of the same species",
         "Crossovers per generation (cM/Mb), a genetic map and crossover interference, which historical "
         "crossovers cannot give. Run `xocall family` or `xocall pool` on it, then "
         "`xocall genomes --map <that run>` calibrates the recombination clock in generations."),
    ],
    "family": [],
    "pool": [
        ("Sequenced offspring of the same individual, or single gametes (`xocall family`)",
         "Crossovers per meiosis, parent-specific maps and crossover interference: a read shows one molecule, "
         "never a whole gamete."),
    ],
}


# ---------------------------------------------------------------- formatting

def _n(x) -> str:
    return f"{int(round(float(x))):,}"


def _g(x, digits=3) -> str:
    x = float(x)
    if not math.isfinite(x):
        return "not available"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:.{digits}g}"


def _bp(x) -> str:
    x = float(x)
    if x >= 1e6:
        return f"{x / 1e6:.3g} Mb"
    if x >= 1e3:
        return f"{x / 1e3:.3g} kb"
    return f"{x:.0f} bp"


def _pct(x) -> str:
    return f"{100 * float(x):.0f}%" if float(x) >= 0.01 or float(x) == 0 else f"{100 * float(x):.1g}%"


def _pooled(share: pd.Series, n: pd.Series) -> tuple[float, float, float] | None:
    """Mean of the rows' shares weighted by their counts n, with the exact interval of share x n summed over n; None
    when no row has both."""
    ok = share.notna() & n.gt(0)
    if not ok.any():
        return None
    total = float(n[ok].sum())
    rec = float((share[ok] * n[ok]).sum() / total)
    k, a = round(rec * total), (1 - K.CONFIDENCE) / 2
    return (rec, float(stats.beta.ppf(a, k, total - k + 1)) if k > 0 else 0.0,
            float(stats.beta.ppf(1 - a, k + 1, total - k)) if k < total else 1.0)


def _recall(pw: pd.DataFrame | None, overall: dict | None):
    """Planted recall: (recall, lo, hi, recalls of the rows with at least K.RECALL_ROW_MIN detectable plantings,
    number of rows scored), None when nothing planted could be scored. The recall is the run's row (pool and genomes
    doors, scope run) when there is one; otherwise the mean over rows weighted by the joins that could show a
    crossover (n_detectable; n_planted in older tables), with the exact interval of the found ones (recall x
    weight). The rows scored are single sequences: a genomes pair's other sequences pooled are left out."""
    # recall = found / n_detectable in every door, so found = recall x n_detectable and the pooled recall is all
    # found over all detectable; weighting by n_planted would count joins of one haplotype, which cannot show a
    # crossover and are left out of each row's recall
    weight = "n_detectable" if pw is not None and "n_detectable" in pw.columns else "n_planted"
    if pw is None or not {"recall", weight} <= set(pw.columns):
        return None
    if "scope" in pw.columns:
        # the genomes door pools a pair's short sequences in one row (scope 'other sequences'): not a chromosome
        pw = pw[pw["scope"].astype(str).str.strip().ne("other sequences")]
    w = pd.to_numeric(pw[weight], errors="coerce")
    r = pd.to_numeric(pw["recall"], errors="coerce")
    ok = r.notna() & w.gt(0)
    o = overall or {}
    vals = [pd.to_numeric(o.get(k), errors="coerce") for k in ("n_detectable", "recall", "recall_lo", "recall_hi")]
    if all(v is not None and math.isfinite(v) for v in vals) and vals[0] > 0:
        pooled = tuple(float(v) for v in vals[1:])
    else:
        pooled = _pooled(r, w)
    return None if pooled is None else (*pooled, r[ok & w.ge(K.RECALL_ROW_MIN)], int(ok.sum()))


def _missed(meta, t: dict, nb: dict, got: tuple, by: str, unseen: float) -> str:
    """The planted recall in words, and which real crossovers it speaks for: each door plants where its runs can show
    a crossover, so the sentence names that place and what lies outside it."""
    rec, lo, hi = got[:3]
    found = f"were found {_pct(rec)} of the time (95% interval {_pct(lo)} to {_pct(hi)}{by})"
    beyond = " Crossovers in the sequence that could not show one (above) come on top." if unseen > 0 else ""
    if meta.design == "pool":
        text = (f"Planted crossovers (power.tsv) {found}. They were planted only in the informative read span (more "
                f"than {_bp(_min_side(meta))} inside a read's outermost markers), which the rates divide by, so the "
                "rates need no correction for crossovers nearer the read ends.")
        if not nb["n_pass"]:
            return text
        if _by_window(t):
            return text + (" The rates and the map are corrected for the crossovers in that span that were not called, "
                           "window by window where the landscape is concerned.")
        if _by_calls(t):
            return text + " The rates and the map are corrected for the crossovers in that span that were not called."
        part = _called_share(t)
        if _posterior_rate(meta, t) is not None and part is not None and _pct(part) != "100%":
            text += (f" The reads that were called hold {_pct(part)} of the crossovers that the overall rate sums, and "
                     "the others count in that rate but not in the window rates or the map.")
        return text
    if meta.design == "genomes":
        size = meta.extra.get("min_block")
        size = f"the minimum block ({_bp(size)})" if size else "the minimum block"
        text = f"Planted crossovers (power.tsv) with at least {size} on each side {found}"
        pw = t["power"]
        run_row = t.get("power_all") or {}
        if {"recall_any", "n_detectable_any"} <= set(pw.columns):
            share, n = (pd.to_numeric(pw[c], errors="coerce") for c in ("recall_any", "n_detectable_any"))
            own = [pd.to_numeric(run_row.get(k), errors="coerce") for k in ("recall_any", "recall_any_lo",
                                                                           "recall_any_hi")]
            # the run's row weighs each sequence by its callable span, with its interval; older tables: pooled
            anywhere = (tuple(float(v) for v in own) if all(v is not None and math.isfinite(v) for v in own)
                        else _pooled(share, n))
            if anywhere:
                a, a_lo, a_hi = anywhere
                if "n_planted_any" in pw.columns:
                    # plantings anywhere differ by row (shared by callable length): detectable over planted
                    each_all = float(pd.to_numeric(pw["n_planted_any"], errors="coerce").sum())
                    joined = float(n.sum()) / each_all if each_all > 0 else None
                else:
                    # older tables plant as many anywhere in every row; n_planted is 0 where no block is long
                    # enough for the others
                    each = float(pw["n_planted"].max())
                    joined = float(n.sum()) / (each * len(pw)) if each > 0 else None
                trace = ("Crossovers that join two stretches of the same kind leave no trace." if joined is None else
                         f"{_pct(joined)} of the planted crossovers joined such stretches, and the rest leave no "
                         "trace.")
                return (f"{text}, and {_pct(a)} ({_pct(a_lo)} to {_pct(a_hi)}) when planted anywhere in the callable "
                        f"sequence. So about {_pct(1 - a)} of the crossovers that join an identical and a divergent "
                        f"stretch are likely missed in any one pair of haplotypes. {trace} The rates are not corrected "
                        f"for any of this.{beyond}")
        return (f"{text}. So about {_pct(1 - rec)} of such crossovers are likely missed in any one pair of haplotypes, "
                f"and more of those closer together. The rates are not corrected for this.{beyond}")
    n, k = nb["n_pass"], nb["n_all"] - nb["n_pass"]
    flagged = ("" if not n or not k else f" The map and the rates count only the {_n(n)} that passed all filters; the "
               + ("flagged one (above) is" if k == 1 else f"{_n(k)} flagged ones (above) are") + " not in them.")
    return (f"Planted crossovers (power.tsv) {found}. They were planted one at a time where the offspring could show "
            f"one, so about {_pct(1 - rec)} (up to {_pct(1 - lo)}) of the crossovers there are likely missed. The "
            f"rates are not corrected for it.{flagged}{beyond}")


def _p(x) -> str:
    """'p = ...', or 'p < 1e-300' for a p-value below what double precision holds (read back as 0)."""
    return "p < 1e-300" if float(x) == 0 else f"p = {_g(x, 2)}"


def _clean(text: str) -> str:
    """Methods text has no colons or semicolons: 'a: b' and 'a; b' become 'a, b'."""
    t = str(text).replace(": ", ", ").replace("; ", ", ")
    return t.replace(":", " ").replace(";", ",")


# ---------------------------------------------------------------- shared numbers

_REASONS_SHOWN = 3           # left-out samples listed with their reason; more are counted by reason in one line
_NOTES_ALIKE = 2             # run notes of one kind (alike but for names and numbers) written out; the rest counted


def _counted(meta) -> int:
    """Offspring the rates of a family run rest on: those of the run without the ones its sample checks left out
    (merged duplicates are not among the run's offspring)."""
    out = [x for x in (meta.extra or {}).get("left_out", []) if x.get("flags") != "duplicate"]
    return int(meta.n_units or 0) - len(out)


def _sample_lines(meta) -> list[str]:
    """Offspring left out of the rates: one sentence each with its reason for up to _REASONS_SHOWN of them, else
    one line that counts them by reason and names them; then one sentence per offspring kept on request."""
    def words(flags):
        return ", ".join(f.replace("_", " ") for f in str(flags).split(",") if f != "kept")
    left = list((meta.extra or {}).get("left_out", []))
    if len(left) <= _REASONS_SHOWN:
        out = [f"{x['sample']} was left out of every rate ({words(x['flags'])}): {x['reason']}." for x in left]
    else:
        by: dict[str, int] = {}
        for x in left:
            by[words(x["flags"])] = by.get(words(x["flags"]), 0) + 1
        kinds = "; ".join(f"{n} {k}" for k, n in sorted(by.items(), key=lambda kv: (-kv[1], kv[0])))
        out = [f"{len(left)} offspring were left out of every rate ({kinds}): "
               f"{', '.join(str(x['sample']) for x in left)}. samples.tsv gives the reason for each."]
    for x in (meta.extra or {}).get("kept_samples", []):
        out.append(f"{x['sample']} was counted as asked with --keep-sample" + (
            "; no check flagged it." if x["flags"] == "none" else
            f", although flagged ({words(x['flags'])}): {x['reason']}."))
    return out


def _numbers(meta, t: dict) -> dict:
    xo = t["crossovers"]
    ok = xo["filter"].astype(str) == "PASS"
    p = xo[ok]
    ex = t["exposure"]
    genome = sum(ex.chrom_sizes.values())
    seen = landscape.observed_bp(ex)
    land = t["landscape"]
    ev = land[land["evaluable"].astype(bool)] if land is not None else None
    scale = landscape.rate_scale(meta)
    expo_total = float(land["exposure"].sum()) if land is not None else 0.0
    overall = scale * float(land["count"].sum()) / (expo_total / 1e6) if expo_total > 0 else float("nan")
    width = (p["end"] - p["start"]).to_numpy(np.float64)
    return {"n_all": len(xo), "n_pass": int(ok.sum()), "flags": xo.loc[~ok, "filter"].astype(str).value_counts(),
            "genome": genome, "seen": seen, "ev": ev, "overall": overall, "width": width,
            "unit": "cM/Mb" if scale == 100 else "crossovers per callable Mb", "window": t["window"],
            "design": meta.design, "longest": max(ex.chrom_sizes.values(), default=0),
            "info": t.get("info") or {}}


def _map_lengths(gmap: pd.DataFrame | None) -> dict:
    if gmap is None or not len(gmap):
        return {}
    last = gmap.groupby(["track", "chrom"], sort=False)["cM"].last()
    return last.groupby(level="track", sort=False).sum().to_dict()


def _fit_rows(inter: pd.DataFrame | None) -> pd.DataFrame:
    if inter is None or not len(inter):
        return pd.DataFrame()
    return inter[inter["kind"].astype(str) == "fit"]


def _min_side(meta) -> int:
    """bp between a switch and the end of a read's markers from which the pool run called it (run.json min_side_bp: the
    run raises the default when the calls near read ends are too many)."""
    v = (meta.extra or {}).get("min_side_bp")
    return int(v) if v else PK.MIN_SIDE_BP


def _control(meta) -> float | None:
    """False crossover reads per Mb measured in the pool's control library; None when no control was given
    (0.0 is a clean control)."""
    v = meta.extra.get("control_fp_per_Mb")
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def _by_calls(t: dict) -> bool:
    """Pool runs whose rate is the called reads over the informative span and the chance of a call (samples.tsv gives that
    chance, power; in older runs the rate sums every read's crossover probability)."""
    s = t.get("samples")
    return s is not None and "power" in s.columns


def _by_window(t: dict) -> bool:
    """Pool runs whose window rates are corrected by the chance of a call in each window (chance in landscape.tsv)."""
    land = t.get("landscape")
    return land is not None and hotspots.RSD in land.columns


def _whole(nb: dict) -> bool:
    """Whether the windows of a pool run are whole chromosomes, each shorter than the window."""
    return nb["design"] == "pool" and nb["longest"] <= nb["window"]


def _windows(nb: dict) -> str:
    """The windows in words, as in 'across 19 evaluated 10 Mb windows'."""
    return f"{_bp(nb['window'])} windows" if not _whole(nb) else "windows of a whole chromosome"


def _posterior_rate(meta, t: dict) -> float | None:
    """Pool runs whose crossovers carry posteriors: the door's overall rate in cM/Mb (run.json cm_per_mb; in older runs
    samples.tsv crossovers_per_mb weighted by span, the sum of every informative read's crossover probability over the
    informative span)."""
    s = t.get("samples")
    if _by_calls(t):
        v = _num((meta.extra or {}).get("cm_per_mb"))
        return v if math.isfinite(v) else None
    if (meta.design != "pool" or "posterior" not in t["crossovers"].columns or s is None
            or not {"crossovers_per_mb", "informative_span_bp"} <= set(s.columns)):
        return None
    rows = s[s["role"].astype(str) != "control"] if "role" in s.columns else s
    rate = pd.to_numeric(rows["crossovers_per_mb"], errors="coerce")
    span = pd.to_numeric(rows["informative_span_bp"], errors="coerce")
    ok = rate.notna() & span.notna() & (span > 0)
    return float(100 * (rate[ok] * span[ok]).sum() / span[ok].sum()) if ok.any() else None


def _span(meta, t: dict) -> float:
    """Informative read span of the pool samples in bp. The exposure of the landscape is this span, in runs whose rate
    rests on the called reads times the chance of a call (_by_calls)."""
    v = _num((meta.extra or {}).get("informative_span_bp")) if _by_calls(t) else float("nan")
    return v if math.isfinite(v) else t["exposure_total"]


def _undecided(meta, t: dict) -> tuple[int, float | None]:
    """Family runs: the number of stretches set aside because they may be two crossovers or none (run.json
    undecided_stretches, else the rows of short_tracts.tsv of that kind), and by how many cM the map would grow if
    all were crossovers (run.json undecided_map_cm; None when not given or 0)."""
    st = t.get("short_tracts")
    n = (meta.extra or {}).get("undecided_stretches")
    if n is None:
        n = int((st["kind"].astype(str) == "undecided").sum()) if st is not None and "kind" in st.columns else 0
    cm = _num((meta.extra or {}).get("undecided_map_cm"))
    return int(n), cm if math.isfinite(cm) and cm > 0 else None


def _chance_range(land: pd.DataFrame) -> str:
    lo, hi = _pct(land["chance"].min()), _pct(land["chance"].max())
    return lo if lo == hi else f"{lo} to {hi}"


def _chances(ev: pd.DataFrame) -> str:
    """How the window rates of a pool run are corrected, the start of a sentence about them."""
    return (f"Window rates are corrected by the chance of a call in each window ({_chance_range(ev)}; chance in "
            "landscape.tsv); ")


def _called_share(t: dict) -> float | None:
    """Called crossover reads of the pool samples over the crossovers expected in them (the sum of every read's
    crossover probability, which the overall rate of older runs uses); None when samples.tsv does not give both, and in
    runs whose rate rests on the called reads."""
    s = t.get("samples")
    if s is None or _by_calls(t) or not {"crossover_reads", "expected_crossovers"} <= set(s.columns):
        return None
    rows = s[s["role"].astype(str) != "control"] if "role" in s.columns else s
    n, e = (pd.to_numeric(rows[c], errors="coerce").sum() for c in ("crossover_reads", "expected_crossovers"))
    return min(1.0, float(n / e)) if e > 0 else None


def _diluted(f: pd.DataFrame | None) -> str:
    """Classes whose median feature is shorter than the median crossover interval, joined in plain words."""
    if f is None or not len(f) or not {"median_feature_bp", "median_interval_bp"} <= set(f.columns):
        return ""
    k = f[pd.to_numeric(f["median_feature_bp"], errors="coerce") < pd.to_numeric(f["median_interval_bp"],
                                                                                  errors="coerce")]
    names = [f"{r['class']} (median {_bp(r['median_feature_bp'])})" for _, r in k.iterrows()]
    return ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1] if names else ""


def _complex_text(by: dict, samples: pd.DataFrame | None) -> str:
    """The complex reads of the pool samples by reason, then those of the control, in one sentence."""
    ctrl = set()
    if samples is not None and {"sample", "role"} <= set(samples.columns):
        ctrl = set(samples.loc[samples["role"].astype(str) == "control", "sample"].astype(str))
    words = {"multiple_switches": "with two or more switches (conversion tracts or two events)",
             "supplementary": "aligned in two places (chimeric molecules)",
             "fits_neither": "with a part that fits neither parent (sequence from another place or copy, or a very noisy read)"}
    pool: dict[str, int] = {}
    n_ctrl = 0
    for (sample, reason), n in by.items():
        if sample in ctrl:
            n_ctrl += n
        else:
            key = words.get(reason, "set aside for another reason")
            pool[key] = pool.get(key, 0) + n
    parts = [f"{_n(n)} {w}" for w, n in pool.items() if n] or ["none of the pooled gametes"]
    tail = f", and {_n(n_ctrl)} of the control" if n_ctrl else ""
    return f"Reads set aside (complex_reads.tsv): {', '.join(parts)}{tail}."


def _fold_range(fold: pd.Series) -> str:
    """'at 1.9 times its chromosome's average', or a range, given once when both ends read the same."""
    lo, hi = _g(fold.min(), 2), _g(fold.max(), 2)
    if len(fold) == 1:
        return f"at {lo} times its chromosome's average"
    return f"at {lo} times their chromosome's average" if lo == hi else \
        f"at {lo} to {hi} times their chromosome's average"


def _expected_false(t: dict) -> float | None:
    """Expected false crossover reads over the pool samples (samples.tsv expected_false_calls), if given."""
    s = t.get("samples")
    if s is None or "expected_false_calls" not in s.columns:
        return None
    rows = s[s["role"].astype(str) != "control"] if "role" in s.columns else s
    v = pd.to_numeric(rows["expected_false_calls"], errors="coerce")
    return float(v.sum()) if v.notna().any() else None


def _null_text(r) -> str:
    """The interference call against the run's own resolution, in plain words."""
    if not math.isfinite(_num(r.get("nu_no_interference"))):
        return ""
    mid, lo, hi = _num(r["nu_no_interference"]), _num(r["nu_no_interference_lo"]), _num(r["nu_no_interference_hi"])
    why = ", because two crossovers in one gap between markers are invisible" if lo > 1.0 else ""
    base = (f" With no interference, crossovers seen at this run's resolution (median interval "
            f"{_num(r['median_interval_cM']):.1f} cM) would give a shape of {r['nu_no_interference']:.2f} (95% range "
            f"{lo:.2f} to {hi:.2f}){why}. ")
    call = str(r.get("interference"))
    if call == "yes":
        return base + "The estimate lies above that range, so this data shows interference."
    if call == "not estimated":
        return base + (f"The markers are too sparse to separate interference from resolution (the call has been "
                       f"checked up to a median interval of {_g(K.MAX_INTERFERENCE_GAP_CM, 2)} cM), so no call "
                       "is made.")
    return base + "The estimate does not lie clearly above that range, so this data does not show interference."


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _who(track) -> str:
    """Plain words for a map or interference track."""
    return {"sex-averaged": "both parents together (sex-averaged)", "both": "all meioses together",
            "cross": "all meioses together", "all": "all crossovers"}.get(str(track), str(track))


def _truthy(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin(("true", "1", "yes"))


def _narrower(nb: dict) -> tuple[int, int, float] | None:
    """(current window, next smaller window, factor of more crossovers needed for it)."""
    w0 = int(nb["window"])
    smaller = [w for w in K.WINDOW_LADDER if w < w0]
    if not smaller or nb["n_pass"] == 0 or nb["seen"] == 0:
        return None
    w1 = smaller[-1]
    need = K.MIN_MEAN_COUNT * nb["seen"] / w1
    return w0, w1, max(need / nb["n_pass"], 1.0)


# ---------------------------------------------------------------- summary.md

def _none_called(meta, t: dict) -> bool:
    """A genomes run in which no pair of haplotypes could be called."""
    pairs = t.get("pairs")
    return (meta.design == "genomes" and pairs is not None and "called" in pairs.columns and len(pairs) > 0
            and not _truthy(pairs["called"]).any())


def _no_ancestry(meta) -> list[str]:
    """What a pair of lines without calls shows (genomes door; the pairs of meta.extra with the cause of their refusal),
    a line each: no shared ancestry, or too little difference, and the long stretches with few SNVs there are."""
    out = []
    for name, p in ((meta.extra or {}).get("pairs") or {}).items():
        x, y = str(name).split("|")
        if p.get("called") or x == y:
            continue
        who = f"{x} and {'the reference' if y == 'ref' else y}"
        if p.get("cause") == GK.NOT_SHARED:
            out.append(f"No recent shared ancestry found between {who}: xocall genomes needs lines that share long "
                       "identical stretches.")
            runs = p.get("low_runs") or {}
            if runs.get("n") is not None and p.get("callable_bp"):
                out[-1] += (f" {_n(runs['n'])} stretch{'es' if runs['n'] != 1 else ''} of {_bp(GK.LOW_RUN_BP)} or more "
                            f"hold{'' if runs['n'] != 1 else 's'} under a tenth of their typical SNV rate"
                            + (f" ({_bp(runs['bp'])}, {_pct(runs['bp'] / p['callable_bp'])} of the sequence compared; "
                               f"the longest {_bp(runs['longest'])}): they may be shared, but are too few to tell "
                               "shared ancestry from chance differences in diversity." if runs["n"] else "."))
        elif p.get("cause") == GK.SHORT_STRETCHES:
            out.append(f"The stretches of shared and of different ancestry between {who} are too short to tell apart: "
                       f"xocall genomes needs stretches well above the minimum block"
                       + (f" ({_bp(meta.extra['min_block'])})." if meta.extra.get("min_block") else "."))
        elif p.get("cause") == GK.FEW_SNVS:
            out.append(f"{who[0].upper() + who[1:]} differ at too few sites to show where they share recent ancestry "
                       "and where they do not.")
    return out


CAUTION = "Caution: "     # a note of the run that starts so qualifies all of its calls: it leads the summary


def _found(meta, t: dict, nb: dict) -> list[str]:
    out = [x for x in map(str, meta.notes or []) if x.startswith(CAUTION)]
    out += _no_ancestry(meta) if meta.design == "genomes" else []
    design = meta.design
    flags = ", ".join(f"{_n(v)} {k.replace('_', ' ')}" for k, v in nb["flags"].items())
    n_flag = nb["n_all"] - nb["n_pass"]
    flagged = (f" {_n(n_flag)} more {'was' if n_flag == 1 else 'were'} flagged and left out ({flags})."
               if flags else "")
    some = "" if nb["n_pass"] == 1 else "s"
    if design == "genomes":
        out.append(f"{_n(nb['n_pass'])} distinct historical crossover{some} passed all filters (each counted once, "
                   f"however many pairs of haplotypes show it).{flagged}")
    elif design == "pool":
        false = _expected_false(t)
        false = "" if false is None else (f" ({'fewer than 0.01' if false < 0.01 else 'about ' + _g(false)} false calls expected "
                                          "among them from sequencing errors alone)")
        which = ("" if not nb["n_pass"] else f" {'They are the reads' if some else 'It is the read'} in which a "
                 "crossover could be seen and was called, not all recombinant molecules of the sample.")
        out.append(f"{_n(nb['n_pass'])} crossover read{some} passed all filters{false}, over "
                   f"{_g(nb['seen'] and _span(meta, t) / 1e6)} Mb of informative read span.{which}{flagged}")
    else:
        out.append(f"{_n(nb['n_pass'])} crossover{some} passed all filters in {_n(_counted(meta))} "
                   f"{CROSS_TEXT.get(meta.cross, 'offspring')}.{flagged}")
        out += _sample_lines(meta)
    if nb["n_pass"]:
        w = nb["width"]
        out.append(f"Resolution: half of the crossovers are placed within {_bp(np.median(w))} and 90% within "
                   f"{_bp(np.quantile(w, 0.9))}.")
    ev = nb["ev"]
    if ev is not None and len(ev) and nb["n_pass"]:
        r = ev["rate"].to_numpy(np.float64)
        post = _posterior_rate(meta, t)
        if post is None:
            out.append(f"Recombination rate: {_g(nb['overall'])} {nb['unit']} on average; across {_n(len(ev))} "
                       f"evaluated {_windows(nb)} it ran from {_g(np.quantile(r, 0.05))} to "
                       f"{_g(np.quantile(r, 0.95))} (5th to 95th percentile, median {_g(np.median(r))}).")
        else:
            net = meta.extra.get("cm_per_mb_minus_control")
            net = f", {_g(net)} after subtracting the control" if net is not None and _control(meta) else ""
            spread = (f"across {_n(len(ev))} evaluated {_windows(nb)} {{}} ran from {_g(np.quantile(r, 0.05))} "
                      f"to {_g(np.quantile(r, 0.95))} (5th to 95th percentile, median {_g(np.median(r))}).")
            share = _called_share(t)
            part = "" if share is None else f" ({_pct(share)} of the crossovers that the overall rate sums)"
            # lower only when the called reads hold visibly less than the overall rate sums
            mean = (f", so they run lower ({_g(nb['overall'])} cM/Mb on average)" if share is None or
                    _pct(share) != "100%" else f", {_g(nb['overall'])} cM/Mb on average")
            if _by_calls(t):
                lo, hi = (_num(meta.extra.get(f"cm_per_mb_{x}")) for x in ("lower", "upper"))
                ci = f" (95% interval {_g(lo)} to {_g(hi)})" if math.isfinite(lo) and math.isfinite(hi) else ""
                out.append(f"Recombination rate: {_g(post)} cM/Mb overall{ci}{net}, from the called reads, the informative "
                           "span and the share of planted crossovers that were called (power in samples.tsv). " +
                           (_chances(ev) if _by_window(t) else "Window rates are corrected by the same share; ")
                           + (spread.format("they") if len(ev) > 1 else
                              f"one window was evaluated, at {_g(r[0])} cM/Mb."))
            else:
                out.append(f"Recombination rate: {_g(post)} cM/Mb overall{net} (the pool door's rate, which sums "
                           "every informative read's probability of carrying a crossover). Window rates count only "
                           f"the confidently called crossover reads{part}{mean}; " + spread.format("they"))
    info = nb["info"]
    if math.isfinite(info.get("half_share", float("nan"))):
        out.append(f"Concentration: half of the crossovers fall in {_pct(info['half_share'])} of the observed "
                   f"sequence (50% if the rate were even). Gini coefficient {info['gini']:.2f}, against "
                   f"{info['gini_uniform']:.2f} from counting noise alone (0 is even, 1 is all in one place).")
    for kind, df, bed in (("hot", t["hot"], "hotspots.bed"), ("cold", t["cold"], "coldspots.bed")):
        if df is not None and len(df):
            fold = _fold_range(df["fold"])
            out.append(f"{len(df)} {kind} region{'s' if len(df) > 1 else ''} {fold}, at a 5% false discovery "
                       f"rate ({_bp((df['end'] - df['start']).sum())} in all; {bed}).")
    for track, v in (_map_lengths(t.get("map")) if nb["n_pass"] else {}).items():
        basis = " (100 times the crossovers per meiosis, in each window over the meioses that could show one there)"
        if t["map"]["basis"].iloc[0] == "molecules":
            basis = " (from molecules, not whole meioses)"
            if _by_calls(t):
                basis = (" (from molecules, not whole meioses), from the called reads, corrected for the crossovers in the "
                         "informative span that were not called")
            elif _posterior_rate(meta, t) is not None:
                part = _called_share(t)
                held = "" if part is None else f", {_pct(part)} of the crossovers that the overall rate sums"
                # with a background subtracted the map is shorter by more than the share not called
                by = "" if part is None or _control(meta) else f"about {_pct(1 - part)} "
                if _control(meta) or part is None or _pct(part) != "100%":
                    basis += f". It counts called reads only{held}, so it is {by}shorter than the overall rate gives"
        out.append(f"Genetic map, {_who(track)}: {_g(v)} cM over all chromosomes{basis}.")
    if design == "family" and nb["n_pass"] and _counted(meta) > 0:
        n_units = _counted(meta)
        p = t["crossovers"][t["crossovers"]["filter"].astype(str) == "PASS"]
        if meta.cross == "f1" and set(p["track"].astype(str)) <= {"parent1", "parent2"}:
            per = ", ".join(f"{k} {_g(v / n_units)}" for k, v in p["track"].astype(str).value_counts()
                            .sort_index().items())
            out.append(f"Crossovers per meiosis: {per}.")
        elif meta.cross == "f2":
            out.append(f"Crossovers per meiosis: {_g(nb['n_pass'] / n_units / 2)} "
                       f"({_g(nb['n_pass'] / n_units)} per F2 offspring, two meioses each).")
        elif meta.cross == "ril":
            out.append(f"Breakpoints per line: {_g(nb['n_pass'] / n_units)} (a selfed line carries about two "
                       "per Morgan).")
        else:
            out.append(f"Crossovers per meiosis: {_g(nb['n_pass'] / n_units / (2 if meta.cross == 'f1' else 1))}.")
    for _, r in _fit_rows(t.get("interference")).iterrows():
        if r["method"] != "not estimated":
            out.append(f"Crossover interference, {_who(r['track'])}: gamma shape {r['nu']:.2f} (95% interval "
                       f"{r['nu_lo']:.2f} to {r['nu_hi']:.2f}, from {_n(r['n_pairs'])} pairs of neighboring "
                       "crossovers). 1 means no interference; larger values mean more evenly spaced crossovers."
                       + _null_text(r))
    f = t.get("features")
    if f is not None:
        for _, r in f.iterrows():
            if math.isfinite(r["fold"]):
                out.append(f"Features, {r['class']}: {_pct(r['observed_share'])} of crossovers against "
                           f"{_pct(r['null_share'])} expected, {_g(r['fold'], 2)}-fold (95% interval "
                           f"{_g(r['lo'], 2)} to {_g(r['hi'], 2)}, {_p(r['p'])}).")
        weak = features.missable(f)
        if weak:
            names = ", ".join(weak[:-1]) + " and " + weak[-1] if len(weak) > 1 else weak[0]
            out.append(f"For {names}, not significant does not mean not enriched: these features are shorter "
                       "than the crossover intervals (below). Read the fold and its interval.")
    if design == "genomes":
        xo = t["crossovers"]
        if "lineage" in xo.columns and nb["n_pass"]:
            lin = xo.loc[xo["filter"].astype(str) == "PASS", "lineage"].astype(str)
            out.append(f"Lineage: {_pct((lin != 'unresolved').mean())} of crossovers were assigned to the line or "
                       "group of lines that carries them.")
        pairs = t.get("pairs")
        if pairs is not None and "called" in pairs.columns:
            out.append(f"Pairs of haplotypes compared: {_n(_truthy(pairs['called']).sum())} of {_n(len(pairs))} "
                       "were called.")
        clock = t.get("clock")
        if clock is not None and "breakpoints_per_snv" in clock.columns and len(clock) and not _none_called(meta, t):
            row = clock
            if "pair" in clock.columns:
                pick = clock[clock["pair"].astype(str).str.lower().isin(("all", "overall"))]
                row = pick if len(pick) else clock
            out.append(f"Recombination clock: {_g(row['breakpoints_per_snv'].iloc[0])} breakpoints per SNV in "
                       "shared tracts, a recombination-to-mutation ratio that needs neither rate (clock.tsv).")
    if design == "pool":
        bg = _control(meta)
        if bg is not None and bg > 0:
            out.append(f"Background: {_g(bg)} false crossover reads per Mb of read span, measured in the control "
                       "library, were subtracted from every window (raw counts kept in landscape.tsv).")
        elif bg is not None:
            out.append("Background: the control library showed no false crossover reads, so nothing was "
                       "subtracted.")
        n_complex = (t.get("counts") or {}).get("complex_reads")
        by = (t.get("counts") or {}).get("complex_by")
        if n_complex and by is not None:
            out.append(_complex_text(by, t.get("samples")))
        elif n_complex:
            one = n_complex == 1
            out.append(f"{_n(n_complex)} read{'' if one else 's'} with two or more switches, a split alignment or a part "
                       "that fits neither parent "
                       f"{'was' if one else 'were'} set aside "
                       "(complex_reads.tsv: chimeras, conversion tracts, sequence from another copy or very noisy reads).")
    st = t.get("short_tracts")
    if st is not None:
        n = int((st["kind"].astype(str) != "undecided").sum()) if "kind" in st.columns else len(st)
        if n:
            out.append(f"{_n(n)} short tract{'' if n == 1 else 's'} (gene conversion or error candidate"
                       f"{'' if n == 1 else 's'}) {'was' if n == 1 else 'were'} set aside and not counted as "
                       f"{'a crossover' if n == 1 else 'crossovers'} (short_tracts.tsv).")
    n, longer = _undecided(meta, t)
    if n:
        one = n == 1
        out.append(f"{_n(n)} stretch{'' if one else 'es'} backed by a single gene or tag {'was' if one else 'were'} "
                   f"set aside: {'it' if one else 'they'} may be two close crossovers, a conversion tract or an "
                   "artifact, and the data cannot tell (short_tracts.tsv, kind undecided)."
                   + ("" if longer is None else f" If {'it were two' if one else 'all were'} crossovers, the map would "
                      f"be up to {_g(longer)} cM longer."))
    return out


_UNSEEN = {"no_sites": "no variant site",
           "no_observed_offspring": "markers, but no offspring with enough reads beside them, as at chromosome ends",
           "misplaced": "inherited like another place of their chromosome",
           "unlinked": "not inherited like the chromosome around them, their markers left out",
           "phase_ambiguous": "only markers whose phase or parent the offspring do not tell",
           "segment_boundary": "between two stretches that nothing ties together in phase",
           "parents_alike": "the two unknown parents are inherited alike",
           "shared_breakpoint": "more crossovers at one place than recombination can explain"}
# reasons of the family command's nocall.bed in plain words
_LEFT_OUT = {"not_segregating": "they do not differ among the offspring",
             "segregation_not_shown": "the offspring do not show that they are inherited",
             "parent_missing": "no parent shows a base there",
             "excess_depth": "reads pile up as in a collapsed repeat"}
# and why most variant sites of a stretch were left out, for the commonest reasons; others are named as written


def _unseen_reasons(meta) -> str:
    """Why stretches of a family run could not show a crossover, the longest first, from run.json nocall_bp; '' when the
    run does not say."""
    words = []
    for reason, bp in ((meta.extra or {}).get("nocall_bp") or {}).items() if meta.design == "family" else ():
        kind, _, of = str(reason).partition(":")
        text = _UNSEEN.get(kind, kind.replace("_", " "))
        if kind == "markers_left_out":
            text = f"variant sites, but they were left out, mostly because {_LEFT_OUT.get(of, of.replace('_', ' '))}"
        words.append(f"{_bp(bp)}: {text}")
    return "; ".join(words)


def _limits(meta, t: dict, nb: dict) -> list[str]:
    out = []
    for name, why in (t.get("absent") or {}).items():
        out.append(f"No {name}. {why}")
    for _, r in (_fit_rows(t.get("interference")) if nb["n_pass"] else pd.DataFrame()).iterrows():
        if r["method"] == "not estimated":
            out.append(f"No interference estimate{'' if r['track'] == 'all' else ' for ' + str(r['track'])}. "
                       f"{r['reason']}")
        elif str(r.get("interference")) == "not estimated":
            out.append(f"No interference call for {_who(r['track'])}. "
                       f"{interference.sparse_reason(_num(r['median_interval_cM']))}")
    info = nb["info"]
    if nb["n_pass"] == 0:
        top = _num((meta.extra or {}).get("cm_per_mb_upper")) if _by_calls(t) else float("nan")
        if math.isfinite(top):
            out.append(f"No crossover read passed the filters: the rate is below {_g(top)} cM/Mb (upper end of the 95% "
                       "interval). No hotspot or map could be estimated.")
        else:
            out.append("No crossover passed the filters, so no rate, hotspot or map could be estimated.")
    elif _whole(nb):
        out.append(f"No hot or cold region could be looked for: with {_n(nb['n_pass'])} crossover "
                   f"read{'' if nb['n_pass'] == 1 else 's'} each window is a whole chromosome, and windows are compared "
                   "with the mean of their chromosome.")
    else:
        if t["hot"] is not None and not len(t["hot"]):
            out.append(f"No region had more crossovers than expected. A {_bp(nb['window'])} window at "
                       f"{_g(info.get('min_detectable_fold', float('nan')), 2)} times its chromosome's average "
                       "would have been found 80% of the time; weaker hotspots may exist.")
        if t["cold"] is not None and not len(t["cold"]):
            if info.get("cold_detectable"):
                out.append("No region had fewer crossovers than expected, and a window with none of its "
                           f"{_g(info.get('median_expected', float('nan')), 2)} expected crossovers would have "
                           "been called cold.")
            else:
                out.append("No region had fewer crossovers than expected, but with about "
                           f"{_g(info.get('median_expected', float('nan')), 2)} crossovers expected per window, even "
                           "a window with none could not have been called cold (that needs about "
                           f"{_g(info.get('min_expected_for_cold', float('nan')), 2)} expected per window).")
    land = t["landscape"]
    none = _none_called(meta, t)
    if none:
        out.append("No pair of haplotypes was called (reasons below), so no window has a rate and nocall.bed covers "
                   "all chromosomes, whatever could be compared there.")
    if land is not None and len(land) and not none:
        bad = ~land["evaluable"].astype(bool)
        if bad.any():
            bp = float((land.loc[bad, "end"] - land.loc[bad, "start"]).sum())
            out.append(f"{_n(bad.sum())} of {_n(len(land))} windows ({_pct(bp / nb['genome'])} of the chromosomes) "
                       "were observed too thinly to give a rate.")
    unseen = nb["genome"] - nb["seen"]
    if unseen > 0 and not none:
        where = "; nocall.bed" if (t.get("files") or {}).get("nocall") else ""
        why = _unseen_reasons(meta) or "no markers, no callable bases or no informative reads there"
        out.append(f"{_bp(unseen)} ({_pct(unseen / nb['genome'])} of the chromosomes) could not show a crossover "
                   f"at all ({why}{where}).")
    small = _diluted(t.get("features"))
    if small and nb["n_pass"]:
        f = t["features"]
        out.append(f"Features of {small} are shorter than the crossover intervals (median "
                   f"{_bp(f['median_interval_bp'].iloc[0])}), so their folds are diluted toward 1 by the resolution: "
                   "an enrichment is at least as strong, and a depletion at least as deep, as reported.")
    got = _recall(t.get("power"), t.get("power_all"))
    if got:
        big, n_rows = got[3:]
        one, many = (("pair and sequence", "pairs and sequences") if "pair" in t["power"].columns
                     else ("sequence", "sequences"))
        need = f"{K.RECALL_ROW_MIN} detectable plantings"
        if len(big) >= 2:
            rows = "pair and chromosome" if "pair" in t["power"].columns else "chromosome"
            by = (f"; by {rows} {_pct(big.min())} to {_pct(big.max())}"
                  + ("" if len(big) == n_rows else f" over the {_n(len(big))} of {_n(n_rows)} {many} with at least "
                     f"{need}"))
        elif n_rows > 1:
            by = (f"; only 1 of {_n(n_rows)} {many} had" if len(big) else f"; no {one} had") + \
                f" the {need} a recall of its own needs"
        else:
            by = ""
        out.append(_missed(meta, t, nb, got, by, unseen))
    tracks = set(t["crossovers"]["track"].astype(str))
    if meta.design == "family" and tracks & {"A", "B"}:
        out.append("No parent-specific maps or interference. The two parents were told apart on each chromosome, "
                   "but which group is which parent is unknown across chromosomes, so the map is sex-averaged.")
    notes = [str(x) for x in meta.notes or []]
    if (meta.design == "pool" and _control(meta) is None and not any("chimera" in x for x in notes)):
        out.append("Rates are upper limits: no control library was given, so false crossover reads from molecules joined "
                   "in the library were neither measured nor subtracted.")
    if meta.design == "pool" and nb["n_pass"]:
        out.append("Where along the chromosomes pooled reads place the hot and cold regions has not been confirmed on "
                   "real data: in the one test of xocall on real pollen (Arabidopsis) the map agreed only weakly with that "
                   "of an F2 of the same cross. Trust the overall rate more than the landscape.")
    if t.get("map") is not None and nb["n_pass"]:
        out.append("Two crossovers inside one gap between markers (or inside one read) look like none, so the map "
                   "and the rates are a lower bound where markers are sparse.")
    gm = t.get("map")
    if (meta.design == "family" and gm is not None and set(gm["track"].astype(str)) & {"parent1", "parent2"}
            and meta.cross == "f1" and not set(t.get("track_exposure") or {}) & {"parent1", "parent2"}):
        out.append("Per-parent maps assume both parents could be observed equally along every chromosome: the run "
                   "saved no per-parent exposure, so the summed exposure was split equally between them.")
    assumed = meta.design == "genomes" and str(meta.extra.get("callable", "")).lower() == "assumed"
    if assumed:
        out.append("Callable sequence was assumed, not measured (a VCF of variants only): regions where variants "
                   "could not be called (repeats, centromeres) may appear as identical blocks, which hides "
                   "crossovers and shifts rates. A mask of uncallable regions, an all-sites VCF or the reads "
                   "remove this doubt.")
    f = t.get("features")
    bg = float(meta.extra.get("control_fp_per_Mb") or 0.0) if meta.design == "pool" else 0.0
    if f is not None and bg > 0 and nb["n_pass"]:
        false = bg * t["exposure_total"] / 1e6
        out.append(f"Feature enrichment counts every crossover read, including about {_g(false)} expected false ones "
                   f"({_pct(min(false / nb['n_pass'], 1))}) from the control's background rate. False reads fall on "
                   "features at the null share, so folds are pulled toward 1 by about that share.")
    close = (meta.extra or {}).get("close_pairs") or {}
    if meta.design == "family" and close.get("flagged"):
        out.append(f"{_n(close['crossovers'])} crossovers lie less than {_bp(FK.CLOSE_PAIR_BP)} from another one "
                   f"in the same offspring, where about {_g(close['expected_crossovers'], 2)} are expected by chance. "
                   "Such pairs are usually a gene whose reads all show the other parent, so they are flagged "
                   "close_pair and not counted.")
    pairs = t.get("pairs")
    listed = set()
    if pairs is not None and {"called", "reason"} <= set(pairs.columns):
        name = "pair" if "pair" in pairs.columns else pairs.columns[0]
        for _, r in pairs[~_truthy(pairs["called"])].iterrows():
            out.append(f"Pair {r[name]} was not called: {r['reason']}.")
            listed.add(f"pair {r[name]} not called")
    kept = []
    for note in notes:
        if note.startswith(CAUTION):                                 # said first, under what was found
            continue
        low = note.lower()
        if assumed and "callable" in low and "assumed" in low:      # the door's note of extra['callable'], said above
            continue
        if not any(note.startswith(x) for x in listed):     # the door also notes each pair it did not call
            kept.append(note)
    return out + _alike(kept)


def _alike(notes: list[str]) -> list[str]:
    """Run notes as summary lines: of notes that differ only in names and numbers (words holding a digit), the
    first _NOTES_ALIKE are written out and the rest counted, so a run with fifty odd stretches stays readable."""
    groups: dict[str, list[str]] = {}
    for note in notes:
        groups.setdefault(" ".join(w for w in note.split() if not any(c.isdigit() for c in w)), []).append(note)
    out = []
    for same in groups.values():
        out += [f"Note from the run: {n}" for n in same[:_NOTES_ALIKE]]
        if len(same) > _NOTES_ALIKE:
            out.append(f"{len(same) - _NOTES_ALIKE} more notes of this kind are in run.json (notes).")
    return out


def _next(meta, t: dict, nb: dict) -> list[tuple[str, str]]:
    rows = list(NEXT_DATA.get(meta.design, []))
    nar = _narrower(nb)
    n_units = _counted(meta) if meta.design == "family" else 0
    if nar:
        w0, w1, f = nar
        if meta.design == "family" and n_units:
            noun = UNIT_NOUN.get(meta.cross, "offspring")
            rows.append((f"About {_n(math.ceil(n_units * f))} {noun} instead of {_n(n_units)}",
                         f"A finer landscape: windows of {_bp(w1)} instead of {_bp(w0)}, with smaller hotspots "
                         "detectable."))
        elif meta.design == "pool":
            rows.append((f"About {_g(f, 2)} times more reads",
                         f"A finer landscape: windows of {_bp(w1)} instead of "
                         f"{_bp(w0) if not _whole(nb) else 'whole chromosomes'}."))
        else:
            rows.append((f"Genomes of more lines (about {_g(f, 2)} times the historical crossovers)",
                         f"A finer landscape: windows of {_bp(w1)} instead of {_bp(w0)}."))
    tracks = set(t["crossovers"]["track"].astype(str))
    if meta.design == "family":
        if tracks & {"A", "B"}:
            rows.append(("Genotypes of one parent, or of a relative of one parent (role relative1 or relative2)",
                         "Parent-specific (female and male) maps and interference."))
        if meta.cross == "ril":
            rows.append(("F1 or backcross offspring, or single gametes",
                         "Crossover interference, which the breakpoints of a RIL mix across generations."))
        if meta.cross == "f2":
            rows.append(("A backcross, or an outcross with genotypes of both parents",
                         "Parent-specific maps: the two meioses of an F2 offspring cannot be told apart."))
        for _, r in _fit_rows(t.get("interference")).iterrows():
            if r["method"] == "not estimated" and r["n_pairs"] > 0 and n_units:
                k = math.ceil(n_units * K.MIN_INTERCO_PAIRS / r["n_pairs"])
                rows.append((f"About {_n(k)} {UNIT_NOUN.get(meta.cross, 'offspring')}",
                             f"Enough pairs of neighboring crossovers ({K.MIN_INTERCO_PAIRS}) to estimate "
                             "interference."))
            elif str(r.get("interference")) == "not estimated":
                denser = (f"Denser markers (median crossover interval at most {_g(K.MAX_INTERFERENCE_GAP_CM, 2)} cM)",
                          "A call on crossover interference, which these markers are too sparse to separate "
                          "from resolution.")
                if denser not in rows:                           # one row however many tracks lack the call
                    rows.append(denser)
    if meta.design == "pool" and _control(meta) is None:
        rows.append(("A control library from somatic tissue of the same individual, or from its parents' DNA mixed "
                     "(role control)",
                     "Measures false crossover reads from library chimeras and subtracts them from every window."))
    if meta.design == "genomes":
        if _none_called(meta, t):
            rows.insert(0, ("Lines that share recent ancestry (inbred lines or plants of one population, landrace or "
                            "breeding pool)", "Historical crossovers: the ends of the "
                            "stretches that two genomes share."))
        xo = t["crossovers"]
        if "lineage" in xo.columns and len(xo) and (xo["lineage"].astype(str) == "unresolved").all():
            rows.append(("Two to eight lines compared with each other (assemblies or reads of each)",
                         "The lineage that carries each crossover (line-against-line pairs)."))
    if t.get("features") is None:
        rows.append(("A gene or repeat annotation (GFF3 or BED)",
                     "Enrichment of crossovers in genes, exons or repeats: `xocall report OUT --features genes.gff3`."))
    return rows


_CHROMS_NAMED = 40          # most chromosomes whose short names are spelled out: as many as a figure draws


def _summary_text(meta, t: dict) -> str:
    nb = _numbers(meta, t)
    title = {"genomes": "historical crossovers between genomes", "family": "crossovers per meiosis",
             "pool": "crossovers on single molecules from pooled gametes"}[meta.design]
    lines = [f"# xocall summary: {title}", "",
             f"Run folder `{os.path.basename(t['outdir'])}`, xocall {meta.version}. Rates are in {nb['unit']}"
             f"{' (per meiosis)' if nb['unit'] == 'cM/Mb' and meta.design == 'family' else ''}"
             f"{' (per molecule, from reads)' if meta.design == 'pool' else ''}. Coordinates are 0-based, "
             "half-open."]
    short = {c: t["names"][c] for c in meta.chrom_sizes if c in (t.get("names") or {}) and t["names"][c] != c}
    if 0 < len(short) <= _CHROMS_NAMED:
        lines += ["", "In the figures, " + ", ".join(f"{v} is {c}" for c, v in short.items()) + "."]
    lines += ["", "## What was found", ""]
    lines += [f"- {s}" for s in _found(meta, t, nb)]
    lines += ["", "## What this data could not show", ""]
    lim = _limits(meta, t, nb)
    lines += [f"- {s}" for s in lim] if lim else ["- Nothing was left out."]
    lines += ["", "## What more data would add", "", "| Data | What it would add |", "|---|---|"]
    lines += [f"| {a} | {b} |" for a, b in _next(meta, t, nb)]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- methods.md

def _tools(meta) -> str:
    parts = []
    for name, ver in (meta.tools or {}).items():
        v = _clean(ver).strip()
        parts.append(v if v.lower().startswith(str(name).lower()) else f"{name} {v}")
    return (" and ".join([", ".join(parts[:-1]), parts[-1]]) if len(parts) > 1 else parts[0]) if parts else ""


def _methods_text(meta, t: dict) -> str:
    nb = _numbers(meta, t)
    info = nb["info"]
    tools = _tools(meta)
    using = f" using {tools}" if tools else ""
    s = []
    if meta.design == "genomes":
        pairs = t.get("pairs")
        n_called = (f" ({_n(_truthy(pairs['called']).sum())} pairs of haplotypes called)"
                    if pairs is not None and "called" in pairs.columns else "")
        s.append(f"Historical crossovers were called with xocall {meta.version} (genomes command){using} as "
                 f"switches between identical and divergent blocks in pairs of haplotypes{n_called}, and a "
                 "crossover shown by several pairs was counted once.")
        how = str(meta.extra.get("methods_intervals") or "").strip()
        if how:
            s.append(how)
    elif meta.design == "pool":
        s.append(f"Crossovers were called with xocall {meta.version} (pool command){using} on single long reads "
                 "from pooled gametes, and each read's informative span was recorded as the sequence on which it "
                 f"could have shown a crossover, more than {_bp(_min_side(meta))} inside its outermost markers.")
        how = str(meta.extra.get("methods_calls") or "").strip()
        if how:
            s.append(how)
        got = _recall(t.get("power"), t.get("power_all"))
        if got:
            s.append("Detection was measured by planting crossovers evenly over the informative span, joining two "
                     "reads without a crossover at each planted position and calling the joined read like any other. "
                     f"Of the plantings that joined the two haplotypes, {_pct(got[0])} were found (95% interval "
                     f"{_pct(got[1])} to {_pct(got[2])})"
                     + (" with an interval that holds the planted position" if _by_calls(t) else "")
                     + ". Crossovers nearer the read ends lie outside the span that "
                     "the rates divide by, so no correction was made for them.")
    else:
        what = CROSS_TEXT.get(meta.cross, "offspring")
        s.append(f"Crossovers were called with xocall {meta.version} (family command){using} in "
                 f"{_n(_counted(meta))} {what}.")
        n, longer = _undecided(meta, t)
        if n:
            s.append(f"{_n(n)} stretch{'' if n == 1 else 'es'} backed by a single gene or tag, which may be two close "
                     f"crossovers, a conversion tract or an artifact, {'was' if n == 1 else 'were'} set aside"
                     + ("." if longer is None else f", and counting {'it' if n == 1 else 'every one'} as two "
                        "crossovers would lengthen the map "
                        f"by up to {_g(longer)} cM."))
    if nb["n_pass"] == 0:
        top = _num((meta.extra or {}).get("cm_per_mb_upper")) if _by_calls(t) else float("nan")
        s.append(f"No crossover passed the caller's filters ({_n(nb['n_all'])} called in all), so no recombination "
                 "landscape, genetic map or interference was estimated."
                 + (f" The rate is below {_g(top)} cM/Mb (upper end of the 95% interval)." if math.isfinite(top) else ""))
        return " ".join(_clean(x) for x in s) + "\n"
    s.append(f"Of {_n(nb['n_all'])} crossovers, {_n(nb['n_pass'])} passed all of the caller's filters and were "
             f"analyzed, with a median interval of {_bp(np.median(nb['width']))}.")
    unit = {"genomes": "distinct crossovers per megabase of callable sequence",
            "pool": "centimorgans per megabase of informative read span",
            "family": "centimorgans per megabase, from the number of meioses observing each base"}[meta.design]
    bg = float(info.get("background") or 0.0)
    land = t["landscape"]
    local = meta.design == "pool" and _by_window(t)
    s.append(f"The recombination landscape was computed in {_windows(nb)} as {unit}, splitting each "
             "crossover between windows by the share of its interval in each, with "
             + ("95% confidence intervals that combine the exact Poisson limits of the count with the uncertainty of the "
                "chance of a call." if local else "exact Poisson 95% confidence intervals."))
    if local:
        s.append("The chance of a call was taken for each window from the crossovers planted in it, shrunk toward the chance "
                 "in the whole run by a beta-binomial model whose spread between windows was estimated from the same "
                 f"plantings ({_chance_range(land)} over the windows).")
    if bg > 0:
        s.append(f"A background of {_g(bg)} false crossover reads per megabase of read span, measured in a control "
                 "library without crossovers, was subtracted from every window.")
    elif meta.design == "pool" and _control(meta) is not None:
        s.append("A control library without crossovers showed no false crossover reads, so no background was "
                 "subtracted.")
    if land is not None and len(land):
        s.append(f"Windows observed at less than half of their chromosome's median depth of observation were not "
                 f"evaluated ({_n((~land['evaluable'].astype(bool)).sum())} of {_n(len(land))}).")
    if nb["n_pass"]:
        nh = len(t["hot"]) if t["hot"] is not None else 0
        nc = len(t["cold"]) if t["cold"] is not None else 0
        seen = {"family": "the bases of the window times the meioses observing them",
                "pool": "the bases of the window times the informative reads spanning them" + (
                    " and the chance that a crossover there is called" if _by_calls(t) else ""),
                "genomes": "the callable bases of the window"}[meta.design]
        s.append("Windows were not tested for hot and cold regions, since each is a whole chromosome and windows are compared "
                 "with the mean of their chromosome." if _whole(nb) else
                 "Each evaluated window was compared with its chromosome's mean rate times the window's observed "
                 f"length ({seen}) "
                 "by a two-sided exact " + ("test of the negative binomial distribution, which adds the uncertainty of the "
                                            "chance of a call to Poisson counting" if local else "Poisson test")
                 + ", and windows with a Benjamini and Hochberg false discovery "
                 f"rate below 5% were called hot or cold, merging adjacent windows of the same kind ({nh} hot and "
                 f"{nc} cold regions). A window {_g(info.get('min_detectable_fold', float('nan')), 2)} times its "
                 "chromosome's mean would have been detected with 80% power.")
        if math.isfinite(info.get("gini", float("nan"))):
            s.append(f"The Gini coefficient of the landscape, weighting windows by their observed length, was "
                     f"{info['gini']:.2f}, against "
                     f"{info['gini_uniform']:.2f} expected from counting noise alone.")
    lengths = _map_lengths(t.get("map"))
    if meta.design == "genomes":
        s.append("Relative historical maps were drawn as the cumulative share of distinct crossovers along each "
                 "chromosome.")
    elif meta.design == "pool" and lengths:
        v = next(iter(lengths.values()))
        s.append(f"A molecule-based genetic map was obtained by summing the landscape along each chromosome "
                 f"({_g(v)} cM in total).")
        post, part = _posterior_rate(meta, t), _called_share(t)
        if post is not None and _by_calls(t):
            how = "in each window" if local else "in the whole run"
            wide = _num(meta.extra.get("with_undecided_cm_per_mb"))
            s.append(f"The landscape and the map count the called crossover reads and are corrected by the chance of a call "
                     f"{how}, as the overall rate of {_g(post)} cM/Mb is by that of the run."
                     + (" With undecided reads, which lean toward a crossover but were not called, the overall rate would "
                        f"be {_g(wide)} cM/Mb." if math.isfinite(wide) else ""))
        elif post is not None:
            if part is not None and _pct(part) == "100%":
                s.append(f"The landscape and the map count confidently called crossover reads only, which hold 100% of "
                         f"the crossovers in the overall rate of {_g(post)} cM/Mb, the sum of every informative read's "
                         "crossover probability over the informative span.")
            else:
                part = "" if part is None else f" The called reads hold {_pct(part)} of the crossovers in that sum."
                s.append("The landscape and the map count confidently called crossover reads only, so they lie below "
                         f"the overall rate of {_g(post)} cM/Mb, the sum of every informative read's crossover "
                         f"probability over the informative span.{part}")
    elif lengths:
        per = " and ".join(f"{_g(v)} cM for {_who(k)}" for k, v in lengths.items())
        unit = {"f2": " (two meioses per F2 offspring)",
                "ril": " (breakpoints per line divided by the meiosis equivalents per selfed line)"}.get(meta.cross, "")
        s.append("Genetic maps were the direct count of crossovers, cumulating along each chromosome 100 times the "
                 f"crossovers in each window divided by the meioses observing it{unit}, which gave {per}. No "
                 "mapping function was applied, because crossovers were observed directly.")
    fits = _fit_rows(t.get("interference"))
    est = fits[fits["method"] != "not estimated"] if len(fits) else fits
    if len(est):
        f2 = (est["method"] == interference.METHOD["f2"]).any()
        how = ("simulating two superimposed meioses per F2 offspring for each shape of a grid and scoring the "
               "observed crossover counts and gaps against them, with 95% intervals from inverting that fit "
               f"over {_n(K.F2_BOOT)} simulated data sets per shape" if f2 else
               "maximum likelihood of the shape alone with the chromosome ends treated as censored, with 95% "
               "profile likelihood intervals")
        vals = " and ".join(f"{r['nu']:.2f} ({r['nu_lo']:.2f} to {r['nu_hi']:.2f}, {_n(r['n_pairs'])} "
                            f"pairs) for {_who(r['track'])}" for _, r in est.iterrows())
        s.append("Crossover interference was estimated with the gamma model, in which chiasmata are spaced by a "
                 "gamma distribution of shape nu and mean 0.5 Morgan and each reaches a given chromatid with "
                 "probability one half, fitted to crossover positions on the run's own direct-count genetic scale by "
                 + how +
                 f", which gave shapes of {vals}.")
        nulls = est[[math.isfinite(_num(v)) for v in est["nu_no_interference"]]]
        if len(nulls):
            word = {"yes": "interference was shown", "not shown": "interference was not shown",
                    "not estimated": "no call was made because the median crossover interval exceeded "
                                     f"{_g(K.MAX_INTERFERENCE_GAP_CM, 2)} cM, the widest at which the call was "
                                     "checked"}
            calls = " and ".join(
                f"{r['nu_no_interference']:.2f} ({r['nu_no_interference_lo']:.2f} to "
                f"{r['nu_no_interference_hi']:.2f}) for {_who(r['track'])}, so "
                f"{word.get(str(r['interference']), 'interference was not shown')}" for _, r in nulls.iterrows())
            s.append("Because two crossovers inside one gap between markers are invisible, which removes short gaps "
                     f"and raises the shape, each estimate was compared with {_n(K.NU_NULL_DRAWS)} replicates of the "
                     "run's own chains simulated without interference on the map lengthened for the hidden "
                     "crossovers, seen through a random marker grid built from the run's crossover interval widths "
                     "and fitted in the same way, and interference was called "
                     "only when the lower limit of the 95% interval lay above the 97.5th percentile of the "
                     f"replicates. The replicates gave shapes of {calls}.")
    elif len(fits):
        s.append("Crossover interference was not estimated. " + _clean(fits["reason"].iloc[0]))
    f = t.get("features")
    if f is not None and len(f):
        vals = " and ".join(f"{_g(r['fold'], 2)}-fold for {r['class']} (95% interval {_g(r['lo'], 2)} to "
                            f"{_g(r['hi'], 2)})" for _, r in f.iterrows() if math.isfinite(r["fold"]))
        s.append("Enrichment in annotated features was measured as the share of each crossover interval that "
                 f"overlapped each feature class, against {_n(K.N_NULL)} null draws that kept each crossover's "
                 "chromosome and interval width and placed it in proportion to the depth of observation, with "
                 "95% intervals from the exact Poisson interval of the effective number of crossovers, the squared "
                 "summed overlap divided by the sum of squared overlaps, scaled back to the summed overlap and "
                 "divided by the number expected"
                 + (f", giving {vals}." if vals else "."))
        s.append("The upper limit of each interval was never set below the one that no overlap at all would give.")
        s.append("P-values came from the exact Poisson test whose inversion gives these intervals, so p is below "
                 "0.05 exactly when the interval leaves out 1.")
        s.append("The spread of the null draws was not used, because an interval moved to a random place no longer "
                 "lies against the features as the gaps between markers do.")
        small = _diluted(f)
        if small:
            s.append(f"Features of {small} were shorter than the median crossover interval, so their folds were "
                     "diluted toward 1 by the resolution, an enrichment being at least as strong and a depletion at "
                     "least as deep as reported, and the intervals cannot rule out a stronger effect.")
    s.append(f"Statistics were computed in Python {sys.version.split()[0]} with numpy {np.__version__}, scipy "
             f"{scipy.__version__} and pandas {pd.__version__}.")
    return " ".join(_clean(x) for x in s) + "\n"



def write(outdir: str, meta, tables: dict) -> None:
    """Write summary.md and methods.md into outdir from this run's tables (the dict of report.pipeline)."""
    t = dict(tables)
    t.setdefault("outdir", outdir)
    t["exposure_total"] = float(t["landscape"]["exposure"].sum()) if t.get("landscape") is not None else 0.0
    for name, text in (("summary.md", _summary_text(meta, t)), ("methods.md", _methods_text(meta, t))):
        path = os.path.join(outdir, name)
        with open(path + ".tmp", "w") as fh:
            fh.write(layout.point(text))
        os.replace(path + ".tmp", path)


FIGURES_HEAD = "## Figures"


def add_figures(outdir: str, figures: list[tuple[str, str]]) -> None:
    """Add (or replace) the last section of summary.md: each figure of the run with its caption."""
    path = os.path.join(outdir, "summary.md")
    if not os.path.exists(path):
        return
    with open(path) as fh:
        text = fh.read().split("\n" + FIGURES_HEAD + "\n")[0].rstrip("\n")
    if figures:
        text += f"\n\n{FIGURES_HEAD}\n\nEach figure is a PDF (the figure, then this caption) and a PNG.\n"
        for name, caption in figures:
            text += f"\n- **{name}.pdf**: {caption}"
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        fh.write(text + "\n")
    os.replace(tmp, path)
