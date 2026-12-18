"""One pair of haplotypes on the reference frame: units and markers, the two-state fit, blocks and switches.

Pair types:
  X vs reference      units = collinear chains of X's track (whole chromosomes for read and VCF tracks),
                      markers = X's SNVs;
  X vs Y              both tracks compared through reference coordinates: units = intersections of chain
                      pairs, markers = sites where exactly one line differs from the reference or both
                      differ with different bases;
  within one sample   the two haplotypes of one diploid sample: units = the callable intervals of its read
                      or VCF track, one per chromosome, markers = its heterozygous sites (identical state =
                      run of homozygosity, divergent = heterozygous region).
Only the pair's own markers and callable bases enter the fit; no annotation is read.

Track: an .npz with per-chromosome keys "<chrom>|bs", "|be" (callable blocks, 0-based half-open, sorted),
"|bchain" (unit id per block), "|snv_pos", "|snv_chain", "|snv_alt" (0-3 = ACGT), "|het_pos".
"""
import logging
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..intervals import iv_cum, merge_iv
from . import _constants as K
from . import caller as C

log = logging.getLogger("xocall")

BLOCK_COLUMNS = ["chrom", "unit", "start", "end", "state", "n_snv", "callable", "rate", "lod", "extent", "prob",
                 "filter"]
SWITCH_COLUMNS = ["chrom", "unit", "start", "end", "width", "ori", "d_rate", "i_rate", "left_span", "right_span",
                  "left_T", "right_T", "left_lod", "right_lod", "prob", "filter"]
_BLOCK_TYPES = dict(chrom=str, unit=str, start=np.int64, end=np.int64, state=str, n_snv=np.int64,
                    callable=np.int64, rate=np.float64, lod=np.float64, extent=np.int64, prob=np.float64, filter=str)
_SWITCH_TYPES = dict(chrom=str, unit=str, start=np.int64, end=np.int64, width=np.int64, ori=str, d_rate=np.float64,
                     i_rate=np.float64, left_span=np.int64, right_span=np.int64, left_T=np.int64, right_T=np.int64,
                     left_lod=np.float64, right_lod=np.float64, prob=np.float64, filter=str)


class Unit(NamedTuple):
    """One unit of a pair: callable intervals [starts, ends) on the reference (0-based, sorted, disjoint),
    cum = iv_cum(starts, ends), T callable bases, u sorted unique marker positions on callable coordinates."""
    chrom: str
    key: str
    starts: np.ndarray
    ends: np.ndarray
    cum: np.ndarray
    T: int
    u: np.ndarray


@dataclass
class PairResult:
    tag: str
    called: bool
    reason: str               # '' when called; otherwise why not, ending "(pair <tag>: <x> Mb callable)"; for a
    #                           pair called although the caller cannot tell (call_uncertain), why it cannot
    params: dict
    blocks: pd.DataFrame      # BLOCK_COLUMNS; start/end 0-based half-open reference coordinates
    switches: pd.DataFrame    # SWITCH_COLUMNS; start/end 0-based half-open reference coordinates
    units: list               # list[Unit]
    note: str = ""            # caution for a called pair that rests on few stretches; '' when there is none


def units_vs_ref(tr, chrom):
    """Per chain on one chromosome: (chain id, starts, ends, snv positions), blocks sorted by position."""
    if f"{chrom}|bs" not in tr:
        return []
    bs, be, bc = tr[f"{chrom}|bs"], tr[f"{chrom}|be"], tr[f"{chrom}|bchain"]
    sp, sc = tr[f"{chrom}|snv_pos"], tr[f"{chrom}|snv_chain"]
    out = []
    for c in np.unique(bc):
        m = bc == c
        s, e = bs[m], be[m]
        o = np.argsort(s)
        s, e = s[o], e[o]
        p = np.sort(sp[sc == c])
        out.append((f"{int(c)}", s, e, p))
    return out


def units_within(tr, chrom):
    """The callable intervals of one chromosome as one unit, with the heterozygous sites as markers."""
    if f"{chrom}|bs" not in tr:
        return []
    s, e = merge_iv(tr[f"{chrom}|bs"], tr[f"{chrom}|be"])
    if s.size == 0:
        return []
    hp = np.sort(np.asarray(tr[f"{chrom}|het_pos"], dtype=np.int64))
    return [(f"{int(tr[f'{chrom}|bchain'][0])}", s, e, hp)]


def intersect_tracks(a, b, chrom):
    """Intersect two tracks' callable blocks. Returns units keyed on chain pair "x:y":
    (key, starts, ends, positions where the two lines differ)."""
    if f"{chrom}|bs" not in a or f"{chrom}|bs" not in b:
        return []
    as_, ae, ac = a[f"{chrom}|bs"], a[f"{chrom}|be"], a[f"{chrom}|bchain"]
    bs_, be, bc = b[f"{chrom}|bs"], b[f"{chrom}|be"], b[f"{chrom}|bchain"]
    i = j = 0
    ps, pe, pa, pb = [], [], [], []
    while i < as_.size and j < bs_.size:
        lo = max(as_[i], bs_[j])
        hi = min(ae[i], be[j])
        if lo < hi:
            ps.append(lo)
            pe.append(hi)
            pa.append(ac[i])
            pb.append(bc[j])
        if ae[i] <= be[j]:
            i += 1
        else:
            j += 1
    if not ps:
        return []
    ps = np.array(ps, dtype=np.int64)
    pe = np.array(pe, dtype=np.int64)
    pa = np.array(pa, dtype=np.int64)
    pb = np.array(pb, dtype=np.int64)
    # differences through the reference: X-only, Y-only, both with different alt
    xp, xa = a[f"{chrom}|snv_pos"], a[f"{chrom}|snv_alt"]
    yp, ya = b[f"{chrom}|snv_pos"], b[f"{chrom}|snv_alt"]
    xi = np.searchsorted(ps, xp, side="right") - 1
    xok = (xi >= 0) & (xp < pe[np.maximum(xi, 0)])
    xp, xa = xp[xok], xa[xok]
    yi = np.searchsorted(ps, yp, side="right") - 1
    yok = (yi >= 0) & (yp < pe[np.maximum(yi, 0)])
    yp, ya = yp[yok], ya[yok]
    com, ix, iy = np.intersect1d(xp, yp, return_indices=True)
    same = xa[ix] == ya[iy]
    drop = com[same]
    diff = np.setdiff1d(np.union1d(xp, yp), drop, assume_unique=False)
    idx = np.searchsorted(ps, diff, side="right") - 1
    out = {}
    key = pa * (1 << 24) + pb
    for k in np.unique(key):
        m = key == k
        s, e = ps[m], pe[m]
        pieces = np.flatnonzero(m)
        pm = np.isin(idx, pieces)
        out[k] = (f"{int(pa[m][0])}:{int(pb[m][0])}", s, e, np.sort(diff[pm]))
    return list(out.values())


def _frame(rows, columns, types):
    df = pd.DataFrame(rows, columns=columns)
    return df.astype(types) if len(df) else pd.DataFrame({c: pd.Series(dtype=t if t is not str else object)
                                                          for c, t in types.items()})


def _inside(p, s, e):
    """Positions p (sorted) that fall inside the sorted disjoint intervals [s, e)."""
    i = np.searchsorted(s, p, side="right") - 1
    return p[(i >= 0) & (p < e[np.maximum(i, 0)])]


def call_pair(tag: str, x_npz: str, y_npz: str | None, chroms: list[str], lmin: int, lod: float = 3.0,
              within: bool = False, support_lod: float = K.SUPPORT_LOD, call_uncertain: bool = False) -> PairResult:
    """Call identical/divergent blocks and switches for one pair of haplotypes.

    x_npz, y_npz: track files; y_npz None compares X with the reference (or, within=True, the two
    haplotypes of sample X through its heterozygous sites). chroms: chromosome names to use, in order.
    lmin: minimum block, in callable bases; lod: minimum evidence for each switch (log10).
    support_lod: LOD drop of the switch intervals (it changes no block).
    A pair whose window SNV rates are not bimodal is not called: called=False and reason says why.
    call_uncertain: call a pair whose only failing check is that the caller cannot tell (reference sequences too
    short, caller.valley, or the two rates too close, caller.contrast; params["cannot_tell"]); reason then keeps
    why it cannot. params["cause"] names the first cause of a refusal in a few words (_constants.NOT_SHARED and the
    names after it).
    params["callable"] is "assumed" when either track's callable bases were assumed (a VCF of variant sites
    only), else "measured"."""
    if within and y_npz is not None:
        raise ValueError("call_pair: within=True compares the two haplotypes of one sample; give no y_npz")
    with np.load(x_npz) as X:
        if y_npz is None:
            units = _units(X, None, x_npz, chroms, within)
            assumed = _assumed(X)
        else:
            with np.load(y_npz) as Y:
                units = _units(X, Y, x_npz, chroms, within)
                assumed = _assumed(X) or _assumed(Y)
    res = _call_units(tag, units, lmin, lod, within, support_lod, call_uncertain)
    res.params["callable"] = "assumed" if assumed else "measured"
    return res


def _assumed(tr) -> bool:
    """True for a track whose callable bases were assumed (a VCF of variant sites only)."""
    return "callable" in tr.files and str(tr["callable"]) == "assumed"


def _units(X, Y, x_npz, chroms, within):
    """Units of a pair from loaded tracks (Y None: against the reference, or within one sample)."""
    if within:
        kind = str(X["track_kind"]) if "track_kind" in X.files else ""
        if kind == "assembly" or not any(f"{c}|het_pos" in X.files for c in chroms):
            raise SystemExit(f"xocall: {x_npz} has no heterozygous sites (an assembly track). The two haplotypes "
                             "of one sample need its reads or VCF, or its two phased assemblies given as two lines.")
    units = []
    for c in chroms:
        if within:
            ul = units_within(X, c)
        elif Y is not None:
            ul = intersect_tracks(X, Y, c)
        else:
            ul = units_vs_ref(X, c)
        for key, s, e, p in ul:
            s, e = np.asarray(s, dtype=np.int64), np.asarray(e, dtype=np.int64)
            if (e - s).sum() < K.MIN_UNIT_BP:
                continue
            cum = iv_cum(s, e)
            p = _inside(np.asarray(p, dtype=np.int64), s, e)
            u = np.unique(C.to_callable(p, s, cum).astype(np.int64))
            units.append(Unit(c, key, s, e, cum, int(cum[-1]), u))
    return units


def _stretches(rows):
    """The fewest stretches of one state that explain the called blocks (rows: chromosome, state, in order along
    the chromosomes): one more than the changes of state along the chromosomes, whatever unit a block lies in, and
    at least two, since a called pair has both states."""
    return max(2, 1 + sum(a[0] == b[0] and a[1] != b[1] for a, b in zip(rows, rows[1:])))


def _call_units(tag, units, lmin, lod, within, support_lod=K.SUPPORT_LOD, call_uncertain=False):
    """Valley, class model, blocks and switches over the units of one pair. The pair is called only when
    - its window rates have two separated components with a valley (caller.valley: two components must beat
      one by LOD >= MOSAIC_MIN_LOD at the effective number of independent windows, params["n_eff"]; the value
      reached is params["mosaic_lod"]);
    - the best path (segment.py) under the refitted mixture (caller.fit_class_model; its rate classes in
      params["emission"]) supports at least one identical and one divergent block, and their observed SNV rates
      bracket the valley of that mixture: rate_i < v < rate_d;
    - inside its blocks the two classes lie at least MIN_FOLD apart (caller.contrast; params fold, fold_lo, fold_hi).
    params["v"] is the valley of the refitted mixture (params["v_first"] that of the first fit); rate_i, rate_d, v
    and rho (switches per callable base) are descriptions. params["lam"] holds [rate_i, rate_d].
    params["stretches"] is the fewest stretches of one state that explain the blocks; below MIN_STRETCHES the
    result carries a note (PairResult.note), which is logged as a warning.
    params["precision"] is the share of the passing switches expected to be real steps between recent shared ancestry
    and none (the mean of their chances, caller.block_doubts), precision_lo and precision_hi its likelihood interval
    (caller.real_range), wide where a pair has few identical blocks; params["flagged"] counts those flagged INTERMEDIATE.
    params["converged"] is False (and a warning is logged) when the class-model fit reached its iteration
    cap."""
    fit_units = [(x.u, x.T, x.starts, x.cum) for x in units]
    chroms = [x.chrom for x in units]
    tot = sum(x.T for x in units)
    nsnv = sum(x.u.size for x in units)
    log.debug(f"[{tag}] units={len(units)} callable={tot / 1e6:.2f} Mb markers={nsnv}"
              + (f" mean rate={nsnv / tot:.2e}" if tot else ""))
    v, info = C.valley(fit_units, K.WINDOW_BP, chroms=chroms)
    params = dict(tag=tag, within=bool(within), lmin=int(lmin), lod=float(lod), callable_bp=int(tot),
                  markers=int(nsnv), n_units=len(units), v=None if np.isnan(v) else float(v),
                  bimodal=bool(info["bimodal"]), mixture_log10_means=info["means"], mixture_sds=info["sds"],
                  mixture_weights=info["weights"], n_windows=info["n_windows"], n_windows_all=info["n_windows_all"],
                  bic_one=info["bic_one"], bic_two=info["bic_two"], separation_sd=info["separation_sd"],
                  ashman_d=info["ashman_d"], fold=info["fold"], fold_lo=None, fold_hi=None, fold_at_least=False,
                  n_windows_snv=info["n_windows_snv"], one_log10_mean=info["one_mean"],
                  one_sd=info["one_sd"], em_converged=info["converged"], lam=None, rho=None, rate_i=None,
                  rate_d=None, tau=info["tau"], n_eff=info["n_eff"], acf_window=info["acf_window"],
                  bic_one_eff=info["bic_one_eff"], bic_two_eff=info["bic_two_eff"], mosaic_lod=info["mosaic_lod"],
                  tau_max=info["tau_max"], mosaic_lod_min=info["mosaic_lod_min"], support_lod=float(support_lod),
                  stretches=None, cannot_tell=False, v_first=None if np.isnan(v) else float(v), converged=None,
                  cause=None, low_runs=low_runs(units), ancestry=None, flagged=0, precision=None,
                  precision_lo=None, precision_hi=None, classes=None)
    # SNVs per minimum block; with fewer than the natural log of the LOD of a switch, a block without any is no evidence
    held = nsnv / tot * lmin if tot else 0.0

    def refuse(why, cause):
        params["cause"] = cause
        if cause == K.NOT_SHARED and held < lod * math.log(10):
            params["cause"] = K.FEW_SNVS
            if not within:
                why += (f"; the two differ at about {held:.2g} SNVs per {lmin} callable bp, too few for a "
                        "minimum block to show whether it is identical")
        if within and info.get("too_few_snvs"):
            why += "; the two copies of this sample are alike, as in an inbred line"
        reason = f"{why} (pair {tag}: {tot / 1e6:.2f} Mb callable)"
        log.debug(f"[{tag}] no calls: {reason}")
        return PairResult(tag, False, reason, params, _frame([], BLOCK_COLUMNS, _BLOCK_TYPES),
                          _frame([], SWITCH_COLUMNS, _SWITCH_TYPES), units)

    if not info["bimodal"] and not info["cannot_tell"]:
        if not info["mosaic_lod"] >= K.MOSAIC_MIN_LOD:
            return refuse(info["reason"], K.NOT_SHARED)
        # two classes of rate, but run together: look at the stretches they would give
        mu, s2 = np.array(info["means"]) * math.log(10), (np.array(info["sds"]) * math.log(10)) ** 2
        model = C.segment_model(C.emission_model(mu, s2, math.exp(mu.mean())), lod)
        paths = [C.G.stretches(x.u, x.T, model) for x in units]
        params.update(_shape(dict(paths=paths, cuts=[C.blocks(p, x, lmin, math.exp(mu.mean()))
                                                     for p, x in zip(paths, fit_units)])))
        short = _short(params)
        return refuse(info["reason"] + (f". {short}, so that many windows hold some of both" if short else ""),
                      K.SHORT_STRETCHES if short else K.NOT_SHARED)
    log.debug(f"[{tag}] valley v={v:.3e} log10 means={np.round(info['means'], 2).tolist()} "
              f"sd={np.round(info['sds'], 2).tolist()} weights={np.round(info['weights'], 3).tolist()} "
              f"Ashman's D={info['ashman_d']:.2f}")
    ln10 = math.log(10)
    fit = _decode(fit_units, np.array(info["means"]) * ln10, (np.array(info["sds"]) * ln10) ** 2,
                  np.array(info["weights"]), lmin, lod, chroms, call_uncertain)
    mu, s2, w, v = fit["mu"], fit["s2"], fit["w"], fit["v"]
    switches = sum(len(c) - 1 for c in fit["cuts"])
    params.update(rho=switches / tot, emission=fit["emission"], state_means=(mu / ln10).tolist(),
                  state_sds=(np.sqrt(s2) / ln10).tolist(), state_weights=w.tolist(), classes=fit["classes"],
                  converged=fit["converged"], v=v)
    if fit["failed"]:
        return refuse(C._no_mosaic(fit["failed"]), K.NOT_SHARED)
    shape = _shape(fit)
    params.update(shape)
    if within and shape["divergent_in_blocks"] < K.WITHIN_MIN_IN_BLOCKS:
        return refuse(f"only {shape['divergent_in_blocks']:.0%} of the heterozygous sequence of this sample lies in "
                      f"stretches long enough for a block ({lmin} callable bp); the rest is in clusters of "
                      f"heterozygous sites, half of them shorter than {shape['divergent_median']} bp. The two "
                      "haplotypes of an outbred plant differ over long stretches; clusters are what copies of "
                      "duplicated sequence collapsed on one place of the reference look like", K.CLUSTERS)
    model = C.segment_model(fit["emission"], lod)
    test = fit["test"]
    bl_rows, sw_rows, beside = [], [], []
    nn, tt = np.zeros(2), np.zeros(2)
    for x, path, cur in zip(units, fit["paths"], fit["cuts"]):
        st = C.describe_blocks(path, cur, x.u, x.T, x.starts, x.cum, model, lmin, support_lod)
        prob = C.block_doubts(path, cur, x.u, lmin, v, test)
        both = np.minimum(prob[:-1], prob[1:])
        ok = np.r_[False, both >= 0.5, False]
        beside.append((ok[:-1].astype(int) + ok[1:])[cur[:, 2] == 0])      # passing switches at each identical block
        for b, p in zip(st, prob.tolist()):
            nn[b["lab"]] += b["n"]
            tt[b["lab"]] += b["T"]
            bl_rows.append((x.chrom, x.key, b["rs"], b["re"], "D" if b["lab"] == 1 else "I", b["n"], b["T"],
                            b["rate"], b["lod"], b["extent"], p, _filter(p)))
        for q, p in zip(C.switches_from_blocks(st, x.u, x.starts, x.cum), both.tolist()):
            sw_rows.append((x.chrom, x.key, q["start"], q["end"], q["width"], q["ori"], q["d_rate"], q["i_rate"],
                            q["left_span"], q["right_span"], q["left_T"], q["right_T"], q["left_lod"], q["right_lod"],
                            p, _filter(p)))
    rate = np.where(tt > 0, nn / np.maximum(tt, 1), np.nan)
    params.update(rate_i=float(rate[0]), rate_d=float(rate[1]), lam=[float(rate[0]), float(rate[1])])
    if not (tt > 0).all():
        state = "identical" if tt[0] == 0 else "divergent"
        return refuse(C._no_mosaic(f"decoding leaves no {state} block (blocks need >= {lmin} callable bp and "
                                   f"LOD >= {lod:g} for each switch)"), K.ONE_STATE)
    if not rate[0] < v < rate[1]:
        short = _short(shape)
        return refuse(C._no_mosaic(f"the observed SNV rates of the identical ({rate[0]:.2e}) and divergent "
                                   f"({rate[1]:.2e}) blocks do not bracket the valley v={v:.2e}"
                                   + (f". {short}, so that its blocks hold some of both" if short else "")),
                      K.SHORT_STRETCHES if short else K.LOW_CONTRAST)
    seen = fit.get("contrast") or C.contrast(fit["windows"], mu, s2, w)
    params.update({k: seen[k] for k in ("fold", "fold_lo", "fold_hi", "fold_at_least")})
    doubts = [(info["reason"], K.SHORT_REFERENCE)] if info["cannot_tell"] else []
    if not seen["enough"]:
        doubts.append(_contrast_doubt(seen, shape, fit["windows"][0].size, rate[1], lmin, lod))
    sure = [q[-2] for q in sw_rows if q[-1] == "PASS"]
    params.update(ancestry=test, flagged=len(sw_rows) - len(sure), precision=float(np.mean(sure)) if sure else None)
    if sure and (not doubts or call_uncertain):
        lo, hi = C.real_range(*fit["identical"].T, float(mu[0]), float(s2[0]), test, np.concatenate(beside))
        params.update(precision_lo=lo, precision_hi=hi)
    reason = C.cannot_tell([why for why, _ in doubts]) if doubts else ""
    params["cannot_tell"] = bool(doubts)
    if doubts and not call_uncertain:
        return refuse(reason, doubts[0][1])
    if doubts:
        log.warning(f"[{tag}] called as asked, although {reason}")
    if not info["converged"]:
        log.warning(f"[{tag}] the SNV-rate mixture was still moving after {K.MIXTURE_MAX_ITER} iterations; "
                    "its valley is not well defined")
    if not fit["converged"]:
        log.warning(f"[{tag}] the class-model fit (blocks and refitted mixture) was still moving after "
                    f"{fit['iterations']} iterations")
    if not fit["settled"]:
        log.warning(f"[{tag}] the calls still change with the number of rate classes at {fit['classes']} per state")
    k = params["stretches"] = _stretches([(r[0], r[4]) for r in sorted(bl_rows, key=lambda r: (r[0], r[2]))])
    places = "one place" if k == 2 else f"{k - 1} places"
    note = (f"called on {k} stretches only: a change in SNV rate at {places} would look the same"
            if k < K.MIN_STRETCHES else "")
    log.debug(f"[{tag}] {len(sw_rows)} switches in {len(bl_rows)} blocks; v={v:.3e}; "
              f"observed SNV rates I {rate[0]:.2e}, D {rate[1]:.2e}")
    if note:
        log.warning(f"[{tag}] {note}")
    return PairResult(tag, True, reason, params, _frame(bl_rows, BLOCK_COLUMNS, _BLOCK_TYPES),
                      _frame(sw_rows, SWITCH_COLUMNS, _SWITCH_TYPES), units, note)


def _filter(p: float) -> str:
    return "PASS" if p >= 0.5 else K.INTERMEDIATE


def _decode(units, mu, s2, w, lmin, lod, chroms, anyway=False):
    """The class model of a pair (caller.fit_class_model, from the mixture mu, s2, w) with the smallest number of rate
    classes per state (EMISSION_CLASSES) from which the next changes fewer than CLASSES_MAX_CHANGE of the passing
    switches, gone or new; each fit starts from the one before. Where the contrast (caller.contrast) is too low for a
    call with the first number, the search ends there (unless the pair is to be called anyway). Adds: test
    (_fit_test), contrast (for the first number), classes, and settled, False when even the last number changed more."""
    last = None
    for k in K.EMISSION_CLASSES:
        fit = C.fit_class_model(units, mu, s2, w, lmin, lod, chroms=chroms, classes=k)
        if fit["failed"]:
            return dict(last or dict(fit, test=None, classes=k), settled=last is None)
        fit.update(test=_fit_test(fit, units, lmin), classes=k)
        fit["sure"] = [_sure(st, cur, x[0], lmin, fit) for st, cur, x in zip(fit["paths"], fit["cuts"], units)]
        if last is not None and _changed(last["sure"], fit["sure"], lmin) < K.CLASSES_MAX_CHANGE:
            return dict(last, settled=True)
        if last is None:
            fit["contrast"] = C.contrast(fit["windows"], fit["mu"], fit["s2"], fit["w"])
            if not fit["contrast"]["enough"] and not anyway:
                return dict(fit, settled=True)
        last, mu, s2, w = fit, fit["mu"], fit["s2"], fit["w"]
    return dict(last, settled=False)


def _sure(st, cur, u, lmin, fit):
    """The passing switches of a unit: callable place, state on the right."""
    p = C.block_doubts(st, cur, u, lmin, fit["v"], fit["test"])
    return cur[1:][np.minimum(p[:-1], p[1:]) >= 0.5][:, [0, 2]]


def _changed(a, b, lmin) -> float:
    """Share of switches (a, b: _sure of each unit) without one of the same direction within lmin callable bases in the
    other set: the larger of the two shares."""
    lone, n = [0, 0], [0, 0]
    for x, y in zip(a, b):
        for i, (p, q) in enumerate(((x, y), (y, x))):
            n[i] += len(p)
            for s in range(2):
                at, to = p[p[:, 1] == s, 0], q[q[:, 1] == s, 0]
                lone[i] += int((np.searchsorted(to, at + lmin) == np.searchsorted(to, at - lmin, side="right")).sum())
    return max(k / m if m else 0.0 for k, m in zip(lone, n))


def _fit_test(fit, units, lmin) -> dict | None:
    """The two kinds of ancestry of a fitted pair's identical blocks (caller.fit_ancestry); None without any."""
    rows = []
    for x, path, cur in zip(units, fit["paths"], fit["cuts"]):
        n, T = C.own_counts(path, cur, x[0])
        at = np.arange(len(cur))
        cut = (at == 0) | (at == len(cur) - 1)
        rows.append(np.column_stack([n, T, cur[:, 1] - cur[:, 0] - lmin, cut])[cur[:, 2] == 0])
    fit["identical"] = rows = np.concatenate(rows)
    return C.fit_ancestry(*rows.T, float(fit["mu"][0]), float(fit["s2"][0]), fit["v"]) if len(rows) else None


def _shape(fit) -> dict:
    """What the stretches of the best paths are like (fit: caller.fit_class_model): for each state the length (callable
    bp) that half of its sequence lies in stretches of at least (_n50), the median length of its stretches, and the
    share of its sequence that lies in blocks of that state."""
    size, inside = ([], []), ([], [])
    for path, cur in zip(fit["paths"], fit["cuts"]):
        block = cur[np.searchsorted(cur[:, 0], path[:, 0], side="right") - 1, 2]
        for k in range(2):
            m = path[:, 2] == k
            size[k].append(path[m, 1] - path[m, 0])
            inside[k].append(block[m] == k)
    out = {}
    for k, name in enumerate(("identical", "divergent")):
        x, at = np.concatenate(size[k]), np.concatenate(inside[k])
        down = np.sort(x)[::-1]
        out[f"{name}_n50"] = int(down[np.searchsorted(np.cumsum(down), down.sum() / 2)]) if x.size else 0
        out[f"{name}_median"] = int(np.median(x)) if x.size else 0
        out[f"{name}_in_blocks"] = float(x[at].sum() / max(x.sum(), 1))
    return out


def _short(shape, W=K.WINDOW_BP) -> str:
    """Says so when the stretches of a pair (_shape) are short: half of the sequence of one state in stretches under
    two windows, within which a window rarely lies whole and away from a switch; '' otherwise."""
    name = min(("identical", "divergent"), key=lambda k: shape[f"{k}_n50"])
    if not 0 < shape[f"{name}_n50"] < 2 * W:
        return ""
    return (f"Its stretches are short (half of the {name} sequence lies in stretches under "
            f"{shape[f'{name}_n50'] / 1000:.0f} kb)")


def low_runs(units, W=K.WINDOW_BP) -> dict:
    """Long runs of sequence with few SNVs, whatever the caller makes of the pair: at least LOW_RUN_BP of neighboring
    windows of W callable bases (on one chromosome) that each lie at least MIN_FOLD below the median window. Returns
    n, bp (callable) and longest; None where the median window holds too few SNVs for that (below MIN_FOLD)."""
    n = C.window_rates([(x.u, x.T) for x in units], W)
    if not n.size or np.median(n) < K.MIN_FOLD:
        return dict(n=None, bp=None, longest=None)
    seq, pos = C._window_places([(x.u, x.T, x.starts, x.cum) for x in units], [x.chrom for x in units], W)
    o = np.lexsort((pos, seq))
    low = np.r_[False, n[o] * K.MIN_FOLD <= np.median(n), False]
    new = np.r_[True, np.diff(seq[o]) != 0, True]          # a chromosome starts here
    size, at = [], 0
    for i in range(1, low.size):
        if at and (not low[i] or new[i - 1]):
            size.append(at)
            at = 0
        at += bool(low[i])
    size = np.array(size, dtype=np.int64) * W
    size = size[size >= K.LOW_RUN_BP]
    return dict(n=int(size.size), bp=int(size.sum()), longest=int(size.max()) if size.size else 0)


def _contrast_doubt(c, shape, n_windows, rate_d, lmin, lod, W=K.WINDOW_BP) -> tuple[str, str]:
    """Why a contrast (caller.contrast) does not show identity, and its cause in a word. c["fold"] below MIN_FOLD:
    the two rates are close. Above it, its interval is wide: few SNVs (so few on the divergent side that a minimum
    block without any would not stand out, or too few to measure the identical side), or few windows inside blocks,
    which short stretches leave."""
    need = f"only a contrast shown to be at least {K.MIN_FOLD:g}-fold, even at the low end of its interval,"
    level = (f"is {c['fold']:.1f}-fold below that of the others ({K.CONTRAST_CONFIDENCE:.0%} interval "
             f"{c['fold_lo']:.1f} to {c['fold_hi']:.1f}), and {need}" if not c["fold_at_least"] else
             f"is at least {c['fold']:.1f}-fold below that of the others, but they hold too few SNVs to show "
             f"how far; {need}")
    why = f"the SNV rate of its low-rate stretches {level} shows that they are identical by recent shared ancestry. "
    short = _short(shape)
    if c["fold"] < K.MIN_FOLD and not c["fold_at_least"] and not short:
        return why + ("Regions of one genome also differ by a few fold where diversity is low around centromeres or "
                      "where recombination is rare, or where segments were introgressed from a more distant line"), \
            K.LOW_CONTRAST
    if c["fold_at_least"] or rate_d * lmin < lod * math.log(10):
        return why + (f"The two differ at few sites (about {rate_d * lmin:.2g} SNVs per {lmin} callable bp of "
                      "divergent sequence), which leaves the contrast uncertain"), K.FEW_SNVS
    if short:
        return why + (f"{short}, so that only {n_windows} windows of {W // 1000} kb lie inside blocks to measure the "
                      "contrast on"), K.SHORT_STRETCHES
    return why + (f"Only {n_windows} windows of {W // 1000} kb lie inside its blocks to measure the contrast "
                  "on"), K.LOW_CONTRAST
