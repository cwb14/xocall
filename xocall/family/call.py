"""Crossovers of each offspring along the phased markers of one chromosome.

Each track (the meioses of one parent, or all meioses of an inbred design) is cut into its separately phased
segments, and each offspring is decoded along the marker loci of a segment with a hidden Markov model:
two states (the two haplotypes of the parent) for f1, bc, dh and gametes; the dosage 0/1/2 of two meioses
for f2 (four hidden states); two homozygous states plus a rare heterozygous one for ril. Emissions are the
likelihoods of the observations under each state, mixed with the genotype error fitted during phasing;
markers within one read length form one locus and count once (the geometric mean of their likelihoods).
The crossover rate is fitted by EM (forward-backward over all offspring of the track), then each offspring
is decoded (Viterbi). Blocks of one state are kept when they reach LOD_MIN against the neighbor state and
rest on two loci or more; weaker blocks, and blocks of one locus (one marker can be a decoy), are merged
into their neighbors, the weakest first. A block that leaves one state and returns to it is two crossovers
only when the loci that support it, first to last, span SHORT_TRACT_BP: less is the evidence of one gene or one tag,
whose loci share their errors, and a conversion tract or an artifact there is far likelier than two crossovers. Such
a block is a short tract: 'short' when the loci flanking it are also within SHORT_TRACT_BP, 'undecided' when
they leave room for two crossovers; the offspring does not count as observed across an undecided one. Every
switch between two kept blocks is a crossover whose interval is its 95% credible interval (0-based,
half-open). Filter values: low_support (a flanking block is below LOD_MIN), near_end (the interval's middle
lies outside the stretch where the offspring's own loci, counted from each end of the segment, hold the
evidence a terminal block needs, LOD_MIN over SHORT_TRACT_BP; that stretch is what the offspring adds to the
exposure), ambiguous_parent (parents unknown, and the two parents' tracks are inherited alike there), else PASS.
"""
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import hmm, intervals, model
from . import _constants as fc
from . import decode
from .markers import Markers, geno_loglik
from .phase import Track, mismatch_bound

MEIOSES = {"f1": 1, "bc": 1, "dh": 1, "gametes": 1, "f2": 2, "ril": 2}   # per offspring and track
COMBINED = ("f2", "ril")            # one track holds every meiosis of the offspring: track label 'both'
PRESENCE = ("f1", "bc")             # evidence is presence or absence of one allele in a heterozygote
BLOCK_COLUMNS = ["chrom", "unit", "track", "start", "end", "state", "n_loci", "lod"]
# per recombinant inbred line, from its blocks that reach LOD_MIN, at the loci left in it (short tracts out):
# heterozygous blocks with reads; their reads; reads of the allele state 0 carries two copies of; the sum over
# those blocks of o log o + (n - o) log(n - o) - n log n (o such reads of n: the binomial deviance of the blocks
# against any share follows from it); the sum of |o - n/2|; loci in heterozygous blocks; loci in all blocks
HET_EVIDENCE = ("het_blocks", "het_reads", "het_counted", "het_saturated", "het_off_half", "het_loci",
                "decoded_loci")
SHORT_COLUMNS = ["chrom", "start", "end", "outer_start", "outer_end", "unit", "track", "state", "flank_state",
                 "n_loci", "lod", "kind", "n_at_site"]       # kind: short, undecided (see _kind)
_LN10 = math.log(10.0)
_NO_INFO = 1e-9                     # a locus whose log-likelihoods differ by less than this carries no information
_MIN_ERROR = 1e-6                   # emissions never claim certainty (a log of zero would forbid a state)


@dataclass
class TrackCalls:
    """Calls of one chromosome. crossovers: model.CROSSOVER_COLUMNS; short_tracts: SHORT_COLUMNS; blocks:
    BLOCK_COLUMNS (every final block of every offspring, LOD included, so weak end blocks can be seen);
    params: fitted numbers per track label plus 'segment_gaps', 'ambiguous' (stretches, 0-based half-open)
    and 'allele_balance' ({unit: (wrong-allele reads, reads, wrong loci, loci with reads) in long homozygous
    blocks, at the loci left in the offspring; a locus counts by the share of its reads that are wrong}),
    'het_evidence' ({unit: HET_EVIDENCE}, zeros outside recombinant inbred lines); observable:
    (unit, track, start, end, weight) where a crossover of that unit and track could have been called,
    weight = meioses per offspring in that track."""
    crossovers: pd.DataFrame
    short_tracts: pd.DataFrame
    blocks: pd.DataFrame
    params: dict
    observable: list = field(default_factory=list)


def labels(cross: str) -> tuple:
    """State labels by state index: 'a'/'b'; f2 dosage '0'/'1'/'2'; ril 'a'/'het'/'b'."""
    return {"f2": ("0", "1", "2"), "ril": ("a", "het", "b")}.get(cross, ("a", "b"))


def track_label(cross: str, name: str) -> str:
    return "both" if cross in COMBINED else name


def segment_label(cross: str, name: str, segment: int, names: dict | None = None) -> str:
    """Output name of one separately phased segment of a track: the parent named for it (names, keyed by
    (track name, segment)), else the track's label. For tracks 'A' / 'B' the parent can differ between
    segments, since nothing ties the phase of one segment to that of the next."""
    return (names or {}).get((name, int(segment)), track_label(cross, name))


def genetic_length(tc, pos: np.ndarray) -> float:
    """Genetic length in Morgans per meiosis of the marked stretch of a chromosome (markers at pos) of a combined
    design: the fitted crossover rate times its length; 0 when nothing was fitted."""
    fit = tc.params.get("both") if tc is not None else None
    return float(fit["rate_per_bp"] * (pos[-1] - pos[0])) if fit and len(pos) > 1 else 0.0


def marker_segments(t: Track) -> np.ndarray:
    """Segment id of every marker of the track (zeros when the phasing gives none per marker)."""
    seg = getattr(t, "segment", None)
    if seg is None or len(seg) != len(t.idx):
        return np.zeros(len(t.idx), dtype=np.int64)
    return np.asarray(seg, dtype=np.int64)


def fit_emissions(m: Markers, tracks: list[Track], cross: str) -> dict:
    """Numbers of the emission model, all fitted from the data: 'error', the share of clear observations
    that contradict the decoded haplotypes (fitted by phase_chrom on these tracks, starting from
    ERROR_PRIOR); 'het_dispersion', the beta-binomial overdispersion of the allele balance of heterozygotes
    (fitted by classify from the offspring reads; RNA-seq with allele-specific expression gets a large one
    from its own data); 'gt_only' (counts stand for genotype calls); 'k', the number of states."""
    err = float(m.fit.get("phase_error", fc.ERROR_PRIOR))
    return {"error": float(min(max(err, _MIN_ERROR), 0.5 - _MIN_ERROR)),
            "het_dispersion": float(m.fit.get("het_dispersion", 0.0)),
            "gt_only": bool(m.fit.get("gt_only", False)), "k": 3 if cross in COMBINED else 2,
            "n_tracks": len(tracks)}


# ---------------------------------------------------------------------------------------------------
# emissions per locus

def _segments_of(t: Track, first_row: np.ndarray, loc: np.ndarray, m: Markers) -> np.ndarray:
    """Segment id per locus of the track (all zeros when the phasing gives none). The phasing may give one id
    per marker of the track, per locus of the track, or per locus of the chromosome."""
    seg = getattr(t, "segment", None)
    n_loc = first_row.size
    if seg is None:
        return np.zeros(n_loc, dtype=np.int64)
    seg = np.asarray(seg, dtype=np.int64)
    if seg.size == t.idx.size:
        return seg[first_row]
    if seg.size == n_loc:
        return seg
    if m.locus.size and seg.size == int(m.locus.max()) + 1:
        return seg[loc]
    raise ValueError(f"track {t.name} on {t.chrom}: {seg.size} segment ids for {t.idx.size} markers")


def track_loglik(m: Markers, t: Track, em: dict, cross: str):
    """Locus log-likelihoods of one track: (L (loci, offspring, K) natural logs, first and last marker
    position of each locus, segment id of each locus, rows of the track's markers per locus start, locus
    index of every marker of the track). States are 0/1 (state 1 = the haplotype the phased evidence
    counts toward) or the dosage 0/1/2 of the state-b allele (f2, ril)."""
    idx = np.asarray(t.idx, dtype=np.int64)
    ph = np.asarray(t.phase, dtype=np.int8)
    n, k = len(m.samples), (3 if cross in COMBINED else 2)
    if idx.size == 0:
        z = np.zeros(0, dtype=np.int64)
        return np.zeros((0, n, k)), z, z, z, z, z
    eps = em["error"]
    if cross in COMBINED:
        called = m.called[idx] if getattr(m, "called", None) is not None else em["gt_only"]
        ll = np.stack(geno_loglik(m.n[idx] - m.k[idx], m.k[idx], em["het_dispersion"], called=called), axis=-1)
        ll = ll - ll.max(axis=-1, keepdims=True)
        lik = (1.0 - eps) * np.exp(ll) + eps
        lik = np.where(ph[:, None, None] == 1, lik[..., ::-1], lik)
        logl = np.log(lik)
    else:
        xs = m.x[idx].astype(np.float64) * (1.0 - 2.0 * eps) * (1.0 - 2.0 * ph.astype(np.float64))[:, None]
        logl = np.log(np.stack([(1.0 - xs) / 2.0, (1.0 + xs) / 2.0], axis=-1))
    loc = m.locus[idx]
    start = np.r_[0, np.flatnonzero(np.diff(loc)) + 1]
    count = np.diff(np.r_[start, idx.size])
    L = np.add.reduceat(logl, start, axis=0) / count[:, None, None]
    pos = m.pos[idx].astype(np.int64)
    first, last = pos[start], np.maximum.reduceat(pos, start)
    seg = _segments_of(t, start, loc[start], m)
    of_marker = np.repeat(np.arange(start.size), count)
    return L, first, last, seg, start, of_marker


# ---------------------------------------------------------------------------------------------------
# chains

def _ril_chain(p: np.ndarray, h: float):
    """States hom a (0), het (1), hom b (2). A change happens with the Haldane chance p of the gap; from a
    homozygous state it leads to the heterozygous one with chance h, from the heterozygous state to either
    homozygote equally."""
    with np.errstate(divide="ignore"):
        lp, lq = np.log(p), np.log1p(-p)
    out = np.empty((p.size, 3, 3))
    out[:, 0, 0] = out[:, 1, 1] = out[:, 2, 2] = lq
    out[:, 0, 1] = out[:, 2, 1] = lp + math.log(h)
    out[:, 0, 2] = out[:, 2, 0] = lp + math.log1p(-h)
    out[:, 1, 0] = out[:, 1, 2] = lp + math.log(0.5)
    return out, np.log(np.array([(1 - h) / 2, h, (1 - h) / 2]))


def decode_states(loglik: np.ndarray, pos: np.ndarray, r: float, cross: str, het: float | None = None) -> np.ndarray:
    """Most likely states of one offspring along one track (Viterbi), int8 per locus.

    loglik  (loci, K) log-likelihoods. K = 2 for every design (states 0/1), except: 'f2' takes the three
            dosage columns 0/1/2 and decodes two meioses at once; 'ril' with three columns (homozygous a,
            heterozygous, homozygous b) decodes a two-state chain with a rare heterozygous state, het being
            its share (default RIL_HET_START). Both return the dosage 0/1/2.
    pos     0-based locus positions, increasing; r the switch rate per bp (per meiosis; per line for ril)."""
    loglik = np.asarray(loglik, dtype=np.float64)
    if cross == "ril" and loglik.ndim == 2 and loglik.shape[1] == 3:
        h = fc.RIL_HET_START if het is None else float(het)
        log_a, log_pi = _ril_chain(hmm.haldane_switch(np.diff(np.asarray(pos, dtype=np.int64)), r), h)
        return hmm.viterbi(loglik, log_a, log_pi).astype(np.int8)
    return np.asarray(decode.decode_states(loglik, pos, r, cross), dtype=np.int8)


def _forward_backward(ll, pos, r, cross, h):
    p = hmm.haldane_switch(np.diff(pos), r)
    if cross == "f2":
        return hmm.forward_backward(ll[:, hmm.F2_DOSAGE], hmm.f2_logA(p), np.full(4, math.log(0.25)),
                                    hmm.F2_SWITCH_WEIGHT)
    if cross == "ril":
        log_a, log_pi = _ril_chain(p, h)
        return hmm.forward_backward(ll, log_a, log_pi)
    return hmm.forward_backward(ll, hmm.two_state_logA(p), np.full(2, math.log(0.5)))


def fit_rate(units: list, r0: float, cross: str, h0: float | None = None) -> tuple[float, float, int]:
    """EM of the switch rate per bp shared by the given chains ((loglik, pos) per offspring and segment):
    expected crossovers (f2: summed over both meioses) over the summed decoded span. ril also refits the
    heterozygous share from the posterior. Returns (rate per bp and meiosis, or per line for ril; het share;
    rounds)."""
    h = fc.RIL_HET_START if h0 is None else float(h0)
    r = float(r0)
    units = [(ll, pos) for ll, pos in units if pos.size >= 2 and pos[-1] > pos[0]]
    if not units:
        return r, h, 0
    per = 2.0 if cross == "f2" else 1.0
    span = float(sum(pos[-1] - pos[0] for _, pos in units))
    for it in range(1, fc.EM_MAX_ITER + 1):
        sw = het = n_loc = 0.0
        for ll, pos in units:
            post, _, s = _forward_backward(ll, pos, r, cross, h)
            sw += s
            if cross == "ril":
                het += float(post[:, 1].sum())
                n_loc += post.shape[0]
        # at least half an expected crossover, so that the rate never reaches zero (which forbids any switch)
        r_new = max(sw, 0.5) / (per * span)
        h_new = min(max(het / n_loc, _MIN_ERROR), 0.5) if cross == "ril" else h
        done = abs(r_new - r) <= fc.EM_TOL * r and abs(h_new - h) <= fc.EM_TOL * h
        r, h = r_new, h_new
        if done:
            break
    return r, h, it


# ---------------------------------------------------------------------------------------------------
# blocks of one offspring

def _block_lod(tot: np.ndarray, st: np.ndarray) -> np.ndarray:
    """LOD of each block against its neighbor states (the lower of the two), or against every other state
    for a block without neighbors."""
    nb, k = tot.shape
    own = tot[np.arange(nb), st]
    lod = np.full(nb, np.inf)
    if nb > 1:
        lod[1:] = np.minimum(lod[1:], own[1:] - tot[np.arange(1, nb), st[:-1]])
        lod[:-1] = np.minimum(lod[:-1], own[:-1] - tot[np.arange(nb - 1), st[1:]])
    else:
        other = np.delete(tot[0], st[0])
        lod[0] = own[0] - other.max() if other.size else np.inf
    return lod / _LN10


def _pick(cand: np.ndarray, keys: tuple, nb: int) -> list[int]:
    """Candidate blocks in order of keys (the first decides, the next ones break its ties, so that the choice does
    not depend on the direction the chromosome is read in), skipping any next to one already picked (they
    interact)."""
    locked = np.zeros(nb, dtype=bool)
    out = []
    for i in cand[np.lexsort([k[cand] for k in keys[::-1]])]:
        if locked[i] or (i > 0 and locked[i - 1]) or (i + 1 < nb and locked[i + 1]):
            continue
        locked[i] = True
        out.append(int(i))
    return out


def _kind(outer_start: int, outer_end: int) -> str:
    """Why a tract whose own loci span less than SHORT_TRACT_BP is not two crossovers: 'short' when it is shorter
    than that for certain (the loci flanking it are no further apart), 'undecided' when it could be longer, so
    that the data cannot tell a tract or an artifact of one gene from two crossovers."""
    return "short" if outer_end - outer_start < fc.SHORT_TRACT_BP else "undecided"


def _own_span(ll: np.ndarray, first: np.ndarray, last: np.ndarray, state: int, flanks: set) -> int:
    """Length (bp) an interior block shows by its own loci (ll, first, last: the loci of the block): the extent of the
    consecutive loci that together favor its state most over the states beside it. A locus that was joined to
    the block only by merging away contrary loci between them adds less than those take away, and does not make a
    block of one gene a long one. Of several runs that favor it equally the shortest counts, whichever end the
    chromosome is read from."""
    gain = (ll[:, [state]] - ll[:, [x for x in flanks if x != state]]).min(axis=1)
    total = np.r_[0.0, np.cumsum(gain)]
    low = np.minimum.accumulate(total[:-1])
    sums = total[1:] - low
    out = []
    for end in np.flatnonzero(sums >= sums.max() - 1e-6):          # equal but for rounding
        start = int(np.flatnonzero(total[:end + 1] <= low[end] + 1e-6)[-1])
        out.append(int(last[end] + 1 - first[start]))
    return min(out)


def _keep_best(best: dict, key: int, cost: tuple, gone: frozenset) -> None:
    """Enter a choice under key when it costs less than the one there; at the same cost the blocks of both go."""
    if key not in best or cost < best[key][0]:
        best[key] = (cost, gone)
    elif cost == best[key][0]:
        best[key] = (cost, best[key][1] | gone)


def _set_aside(bs: np.ndarray, span: np.ndarray, lod: np.ndarray) -> list:
    """Blocks of one offspring that are short tracts: [(block, kept block before, kept block after)].

    bs, span, lod: state, length shown by its own loci (_own_span) and LOD of every block. Only interior blocks
    where that is less than SHORT_TRACT_BP can be set aside. Such blocks often stand next to each other (genes of the
    two states in turn); a run of them between two longer (or terminal) blocks is settled as a whole: keep the
    blocks that leave the fewest switches (in copies, so that a step of an f2 dosage from 0 over 1 to 2 stays), of
    those the choice with the fewest tracts, of those the one that sets aside the least LOD. So a block that
    leaves and returns always goes, and between two different states one switch is left, where the evidence
    for it is strongest. Choices that stay tied all count: every block one of them sets aside goes, so that the
    interval of the switch left covers the places they would put it (and the direction of reading decides
    nothing)."""
    nb = bs.size
    small = np.zeros(nb, dtype=bool)
    small[1:-1] = span[1:-1] < fc.SHORT_TRACT_BP
    out, i = [], 1
    while i < nb - 1:
        if not small[i]:
            i += 1
            continue
        j = i
        while small[j + 1]:
            j += 1
        best = {int(bs[i - 1]): ((0, 0, 0.0), frozenset())}       # state of the last kept block -> cost, blocks gone
        for b in range(i, j + 1):
            new = {}
            for st, ((sw, k, w), gone) in best.items():
                _keep_best(new, st, (sw, k + 1, round(w + float(lod[b]), 6)), gone | {b})
                _keep_best(new, int(bs[b]), (sw + abs(int(bs[b]) - st), k, w), gone)
            best = new
        last = {}
        for st, ((sw, k, w), gone) in best.items():
            _keep_best(last, 0, (sw + abs(int(bs[j + 1]) - st), k, w), gone)
        gone = sorted(last[0][1])
        kept = [b for b in range(i - 1, j + 2) if b not in gone]
        for b in gone:
            out.append((b, max(k for k in kept if k < b), min(k for k in kept if k > b)))
        i = j + 1
    return out


def _excursions(ll, first, last, sel, b0, b1, bs) -> list:
    """Runs of two or more consecutive loci inside a block (never its first or last locus) whose own loci span less
    than SHORT_TRACT_BP and that favor another state: conversion tracts that the crossover prior of the chain keeps
    out of the decoded path.
    A run is tested against the block state with the one other state that fits it best, and must reach LOD_MIN +
    log10(loci of the offspring): LOD_MIN after a Bonferroni correction for the places a run could start, since one
    or two wrong loci among thousands are expected from the fitted error. Outer bounds: one past the kept locus before
    the run to the kept locus after it. Returns
    (first locus, last locus, state, block state, lod, n_loci, outer start, outer end) with loci indexing ll."""
    out = []
    need = fc.LOD_MIN + math.log10(max(sel.size, 1))
    for j in range(b0.size):
        lo, hi = b0[j] + 1, b1[j] - 1
        if hi - lo < 1:
            continue
        rows = sel[lo:hi]
        li = ll[rows]
        diff = li - li[:, [bs[j]]]
        diff[:, bs[j]] = -np.inf
        favor = diff.max(axis=1) > 0
        edges = np.flatnonzero(np.diff(np.r_[0, favor.astype(np.int8), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            gain = diff[a:b].sum(axis=0)
            st = int(gain.argmax())
            lod = float(gain[st]) / _LN10
            o0, o1 = int(last[sel[lo + a - 1]]) + 1, int(first[sel[lo + b]])
            own = int(last[rows[b - 1]]) + 1 - int(first[rows[a]])
            if lod >= need and own < fc.SHORT_TRACT_BP and b - a >= 2:
                out.append((int(rows[a]), int(rows[b - 1]), st, int(bs[j]), lod, int(b - a), o0, o1))
    return out


def call_unit(ll: np.ndarray, first: np.ndarray, last: np.ndarray, r: float, cross: str, het: float | None = None):
    """Blocks and short tracts of one offspring along one segment of a track.

    ll (loci, K) log-likelihoods of the
    offspring's informative loci; first/last marker positions of those loci. Viterbi with rate r, then: interior
    blocks below LOD_MIN, and any block of a single locus, are merged into a neighbor, weakest first; interior
    blocks that return to the flanking state and whose own loci span less than SHORT_TRACT_BP (_set_aside), and
    runs of loci that short inside a block that favor another state (_excursions), become short tracts and
    their loci leave the offspring; repeated until nothing changes. Returns
    (blocks, tracts, kept): blocks as (first locus, last locus, state, lod, n_loci), tracts as (first locus, last
    locus, state, flanking state, lod, n_loci, outer start, outer end), loci indexing ll, and the loci left in the
    offspring."""
    n, k = ll.shape
    if n == 0:
        return [], [], np.zeros(0, dtype=np.int64)
    path = decode_states(ll, first, r, cross, het).astype(np.int64)
    keep = np.ones(n, dtype=bool)
    tracts = []
    while True:
        sel = np.flatnonzero(keep)
        st = path[sel]
        cut = np.flatnonzero(np.diff(st)) + 1
        b0, b1 = np.r_[0, cut], np.r_[cut, sel.size]
        bs = st[b0]
        cum = np.vstack([np.zeros(k), np.cumsum(ll[sel], axis=0)])
        tot = cum[b1] - cum[b0]
        lod = _block_lod(tot, bs)
        nb = b0.size
        inner = np.arange(1, nb - 1)
        # a block resting on one locus is never a block of its own: one marker (a locus counts as one) whose
        # genotypes are partly wrong (a paralog or a decoy that passed the marker filters) cannot be told
        # from a real switch, so it makes no crossover and no short tract
        single = np.flatnonzero(b1 - b0 == 1) if nb > 1 else np.zeros(0, dtype=np.int64)
        fail = np.union1d(inner[lod[inner] < fc.LOD_MIN], single)
        if fail.size:
            lo, hi = first[sel[b0]], last[sel[b1 - 1]]
            gap = np.r_[np.inf, lo[1:] - hi[:-1], np.inf]              # bp to the block before, after
            for i in _pick(fail, (np.round(lod, 6), b1 - b0, hi - lo, -np.minimum(gap[:-1], gap[1:])), nb):
                if i == 0 or i == nb - 1:
                    path[sel[b0[i]:b1[i]]] = bs[1] if i == 0 else bs[nb - 2]
                    continue
                a, b = bs[i - 1], bs[i + 1]
                better = round(float(tot[i, a] - tot[i, b]), 6)
                path[sel[b0[i]:b1[i]]] = a if (better, gap[i + 1]) >= (0.0, gap[i]) else b
            continue
        own = np.zeros(nb, dtype=np.int64)
        for j in inner:
            rows = sel[b0[j]:b1[j]]
            own[j] = _own_span(ll[rows], first[rows], last[rows], int(bs[j]), {int(bs[j - 1]), int(bs[j + 1])})
        aside = _set_aside(bs, own, lod)
        if aside:
            for i, before, after in aside:
                tracts.append((int(sel[b0[i]]), int(sel[b1[i] - 1]), int(bs[i]), int(bs[before]), float(lod[i]),
                               int(b1[i] - b0[i]), int(last[sel[b1[before] - 1]]) + 1, int(first[sel[b0[after]]])))
                keep[sel[b0[i]:b1[i]]] = False
            continue
        found = _excursions(ll, first, last, sel, b0, b1, bs)
        if found:
            for t in found:
                tracts.append(t)
                keep[t[0]:t[1] + 1] = False
            continue
        break
    blocks = [(int(sel[b0[j]]), int(sel[b1[j] - 1]), int(bs[j]), float(lod[j]), int(b1[j] - b0[j]))
              for j in range(nb)]
    return blocks, tracts, sel


def _credible(ll, first, last, w, sl, sr, r):
    """Interval of one switch from state sl to sr among the loci w (indices into ll, increasing): posterior of
    the switch lying in each gap given one switch in the window, gap priors from the Haldane chance at rate r;
    the shortest run of gaps around the most likely one holding INTERVAL_MASS. Returns (start, end): one
    past the last marker of the locus left of the run, the first marker of the locus right of it."""
    a = np.cumsum(ll[w, sl])
    b = np.cumsum(ll[w, sr])
    with np.errstate(divide="ignore"):
        prior = np.log(hmm.haldane_switch(np.maximum(first[w[1:]] - first[w[:-1]], 1), r))
    lp = a[:-1] + (b[-1] - b[:-1]) + prior
    post = np.exp(lp - lp.max())
    post /= post.sum()
    lo = hi = int(post.argmax())
    mass = post[lo]
    while mass < fc.INTERVAL_MASS and (lo > 0 or hi < post.size - 1):
        left = post[lo - 1] if lo > 0 else -1.0
        right = post[hi + 1] if hi < post.size - 1 else -1.0
        if left >= right:
            lo -= 1
            mass += left
        else:
            hi += 1
            mass += right
    s = int(last[w[lo]]) + 1
    return s, max(int(first[w[hi + 1]]), s + 1)


def _reach(ll: np.ndarray, first: np.ndarray, last: np.ndarray, sel: np.ndarray, blocks: list):
    """Where this offspring could show a crossover on this segment: from each end, the first place where its
    own loci, counted from that end, hold the evidence a terminal block needs to be called: LOD_MIN for the
    block's state against every other state (the block filter), from loci that span SHORT_TRACT_BP (as for a
    block between two switches: one gene is not enough evidence for a crossover, at the end of a chromosome as
    inside it). A crossover before that place leaves a terminal block too weak or too short to call
    (low_support, near_end); the count then starts again from the next block, as a crossover after such a
    terminal block needs a block of its own with that evidence. Returns (S, E): a crossover is observable in
    [S, E); None when the two do not meet."""
    if not blocks:
        return None
    where = {int(x): i for i, x in enumerate(sel)}

    def first_reach(order, backward):
        for b in order:
            idx = sel[where[b[0]]:where[b[1]] + 1]
            if backward:
                idx = idx[::-1]
            d = ll[idx, b[2]][:, None] - np.delete(ll[idx], b[2], axis=1)
            own = last[idx[0]] + 1 - first[idx] if backward else last[idx] + 1 - first[idx[0]]
            hit = np.flatnonzero((np.cumsum(d, axis=0).min(axis=1) / _LN10 >= fc.LOD_MIN) & (own >= fc.SHORT_TRACT_BP))
            if hit.size:
                return int(idx[hit[0]])
        return None

    a = first_reach(blocks, False)
    b = first_reach(blocks[::-1], True)
    if a is None or b is None:
        return None
    s, e = int(last[a]) + 1, int(first[b])
    return (s, e) if e > s else None


def crossovers_of(blocks: list, ll: np.ndarray, first: np.ndarray, last: np.ndarray, sel: np.ndarray, r: float,
                  cross: str):
    """Crossovers between neighboring blocks of one offspring and segment (from call_unit; sel = its kept
    loci), where crossovers could be seen, and the block bounds.
    Each interval is the credible interval of the switch (INTERVAL_MASS) over the loci from the middle of the
    left block to the middle of the right block (a terminal block counts whole), so intervals never overlap.
    Filters: low_support (a flanking block below LOD_MIN), near_end (the middle of the interval lies outside
    [S, E), the stretch where this offspring's own evidence could call a crossover, see _reach: a crossover
    counts where the exposure counts it), else PASS.
    Returns (rows as (start, end, left state, right state, support_left, support_right, lod, filter,
    copies), (S, E) or None, [(start, end)] of every block with the intervals cut out). copies is 2 for a
    change of f2 dosage by two (one crossover in each meiosis)."""
    span = _reach(ll, first, last, sel, blocks)
    where = {int(x): i for i, x in enumerate(sel)}
    nb = len(blocks)
    bounds = [[int(first[b[0]]), int(last[b[1]]) + 1] for b in blocks]
    rows = []
    for j in range(nb - 1):
        a, b = blocks[j], blocks[j + 1]
        i0, i1 = where[a[0]], where[a[1]]
        k0, k1 = where[b[0]], where[b[1]]
        lo = i0 if j == 0 else (i0 + i1 + 1) // 2
        hi = k1 if j + 1 == nb - 1 else (k0 + k1) // 2
        s, e = _credible(ll, first, last, sel[lo:hi + 1], a[2], b[2], r)
        bounds[j][1], bounds[j + 1][0] = s, e
        lod = min(a[3], b[3])
        if lod < fc.LOD_MIN or span is None:
            filt = "low_support"
        elif not span[0] <= (s + e) // 2 < span[1]:
            filt = "near_end"
        else:
            filt = "PASS"
        copies = abs(b[2] - a[2]) if cross == "f2" else 1
        rows.append((s, e, a[2], b[2], a[4], b[4], lod, filt, copies))
    return rows, span, [tuple(x) for x in bounds]


# ---------------------------------------------------------------------------------------------------
# whole chromosome

def _stretches(seg):
    """Index ranges of the loci of each segment (consecutive loci with one id)."""
    if seg.size == 0:
        return []
    cut = np.flatnonzero(np.diff(seg)) + 1
    return list(zip(np.r_[0, cut], np.r_[cut, seg.size]))


def _wrong_reads(m, t, of_marker, lo, hi, state, unit_col, cross, keep):
    """Evidence of the allele the offspring should not carry at the markers of loci lo..hi (inclusive) of a
    homozygous stretch in state `state`: (wrong reads, reads, wrong loci, loci with reads). A locus counts
    by the share of its reads that are wrong (one wrong genotype puts all reads of its locus on the wrong
    allele, so reads of one locus are not independent evidence). keep: the loci left in the offspring; the
    loci of its decoded short tracts carry the other allele for a reason and are not counted."""
    sel = (of_marker >= lo) & (of_marker <= hi) & np.isin(of_marker, keep)
    rows = t.idx[sel]
    loc = of_marker[sel]
    ph = t.phase[sel].astype(np.int64)
    nn = m.n[rows, unit_col].astype(np.int64)
    kk = m.k[rows, unit_col].astype(np.int64)
    if cross in PRESENCE:
        use = (state ^ ph) == 0                    # does not carry the counted allele: every such read is wrong
        wrong = kk
    elif cross in COMBINED:
        if state == 1:
            return 0, 0, 0.0, 0
        counted = np.where(ph == 0, state, 2 - state)
        use = np.ones(rows.size, dtype=bool)
        wrong = np.where(counted == 0, kk, nn - kk)
    else:
        use = np.ones(rows.size, dtype=bool)
        wrong = np.where((state ^ ph) == 1, nn - kk, kk)
    if not use.any():
        return 0, 0, 0.0, 0
    first = int(loc.min())
    w_l = np.bincount(loc[use] - first, weights=wrong[use])
    n_l = np.bincount(loc[use] - first, weights=nn[use])
    seen = n_l > 0
    return (int(wrong[use].sum()), int(nn[use].sum()), float((w_l[seen] / n_l[seen]).sum()), int(seen.sum()))


def _het_reads(m, t, of_marker, lo, hi, unit_col, keep):
    """Reads of a heterozygous block of a recombinant inbred line at its loci lo..hi (inclusive) left in the
    line: (reads, reads of the allele that state 0 carries two copies of)."""
    sel = (of_marker >= lo) & (of_marker <= hi) & np.isin(of_marker, keep)
    rows = t.idx[sel]
    nn = m.n[rows, unit_col].astype(np.int64)
    kk = m.k[rows, unit_col].astype(np.int64)
    o = np.where(t.phase[sel] == 0, kk, nn - kk)
    return int(nn.sum()), int(o.sum())


def _xlogx(x: float) -> float:
    return x * math.log(x) if x > 0 else 0.0


def _ambiguous(by_track: dict, grid: np.ndarray, units: list, n: int, error: float) -> list[tuple[int, int]]:
    """Stretches where the decoded patterns of tracks A and B across the offspring are alike or mirrored
    within the mismatch allowance of the fitted error: there the two parents cannot be told apart.
    by_track: {'A'|'B': {unit: [(start, end, state)]}} of blocks that reach LOD_MIN."""
    g = grid.size
    if g == 0:
        return []
    mats = {}
    for name in ("A", "B"):
        s = np.full((g, n), -1, dtype=np.int8)
        for i, u in enumerate(units):
            for b0, b1, st in by_track[name].get(u, []):
                s[np.searchsorted(grid, b0, side="left"):np.searchsorted(grid, b1, side="left"), i] = st
        mats[name] = s
    a, b = mats["A"], mats["B"]
    both = (a >= 0) & (b >= 0)
    c = both.sum(axis=1)
    d = (both & (a != b)).sum(axis=1)
    bound = mismatch_bound(n, error)
    amb = (c > 0) & (np.minimum(d, c - d) <= bound[c])
    out = []
    i = 0
    while i < g:
        if not amb[i]:
            i += 1
            continue
        j = i
        while j + 1 < g and amb[j + 1]:
            j += 1
        lo = int(grid[i - 1]) + 1 if i > 0 else int(grid[i])
        hi = int(grid[j + 1]) if j + 1 < g else int(grid[j]) + 1
        out.append((lo, hi))
        i = j + 1
    return out


def at_site(short: pd.DataFrame) -> np.ndarray:
    """For each short tract, the number of offspring with a short tract overlapping its outer bounds on the
    same chromosome (any track). Several at one place is a sign of a marker artifact."""
    out = np.zeros(len(short), dtype=np.int64)
    for _, g in short.groupby("chrom", sort=False):
        s, e = g["outer_start"].to_numpy(np.int64), g["outer_end"].to_numpy(np.int64)
        u = g["unit"].astype(str).to_numpy()
        for k, i in enumerate(g.index):
            hit = (s < e[k]) & (e > s[k])
            out[short.index.get_loc(i)] = np.unique(u[hit]).size
    return out


def call_chrom(m: Markers, tracks: list[Track], cross: str, em: dict, r0: float,
               names: dict | None = None) -> TrackCalls:
    """Crossovers, short tracts and blocks of every offspring on one chromosome (see the module docstring).
    r0: starting crossover rate per bp and meiosis for the EM. names: {(track name, segment): output name},
    the parents named per segment (segment_label); the rate is fitted per track over all its segments."""
    chrom, units, n = m.chrom, list(m.samples), len(m.samples)
    lab = labels(cross)
    weight = MEIOSES[cross]
    xo, short, blocks, observable = [], [], [], []
    params = {"segment_gaps": [], "ambiguous": [], "allele_balance": {u: (0, 0, 0.0, 0) for u in units},
              "het_evidence": {u: (0.0,) * len(HET_EVIDENCE) for u in units},
              # phase joints: (track, last marker before, first marker after, LOD of the chosen way of joining
              # against the best other way, which is what a wrong joint would contradict)
              "joints": [],
              "reads": {u: 0 for u in units}, "segment_names": dict(names or {})}
    for t in tracks:
        if not len(t.idx):
            continue
        tp, ts = m.pos[np.asarray(t.idx)], marker_segments(t)
        for j in getattr(t, "joints", None) or []:
            sid = ts[max(int(np.searchsorted(tp, int(j[0]), side="right")) - 1, 0)]
            params["joints"].append((segment_label(cross, t.name, sid, names), int(j[0]), int(j[1]),
                                     float(j[3] if len(j) > 3 else j[2])))
    for t in tracks:
        if len(t.idx):
            for u, v in zip(units, np.asarray(m.n[np.asarray(t.idx)]).sum(axis=0)):
                params["reads"][u] += int(v)
    balance = {u: [0, 0, 0.0, 0] for u in units}
    het_ev = {u: [0.0] * len(HET_EVIDENCE) for u in units}
    good_blocks = {}                          # track name -> unit -> [(start, end, state)] of LOD_MIN blocks
    ab_labels = set()                         # output names of the tracks 'A' and 'B'
    gaps = set()
    by_name: dict[str, list] = {}
    for t in tracks:
        by_name.setdefault(t.name, []).append(t)
    k_ev = 0                                  # numbers the crossovers of the chromosome
    for name, tl in by_name.items():
        label = track_label(cross, name)
        chains = []                           # one per offspring and segment
        n_loci = 0
        for t in tl:
            L, first, last, seg, _, of_marker = track_loglik(m, t, em, cross)
            n_loci += first.size
            parts = _stretches(seg)
            for (_, a1), (b0, _) in zip(parts[:-1], parts[1:]):
                gaps.add((int(last[a1 - 1]) + 1, int(first[b0])))
            for a0, a1 in parts:
                lbl = segment_label(cross, name, seg[a0], names)
                for i in range(n):
                    li = L[a0:a1, i]
                    inf = np.flatnonzero(np.ptp(li, axis=1) > _NO_INFO)
                    chains.append(dict(col=i, ll=li[inf], first=first[a0:a1][inf], last=last[a0:a1][inf],
                                       loci=a0 + inf, track=t, of_marker=of_marker, label=lbl))
        rate0 = r0 * (MEIOSES[cross] if cross == "ril" else 1)
        r, h, it = fit_rate([(c["ll"], c["first"]) for c in chains], rate0, cross)
        fit = {"rate_per_bp": r / (2.0 if cross == "ril" else 1.0), "iterations": it, "error": em["error"],
               "n_loci": int(n_loci)}
        if cross == "ril":
            fit.update(rate_per_bp_line=r, het_share=h)
        for lbl in {c["label"] for c in chains} | {label}:
            params[lbl] = dict(fit)
            if name in ("A", "B"):
                ab_labels.add(lbl)
        gb = good_blocks.setdefault(name, {})
        for c in chains:
            u, fi, la, label = units[c["col"]], c["first"], c["last"], c["label"]
            bl, tr, kept = call_unit(c["ll"], fi, la, r, cross, h)
            if not bl:
                continue
            rows, span, bounds = crossovers_of(bl, c["ll"], fi, la, kept, r, cross)
            for (a, b, st, lod, nl), (b0p, b1p) in zip(bl, bounds):
                blocks.append((chrom, u, label, b0p, b1p, lab[st], nl, lod))
            for a, b, st, fl, lod, nl, o0, o1 in tr:
                short.append((chrom, int(fi[a]), int(la[b]) + 1, o0, o1, u, label, lab[st], lab[fl], nl, lod,
                              _kind(o0, o1)))
            for s, e, ls, rs, sl, sr, lod, filt, copies in rows:
                for _ in range(copies):
                    k_ev += 1
                    xo.append(dict(chrom=chrom, start=s, end=e, mid=(s + e) // 2, width=e - s, design="family",
                                   unit=u, track=label, left_state=lab[ls], right_state=lab[rs], support_left=sl,
                                   support_right=sr, lod=lod, filter=filt, event_id=f"{chrom}:{u}:{label}:{k_ev}"))
            if span is None:
                continue
            # across an undecided tract the data cannot tell none from two crossovers: not observed
            cut = sorted((o0, o1) for *_, o0, o1 in tr if _kind(o0, o1) == "undecided")
            ps, pe, _ = intervals.subtract(np.array([span[0]]), np.array([span[1]]),
                                           np.array([x for x, _ in cut], dtype=np.int64),
                                           np.array([x for _, x in cut], dtype=np.int64))
            observable += [(u, label, int(x), int(y), weight) for x, y in zip(ps, pe) if y > x]
            keep = np.sort(c["loci"][kept])
            for a, b, st, lod, nl in bl:
                if lod < fc.LOD_MIN:
                    continue
                gb.setdefault(u, []).append((int(fi[a]), int(la[b]) + 1, st))
                lo, hi = int(c["loci"][a]), int(c["loci"][b])
                # the allele the offspring should lack, in long homozygous blocks (mixed samples)
                if la[b] + 1 - fi[a] >= fc.SHORT_TRACT_BP:
                    got = _wrong_reads(m, c["track"], c["of_marker"], lo, hi, st, c["col"], cross, keep)
                    for i, v in enumerate(got):
                        balance[u][i] += v
                if cross == "ril":
                    ev = het_ev[u]
                    ev[6] += nl
                    if st == 1:
                        nr, o = _het_reads(m, c["track"], c["of_marker"], lo, hi, c["col"], keep)
                        ev[5] += nl
                        if nr:
                            ev[0] += 1
                            ev[1] += nr
                            ev[2] += o
                            ev[3] += _xlogx(o) + _xlogx(nr - o) - _xlogx(nr)
                            ev[4] += abs(o - nr / 2.0)
    params["allele_balance"] = {u: (int(v[0]), int(v[1]), float(v[2]), int(v[3])) for u, v in balance.items()}
    params["het_evidence"] = {u: tuple(float(x) for x in v) for u, v in het_ev.items()}
    params["segment_gaps"] = sorted(gaps)

    xo_df = pd.DataFrame(xo, columns=model.CROSSOVER_COLUMNS) if xo else model.empty_crossovers()
    if cross == "f1" and {"A", "B"} <= set(by_name):
        grid = np.unique(np.concatenate([m.pos[t.idx] for t in tracks if t.name in ("A", "B")]))
        amb = _ambiguous(good_blocks, grid, units, n, em["error"])
        params["ambiguous"] = amb
        if amb and len(xo_df):
            s_, e_ = np.array([a for a, _ in amb]), np.array([b for _, b in amb])
            hit = intervals.overlaps_any(xo_df["start"].to_numpy(np.int64), xo_df["end"].to_numpy(np.int64), s_, e_)
            hit &= xo_df["track"].isin(ab_labels).to_numpy()
            xo_df.loc[hit, "filter"] = "ambiguous_parent"
        if amb:
            s_, e_ = np.array([a for a, _ in amb]), np.array([b for _, b in amb])
            kept = []
            for u, name, s0, e0, w in observable:
                if name in ab_labels:
                    ps, pe, _ = intervals.subtract(np.array([s0]), np.array([e0]), s_, e_)
                    kept += [(u, name, int(a), int(b), w) for a, b in zip(ps, pe) if b > a]
                else:
                    kept.append((u, name, s0, e0, w))
            observable = kept
    for c in ("start", "end", "mid", "width", "support_left", "support_right"):
        xo_df[c] = xo_df[c].astype(np.int64)
    short_df = pd.DataFrame(short, columns=SHORT_COLUMNS[:-1]).astype(
        {"start": np.int64, "end": np.int64, "outer_start": np.int64, "outer_end": np.int64, "n_loci": np.int64})
    short_df["n_at_site"] = at_site(short_df)
    block_df = pd.DataFrame(blocks, columns=BLOCK_COLUMNS).astype({"start": np.int64, "end": np.int64,
                                                                   "n_loci": np.int64})
    return TrackCalls(xo_df, short_df, block_df, params, observable)
