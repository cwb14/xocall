"""Phase of markers, found from the offspring themselves.

Along a chromosome the offspring that carry one parental haplotype change only where one of them had a
crossover, so a marker's pattern across the offspring equals that of its neighbors, or its mirror image
when the marker's allele sits on the other haplotype. Each marker is therefore placed on a haplotype by
comparing its evidence with the haplotype each offspring is believed to carry at that position.

Two measures decide every placement, both from the signed evidence x of the marker and the believed state
v of each offspring (v in [-1, 1]; for an F2 the allele dosage minus one):
  LOD       log10 odds of one phase against the other, sum over offspring of log10((1 + x v) / (1 - x v))
  mismatch  among the offspring in which both the marker's evidence and the believed state are plain
            (each wrong with chance ERROR_PRIOR at most: |x| and |v| >= 1 - 2 * ERROR_PRIOR), the number
            that contradict the chosen phase, compared with the MISMATCH_QUANTILE point of a binomial at
            the error rate. Unsure observations count toward the LOD only, so low depth is not mistaken
            for error.

Steps for one chromosome:
  1. Start: among neighboring markers (a window), the marker linked to the most others, and to more
     than chance gives, is the seed. From it a running estimate of every offspring's state (a forward
     filter) is carried to both chromosome ends; each marker that fits it in one phase is claimed. This
     is repeated on the markers left over, which gives the second parent's haplotype when the parents
     are not known, and pieces beyond a point where many offspring switch at once (a misjoined contig)
     or beyond a stretch without markers.
  2. The pieces are put in order into one track per meiosis (two when the parents are unknown). Each piece
     first gives way, stretch by stretch, to pieces that hold more markers there (_by_region), so that a
     long piece that is thin somewhere does not keep out the piece that holds that stretch. A piece is
     joined to the one before it only when the joint has significant support (_supported); otherwise it
     starts a new segment of the track, whose phase is unrelated to the segment before.
  3. Rounds: decode every offspring along each track, segment by segment, with all its markers
     (forward-backward), then place every marker again against the decoded states, leaving the evidence
     of the marker's whole locus out. Boundaries between segments are tested again with the finished
     stretches (_rejoin). With two tracks of unknown parents, exchanges between them are undone first
     (_uncross). A marker leaves whose reads do not show the alleles in the shares that the haplotypes on both
     sides give (_odd): a site in several copies, or one at which a parent does not have the allele it was taken to have.
  4. Order: linkage is what places a marker on the chromosome, so a stretch that the offspring inherit like
     another place leaves the tracks (_settle, relocate.misplaced), one that is linked to no place leaves or
     becomes a segment of its own, and a joint that the offspring show to be worse than no linkage is a
     segment boundary. Stretches that the tracks jumped are phased on their own (_fill).
When inbred parents give the polarity of every marker (and in a backcross), steps 1 and 2 are skipped.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy import sparse
from scipy.special import betaln
from scipy.stats import binom, poisson
from scipy.stats import t as student_t

from . import _constants as fc
from . import relocate, shares
from .. import hmm
from .decode import messages_batch, posterior_batch, step
from .markers import Markers, absent_depth, evidence, geno_loglik, subset
from .observe import Obs

_PAIR_CELLS = 8_000_000        # marker x marker x offspring cells compared at once when looking for a seed
_PLAIN = 1.0 - 2.0 * fc.ERROR_PRIOR - 1e-6     # |x| or |v| from which an observation or a state counts as plain
_REASONS = ("phase_ambiguous", "phase_mismatch", "unlinked", "segregation_not_shown", "allele_shares", "misplaced")
_SEG_CELLS = 2_000_000                  # marker x offspring cells per chunk of segregation_lod (memory)
_CARRIER_CLASS = {"f1": 1, "bc": 1, "ril": 2, "dh": 2, "gametes": 2}    # genotype (copies of the counted allele)
                                                                         # of an offspring in state 1, phase 0
_FAR = 10 ** 12                # bp put between two segments when decoding: their states are then unrelated


@dataclass
class Track:
    """Markers of one meiosis track on one chromosome. idx: rows of the Markers, increasing. phase: 0 when
    the marker's evidence x counts toward state 1 as it is, 1 when it is mirrored: the evidence for
    state 1 at marker idx[i] is x[idx[i]] * (1 - 2 * phase[i]). name: 'parent1' / 'parent2' (f1 with a
    parent known), 'A' / 'B' (f1, parents unknown), 'cross' (other designs). Which haplotype is called
    state 1 is arbitrary unless the parents fix it (then state 1, or dosage 2, is parent 2; bc: the donor).
    segment: per marker of idx, the separately phased stretch it belongs to (0, 1, ... along the
    chromosome; all 0 when the track is one piece). Between two segments no joint had significant
    support: the phase of one says nothing about the phase of the other, state 1 left and right of the
    boundary are unrelated, and for tracks 'A' / 'B' so is the parent. joints: every bridge inside a segment
    across a gap wider than the reach of linkage (the offspring are expected to hold at least one crossover
    in it), however it was made, and every place where separately grown pieces were joined: (position of the
    last marker before, position of the first marker after, LOD of the joint against no linkage, which
    says how much recombination the gap holds, LOD against its mirror image, which is what the phase across
    the gap rests on), both recounted from the finished track (_joints). No joint is LOD_MIN worse than no
    linkage: the track has a segment boundary there instead."""
    chrom: str
    name: str
    idx: np.ndarray
    phase: np.ndarray
    segment: np.ndarray | None = None
    joints: list = field(default_factory=list)

    def __post_init__(self):
        if self.segment is None:
            self.segment = np.zeros(len(self.idx), dtype=np.int64)


def mismatch_bound(n_max: int, error: float) -> np.ndarray:
    """bound[c]: most mismatches allowed among c informative offspring at the given error rate."""
    return binom.ppf(fc.MISMATCH_QUANTILE, np.arange(n_max + 2), min(max(error, 0.0), 0.49)).astype(np.float64)


def min_family_size(error: float) -> int:
    """Smallest number of offspring at which two unrelated inheritance patterns (or one and the mirror
    image of the other) agree within the mismatch allowance with chance below VECTOR_COLLISION_P:
    2 * BinomCDF(t; n, 0.5) with t the MISMATCH_QUANTILE point of Binomial(n, error)."""
    n = 2
    while 2 * binom.cdf(binom.ppf(fc.MISMATCH_QUANTILE, n, error), n, 0.5) >= fc.VECTOR_COLLISION_P:
        n += 1
    return n


def link_shown(bound: np.ndarray) -> np.ndarray:
    """shown[t, j]: whether t offspring plain in both a marker and a haplotype state, j of them contradicting it
    (j up to the bound, which is checked apart), show the marker to be linked to the state. A marker unrelated to
    the state agrees that well, in one phase or the other, with chance 2 * BinomCDF(j; t, 1/2); linkage is shown
    where that chance is below LINK_SHOWN_P: from 8 offspring when all agree, from 12 with one contradiction.
    Elsewhere linkage must come from the LOD against no linkage."""
    t = np.arange(bound.size)[:, None]
    j = np.arange(int(bound.max()) + 1)[None, :]
    return (2.0 * binom.cdf(j, t, 0.5) < fc.LINK_SHOWN_P) & (j <= t)


# ---------------------------------------------------------------------------------------------------
# step 1: seeds and pieces

@njit(cache=True)
def _extend(order, pos, locus, link, shown, xs, hard, em, r, lod_min, bound, plain):
    """Carry the state of every offspring from the seed order[0] along the markers in `order`, claiming
    each marker that fits in one phase. Markers of one locus sit on the same reads: they are all judged
    against the state before the locus, and together they update it once (geometric mean of their
    likelihoods). A marker fits when one phase is lod_min better than the other and its plain
    contradictions stay within the bound. A marker whose parent is open (link) must also show that it is
    linked to this state at all, or the other parent's markers would be taken where the state is vague,
    as after a long stretch without markers: its plain offspring agree with the state better than an
    unrelated marker would by chance (shown[t, contradictions], link_shown), or the marker is lod_min better
    explained by the state than by no linkage. The first marker to join the seed is exempt: a single marker makes
    no plain state, and the seed was chosen for having more linked neighbors than chance gives.
    Returns the phase per visited marker (-1 = not claimed) and the state estimate (offspring, K) at the
    last marker claimed."""
    n_o, n, k = order.shape[0], xs.shape[1], em.shape[2]
    out = np.full(n_o, -1, dtype=np.int8)
    q = np.empty((n, k))
    q[:] = 1.0 / k
    if k == 3:
        q[:, 0], q[:, 1], q[:, 2] = 0.25, 0.5, 0.25
    pred = np.empty((n, k))
    base = np.empty((n, k))
    acc = np.zeros((n, k))
    count, here, claimed = 0, -1, 0
    last = pos[order[0]]
    for t in range(n_o):
        j = order[t]
        same = locus[j] == here
        p = 0.5 * (1.0 - math.exp(-2.0 * r * abs(pos[j] - last)))
        tot, miss, with_state, mirrored = 0.0, 0.0, 0.0, 0.0
        for i in range(n):
            if same:
                pred[i, :] = base[i, :]
            else:
                step(q[i], p, pred[i])
            v = pred[i, k - 1] - pred[i, 0]
            pr = xs[j, i] * v
            if pr != 0.0:
                with_state += math.log10(1.0 + pr)
                mirrored += math.log10(1.0 - pr)
            if hard[j, i] != 0 and abs(v) >= plain:
                tot += 1.0
                if hard[j, i] * v < 0.0:
                    miss += 1.0
        ph = 0
        if t > 0:
            llr = with_state - mirrored
            if llr >= lod_min:
                ph = 0
            elif llr <= -lod_min:
                ph = 1
                miss = tot - miss
                with_state = mirrored
            else:
                continue
            if miss > bound[int(tot)] or (link[j] and claimed > 0 and not shown[int(tot), int(miss)] and
                                          with_state < lod_min):
                continue
            claimed += 1
        out[t] = ph
        if not same:
            base[:, :] = pred
            acc[:, :] = 0.0
            count, here = 0, locus[j]
            last = pos[j]
        count += 1
        for i in range(n):
            s = 0.0
            for c in range(k):
                acc[i, c] += math.log(em[j, i, c] if ph == 0 else em[j, i, k - 1 - c])
                q[i, c] = base[i, c] * math.exp(acc[i, c] / count)
                s += q[i, c]
            for c in range(k):
                q[i, c] /= s
    return out, q


def _pair_stats(xs: np.ndarray, hard: np.ndarray):
    """For every pair of the given markers: LOD between the two phases, number of offspring plain at both,
    and how many of those contradict the better phase."""
    pr = xs[:, None, :] * xs[None, :, :]
    llr = np.arctanh(pr).sum(axis=-1, dtype=np.float64) * (2.0 / math.log(10.0))     # log10((1 + pr) / (1 - pr))
    both = hard[:, None, :] * hard[None, :, :]
    tot = np.count_nonzero(both, axis=-1)
    miss = np.count_nonzero(both < 0, axis=-1)
    return llr, tot, np.where(llr >= 0, miss, tot - miss)


def _find_seed(seeds, free, start, xs, hard, locus, bound):
    """A marker to start a piece from: in a window of neighboring free markers, the one linked to the
    most others (LOD_MIN in one phase, mismatches within the bound, another locus), if it has more links
    than chance gives. Two unlinked markers reach LOD_MIN in either phase with chance at most
    2 * 10**-LOD_MIN, so among w markers the number with d or more chance links is expected to be below
    w * P(Binomial(w - 1, 2 * 10**-LOD_MIN) >= d); d is the smallest value that puts this below
    10**-LOD_MIN (3 links in a window of 10 markers, 6 in a window of 200). Windows slide over the free
    markers of `seeds` from index `start`. Returns (marker or -1, index to resume from)."""
    cand = np.nonzero(free[seeds])[0]
    cand = cand[cand >= start]
    width = int(min(fc.SEED_WINDOW, max(8, math.isqrt(_PAIR_CELLS // max(xs.shape[1], 1)))))
    chance = 10.0 ** -fc.LOD_MIN
    for w0 in range(0, cand.size, max(1, width // 2)):
        at = cand[w0:w0 + width]
        if at.size < 3:
            break
        win = seeds[at]
        llr, tot, miss = _pair_stats(xs[win], hard[win])
        link = (np.abs(llr) >= fc.LOD_MIN) & (miss <= bound[tot]) & (locus[win][:, None] != locus[win][None, :])
        degree = link.sum(axis=1)
        d = np.arange(1, at.size)
        enough = d[at.size * binom.sf(d - 1, at.size - 1, 2 * chance) <= chance]
        if enough.size and degree.max() >= enough[0]:
            return int(win[degree.argmax()]), int(at[0])
    return -1, int(seeds.size)


def _pieces(m, seeds, claimable, free, link, xs, hard, em, r, bound, k):
    """Peel haplotype pieces off the free markers until no seed is left. After a piece has been followed
    to both chromosome ends, the offspring are decoded along it and the free markers are tried once more
    against the decoded states, which know both sides of every marker."""
    out, start = [], 0
    pos, locus, at = m.pos.astype(np.int64), m.locus, _locus_pos(m)
    link_ok = link_shown(bound)
    while True:
        s, start = _find_seed(seeds, free, start, xs, hard, locus, bound)
        if s < 0:
            return out
        cl = claimable[free[claimable]]
        right = np.r_[s, cl[cl > s]]
        left = np.r_[s, cl[cl < s][::-1]]
        ph_r, v_r = _extend(right, pos, locus, link, link_ok, xs, hard, em, r, fc.LOD_MIN, bound, _PLAIN)
        ph_l, v_l = _extend(left, pos, locus, link, link_ok, xs, hard, em, r, fc.LOD_MIN, bound, _PLAIN)
        idx = np.r_[left[1:][ph_l[1:] >= 0][::-1], s, right[1:][ph_r[1:] >= 0]]
        ph = np.r_[ph_l[1:][ph_l[1:] >= 0][::-1], 0, ph_r[1:][ph_r[1:] >= 0]].astype(np.int8)
        free[idx] = False
        cand = claimable[free[claimable]]               # only these can join: decode and place them alone
        lod_same, lod_mirror, tot, miss = _place(xs[cand], hard[cand], _decoded(m, idx, ph, em, r, k, rows=cand))
        top = link_ok.shape[1] - 1
        free_link = link[cand]
        same = (lod_same - lod_mirror >= fc.LOD_MIN) & (miss <= bound[tot]) & \
            (~free_link | link_ok[tot, np.minimum(miss, top)] | (lod_same >= fc.LOD_MIN))
        mirror = (lod_mirror - lod_same >= fc.LOD_MIN) & (tot - miss <= bound[tot]) & \
            (~free_link | link_ok[tot, np.minimum(tot - miss, top)] | (lod_mirror >= fc.LOD_MIN))
        more = cand[same | mirror]
        free[more] = False
        idx, ph = np.r_[idx, more], np.r_[ph, mirror[same | mirror].astype(np.int8)]
        order = np.argsort(idx, kind="stable")
        idx, ph = idx[order], ph[order]
        if idx.size < 2:                                 # a marker that nothing joined is no piece of a haplotype
            continue
        out.append({"idx": idx, "phase": ph, "left": v_l, "right": v_r,
                    "lo": int(at[idx[0]]), "hi": int(at[idx[-1]])})


# ---------------------------------------------------------------------------------------------------
# step 2: pieces into tracks

def _join_lod(left, right, p, k):
    """Support for a joint between two separately decoded stretches: log10 of the likelihood with the
    states at the two loci linked (switch chance p) over that with them unrelated, summed over the
    offspring, for the right stretch as it is and mirrored. left, right: posteriors (offspring, K)."""
    if k == 2:
        trans, prior = np.array([[1 - p, p], [p, 1 - p]]), np.array([0.5, 0.5])
    else:
        s2, d2, o = (1 - p) ** 2, p * p, p * (1 - p)
        trans = np.array([[s2, 2 * o, d2], [o, s2 + d2, o], [d2, 2 * o, s2]])
        prior = np.array([0.25, 0.5, 0.25])
    fwd = left @ trans
    w = right / prior
    tiny = np.finfo(np.float64).tiny
    return (float(np.log10(np.maximum((fwd * w).sum(axis=1), tiny)).sum()),
            float(np.log10(np.maximum((fwd * w[:, ::-1]).sum(axis=1), tiny)).sum()))


def _gap_lods(left, right, p, k):
    """_join_lod for many joints at once: left, right (joints, offspring, K) posteriors, p (joints,) switch
    chances. Returns (same, mirror), each (joints,)."""
    left, right, p = np.asarray(left, np.float64), np.asarray(right, np.float64), np.asarray(p, np.float64)
    if k == 2:
        fwd = left * (1.0 - p)[:, None, None] + left[..., ::-1] * p[:, None, None]
        prior = np.array([0.5, 0.5])
    else:
        s2, d2, o = (1 - p) ** 2, p * p, p * (1 - p)
        trans = np.stack([np.stack([s2, 2 * o, d2], -1), np.stack([o, s2 + d2, o], -1),
                          np.stack([d2, 2 * o, s2], -1)], 1)
        fwd = np.einsum("gns,gst->gnt", left, trans)
        prior = np.array([0.25, 0.5, 0.25])
    w = right / prior
    tiny = np.finfo(np.float64).tiny
    return (np.log10(np.maximum((fwd * w).sum(axis=-1), tiny)).sum(axis=-1),
            np.log10(np.maximum((fwd * w[..., ::-1]).sum(axis=-1), tiny)).sum(axis=-1))


def _supported(best: float, rivals: list, complete: bool) -> bool:
    """Is a joint with LOD `best` (against no linkage) supported? Yes when it is LOD_MIN better than no
    linkage; or, when every other way to connect the pieces is among `rivals` (complete), when it is
    LOD_MIN better than each of them and not less likely than no linkage. The second route is what a
    small family can reach: 16 offspring with a fifth missing give LOD 3.8 against no linkage at best,
    but tell a joint from its mirror image, or from a joint to the other parent's haplotypes, by far more.
    All LODs are taken at the switch chance of the average recombination rate over the distance."""
    if best >= fc.LOD_MIN:
        return True
    return complete and best >= 0.0 and all(best - x >= fc.LOD_MIN for x in rivals)


def _ends(m, idx, ph, em, r, k):
    """State distributions (offspring, K) of a piece at its first and at its last locus, from its own markers."""
    loci, inv = np.unique(m.locus[idx], return_inverse=True)
    inv = inv.ravel()
    own = np.where(np.asarray(ph)[:, None, None] == 0, em[idx], em[idx][:, :, ::-1]).astype(np.float64)
    log_lik = np.zeros((loci.size,) + own.shape[1:])
    np.add.at(log_lik, inv, np.log(own) / np.bincount(inv)[inv][:, None, None])
    head, tail = messages_batch(np.exp(log_lik), np.unique(_locus_pos(m)[idx]), r)
    first = tail[0].astype(np.float64) * (np.full(k, 0.5) if k == 2 else np.array([0.25, 0.5, 0.25]))
    return first / first.sum(axis=1, keepdims=True), head[-1].astype(np.float64)


def _at_windows(m, pc, centers, em, r, k):
    """State distributions (windows, offspring, K) of a piece at the given positions, from its own markers."""
    loci, inv = np.unique(m.locus[pc["idx"]], return_inverse=True)
    inv = inv.ravel()
    own = em[pc["idx"]]
    own = np.log(np.where(np.asarray(pc["phase"])[:, None, None] == 0, own, own[:, :, ::-1]).astype(np.float64))
    log_lik = np.zeros((loci.size + centers.size,) + own.shape[1:])
    np.add.at(log_lik, inv, own / np.bincount(inv)[inv][:, None, None])
    pos = np.r_[np.unique(_locus_pos(m)[pc["idx"]]), centers]
    order = np.argsort(pos, kind="stable")
    post = posterior_batch(np.exp(log_lik[order]), pos[order], r)
    back = np.empty(order.size, dtype=np.int64)
    back[order] = np.arange(order.size)
    return post[back[loci.size:]].astype(np.float64)


def _haplotypes(m, pieces, count, centers, em, r, k):
    """Markers of each piece's haplotype in each window (pieces, windows), a number for that haplotype, and the pairs
    of pieces shown to be different haplotypes. Pieces with markers in a window carry one parent's haplotype there and
    count together when their decoded states at its middle are shown linked, in either phase, at LOD_MIN (a state
    being wrong with chance ERROR_PRIOR). In a small family the two parents' patterns look alike somewhere on a
    chromosome, so pieces that are shown not to be linked in any window (LOD_MIN worse than no linkage) are never one
    haplotype, nor are pieces that a third one connects."""
    n = len(pieces)
    which = np.tile(np.arange(n)[:, None], (1, count.shape[1]))
    held = [np.nonzero(c)[0] for c in count]
    states = [_at_windows(m, pc, centers[w], em, r, k) for pc, w in zip(pieces, held)]
    links, unlike = {}, set()
    for w in np.nonzero((count > 0).sum(axis=0) > 1)[0]:
        here = np.nonzero(count[:, w])[0]
        post = np.stack([states[i][np.searchsorted(held[i], w)] for i in here])
        got = []
        for x, i in enumerate(here[:-1]):
            rest = post[x + 1:]
            lod = np.max(_gap_lods(np.broadcast_to(post[x], rest.shape), rest, np.full(len(rest), fc.ERROR_PRIOR), k),
                         axis=0)
            got += [(-float(v), int(i), int(j)) for v, j in zip(lod, here[x + 1:]) if v >= fc.LOD_MIN]
            unlike.update((int(i), int(j)) for j in here[x + 1:][lod <= -fc.LOD_MIN])
        links[w] = sorted(got)
    for w, got in links.items():
        group = {}
        for _, i, j in got:
            a, b = group.get(i, [i]), group.get(j, [j])
            if a is b or any((min(x, y), max(x, y)) in unlike for x in a for y in b):
                continue
            a = a + b
            group.update((x, a) for x in a)
        for i, a in group.items():
            which[i, w] = min(a)
    total = np.zeros_like(count)
    np.add.at(total, (which, np.arange(count.shape[1])[None, :]), count)
    return np.take_along_axis(total, which, axis=0), which, unlike


def _by_region(m, pieces, n_slots, em, r, k):
    """Pieces cut back to the stretches that they serve best. The chromosome is cut into windows as wide as the reach
    of linkage (offspring x switch chance = 1: inside one, the offspring hold less than one crossover, and each
    parent's haplotype is one block). In every window the pieces that are shown linked to each other are one haplotype
    and their markers count together (_haplotypes), and the n_slots haplotypes with the most markers are the parents'.
    A piece whose haplotype holds fewer markers in some window than the weakest of these, by more than chance allows
    (REGION_SHARE_P), does not serve its whole span: it is cut back to the windows where its haplotype is clearly one
    of the parents', that is, holds clearly more markers (by the same test) than the n_slots-th strongest of the
    haplotypes that are shown to be others than it. One that is not shown to be another may be more of the same
    parent's, and does not count against it. A long piece that is thin over a stretch where another piece holds that
    parent's markers so gives way to it there, and in a stretch where no haplotype stands out (a desert with a few
    misplaced markers) it keeps nothing. Of two pieces of one haplotype that lie over each other in a window, one with
    clearly fewer markers (the same test) gives way there and serves the rest of its span. One marker in a window is
    fewer than chance allows only against 10 or more, so most short pieces (low depth) go to the chaining as they are.
    The level holds per window."""
    n = pieces[0]["left"].shape[0] if pieces else 0
    if n <= 2 or len(pieces) <= n_slots:
        return pieces
    at = _locus_pos(m)
    width = _reach(n, r)
    x0 = min(pc["lo"] for pc in pieces)
    win = [((at[pc["idx"]] - x0) // width).astype(np.int64) for pc in pieces]
    n_win = int(max(w.max() for w in win)) + 1
    count = np.stack([np.bincount(w, minlength=n_win) for w in win])
    centers = (x0 + (np.arange(n_win) + 0.5) * width).astype(np.int64)
    hap, which, unlike = _haplotypes(m, pieces, count, centers, em, r, k)
    # markers of the weakest parent's haplotype of each window, and, per piece, of the n_slots-th strongest haplotype
    # that is shown to be another one than the piece's
    weakest, rival = np.zeros(n_win, dtype=np.int64), np.zeros(count.shape, dtype=np.int64)
    for w in range(n_win):
        here = np.nonzero(count[:, w])[0]
        group = {h: here[which[here, w] == h] for h in np.unique(which[here, w])}
        if len(group) < n_slots:
            continue
        held = {h: int(hap[own[0], w]) for h, own in group.items()}
        weakest[w] = sorted(held.values())[-n_slots]
        for h, own in group.items():
            other = sorted(held[x] for x, g in group.items() if x != h and
                           any((min(i, j), max(i, j)) in unlike for i in own for j in g))
            rival[own, w] = other[-n_slots] if len(other) >= n_slots else 0
    # fewer markers than the weakest, by more than an even split of the two would give
    thin = ((count > 0) & (binom.cdf(hap, hap + weakest[None, :], 0.5) < fc.REGION_SHARE_P)).any(axis=1)
    lost_w = thin[:, None] & (count > 0) & (binom.cdf(rival, hap + rival, 0.5) >= fc.REGION_SHARE_P)
    # two pieces of one haplotype, one over the other
    for w in np.nonzero((count > 0).sum(axis=0) > 1)[0]:
        here = np.nonzero(count[:, w])[0]
        ends = np.array([at[pieces[i]["idx"][win[i] == w]][[0, -1]] for i in here])
        for x, i in enumerate(here):
            over = (which[here, w] == which[i, w]) & (ends[:, 0] <= ends[x, 1]) & (ends[:, 1] >= ends[x, 0])
            most = count[here[over], w].max()
            lost_w[i, w] |= binom.cdf(count[i, w], count[i, w] + most, 0.5) < fc.REGION_SHARE_P
    out = []
    for i, pc in enumerate(pieces):
        lost = lost_w[i][win[i]]
        if not lost.any():
            out.append(pc)
            continue
        stay = np.nonzero(~lost)[0]
        part = np.cumsum(lost)[stay]                                            # runs between lost markers
        for j in np.unique(part):
            sel = stay[part == j]
            if sel.size < 2:
                continue
            idx, ph = pc["idx"][sel], pc["phase"][sel]
            left, right = _ends(m, idx, ph, em, r, k)
            out.append({"idx": idx, "phase": ph, "left": left, "right": right, "lo": int(at[idx[0]]),
                        "hi": int(at[idx[-1]])})
    return out


def _chain(m, pieces: list, n_slots: int, em, r: float, k: int) -> list:
    """Order pieces into n_slots tracks. Each piece is first cut back to the stretches that it serves best
    (_by_region). Larger pieces are kept first; a piece is kept when it overlaps no kept piece of some track, or,
    cut back to the part beyond them, when the kept pieces of a track hold clearly fewer of its markers than lie
    beyond them (REGION_SHARE_P; two pieces of one parent can meet with a short overlap). Kept pieces are then
    placed left to right. A piece is joined to the
    earlier piece of a track that it continues best, the offspring's states at the end of the one and
    the start of the other being compared as linked over the distance between them (_join_lod), the
    piece mirrored when that fits better, if that joint is supported (_supported) against no linkage,
    against its mirror image and against a joint to the other track. The pieces of the track that the
    joint passes over are not part of it and are let go. A piece that continues nothing goes into an
    empty track, else behind a track's end as a new segment, without a joint: its phase, and with two
    tracks its parent, are then unrelated to what lies before.
    Returns per track [idx, phase, cuts, joints]: cuts are the positions of the first locus of every new
    segment, joints (left position, right position, LOD against no linkage, LOD against the best other
    way to connect the piece) of every joint."""
    kept = [[] for _ in range(n_slots)]
    chosen = []
    at = _locus_pos(m)
    for pc in sorted(_by_region(m, pieces, n_slots, em, r, k), key=lambda d: -d["idx"].size):
        fits = [slot for slot in kept if all(pc["hi"] < o["lo"] or pc["lo"] > o["hi"] for o in slot)]
        if not fits:
            # two pieces of one parent can meet with a short overlap (at a locus of several markers, or over a few
            # markers): where the kept pieces of a track hold clearly fewer of this piece's markers than lie beyond
            # them, in one run (BinomCDF(within; all, 1/2) < REGION_SHARE_P), they serve their spans and it the rest
            loc = at[pc["idx"]]
            for slot in kept:
                sel = np.nonzero(np.all([(loc < o["lo"]) | (loc > o["hi"]) for o in slot], axis=0))[0]
                if (sel.size >= 2 and sel[-1] - sel[0] + 1 == sel.size
                        and binom.cdf(loc.size - sel.size, loc.size, 0.5) < fc.REGION_SHARE_P
                        and all(loc[sel[-1]] < o["lo"] or loc[sel[0]] > o["hi"] for o in slot)):
                    break
            else:
                continue
            idx, ph = pc["idx"][sel], pc["phase"][sel]
            left, right = _ends(m, idx, ph, em, r, k)
            pc = {"idx": idx, "phase": ph, "left": left, "right": right, "lo": int(at[idx[0]]), "hi": int(at[idx[-1]])}
            fits = [slot]
        fits[0].append(pc)
        chosen.append(pc)
    tracks = [[] for _ in range(n_slots)]                # per track: [piece, joint or None]
    for pc in sorted(chosen, key=lambda d: d["lo"]):
        options, room = [], []                           # (LOD, mirror LOD, track, piece joined to, mirrored)
        for si, tr in enumerate(tracks):
            if tr and tr[-1][0]["hi"] >= pc["lo"]:
                continue
            room.append(si)
            top = None
            for back in range(len(tr) - 1, -1, -1):
                end = tr[back][0]
                same, mirror = _join_lod(end["right"], pc["left"],
                                         float(hmm.haldane_switch(pc["lo"] - end["hi"], r)), k)
                if top is None or max(same, mirror) > top[0]:
                    top = (max(same, mirror), min(same, mirror), si, back, mirror > same)
            if top is not None:
                options.append(top)
        if not room:
            continue
        options.sort(reverse=True)
        joined = False
        if options:
            lod, other_way, si, back, flip = options[0]
            # every other connection is known when each track has an end that the piece could continue
            complete = len(options) == n_slots
            rivals = [other_way] + [o[0] for o in options[1:]]
            if _supported(lod, rivals, complete):
                tr = tracks[si]
                del tr[back + 1:]
                if flip:
                    pc = dict(pc, phase=(1 - pc["phase"]).astype(np.int8), left=pc["left"][:, ::-1],
                              right=pc["right"][:, ::-1])
                tr.append([pc, (tr[-1][0]["hi"], pc["lo"], lod, lod - max(rivals))])
                joined = True
        if not joined:
            empty = [si for si in room if not tracks[si]]
            tracks[empty[0] if empty else room[0]].append([pc, None])
    out = []
    for tr in tracks:
        if tr:
            out.append([np.concatenate([p["idx"] for p, _ in tr]), np.concatenate([p["phase"] for p, _ in tr]),
                        np.array([p["lo"] for p, jt in tr[1:] if jt is None], dtype=np.int64),
                        [jt for _, jt in tr if jt is not None]])
    return out


# ---------------------------------------------------------------------------------------------------
# step 3: decode and place again

def _emissions(m: Markers, eps: float, k: int):
    """Scaled evidence xs = x * (1 - 2 eps) and the likelihood of each observation under each state,
    (markers, offspring, K), an observation being wrong with chance eps. K = 2: from xs. K = 3 (F2):
    from the read counts under dosage 0, 1, 2 of the counted allele."""
    xs = (m.x * (1.0 - 2.0 * eps)).astype(np.float32)
    if k == 2:
        return xs, np.stack([(1.0 - xs) / 2.0, (1.0 + xs) / 2.0], axis=-1).astype(np.float32)
    ll = np.stack(geno_loglik(m.n - m.k, m.k, m.fit.get("het_dispersion", 0.0),
                              called=m.called if m.called is not None else bool(m.fit.get("gt_only", False))),
                  axis=-1)
    lik = np.exp(ll - ll.max(axis=-1, keepdims=True))
    return xs, ((1.0 - eps) * lik + eps).astype(np.float32)


def _track_lik(m, idx, ph, em, k):
    """Likelihood (loci, offspring, K) of a track's markers under each state, a locus counting once (the
    geometric mean of its markers), with each marker's own share of it in logs, and the locus positions."""
    n_loci = int(m.locus.max()) + 1
    first = np.r_[0, np.nonzero(np.diff(m.locus))[0] + 1]
    own = np.where(ph[:, None, None] == 0, em[idx], em[idx][:, :, ::-1]).astype(np.float64)
    share = 1.0 / np.bincount(m.locus[idx], minlength=n_loci)[m.locus[idx]]
    log_own = np.log(own) * share[:, None, None]
    log_lik = np.zeros((n_loci, len(m.samples), k))
    np.add.at(log_lik, m.locus[idx], log_own)
    return np.exp(log_lik), log_own, m.pos[first].astype(np.int64)


def _locus_pos(m):
    """Per marker, the position of its locus (of the first marker in it): segment boundaries lie between
    loci, never inside one."""
    first = np.r_[0, np.nonzero(np.diff(m.locus))[0] + 1]
    return m.pos[first].astype(np.int64)[m.locus]


def _apart(lpos, cuts):
    """Locus positions with the segments of a track moved far apart, so that decoding does not carry a
    state across a boundary."""
    return lpos + np.searchsorted(cuts, lpos, side="right") * _FAR if len(cuts) else lpos


def _uncross(m, ta, tb, em, r):
    """Undo exchanges between two tracks of unknown parents. Where the two parents' haplotypes are
    inherited by nearly the same offspring (or mirrored), a piece can run on along the other parent, and
    both tracks then change parent at that point: the same few offspring appear to switch in both. For
    every gap between loci the likelihood of joining each track's left part to the other's right part (in
    the better orientation) is compared with leaving them; the best exchange is made while it is LOD_MIN
    better. Each exchange raises the likelihood, so this ends. Segment boundaries are looked through
    here (both tracks are followed as if joined at their true distances): which stretch sits in which
    track is settled across them like anywhere else, and the boundaries move with their stretches.
    Tracks are [name, idx, phase, cuts, joints], changed in place."""
    while ta[1].size and tb[1].size:
        la, _, lpos = _track_lik(m, ta[1], ta[2], em, 2)
        lb, _, _ = _track_lik(m, tb[1], tb[2], em, 2)
        if lpos.size < 2:
            return
        head_a, tail_a = messages_batch(la, lpos, r)
        head_b, tail_b = messages_batch(lb, lpos, r)
        p = hmm.haldane_switch(np.diff(lpos), r)[:, None]

        def join(head, tail):
            same = (head[:-1].astype(np.float64) * tail[1:]).sum(axis=-1)
            other = (head[:-1].astype(np.float64) * tail[1:, :, ::-1]).sum(axis=-1)
            tiny = np.finfo(np.float64).tiny
            return (np.log10(np.maximum((1 - p) * same + p * other, tiny)).sum(axis=1),
                    np.log10(np.maximum((1 - p) * other + p * same, tiny)).sum(axis=1))

        # across a boundary of a track the phase of its two sides is unrelated: staying takes the better
        # orientation there, as exchanging does everywhere
        lp = _locus_pos(m)
        keep = 0.0
        for tr, head, tail in ((ta, head_a, tail_a), (tb, head_b, tail_b)):
            as_is, mirrored = join(head, tail)
            own = np.sort(lp[tr[1]])
            loose = np.zeros(lpos.size - 1, dtype=bool)
            for c in tr[3]:
                before = own[own < c]
                loose |= (lpos[:-1] >= (before[-1] if before.size else -1)) & (lpos[1:] <= c)
            keep = keep + np.where(loose, np.maximum(as_is, mirrored), as_is)
        ab, ba = join(head_a, tail_b), join(head_b, tail_a)
        gain = np.maximum(ab[0], ab[1]) + np.maximum(ba[0], ba[1]) - keep
        t = int(gain.argmax())
        if gain[t] < fc.LOD_MIN:
            return
        right_a, right_b = m.locus[ta[1]] > t, m.locus[tb[1]] > t
        flip_ab, flip_ba = int(ab[1][t] > ab[0][t]), int(ba[1][t] > ba[0][t])
        new_a = (np.r_[ta[1][~right_a], tb[1][right_b]], np.r_[ta[2][~right_a], tb[2][right_b] ^ flip_ab])
        new_b = (np.r_[tb[1][~right_b], ta[1][right_a]], np.r_[tb[2][~right_b], ta[2][right_a] ^ flip_ba])
        at = lpos[t]
        # boundaries stay with their stretches. Where either track had a boundary between its last locus
        # left of the exchange and its first locus right of it, the new neighbors are not joined either
        # (_rejoin tests them)
        edge = []
        for tr, right in ((ta, right_a), (tb, right_b)):
            last = lp[tr[1][~right]].max() if (~right).any() else -1
            first = lp[tr[1][right]].min() if right.any() else _FAR
            edge.append((last, first, bool(((tr[3] > last) & (tr[3] <= first)).any())))
        open_here = edge[0][2] or edge[1][2]
        cuts = tuple(np.unique(np.r_[left[3][left[3] <= e_left[0]], right[3][right[3] > e_right[1]],
                                     np.array([e_right[1]] if open_here and e_right[1] < _FAR and e_left[0] >= 0
                                              else [], dtype=np.int64)]).astype(np.int64)
                     for left, right, e_left, e_right in ((ta, tb, edge[0], edge[1]), (tb, ta, edge[1], edge[0])))
        joints = ([j for j in ta[4] if j[1] <= at] + [j for j in tb[4] if j[1] > at],
                  [j for j in tb[4] if j[1] <= at] + [j for j in ta[4] if j[1] > at])
        ta[1], ta[2], ta[3], ta[4] = new_a[0], new_a[1].astype(np.int8), cuts[0], joints[0]
        tb[1], tb[2], tb[3], tb[4] = new_b[0], new_b[1].astype(np.int8), cuts[1], joints[1]


def _open_wide_gaps(m, t, em, r, k):
    """Segment boundaries of track t, with one added at every gap between neighboring loci of the track that is
    wider than the reach of linkage (offspring x switch chance >= 1, as in _joints) and whose phase, as it
    stands, is not LOD_MIN better supported than its mirror image, or is LOD_MIN worse than no linkage (states
    before the gap from the loci on its left only, after it from those on its right only). _rejoin then
    decides the phase across such a gap from the offspring, however the bridge was first made: a piece grown
    across it may have been carried by markers that later left the track."""
    idx, ph, cuts = t[1], t[2], np.asarray(t[3], dtype=np.int64)
    if idx.size < 2:
        return cuts
    lik, _, lpos = _track_lik(m, idx, ph, em, k)
    own = np.unique(m.locus[idx])
    lp, lk = lpos[own], lik[own]
    seg = np.searchsorted(cuts, lp, side="right")
    p = hmm.haldane_switch(np.diff(lp), r)
    wide = (lk.shape[1] * p >= 1.0) & (seg[1:] == seg[:-1])
    if not wide.any():
        return cuts
    head, tail = messages_batch(lk, _apart(lp, cuts), r)
    prior = np.full(k, 0.5) if k == 2 else np.array([0.25, 0.5, 0.25])
    weak = []
    for g in np.nonzero(wide)[0]:
        right_post = tail[g + 1].astype(np.float64) * prior
        right_post /= right_post.sum(axis=1, keepdims=True)
        same, mirror = _join_lod(head[g].astype(np.float64), right_post, float(p[g]), k)
        if same - mirror < fc.LOD_MIN or same <= -fc.LOD_MIN:
            weak.append(lp[g + 1])
    return np.unique(np.r_[cuts, np.asarray(weak, dtype=np.int64)]).astype(np.int64)


def _tidy_cuts(m, idx, cuts):
    """Segment boundaries moved to the first locus of the track at or after them; a boundary with no locus of the
    track on one side, or a second one between the same two loci, is dropped (after markers have left)."""
    cuts = np.asarray(cuts, dtype=np.int64)
    if not cuts.size or not len(idx):
        return np.zeros(0, dtype=np.int64)
    lp = np.unique(_locus_pos(m)[idx])
    at = np.searchsorted(lp, cuts)
    return np.unique(lp[at[(at > 0) & (at < lp.size)]]).astype(np.int64)


def _common_lik(m, tracks, em, k):
    """What every track says at the loci that any of them has markers at: (likelihoods (loci, offspring, K) per track,
    ones where a track has no marker; locus positions; locus ids)."""
    own = np.unique(np.concatenate([m.locus[t[1]] for t in tracks]))
    liks = []
    for t in tracks:
        lik, _, lpos = _track_lik(m, t[1], t[2], em, k)
        liks.append(lik[own])
    return liks, lpos[own], own


def _reach(n, r):
    """Distance in bp over which n offspring are expected to have one crossover: the reach of linkage."""
    return -math.log1p(-2.0 / n) / (2.0 * r) if n > 2 else math.inf


def _sparse(loci, expected):
    """Whether a stretch with this many loci has too few to be a piece of sequence, where its chromosome's rate gives
    `expected`: fewer than chance leaves (SPARSE_P, Poisson) and less than SPARSE_DENSITY of them."""
    return loci < fc.SPARSE_DENSITY * expected and poisson.cdf(loci, expected) < fc.SPARSE_P


def _contig_like(m, idx, track, reach):
    """Whether markers idx, linked to nothing else on the chromosome, are a piece of sequence of their own rather than
    scattered misplaced markers: they span at least `reach`, the reach of linkage (the family is expected to have a
    crossover inside, so leaving them out would lose some), about as densely as the track has loci (_sparse)."""
    if not idx.size or not track.size:
        return False
    at = _locus_pos(m)
    span = float(at[idx].max() - at[idx].min())
    rate = np.unique(m.locus[track]).size / max(float(at[track].max() - at[track].min()), 1.0)
    return span >= reach and not _sparse(np.unique(m.locus[idx]).size, rate * span)


@dataclass
class _Order:
    """What the tracks say about the order of the reference (filled by _settle). barred: per marker, why it left the
    tracks for good, or "". places: the misplaced stretches, as in Markers.fit['misplaced']. walls: junctions
    of the reference that the family does not have, (last position before, first position after); no joint is made
    across one. apart: stretches that stay as segments of their own, as in Markers.fit['set_apart']. inbred: the
    offspring are recombinant inbred lines (_heterozygous)."""
    barred: np.ndarray
    places: list = field(default_factory=list)
    apart: list = field(default_factory=list)
    walls: list = field(default_factory=list)
    inbred: bool = False


def _settle(m, tracks, em, r, k, known, order):
    """Put right what the reference has in the wrong place (relocate.misplaced), all tracks together, in place. A
    stretch that is inherited like another place of the chromosome leaves the tracks whole, with reason 'misplaced'
    (order.places). One linked to no place of the chromosome, or that fits its place only the other way around, leaves
    with reason 'unlinked' when it is a few scattered markers or too short to hold a crossover (_contig_like); what lies
    beside it is then joined, and an offspring with a crossover in it still shows it. A longer one is a segment of its
    own (order.apart), with boundaries at both its ends: the crossovers inside it are real, those at its ends are not.
    Where the part up to a chromosome end is linked to nothing there is one junction at which many offspring switch: it
    is a boundary while the rest is settled, but in the end the calls there are made, for qc.shared_sites to report it
    by name (_close_ends). Everything else is joined by the usual test (_rejoin), and scattered markers left between
    two boundaries go (_drop_scattered)."""
    pair = [t[0] for t in tracks] == ["A", "B"]
    pos = m.pos.astype(np.int64)
    set_apart = []                                       # stretches already given boundaries, (first, last) position
    ends = []                                            # junctions with a part up to a chromosome end linked to nothing
    while True:
        for ti, t in enumerate(tracks):
            if t[1].size:
                other = tracks[1 - ti] if pair else None
                t[3] = _tidy_cuts(m, t[1], t[3])
                if not known:
                    t[3] = _open_wide_gaps(m, t, em, r, k)
                _rejoin(m, t, em, r, k, other, order.walls)
                if _drop_scattered(m, t, em, r, k, order):
                    _rejoin(m, t, em, r, k, other, order.walls)
        held = [t for t in tracks if t[1].size]
        if not held:
            return
        liks, lpos, own = _common_lik(m, held, em, k)
        if order.inbred:
            for lik, t in zip(liks, held):
                lik[_heterozygous(m, t, r)[own]] = 1.0
        n = liks[0].shape[1]
        changed = False
        for f in relocate.misplaced(liks, lpos, [np.asarray(t[3], dtype=np.int64) for t in held], r, not known, pair):
            a, b = f["first"], f["last"]
            inside = (m.locus >= own[a]) & (m.locus <= own[b])
            mine = np.sort(np.concatenate([t[1][inside[t[1]]] for t in held]))
            end = a == 0 or b == lpos.size - 1
            if f["kind"] != "place" and (f["kind"] == "none" and end or any(
                    _contig_like(m, t[1][inside[t[1]]], t[1], _reach(n, r)) for t in held)):
                x, y = int(lpos[a]), int(lpos[b])
                if any(2 * (min(y, v) - max(x, u)) > max(y - x, v - u) for u, v in set_apart):
                    continue                             # the same stretch again, give or take a locus at its ends
                set_apart.append((x, y))
                if not end or f["kind"] == "turned":
                    order.apart.append(dict(start=int(pos[mine[0]]), end=int(pos[mine[-1]]) + 1, markers=int(mine.size),
                                            kind=f["kind"], lod=round(float(f["lod"]), 1)))
                changed = True
                edges = [(lpos[g], lpos[g + 1]) for g in (a - 1, b) if 0 <= g < lpos.size - 1]
                for t in held:
                    t[3] = _tidy_cuts(m, t[1], np.r_[np.asarray(t[3], dtype=np.int64), [e[1] for e in edges]])
                if end and f["kind"] == "none":
                    ends += edges
                if not end:
                    order.walls += edges
                continue
            changed = True
            if f["kind"] == "place" and b > a:           # (one locus is a single bad marker: no stretch)
                lo, hi = f["home"]
                order.places.append(dict(start=int(pos[mine[0]]), end=int(pos[mine[-1]]) + 1,
                                         place_start=int(lpos[lo]), place_end=int(lpos[hi]) + 1,
                                         offspring_agree=int(f["agree"]), offspring=int(f["data"]),
                                         markers=int(mine.size),
                                         lod=round(float(f["lod"]), 1)))
            if f["kind"] == "place":
                order.barred[inside & (order.barred == "")] = "misplaced"
            else:
                order.barred[mine] = "unlinked"
            # a junction next to the stretch is gone with it
            order.walls = [w for w in order.walls if w[1] < lpos[a] or w[0] > lpos[b]]
            for t in held:
                stay = order.barred[t[1]] == ""
                t[1], t[2] = t[1][stay], t[2][stay]
                t[3] = _tidy_cuts(m, t[1], t[3])
        if not changed:
            for t in held:
                _close_ends(m, t, em, r, k, known, ends, order.walls)
            return


def _heterozygous(m, t, r):
    """Where each recombinant inbred line is still heterozygous along track t (loci, offspring), as the calls decode it.
    It holds both haplotypes there. Read as one of two states it would switch from marker to marker, and look like a
    line that does not belong at any place; it says nothing of where a stretch belongs."""
    from .call import decode_states                      # call imports this module
    lik, _, lpos = _track_lik(m, t[1], t[2], _emissions(m, fc.ERROR_PRIOR, 3)[1], 3)
    ll = np.log(lik)
    return np.stack([decode_states(ll[:, i], lpos, r, "ril") == 1 for i in range(ll.shape[1])], axis=1)


def _close_ends(m, t, em, r, k, known, ends, walls):
    """Take away the boundaries of track t at the junctions ends (position before, position after), in the better
    phase, where its gap is narrower than the reach of linkage: neighbors that near are linked unless the reference
    is wrong, so many offspring that switch there are a finding. Over a wider gap no linkage is nothing unusual."""
    at = _locus_pos(m)
    lik, _, lpos = _track_lik(m, t[1], t[2], em, k)
    tpos = np.unique(at[t[1]])
    for c in t[3]:
        left = int(tpos[np.searchsorted(tpos, c) - 1])
        if not any(left <= x and y <= c for x, y in ends) or any(left <= x and y <= c for x, y in walls) or \
                c - left >= _reach(m.x.shape[1], r):
            continue
        if not known:
            post = posterior_batch(lik, _apart(lpos, t[3]), r).astype(np.float64)
            same, mirror = _join_lod(post[np.searchsorted(lpos, left)], post[np.searchsorted(lpos, c)],
                                     float(hmm.haldane_switch(c - left, r)), k)
            if mirror > same:
                later = t[3][t[3] > c]
                sel = (at[t[1]] >= c) & (at[t[1]] < (later[0] if later.size else np.inf))
                t[2] = np.where(sel, 1 - t[2], t[2]).astype(np.int8)
                lik, _, _ = _track_lik(m, t[1], t[2], em, k)
        t[3] = t[3][t[3] != c]


def _rejoin(m, t, em, r, k, other=None, walls=()):
    """Make the joints that the finished stretches support. At every segment boundary of track t the
    offspring's states just before it (decoded from the left segment only) are compared with those just
    after it (from the right segment only); the best-supported joint (_supported) is made, the right
    segment being mirrored when that fits better, until none is left. With a second track of unknown
    parent (other), the two tracks running on as they are must also be LOD_MIN better than the two
    exchanging their right sides: else which parent continues is open (_uncross settles it if it can).
    walls: junctions that no joint may cross (_Order)."""
    while len(t[3]) and t[1].size:
        lik, _, lpos = _track_lik(m, t[1], t[2], em, k)
        post = posterior_batch(lik, _apart(lpos, t[3]), r).astype(np.float64)
        at = _locus_pos(m)
        post_o, tpos = None, np.sort(at[t[1]])
        if other is not None and other[1].size:
            lik_o, _, _ = _track_lik(m, other[1], other[2], em, k)
            post_o = posterior_batch(lik_o, _apart(lpos, other[3]), r).astype(np.float64)
        best, stale = None, []
        for c in t[3]:
            jr = int(np.searchsorted(lpos, c))
            before = tpos[tpos < c]
            if jr == 0 or jr >= lpos.size or before.size == 0 or not (tpos >= c).any():
                stale.append(c)                          # nothing left on one side: no boundary
                continue
            if any(before[-1] <= x and y <= c for x, y in walls):
                continue
            # the two ends of the stretch that the joint spans: the track's last locus before the boundary
            # and its first locus after it; both tracks are read at these two loci
            jl = int(np.searchsorted(lpos, before[-1]))
            p_x = float(hmm.haldane_switch(lpos[jr] - lpos[jl], r))
            same, mirror = _join_lod(post[jl], post[jr], p_x, k)
            lod, rivals = max(same, mirror), [min(same, mirror)]
            if post_o is not None:
                # or the stretches of the two tracks belong crosswise: this track's left side with the other
                # track's right side and the reverse, against both tracks running on as they are
                crosswise = max(_join_lod(post[jl], post_o[jr], p_x, k)) + \
                    max(_join_lod(post_o[jl], post[jr], p_x, k))
                rivals.append(crosswise - max(_join_lod(post_o[jl], post_o[jr], p_x, k)))
            if all(lod - x >= fc.LOD_MIN for x in rivals[1:]) and _supported(lod, rivals, True) and \
                    (best is None or lod > best[0]):
                best = (lod, c, mirror > same, int(lpos[jl]), int(lpos[jr]), lod - max(rivals))
        if stale:
            t[3] = t[3][~np.isin(t[3], stale)]
            continue
        if best is None:
            return
        lod, c, flip, left_pos, right_pos, margin = best
        if flip:
            later = t[3][t[3] > c]
            sel = (at[t[1]] >= c) & (at[t[1]] < (later[0] if later.size else np.inf))
            t[2] = np.where(sel, 1 - t[2], t[2]).astype(np.int8)
        t[3] = t[3][t[3] != c]
        t[4] = sorted(t[4] + [(left_pos, right_pos, lod, margin)])


def _drop_scattered(m, t, em, r, k, order):
    """Scattered markers do not part a track. A segment between two boundaries of track t that is no piece of sequence
    of its own (_contig_like), and that fits both its neighbors worse than no linkage, leaves with reason 'unlinked'.
    Returns whether one left."""
    gone = np.zeros(t[1].size, dtype=bool)
    at = _locus_pos(m)[t[1]]
    for a, b in zip(t[3][:-1], t[3][1:]):
        part = (at >= a) & (at < b)
        if not _contig_like(m, t[1][part], t[1], _reach(m.x.shape[1], r)) and \
                max(_side_lods(m, t, a, b, em, r, k)) < 0.0:
            gone |= part
    order.barred[t[1][gone]] = "unlinked"
    t[1], t[2] = t[1][~gone], t[2][~gone]
    t[3] = _tidy_cuts(m, t[1], t[3])
    return bool(gone.any())


def _side_lods(m, t, a, b, em, r, k):
    """LOD against no linkage, in the better phase, of the joints at the two ends (boundaries a and b) of a segment."""
    lik, _, lpos = _track_lik(m, t[1], t[2], em, k)
    post = posterior_batch(lik, _apart(lpos, t[3]), r).astype(np.float64)
    own = np.unique(np.searchsorted(lpos, _locus_pos(m)[t[1]]))
    out = []
    for c in (a, b):
        g = int(np.searchsorted(lpos[own], c))
        i, j = own[g - 1], own[g]
        out.append(max(_join_lod(post[i], post[j], float(hmm.haldane_switch(lpos[j] - lpos[i], r)), k)))
    return out


def _locus_posteriors(m, idx, ph, em, r, k, cuts=()):
    """State probabilities (loci, offspring, K) of every offspring at every locus for a track with markers
    idx in phases ph, decoded segment by segment (cuts): with all evidence, and with the evidence of the
    locus itself left out (the markers of a locus sit on the same reads, so a marker is judged by the
    other loci)."""
    lik, _, lpos = _track_lik(m, idx, ph, em, k)
    full = posterior_batch(lik, _apart(lpos, cuts), r).astype(np.float64)
    loo = full / lik
    loo /= loo.sum(axis=-1, keepdims=True)
    return full, loo


def _decoded(m, idx, ph, em, r, k, cuts=(), parts=None, rows=None):
    """State estimate v (markers, offspring) = P(state K-1) - P(state 0) of every offspring at every marker
    (or at the markers `rows` only), the evidence of its locus left out at the markers of the track (idx).
    parts: _locus_posteriors, if at hand."""
    if parts is None:
        lik, _, lpos = _track_lik(m, idx, ph, em, k)
        full = posterior_batch(lik, _apart(lpos, cuts), r).astype(np.float64)
    else:
        full, loo = parts
    rows = np.arange(m.pos.size) if rows is None else rows
    post = full[m.locus[rows]]
    own = np.isin(rows, idx)
    if own.any():
        at = m.locus[rows[own]]
        if parts is None:
            left_out = full[at] / lik[at]
            post[own] = left_out / left_out.sum(axis=-1, keepdims=True)
        else:
            post[own] = loo[at]
    return (post[..., k - 1] - post[..., 0]).astype(np.float32)


def _het_at(n, k, b, rho):
    """Log-likelihood (binomial coefficient left out) of k reads of the counted allele out of n in a
    heterozygote whose share of that allele is b per marker (rows), overdispersed by rho as in geno_loglik."""
    b = np.clip(b, fc.ERROR_PRIOR, 1.0 - fc.ERROR_PRIOR)[:, None]
    if rho > 0:
        tot = 1.0 / rho - 1.0
        return betaln(k + b * tot, n - k + (1.0 - b) * tot) - betaln(b * tot, (1.0 - b) * tot)
    return k * np.log(b) + (n - k) * np.log1p(-b)


def segregation_lod(m: Markers, idx: np.ndarray, ph: np.ndarray, post: np.ndarray, eps: float, cross: str) -> np.ndarray:
    """Per marker idx (phases ph): log10 of the likelihood of its read counts, summed over offspring, when
    every offspring has the genotype of its haplotype state (post: (len(idx), offspring, K) state
    probabilities with the marker's locus left out) over that when every offspring has the same genotype
    (the best of the three: all heterozygous, or all homozygous for one allele). Both with a share eps of wrong
    genotypes; heterozygotes show the counted allele at the marker's own share of it (fitted for each model
    from the reads it gives to heterozygotes) with the beta-binomial overdispersion of the markers, since in
    expression data one allele of a gene may be read more than the other in every offspring alike. Positive:
    the marker segregates with the track; negative: its reads fit one genotype for everyone (a collapsed
    duplicate, parents homozygous for different alleles)."""
    haploid = cross == "gametes"
    rho = float(m.fit.get("het_dispersion", 0.0))
    err = np.array([0.5, 0.0, 0.5]) if haploid else np.full(3, 1.0 / 3.0)
    tiny = np.finfo(np.float64).tiny
    out = np.zeros(len(idx))
    step = max(1, _SEG_CELLS // max(m.x.shape[1], 1))
    for lo in range(0, len(idx), step):
        sl = slice(lo, min(len(idx), lo + step))
        rows = idx[sl]
        called = m.called[rows] if m.called is not None else bool(m.fit.get("gt_only", False))
        n, kk = m.n[rows].astype(np.float64), m.k[rows].astype(np.float64)
        ll = np.stack(geno_loglik(n - kk, kk, rho, haploid, called), axis=-1)
        reads = ~np.broadcast_to(np.asarray(called, dtype=bool), n.shape)
        pst = post[sl].astype(np.float64)
        flip = (np.asarray(ph[sl]) == 1)[:, None]
        if pst.shape[-1] == 3:                    # f2: dosage of the state-1 haplotype; phase 1 mirrors it
            w = np.where(flip[..., None], pst[..., ::-1], pst)
        else:
            carrier = np.where(flip, pst[..., 0], pst[..., 1])
            w = np.zeros(carrier.shape + (3,))
            w[..., 0] = 1.0 - carrier
            w[..., _CARRIER_CLASS[cross]] += carrier

        def ll_of(wc, het_share):
            lc = ll.copy()
            if not haploid:
                lc[..., 1] = np.where(reads, _het_at(n, kk, het_share, rho), ll[..., 1])
            top = lc.max(axis=-1, keepdims=True)
            lik = np.exp(lc - top)
            return (np.log(np.maximum((lik * ((1.0 - eps) * wc + eps * err)).sum(axis=-1), tiny)) + top[..., 0]).sum(axis=1)

        def share(wh):
            return (wh * kk * reads).sum(axis=1) / np.maximum((wh * n * reads).sum(axis=1), 1e-12)

        eye = np.eye(3)
        seg = ll_of(w, share(w[..., 1]))
        single = [ll_of(np.broadcast_to(eye[c], w.shape), share(np.full(n.shape, float(c == 1))))
                  for c in ((0, 2) if haploid else (0, 1, 2))]
        out[sl] = (seg - np.max(single, axis=0)) / np.log(10.0)
    return out


@njit(cache=True)
def _run_ids(best, plain):
    """Run id per marker (rows, in position order): a new run starts where some offspring is plainly in another
    state than at its last plain marker before."""
    n_rows, n = best.shape
    last = np.full(n, -1, dtype=np.int64)
    out = np.zeros(n_rows, dtype=np.int64)
    run = 0
    for i in range(n_rows):
        brk = False
        for o in range(n):
            if plain[i, o]:
                if last[o] >= 0 and last[o] != best[i, o]:
                    brk = True
                last[o] = best[i, o]
        if brk:
            run += 1
        out[i] = run
    return out


def _runs(post: np.ndarray) -> np.ndarray:
    """Run id per marker (rows of post, in position order): a new run starts where some offspring is plainly
    (probability >= 1 - 2 ERROR_PRIOR) in another state than at its last plain marker before."""
    if post.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    return _run_ids(post.argmax(axis=-1).astype(np.int64), post.max(axis=-1) >= 1.0 - 2.0 * fc.ERROR_PRIOR)


def run_lod(m: Markers, idx: np.ndarray, ph: np.ndarray, run: np.ndarray, eps: float, cross: str) -> np.ndarray:
    """Per run of markers idx (run ids, consecutive markers of a track with no change of state in any
    offspring): does the run segregate? log10 of the likelihood of all its reads when each offspring has one
    haplotype state over the whole run (unknown, in the design's prior: 1:1, or 1:2:1 in an F2) and every
    marker the genotype that its phase gives that state, over that when every offspring has the same genotype
    at each marker. The states are not taken from decoding, so a stretch of sites that do not segregate
    cannot vouch for itself: there every offspring falls in the same state, and the prior's share of it is
    the price. Markers of one locus count once (geometric mean). Genotype error eps; heterozygotes at the
    marker's own allele share (from the offspring that show both alleles) with the markers' dispersion.
    Returns one LOD per run id (0 .. run.max())."""
    haploid = cross == "gametes"
    rho = float(m.fit.get("het_dispersion", 0.0))
    k_states = 3 if cross == "f2" else 2
    prior = np.array([0.25, 0.5, 0.25]) if k_states == 3 else np.array([0.5, 0.5])
    err = np.array([0.5, 0.0, 0.5]) if haploid else np.full(3, 1.0 / 3.0)
    called = m.called[idx] if m.called is not None else bool(m.fit.get("gt_only", False))
    n, kk = m.n[idx].astype(np.float64), m.k[idx].astype(np.float64)
    ll = np.stack(geno_loglik(n - kk, kk, rho, haploid, called), axis=-1)
    reads = ~np.broadcast_to(np.asarray(called, dtype=bool), n.shape)
    if not haploid:
        both = reads & (kk > 0) & (kk < n)
        b = np.where(both.any(axis=1), (kk * both).sum(axis=1) / np.maximum((n * both).sum(axis=1), 1.0), 0.5)
        ll[..., 1] = np.where(reads, _het_at(n, kk, b, rho), ll[..., 1])
    top = ll.max(axis=-1, keepdims=True)
    cls = np.log((1.0 - eps) * np.exp(ll - top) + eps * (np.exp(ll - top) @ err)[..., None]) + top   # (m, n, 3)
    # the genotype class of each state at each marker
    if k_states == 3:
        of_state = np.where((np.asarray(ph) == 1)[:, None], [2, 1, 0], [0, 1, 2])
    else:
        carrier = _CARRIER_CLASS[cross]
        of_state = np.where((np.asarray(ph) == 1)[:, None], [carrier, 0], [0, carrier])
    per_state = np.take_along_axis(cls, of_state[:, None, :], axis=2)                           # (m, n, K)
    same = np.max([cls[:, :, c].sum(axis=1) for c in ((0, 2) if haploid else (0, 1, 2))], axis=0)  # (m,)
    _, inv, cnt = np.unique(m.locus[idx], return_inverse=True, return_counts=True)
    w = 1.0 / cnt[np.ravel(inv)]
    n_runs = int(run.max()) + 1 if run.size else 0
    seg_s = np.zeros((n_runs, n.shape[1], k_states))
    np.add.at(seg_s, run, per_state * w[:, None, None])
    seg = (np.logaddexp.reduce(seg_s + np.log(prior), axis=2)).sum(axis=1)
    alone = np.bincount(run, weights=same * w, minlength=n_runs)
    return (seg - alone) / np.log(10.0)


def _segregates(m, idx, ph, post, eps, cross, vouched):
    """Which markers idx of a track (in position order) show that they segregate with it. A marker passes on its
    own when its reads favor segregating with the track's states over one genotype for every offspring at
    LOD_MIN (segregation_lod, states with its locus left out), and is out when they favor the latter at LOD_MIN.
    The markers in between (low depth) are pooled with the undecided markers of their run (consecutive markers
    without a change of state in any offspring, _runs) and pass when those segregate together, run_lod >=
    LOD_MIN; the run's markers that are out on their own reads are not pooled with them. A marker that the
    parents vouch for (vouched) stays whenever its pooled run does not favor one genotype for every offspring at
    LOD_MIN, so where the reads of the run are too few to reach that verdict (low depth, a poorly expressed
    gene) the parents' word stands. The verdict also needs a family large enough that all its offspring sharing
    one state is itself LOD_MIN unlikely under segregation (10 offspring: 2**-10 < 10**-LOD_MIN); a smaller
    family (down to a single plant) cannot refute what the parents say. Returns keep."""
    lod = segregation_lod(m, idx, ph, post, eps, cross)
    keep = lod >= fc.LOD_MIN
    open_ = np.nonzero(~keep & (lod > -fc.LOD_MIN))[0]
    if open_.size:
        run = _runs(post)[open_]
        run = np.unique(run, return_inverse=True)[1].ravel()
        joint = run_lod(m, idx[open_], ph[open_], run, eps, cross)[run]
        can_refute = m.x.shape[1] * np.log10(2.0) >= fc.LOD_MIN           # the largest state share is 1/2
        keep[open_] = (joint >= fc.LOD_MIN) | (vouched[open_] & ((joint > -fc.LOD_MIN) | ~can_refute))
    return keep


def _odd(m, idx, ph, post, cross, few):
    """Whether markers idx of a track show other allele shares than the offspring's haplotypes give (shares.odd_markers).
    post: states (markers, offspring, K) from the track beyond each marker. few: see _solve."""
    sure = post.max(axis=-1) >= 1.0 - fc.OUTSIDE_SHARE
    state = post.argmax(axis=-1)
    state = np.where((np.asarray(ph) == 1)[:, None], post.shape[-1] - 1 - state, state)
    copies = state if post.shape[-1] == 3 else state * _CARRIER_CLASS[cross]        # of the counted allele
    ref = (m.allele[idx] == 0)[:, None]
    n = m.n[idx]
    rho, rna = float(m.fit.get("het_dispersion", 0.0)), m.fit.get("technology") == "rna"
    odd, fit = shares.odd_markers(n, np.where(ref, n - m.k[idx], m.k[idx]),
                                  np.where(sure, np.where(ref, 2 - copies, copies), -1).astype(np.int8),
                                  m.kind[idx] if m.kind is not None else np.zeros(idx.size, dtype=np.int8),
                                  rho, rna, (m.fit["het_share"], m.fit["het_spread"]) if few and "het_share" in m.fit
                                  else None)
    if few or rna or rho == 0.0 and (cross == "gametes" or m.fit.get("gt_only", False)):
        fit = {}                                         # (known, or no heterozygotes, or calls instead of reads)
    elif fit["het_dispersion"] == rho:
        del fit["het_dispersion"]
    return odd >= 0.5, fit


def _joints(m, idx, ph, cuts, made, em, r, k):
    """Every joint of a finished track, with its support recounted from the track itself. A joint is a gap
    between two neighboring loci of the track, inside one segment, that is wider than the reach of
    linkage: the offspring are expected to hold at least one crossover in it (offspring x switch chance at
    the phasing rate >= 1), so that the phase across it is no longer carried by complete linkage but has to
    be supported by the offspring that do not recombine there, however the bridge was made. Gaps where
    separately grown pieces were joined (made: (left, right, ...) from _chain and _rejoin) are joints too.
    Per joint: (position of the last marker before, of the first marker after, LOD of the joint as made
    against no linkage, LOD against its mirror image), the states before the gap decoded from the loci of
    the segment on its left only and those after from the loci on its right only."""
    if idx.size < 2:
        return []
    lik, _, lpos = _track_lik(m, idx, ph, em, k)
    own = np.unique(m.locus[idx])
    lp, lk = lpos[own], lik[own]
    n = lk.shape[1]
    seg = np.searchsorted(np.asarray(cuts, dtype=np.int64), lp, side="right")
    gap = np.diff(lp)
    p = hmm.haldane_switch(gap, r)
    wide = (n * p >= 1.0) & (seg[1:] == seg[:-1])
    pos = m.pos.astype(np.int64)
    for left, right, *_ in made:
        g = int(np.searchsorted(lp, right, side="left")) - 1
        if 0 <= g < gap.size and seg[g] == seg[g + 1]:
            wide[g] = True
    if not wide.any():
        return []
    head, tail = messages_batch(lk, _apart(lp, cuts), r)
    prior = np.full(k, 0.5) if k == 2 else np.array([0.25, 0.5, 0.25])
    last = np.zeros(m.locus.max() + 1, dtype=np.int64)
    np.maximum.at(last, m.locus[idx], pos[idx])
    first = np.full(m.locus.max() + 1, np.iinfo(np.int64).max)
    np.minimum.at(first, m.locus[idx], pos[idx])
    out = []
    for g in np.nonzero(wide)[0]:
        right_post = tail[g + 1].astype(np.float64) * prior
        right_post /= right_post.sum(axis=1, keepdims=True)
        same, mirror = _join_lod(head[g].astype(np.float64), right_post, float(p[g]), k)
        out.append((int(last[own[g]]), int(first[own[g + 1]]), same, same - mirror))
    return out


def _place(xs, hard, v):
    """Per marker against the state estimate v: LOD of each phase against no linkage, the number of
    offspring in which evidence and state are both plain, and how many of those contradict phase 0."""
    pr = xs.astype(np.float64) * v
    both = hard * (np.abs(v) >= _PLAIN) * np.sign(v)
    return (np.log10(1.0 + pr).sum(axis=1), np.log10(1.0 - pr).sum(axis=1),
            np.count_nonzero(both, axis=1), np.count_nonzero(both < 0, axis=1))


def linkage_reach(m: Markers) -> dict:
    """How far the data are from putting two neighboring markers in phase. Returns 'lod': the median, over
    pairs of neighboring markers of different loci, of the LOD the pair would give if every offspring
    agreed (each offspring adds log10((1 + w) / (1 - w)), w the product of its two evidence values);
    'depth': mean reads per offspring and marker; 'offspring': the family size; 'offspring_needed': the
    family size at which the median pair reaches LOD_MIN at this depth (None when no pair shares any
    evidence); 'note': the same in a plain sentence for a log or an exit message."""
    n_m, n = m.x.shape
    out = {"lod": 0.0, "depth": float(m.n.mean()) if m.n.size else 0.0, "offspring": int(n), "offspring_needed": None}
    first = np.r_[0, np.nonzero(np.diff(m.locus))[0] + 1] if n_m else np.zeros(0, dtype=np.int64)
    if first.size >= 2:
        x = np.abs(m.x[first].astype(np.float64)) * (1.0 - 2.0 * fc.ERROR_PRIOR)
        w = np.minimum(x[:-1] * x[1:], 1.0 - 1e-9)
        out["lod"] = float(np.median(np.log10((1.0 + w) / (1.0 - w)).sum(axis=1)))
        if out["lod"] > 0:
            out["offspring_needed"] = int(math.ceil(n * fc.LOD_MIN / out["lod"]))
    need = out["offspring_needed"]
    out["note"] = (
        f"on {m.chrom} two neighboring markers share evidence worth LOD {out['lod']:.1f} at best (median), and "
        f"LOD {fc.LOD_MIN:g} is needed to tell which alleles travel together; the offspring have "
        f"{out['depth']:.1f} reads per marker on average. "
        + (f"At this depth at least about {need} offspring are needed before half of the neighboring pairs can be "
           f"put in phase (there are {n}). " if need and need > n else "")
        + "More reads per offspring help more than proportionally: an offspring says something about a pair of "
        "markers only when it has reads at both. Parental genotypes, where they exist (roles parent1, "
        "parent2), settle which parent (for inbred parents: which allele) each marker belongs to and make low "
        "depth per offspring usable.")
    return out


def _solve(m, use, cross, r, eps, n_iter, few=False):
    """Phase the markers `use` of a chromosome (steps 1 to 4 of the module docstring). eps: the error rate to start
    from. few: these are a few of the markers; the allele shares of sound ones are known from the others. Returns
    (tracks as [name, markers, phases, segment starts, joints], the reason per marker that is in none of them, the
    fitted error rate)."""
    n_m, n = m.x.shape
    k = 3 if cross == "f2" else 2
    known = bool(m.fit.get("phase_known", False))
    forced = np.isin(m.cls, ["p1", "p2"])
    free_u = m.cls == "u"
    vouched = np.asarray(m.vouched, dtype=bool) if m.vouched is not None else np.zeros(n_m, dtype=bool)
    bound = mismatch_bound(n, eps)
    xs, em = _emissions(m, eps, k)
    hard = np.where(np.abs(m.x) >= _PLAIN, np.sign(m.x), 0).astype(np.int8)

    # tracks: name, markers, phases, and which marker classes may join
    if known:
        idx = np.nonzero(use)[0]
        tracks = [["cross", idx, np.zeros(idx.size, dtype=np.int8), np.zeros(0, dtype=np.int64), []]]
    else:
        free = use.copy()
        all_idx = np.arange(n_m)
        if cross == "f1" and forced.any():
            tracks = []
            for name, tag in (("parent1", "p1"), ("parent2", "p2")):
                seeds = all_idx[(m.cls == tag) & use]
                if seeds.size == 0:
                    continue
                claim = all_idx[((m.cls == tag) | free_u) & use]
                got = _chain(m, _pieces(m, seeds, claim, free, free_u, xs, hard, em, r, bound, k), 1, em, r, k)
                if got:
                    tracks.append([name] + got[0])
                free = use.copy()                        # markers of pieces that were not kept are free again
                for t in tracks:
                    free[t[1]] = False
        else:
            seeds = all_idx[use]
            two = cross == "f1"
            got = _chain(m, _pieces(m, seeds, seeds, free, free_u, xs, hard, em, r, bound, k), 2 if two else 1, em, r,
                         k)
            got.sort(key=lambda g: -g[0].size)
            tracks = [[("AB"[i] if two else "cross")] + g for i, g in enumerate(got)]

    def eligible(name):
        if name == "parent1":
            return (m.cls == "p1") | free_u
        if name == "parent2":
            return (m.cls == "p2") | free_u
        return np.ones(n_m, dtype=bool)

    reason = np.full(n_m, "unlinked", dtype=object)
    for _ in range(max(1, int(n_iter))):
        if not tracks:
            break
        pair = [t[0] for t in tracks] == ["A", "B"]
        if not known:
            for t in tracks:
                t[3] = _open_wide_gaps(m, t, em, r, k)
        if pair:
            _uncross(m, tracks[0], tracks[1], em, r)
        for ti, t in enumerate(tracks):
            _rejoin(m, t, em, r, k, tracks[1 - ti] if pair else None)
        posts, stats, far = [], [], []
        for t in tracks:
            parts = _locus_posteriors(m, t[1], t[2], em, r, k, t[3])
            lik, _, lpos = _track_lik(m, t[1], t[2], em, k)
            far.append(shares.beyond(lik, _apart(lpos, t[3]), r, fc.OUTSIDE_SHARE / (4.0 * r * (k - 1))))
            stats.append(_place(xs, hard, _decoded(m, t[1], t[2], em, r, k, t[3], parts)))
            posts.append(parts[1].astype(np.float32))
            del parts
        mirrored = np.zeros(n_m, dtype=bool)
        if known:
            lp, lm, tot, miss = stats[0]
            best_ll, best_tot, best_miss = lp, tot, miss
            decided = np.ones(n_m, dtype=bool)
            pick = np.zeros(n_m, dtype=np.int64)
            # the parents give the phase; a marker whose mirror image fits LOD_MIN better contradicts it
            mirrored = lm - lp >= fc.LOD_MIN
        else:
            hyp = np.full((2 * len(tracks), n_m), -np.inf)
            for ti, t in enumerate(tracks):
                el = eligible(t[0])
                hyp[2 * ti, el], hyp[2 * ti + 1, el] = stats[ti][0][el], stats[ti][1][el]
            ranked = np.sort(hyp, axis=0)
            pick = hyp.argmax(axis=0)
            best_ll = ranked[-1]
            with np.errstate(invalid="ignore"):            # no eligible track at all: -inf - -inf
                decided = (best_ll - ranked[-2] >= fc.LOD_MIN) & np.isfinite(best_ll)
            tot = np.stack([s[2] for s in stats])[pick // 2, np.arange(n_m)]
            miss0 = np.stack([s[3] for s in stats])[pick // 2, np.arange(n_m)]
            best_tot, best_miss = tot, np.where(pick % 2 == 0, miss0, tot - miss0)
        within = best_miss <= bound[best_tot]
        fits = within & ~mirrored
        # a marker whose parent is open must show that it is linked to its track at all (see _extend)
        table = link_shown(bound)
        shown = ~free_u | table[best_tot, np.minimum(best_miss, table.shape[1] - 1)] | (best_ll >= fc.LOD_MIN)
        linked = use & decided & (best_ll >= 0)
        decided = decided & shown
        ok = use & decided & fits
        reason[:] = np.where(ok, "", np.where(~decided, "phase_ambiguous",
                                               np.where((best_ll <= -fc.LOD_MIN) & ~(within & mirrored), "unlinked",
                                                        "phase_mismatch")))
        # a marker in a track must show by its own reads that it segregates with the track (_segregates), its alleles in
        # the shares that the haplotypes give (_odd)
        refit = False
        for ti in range(len(tracks)):
            sel = np.nonzero(ok & (pick // 2 == ti))[0]
            if sel.size:
                keep = _segregates(m, sel, (pick[sel] % 2).astype(np.int8), posts[ti][m.locus[sel]], eps, cross,
                                   vouched[sel])
                ok[sel[~keep]] = False
                reason[sel[~keep]] = "segregation_not_shown"
                sel = sel[keep]
            if sel.size:
                odd, found = _odd(m, sel, (pick[sel] % 2).astype(np.int8), far[ti][m.locus[sel]], cross, few)
                ok[sel[odd]] = False
                reason[sel[odd]] = "allele_shares"
                m.fit.update(found)
                refit |= "het_dispersion" in found
        del posts, far
        tracks = [[t[0], np.nonzero(ok & (pick // 2 == ti))[0],
                   (pick[ok & (pick // 2 == ti)] % 2).astype(np.int8), t[3], t[4]] for ti, t in enumerate(tracks)]
        tracks = [t for t in tracks if t[1].size]
        # error rate from every marker that is linked to its track, whether or not it passes the bound; the
        # prior counts as the 1 / ERROR_PRIOR observations among which it expects one error
        eps = float((best_miss[linked].sum() + 1.0) / (best_tot[linked].sum() + 1.0 / fc.ERROR_PRIOR))
        bound = mismatch_bound(n, eps)
        if refit:
            rho = m.fit["het_dispersion"]
            m.fit["absent_depth"] = int(absent_depth(rho))
            m.x = evidence(m.k, m.n, rho, cross, False, m.called if m.called is not None else False)
            hard = np.where(np.abs(m.x) >= _PLAIN, np.sign(m.x), 0).astype(np.int8)
        xs, em = _emissions(m, eps, k)

    return tracks, reason, eps


def _settled(m, tracks, eps, cross, r, order):
    """The tracks of _solve after _settle. order: what left the tracks for good (_Order), added to."""
    if tracks:
        k = 3 if cross == "f2" else 2
        _settle(m, tracks, _emissions(m, eps, k)[1], r, k, bool(m.fit.get("phase_known", False)), order)
    return [t for t in tracks if t[1].size]


def _fill(m, tracks, use, reason, cross, r, eps, n_iter, order):
    """Phase what the tracks jump. Where a track has a gap wider than the reach of linkage that holds markers which
    passed the filters and entered no track (a piece of another chromosome, or of another part of this one, between
    two sides that are linked to each other), these markers are phased on their own. What comes out is a segment of
    its own in a track that has nothing there, joined to its sides or found misplaced by the usual tests."""
    k = 3 if cross == "f2" else 2
    n = m.x.shape[1]
    _, em = _emissions(m, eps, k)
    at = _locus_pos(m)
    reach = _reach(n, r)
    open_ = use & (order.barred == "") & np.isin(reason, ("phase_ambiguous", "phase_mismatch", "unlinked"))
    for t in tracks:
        open_[t[1]] = False
    gaps = []
    for t in tracks:
        lp = np.unique(at[t[1]])
        lp = np.r_[at[0] - 1, lp, at[-1] + 1]
        gaps += [(int(a), int(b)) for a, b in zip(lp[:-1], lp[1:]) if b - a > reach]
    done, added = np.zeros(at.size, dtype=bool), False
    for a, b in sorted(gaps, key=lambda g: g[0] - g[1]):
        inside = open_ & ~done & (at > a) & (at < b)
        if np.unique(m.locus[inside]).size < 3:
            continue
        done |= inside
        got, _, found_eps = _solve(m, inside, cross, r, eps, n_iter, few=True)
        got = _settled(m, got, found_eps, cross, r, order)
        for name, idx, ph, cuts, joints in sorted(got, key=lambda t: -t[1].size):
            lo, hi = at[idx].min(), at[idx].max()
            free = [t for t in tracks if (t[0] == name or t[0] in ("A", "B"))
                    and not ((at[t[1]] >= lo) & (at[t[1]] <= hi)).any()]
            if not free:
                continue
            t = free[0]
            if not _contig_like(m, idx, t[1], reach):
                continue                                 # scattered markers: they stay out
            by_pos = np.argsort(np.r_[t[1], idx], kind="stable")
            later = at[t[1]][at[t[1]] > hi]
            t[1], t[2] = np.r_[t[1], idx][by_pos], np.r_[t[2], ph][by_pos]
            t[3] = _tidy_cuts(m, t[1], np.unique(np.r_[np.asarray(t[3], dtype=np.int64), cuts, lo,
                                                      later.min() if later.size else lo]))
            t[4] = sorted(t[4] + joints)
            added = True
    if added:
        pair = [t[0] for t in tracks] == ["A", "B"]
        for ti, t in enumerate(tracks):
            _rejoin(m, t, em, r, k, tracks[1 - ti] if pair else None, order.walls)
        _settle(m, tracks, em, r, k, False, order)
        tracks = [t for t in tracks if t[1].size]
    return tracks


def _merged(places):
    """Misplaced stretches that overlap (the rest of one, found in a later round) as one, with the place, LOD and
    offspring of the best supported of them."""
    out = []
    for x in sorted(places, key=lambda x: x["start"]):
        if out and x["start"] < out[-1]["end"]:
            best = max(out[-1], x, key=lambda y: y["lod"])
            out[-1] = dict(best, start=out[-1]["start"], end=max(out[-1]["end"], x["end"]))
        else:
            out.append(x)
    return out


def _gone(m, tracks, use):
    """Stretches of markers that left the tracks together, or never entered them, because they do not fit the
    haplotypes around them (kind 'unlinked') or because the offspring do not tell their phase or parent (kind
    'phase_ambiguous'): dicts start, end, markers, kind. Single bad markers are no stretch: between two loci of the
    tracks lie more such loci in a row than their share of all loci gives anywhere on the chromosome with chance
    SPARSE_P, over more than SHORT_TRACT_BP, about as densely as the tracks have loci (_sparse)."""
    at = _locus_pos(m)
    held = np.zeros(at.size, dtype=bool)
    for t in tracks:
        held[t[1]] = True
    out_ = use & ~held & np.isin(m.reason, ("unlinked", "phase_mismatch", "phase_ambiguous"))
    inside = np.unique(at[held])
    loci = np.setdiff1d(at[out_], inside)
    if not loci.size or inside.size < 2:
        return []
    share = loci.size / (loci.size + inside.size)
    rate = inside.size / float(inside[-1] - inside[0])
    run = np.searchsorted(inside, loci)
    found = []
    for k in np.unique(run):
        own = loci[run == k]
        span = float(own[-1] - own[0])
        if span <= fc.SHORT_TRACT_BP or (loci.size + inside.size) * share ** own.size >= fc.SPARSE_P \
                or _sparse(own.size, rate * span):
            continue
        mine = np.nonzero(out_ & (at >= own[0]) & (at <= own[-1]))[0]
        unlike = np.any(m.reason[mine] != "phase_ambiguous")
        found.append(dict(start=int(m.pos[mine[0]]), end=int(m.pos[mine[-1]]) + 1, markers=int(mine.size),
                          kind="unlinked" if unlike else "phase_ambiguous"))
    return found


def _is_apart(m, tracks, f):
    """Whether stretch f of _Order.apart is a segment of a finished track: the track has markers in it, and a boundary
    between these and its markers beside the stretch."""
    for t in tracks:
        lp = m.pos[t[1]].astype(np.int64)
        seg = np.searchsorted(np.asarray(t[3], dtype=np.int64), _locus_pos(m)[t[1]], side="right")
        inside = (lp >= f["start"]) & (lp < f["end"])
        if inside.any() and not set(seg[inside]) & set(seg[~inside]):
            return True
    return False


def copy_lod(n):
    """The evidence (_same_crossovers) at which two of n offspring are one individual: one pair of sibs among all n (n - 1)
    / 2 is that much alike with chance DUPLICATE_LIST_P."""
    return np.log10(max(n * (n - 1) / 2.0, 1.0) / fc.DUPLICATE_LIST_P)


def _own_switch(x, u, v, s0):
    """Where offspring x (sure states, -1 where unsure) leaves state s0 between loci u and v, at which the pair it is
    compared with switches together (x is s0 at u and something else at v): the last locus at which it is surely
    still s0 and the first at which it surely is not."""
    t = u + 1 + int(np.argmax((x[u + 1:v + 1] >= 0) & (x[u + 1:v + 1] != s0)))
    return u + int(np.nonzero(x[u:t] == s0)[0][-1]), t


def _same_crossovers(m, tracks, pairs, r, cross):
    """For each pair of offspring (names): the evidence of the tracks that the two are one individual, log10 of one over
    the chance that a sib has the same haplotypes, or None where the two differ. A state counts where it is 10**LOD_MIN
    times as likely as all others. The two differ where they are in different states over more than SHORT_TRACT_BP (the
    same crossover is placed by different reads), and where they switch together but each one's own sure loci place
    its crossover apart from the other's (the two stretches in which each can lie do not overlap). With r crossovers
    per bp and offspring on the track, a sib has the same state at the first locus where both are sure, none where the
    two have none (exp(-r x distance)), and one between the same two loci as the two have one: r x distance, or the
    share of the other offspring that switch there where that is larger (a hotspot), each counted with the part of its
    own stretch that lies there."""
    k = 3 if cross == "f2" else 2
    sure = 1.0 - 10.0 ** -fc.LOD_MIN
    _, em = _emissions(m, fc.ERROR_PRIOR, k)
    lod, differ = np.zeros(len(pairs)), np.zeros(len(pairs), dtype=bool)
    col = {x: i for i, x in enumerate(m.samples)}
    others = max(len(m.samples) - 2, 1)
    for t in tracks:
        if not t[1].size:
            continue
        lik, _, lpos = _track_lik(m, t[1], t[2], em, k)
        post = posterior_batch(lik, _apart(lpos, t[3]), r)
        state = np.where(post.max(axis=-1) >= sure, post.argmax(axis=-1), -1)          # (loci, offspring)
        seg = np.searchsorted(np.asarray(t[3], dtype=np.int64), lpos, side="right")

        def steps(x):                                    # sure loci next to each other: first, second, switch between
            at = np.nonzero(x >= 0)[0]
            i, j = at[:-1], at[1:]
            one = seg[i] == seg[j]
            return i[one], j[one], (x[i] != x[j])[one]
        own = [steps(x) for x in state.T]
        rate = (1.0 + sum(s.sum() for *_, s in own)) / (
            state.shape[1] * max(float(lpos[-1] - lpos[0]), 1.0))
        lo = np.concatenate([lpos[i[s]] for i, _, s in own]).astype(np.float64)       # every offspring's switches
        hi = np.concatenate([lpos[j[s]] for _, j, s in own]).astype(np.float64)
        who = np.repeat(np.arange(len(own)), [int(s.sum()) for *_, s in own])
        start = np.log10(1.0 / np.sum(np.array([0.5, 0.5] if k == 2 else [0.25, 0.5, 0.25]) ** 2))
        for p, (a, b) in enumerate(pairs):
            x, y = state[:, col[a]], state[:, col[b]]
            both = (x >= 0) & (y >= 0)
            edge = np.nonzero(np.diff(np.r_[False, (x != y)[both], False].astype(np.int8)))[0].reshape(-1, 2)
            at = lpos[both]
            differ[p] |= any(at[v - 1] - at[u] > fc.SHORT_TRACT_BP for u, v in edge)
            z = np.where(both & (x == y), x, -1)
            i, j, switch = steps(z)
            if not both.any():
                continue
            mine = (who != col[a]) & (who != col[b])
            chance = []
            for u, v in zip(i[switch], j[switch]):
                sx, tx = _own_switch(x, u, v, z[u])
                sy, ty = _own_switch(y, u, v, z[u])
                differ[p] |= tx <= sy or ty <= sx
                over = np.clip(np.minimum(hi[mine], lpos[v]) - np.maximum(lo[mine], lpos[u]), 0.0, None)
                there = float((over / np.maximum(hi[mine] - lo[mine], 1.0)).sum()) / others
                chance.append(max(rate * float(lpos[v] - lpos[u]), there))
            wide = (lpos[j] - lpos[i])[~switch].astype(np.float64)
            lod[p] += start + rate * wide.sum() / np.log(10.0) - np.log10(np.minimum(chance, 1.0)).sum()
    return [None if d else float(x) for x, d in zip(lod, differ)]


def phase_chrom(m: Markers, cross: str, n_iter: int = 3, copies: list | None = None,
                once: dict | None = None) -> list[Track]:
    """Tracks of one chromosome with the phase of their markers.

    Markers that end in no track get a reason in m.reason, counted in m.dropped:
      phase_ambiguous  no phase (or, parents unknown, no parent) is LOD_MIN better than the alternatives, or
                       a marker of unknown parent does not show linkage to its track (its plain offspring
                       could agree that well by chance, link_shown, and its LOD against no linkage is
                       below LOD_MIN)
      phase_mismatch   contradicts the decoded haplotypes in more offspring than the error rate allows
      unlinked         as phase_mismatch, and fits no track better than chance: another locus's pattern; or
                       among a few scattered markers that are linked to no place of the chromosome (_settle)
      misplaced        in a stretch that the offspring inherit like another place of the chromosome (_settle);
                       m.fit['misplaced'] lists these stretches: start, end, markers, place_start, place_end
                       (where it can belong: no place outside fits less than LOD_MIN worse than the best),
                       offspring_agree of offspring (those with data in it), lod
      segregation_not_shown  neither its reads, given the decoded states, nor those of its run as a whole
                       favor segregating over one genotype for every offspring at LOD_MIN; a marker the
                       parents vouch for (Markers.vouched) only when its run favors one genotype for every
                       offspring at LOD_MIN, or its own reads do (_segregates)
      allele_shares    its reads do not show the alleles in the shares that the offspring's genotypes give, as at sites in
                       several copies of which one carries the variant, or where a parent was taken to carry an allele
                       that it does not have (shares.odd_markers)
    With the phase given by the parents (or a backcross), a marker whose mirror image fits the decoded
    haplotypes LOD_MIN better than the phase given is phase_mismatch; one with fewer clear observations is
    kept in the phase given.
    No stretch leaves the tracks without a trace: m.fit['left_out'] lists those that went as 'unlinked' or
    'phase_mismatch' (_gone), m.fit['set_apart'] those that stay as a segment of their own, whose ends are no
    crossovers (start, end, markers, kind 'turned': fits its place the other way around, or 'none': linked to
    nothing on the chromosome, lod).
    copies: pairs of samples that can be one individual (markers.copies): m.fit['same_crossovers'] gets every pair with
    the evidence of this chromosome that the two are one, None where they differ (_same_crossovers). Whether they are is
    decided over the whole genome by the caller (copy_lod), which then phases again with
    once: {sample: the one it is a copy of}; the first is left out of the linkage and counts as one offspring with the
    second (m.fit['counted_once']), and an exit for a family too small names the two.
    m.fit['phase_error'] is the fitted share of plain observations that contradict the decoded haplotypes
    (genotype error as the phasing sees it; it starts from ERROR_PRIOR, which weighs as 1 / ERROR_PRIOR
    observations).
    A track can come in several segments (Track.segment): where no joint between two stretches has
    significant support, as across a stretch without markers that is long in crossovers, the stretches
    are phased separately and not joined. Every joint is in Track.joints with its support (see Track).
    Exits when the family is too small: fewer than min_family_size offspring to tell two unknown parents
    apart, or fewer than MIN_PHASE_OFFSPRING to link two markers at all.
    When no track can be built from the data of a chromosome (too few reads per offspring for the family
    size), the list is empty and m.fit['phase_note'] says in plain words what is missing and what family
    size or depth would do (linkage_reach); the caller decides whether that ends the run.
    """
    n_m, n = m.x.shape
    m.fit["phase_error"] = fc.ERROR_PRIOR
    m.fit.pop("phase_note", None)
    if n_m == 0:
        return []
    told = ""
    once = {a: b for a, b in (once or {}).items() if a in m.samples and b in m.samples}
    if once:
        m.fit["counted_once"] = once
        told = (f" ({n} samples, but " + ", and ".join(f"{a} has the same genotypes and crossovers as {b}"
                                                       for a, b in sorted(once.items()))
                + (": one individual sequenced twice, counted once)" if len(once) == 1 else
                   ": each such pair is one individual sequenced twice, counted once)"))
        m = subset(m, [x for x in m.samples if x not in once])
        n = len(m.samples)
    m.reason[np.isin(m.reason, _REASONS)] = ""               # a second call starts afresh
    k = 3 if cross == "f2" else 2
    known = bool(m.fit.get("phase_known", False))
    forced = np.isin(m.cls, ["p1", "p2"])
    free_u = m.cls == "u"
    if not known and n < fc.MIN_PHASE_OFFSPRING:
        raise SystemExit(f"xocall family: {n} offspring{told} are too few to find the phase of the markers on "
                         f"{m.chrom}: which alleles travel together is read from the offspring that inherit "
                         f"them together, and at least {fc.MIN_PHASE_OFFSPRING} are needed for significant "
                         "linkage between two markers. Add offspring, or give inbred parents so that phase "
                         "is known.")
    use = m.reason == ""
    pos = m.pos.astype(np.int64)
    r = fc.MORGANS_PER_CHROM / max(int(pos[-1] - pos[0]) + 1, 1)
    pairs = [p for p in copies or [] if set(p) <= set(m.samples)]
    solved = None
    if pairs:
        solved = _solve(m, use, cross, r, fc.ERROR_PRIOR, n_iter)
        same = _same_crossovers(m, solved[0], pairs, r, cross)
        m.fit["same_crossovers"] = [(*p, x) for p, x in zip(pairs, same)]
    need = min_family_size(fc.ERROR_PRIOR)
    if free_u.any() and n < need:
        if not forced.any():
            raise SystemExit(
                f"xocall family: {n} offspring{told} are too few to tell the two parents apart without parental "
                f"genotypes: at least {need} are needed, so that at any one point of a chromosome the two "
                f"parents' inheritance patterns look alike by chance in fewer than {fc.VECTOR_COLLISION_P:.0%} "
                "of cases. Add a parent to the samples "
                "(role parent1 or parent2) or more offspring.")
        m.reason[free_u] = "phase_ambiguous"
        use, solved = m.reason == "", None
    order = _Order(np.full(n_m, "", dtype=object), inbred=cross == "ril")
    tracks, reason, eps = solved or _solve(m, use, cross, r, fc.ERROR_PRIOR, n_iter)
    tracks = _settled(m, tracks, eps, cross, r, order)
    if tracks and not known:
        tracks = _fill(m, tracks, use, reason, cross, r, eps, n_iter, order)
    held = np.zeros(n_m, dtype=bool)
    for t in tracks:
        held[t[1]] = True
    out_for = (order.barred != "") & ~held
    reason[out_for] = order.barred[out_for]
    reason[held] = ""
    m.reason[use] = reason[use]
    for why in _REASONS:
        m.dropped[why] = int((m.reason == why).sum())
    m.fit["phase_error"] = eps
    m.fit["misplaced"] = _merged(order.places)
    m.fit["set_apart"] = [f for f in order.apart if _is_apart(m, tracks, f)]
    m.fit["left_out"] = _gone(m, tracks, use)
    if not tracks:
        m.fit["phase_note"] = "no haplotypes could be built: " + linkage_reach(m)["note"]
    _, em = _emissions(m, eps, k)
    if tracks and tracks[0][0] in ("A", "B"):                # A is the group with more markers
        tracks.sort(key=lambda t: -t[1].size)
        tracks = [["AB"[i]] + t[1:] for i, t in enumerate(tracks)]
    out = []
    at = _locus_pos(m)
    for name, idx, ph, cuts, joints in tracks:
        made = [j for j in joints if idx.size and pos[idx[0]] <= j[0] and j[1] <= pos[idx[-1]]]
        cuts = np.asarray(cuts, dtype=np.int64)
        while True:
            # a joint LOD_MIN worse than no linkage is none: the two sides are separate linkage groups
            got = _joints(m, idx, ph, cuts, made, em, r, k)
            worse = [j for j in got if j[2] <= -fc.LOD_MIN]
            if not worse:
                break
            cuts = np.unique(np.r_[cuts, [at[idx[np.searchsorted(pos[idx], j[1])]] for j in worse]]).astype(np.int64)
        seg = np.searchsorted(cuts, at[idx], side="right")
        seg = np.unique(seg, return_inverse=True)[1].astype(np.int64)        # 0, 1, ... without holes
        out.append(Track(m.chrom, name, idx.astype(np.int64), ph, seg, got))
    return out


# ---------------------------------------------------------------------------------------------------
# which parent is which

def _carriage(rel: Obs, cols: list, pos, allele, depth_absent: int):
    """Per marker: in how many of the given samples the marker's counted allele was seen, and in how many
    it could be judged (seen, or absent at a depth that would have shown it)."""
    row = np.searchsorted(rel.pos, pos)
    hit = (row < rel.pos.size) & (rel.pos[np.minimum(row, max(rel.pos.size - 1, 0))] == pos)
    row = np.where(hit, row, 0)
    ad_ref = (rel.ad_ref.toarray() if sparse.issparse(rel.ad_ref) else rel.ad_ref)[row][:, cols]
    ad_alt = (rel.ad_alt.toarray() if sparse.issparse(rel.ad_alt) else rel.ad_alt)[row][:, cols]
    k = np.where(allele[:, None] == 1, ad_alt, ad_ref)
    n = ad_ref + ad_alt
    if rel.gt_only:
        seen, absent = k > 0, (k == 0) & (n > 0)
    else:
        seen = (k >= fc.PRESENT_MIN_READS) & (k >= fc.PRESENT_MIN_FRACTION * n)
        absent = (k == 0) & (n >= depth_absent)
    seen, absent = seen & hit[:, None], absent & hit[:, None]
    return seen.sum(axis=1).astype(np.float64), (seen | absent).sum(axis=1).astype(np.float64)


def _relative_side(mk: Markers, rel: Obs, cols: dict, idx_a: np.ndarray, idx_b: np.ndarray) -> int:
    """+1 when the markers idx_a are parent 1's and idx_b parent 2's, -1 the other way round, 0 when the
    relatives do not say (see assign_parents_segments for the test)."""
    idx = np.concatenate([idx_a, idx_b])
    is_a = np.r_[np.ones(idx_a.size, dtype=bool), np.zeros(idx_b.size, dtype=bool)]
    order = np.argsort(idx, kind="stable")
    idx, is_a = idx[order], is_a[order]
    n_blocks = fc.JACKKNIFE_BLOCKS
    if idx.size < n_blocks or idx_a.size == 0 or idx_b.size == 0:
        return 0
    block = (np.arange(idx.size) * n_blocks) // idx.size
    theta, loo = 0.0, np.zeros(n_blocks)
    for which, sign in (("relative1", 1.0), ("relative2", -1.0)):
        if not cols[which]:
            continue
        seen, typed = _carriage(rel, cols[which], mk.pos[idx], mk.allele[idx], int(mk.fit.get("absent_depth", 1)))
        sums = [np.bincount(block, weights=w * sel, minlength=n_blocks)
                for sel in (is_a, ~is_a) for w in (seen, typed)]          # seen A, typed A, seen B, typed B
        tot = [x.sum() for x in sums]
        rest = [t - x for t, x in zip(tot, sums)]
        if min(tot[1], tot[3]) == 0 or min(rest[1].min(), rest[3].min()) <= 0:
            return 0
        theta += sign * (tot[0] / tot[1] - tot[2] / tot[3])
        loo += sign * (rest[0] / rest[1] - rest[2] / rest[3])
    se = math.sqrt((n_blocks - 1) / n_blocks * float(((loo - loo.mean()) ** 2).sum()))
    if se == 0.0 or 2 * student_t.sf(abs(theta) / se, n_blocks - 1) >= fc.ASSIGN_P:
        return 0
    return 1 if theta > 0 else -1


def assign_parents_segments(tracks: dict[str, list[Track]], m: dict[str, Markers], relatives: dict[str, Obs],
                            roles: dict) -> dict[tuple[str, str, int], str]:
    """Name the parent of every separately phased segment of the tracks 'A' and 'B', where a relative allows it.

    tracks, m   per chromosome, from phase_chrom and classify
    relatives   per chromosome, an Obs whose samples have the role 'relative1' or 'relative2' in roles
    Returns {(chrom, 'A' | 'B', segment): 'parent1' | 'parent2' | 'unresolved'}.

    A relative of parent 1 carries the alleles private to parent 1's haplotypes more often than those
    private to parent 2's, whatever their frequency in the population. For one segment, the share of its
    private alleles seen in the relative is compared with that of the other track's markers over the same
    stretch of the chromosome (they are the other parent's there; for a relative of parent 2 the sign is
    opposite): difference of the two shares, standard error from a block jackknife over JACKKNIFE_BLOCKS
    stretches of the segment, t test; the segment is named when p < ASSIGN_P. Segments are tested one by
    one because which parent a track follows is not known across a boundary between segments.
    """
    out = {}
    for chrom, tl in tracks.items():
        groups = {t.name: t for t in tl if t.name in ("A", "B")}
        for g, t in groups.items():
            for seg in np.unique(t.segment).tolist():
                out[(chrom, g, int(seg))] = "unresolved"
        rel = relatives.get(chrom)
        if len(groups) < 2 or rel is None or rel.pos.size == 0:
            continue
        mk = m[chrom]
        cols = {w: [i for i, x in enumerate(rel.samples) if roles.get(x) == w] for w in ("relative1", "relative2")}
        if not (cols["relative1"] or cols["relative2"]):
            continue
        for g, other in (("A", "B"), ("B", "A")):
            t, o = groups[g], groups[other]
            segs = np.unique(t.segment)
            starts = np.array([mk.pos[t.idx[t.segment == seg]].min() for seg in segs])
            for j, seg in enumerate(segs.tolist()):
                lo = -np.inf if j == 0 else starts[j]
                hi = np.inf if j == segs.size - 1 else starts[j + 1]
                across = o.idx[(mk.pos[o.idx] >= lo) & (mk.pos[o.idx] < hi)]
                side = _relative_side(mk, rel, cols, t.idx[t.segment == seg], across)
                if side:
                    out[(chrom, g, int(seg))] = "parent1" if side > 0 else "parent2"
    return out


def assign_parents(tracks: dict[str, list[Track]], m: dict[str, Markers], relatives: dict[str, Obs],
                   roles: dict) -> dict[tuple[str, str], str]:
    """Name the two parent groups 'A' and 'B' of each chromosome, where a relative allows it.

    Returns {(chrom, 'A' | 'B'): 'parent1' | 'parent2' | 'unresolved'} for every A/B track: the name that
    all segments of the track share (assign_parents_segments), with the other track's segments all named
    the other parent; 'unresolved' otherwise. A track in one segment is tested over the whole chromosome.
    """
    by_segment = assign_parents_segments(tracks, m, relatives, roles)
    out = {}
    for chrom, tl in tracks.items():
        names = {g: {v for (c, x, _), v in by_segment.items() if c == chrom and x == g}
                 for g in ("A", "B") if any(t.name == g for t in tl)}
        for g in names:
            out[(chrom, g)] = "unresolved"
        if len(names) == 2 and all(len(v) == 1 for v in names.values()):
            a, b = next(iter(names["A"])), next(iter(names["B"]))
            if {a, b} == {"parent1", "parent2"}:
                out[(chrom, "A")], out[(chrom, "B")] = a, b
    return out
