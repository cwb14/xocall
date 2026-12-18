"""Molecules read twice: reads that show the same molecule as another read.

Nanopore sequencing may read both strands of a molecule one after the other, as two reads, and PCR copies molecules.
Such reads begin and end at the same places of the reference, give or take the bases lost at read ends, and carry the
same haplotypes: taken for two meioses, a crossover would count twice. Independent molecules may share both ends by
chance, the more often the deeper the pool and the more alike its read lengths.

The distance of two reads is the larger of the distances between their starts and between their ends, both taken at the
ends of the whole molecule (clipped bases included). Independent molecules start anywhere, whatever their lengths: the
pairs of reads of like length whose starts lie COPY_REACH_BP to COPY_RING_BP apart tell how many pairs to expect at each
shorter distance (_weights), and what exceeds that number is molecules read twice (fit). A pair is taken for one
molecule when at its distance a second copy is more likely than an independent read, at the density of reads around it
(second_copies); of each such group the read with the fewest expected sequencing errors stays. Pairs on the same strand
and on opposite strands are judged apart, since a library often has copies of one kind alone. Positions are 0-based."""
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.stats import chi2

from . import _constants as K

SHELLS = K.COPY_REACH_BP.bit_length()             # shells of distance: 0, 1, 2-3, 4-7, ... below COPY_REACH_BP
_HIGH = np.r_[0, (2 << np.arange(SHELLS - 1)) - 1]                       # the largest distance of each


def _weights() -> np.ndarray:
    """Pairs of independent reads expected in each shell (columns) for one pair whose starts lie COPY_REACH_BP to
    COPY_RING_BP apart and whose lengths differ by x (rows): with starts at distance v, both ends are within D when
    -D <= v <= D and -D <= v + x <= D, which 2 D + 1 - x starts fulfil, out of twice the starts in the ring."""
    x = np.arange(2 * K.COPY_REACH_BP)[:, None]
    within = np.maximum(2 * _HIGH + 1 - x, 0)
    return np.diff(within, axis=1, prepend=0) / (2.0 * (K.COPY_RING_BP - K.COPY_REACH_BP))


@njit(cache=True)
def _near(s, e, rev, reach, ring, n_shells):
    """Reads sorted by start: the pairs nearer than reach (first read, second read, kind), per read the other reads in
    the ring of like length, and the number of such pairs by difference in length. Kind: the shell of the distance, plus
    n_shells on opposite strands."""
    n = s.size
    around, diff = np.zeros(n, np.int64), np.zeros(2 * reach, np.int64)
    out = []
    for i in range(n):
        j = i + 1
        while j < n and s[j] - s[i] < ring:
            v, w = s[j] - s[i], abs(e[j] - e[i])
            if v >= reach:
                x = abs((e[j] - s[j]) - (e[i] - s[i]))
                if x < 2 * reach:
                    diff[x] += 1
                    around[i] += 1
                    around[j] += 1
            elif w < reach:
                d, b = max(v, w), 0
                while d >> b:
                    b += 1
                out.append((i, j, b + (n_shells if rev[i] != rev[j] else 0)))
            j += 1
    pairs = np.empty((len(out), 3), np.int64)
    for k in range(len(out)):
        pairs[k, 0], pairs[k, 1], pairs[k, 2] = out[k]
    return pairs, around, diff


class Near(NamedTuple):
    """The near pairs of one sequence's reads (near)."""
    pairs: np.ndarray           # (read, read, kind) of every pair nearer than COPY_REACH_BP
    around: np.ndarray          # per read, the other reads of like length in the ring
    diff: np.ndarray            # number of pairs in the ring by difference in length


def near(start, end, reverse) -> Near:
    """The near pairs of one sequence's reads, from the starts and ends of their molecules and their strands."""
    s, e = np.asarray(start, dtype=np.int64), np.asarray(end, dtype=np.int64)
    o = np.argsort(s, kind="stable")
    pairs, around, diff = _near(s[o], e[o], np.asarray(reverse, dtype=bool)[o], K.COPY_REACH_BP, K.COPY_RING_BP, SHELLS)
    back = np.empty_like(around)
    back[o] = around
    pairs[:, :2] = o[pairs[:, :2]]
    return Near(pairs, back, diff)


class Fit(NamedTuple):
    """How the reads of a sample pair up (fit)."""
    copies: np.ndarray          # per kind, second copies per read: what certainly exceeds chance
    chance: np.ndarray          # per kind, independent reads per read
    around: float               # reads of like length in the ring per read


def fit(parts: list) -> Fit:
    """A Fit from the Near of every sequence of a sample. Of the pairs of a kind only those count as copies that the
    lower COPY_CONFIDENCE limit of their number leaves above chance, so a sample without copies loses no reads to the
    scatter of its counts."""
    n = sum(p.around.size for p in parts)
    if n == 0:
        return Fit(np.zeros(2 * SHELLS), np.zeros(2 * SHELLS), 0.0)
    obs = sum(np.bincount(p.pairs[:, 2], minlength=2 * SHELLS) for p in parts).astype(np.float64)
    chance = np.tile(sum(p.diff for p in parts) @ _weights() / 2, 2)         # half of them on either strand
    low = np.where(obs > 0, chi2.ppf(1 - K.COPY_CONFIDENCE, 2 * np.maximum(obs, 1)) / 2, 0.0)
    return Fit(2 * np.maximum(low - chance, 0.0) / n, 2 * chance / n, sum(int(p.around.sum()) for p in parts) / n)


def second_copies(part: Near, f: Fit, length, error) -> tuple[np.ndarray, float]:
    """For each read of one sequence that is a second copy of a molecule, the read that stays in its place (-1 for all
    others), and how many of these are expected to be independent reads that share both ends by chance. length: bp of
    each read; error: its expected sequencing errors per base (NaN: unknown). Chance goes with the number of reads in a
    read's ring, with one read at the sample's mean as prior."""
    n = part.around.size
    out = np.full(n, -1, dtype=np.int64)
    if not f.copies.any():
        return out, 0.0
    dens = (part.around + 1) / (f.around + 1)                                 # times the sample's mean
    lost = sum(float(dens[dens * p < c].sum()) * p for c, p in zip(f.copies, f.chance)) / 2
    i, j, b = part.pairs.T
    ok = np.maximum(dens[i], dens[j]) * f.chance[b] < f.copies[b]
    root = np.arange(n)

    def top(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    for x, y in part.pairs[ok, :2].tolist():
        root[top(x)] = top(y)
    members = np.unique(part.pairs[ok, :2])
    group = np.array([top(x) for x in members.tolist()], dtype=np.int64)
    err = np.nan_to_num(np.asarray(error, dtype=np.float64)[members], nan=1.0)
    o = np.lexsort((members, -np.asarray(length)[members], err, group))
    group, members = group[o], members[o]
    best = members[np.searchsorted(group, group)]                            # the first, best read of each group
    out[members] = np.where(best == members, -1, best)
    return out, lost
