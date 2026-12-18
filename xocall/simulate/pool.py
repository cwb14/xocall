"""Simulated long reads from pooled gametes of one heterozygous individual, with exact truth.

Haplotype 1 and haplotype 2 are the reference with two disjoint sets of SNVs (together a share hap_div
of all bases, so the haplotypes differ at that rate). Each pool read is one molecule of one gamete: a
read from haplotype 1 or 2 that switches to the other haplotype at a uniform position with chance
co_rate_per_bp x read length (a crossover); a few reads instead carry a short tract of the other
haplotype (a conversion) anywhere along them, also running off a read end. A share chimera_frac of reads are two
unrelated fragments joined end to end. Errors are substitutions (half), 1-bp insertions and 1-bp deletions (a quarter each) at total
rate `error`. The control sample is made the same way with no crossovers and no conversions (chimeras
remain). Read names: pool_<i>, control_<i>.

Bad markers: a share of the sites where the haplotypes differ can be written wrong in the parent FASTAs
(hap1.fa, hap2.fa: the two alleles swapped) while the reads come from the true haplotypes, so every read
disagrees with those markers; they come singly or in runs of neighboring sites. Segments wrong in one
haplotype: hap1.fa says haplotype 1 there, but the reads of haplotype 1 carry haplotype 2's sequence (the
individual is homozygous there; a misassembled or misphased stretch). Artifact sites: a share of the pool
reads spanning a position switch haplotype there: their haplotype is flipped from that position on, on top of
anything else they carry (a crossover after it stays visible as a second switch).

Sequence that fits neither haplotype: a mosaic that shows haplotype 2's base at a given share of the sites where the
haplotypes differ, haplotype 1's at the others, and a third base at as many further sites of them as tell two copies
apart. Collapsed copies: the individual has two copies of a stretch where hap1.fa has one, and the second is such a
mosaic; half of the reads of haplotype 1 show it there, and as many further reads hold nothing else of this genome.
Foreign ends: the last bases of a share of the reads are such a mosaic, a new one for every read.
Molecules read twice: a share of the molecules is read a second time from the other strand, with errors of its own, and
each read has lost a few bases at either end.
Segregation distortion: the share of reads of haplotype 1 is raised at one place and decays with distance from it.
"""
import gzip
import math
import os

import numpy as np
import pandas as pd

from .genome import _BASES, _COMP, _codes, _text, mutate, write_fasta

_CONVERSION_FRAC = 0.02       # share of non-chimeric, non-crossover pool reads with a conversion tract
_TRACT_BP = (50, 2000)        # conversion tract length range: tens of bp to about 2 kb across species
_THIRD_SHARE = 0.1            # share of the differing sites at which a mosaic has a base of neither haplotype
_LOST_BP = 20                 # bases lost at a read end: below this, evenly (adapter trimming, unread last bases)
_CHIMERA_MIN = 0.25           # each chimera fragment holds at least this share of the read


def _errors(codes: np.ndarray, error: float, rng) -> np.ndarray:
    u = rng.random(codes.size)
    sub = (u < error / 2) & (codes < 4)
    ins = (u >= error / 2) & (u < 0.75 * error)
    dele = (u >= 0.75 * error) & (u < error)
    out = codes.copy()
    out[sub] = (out[sub] + rng.integers(1, 4, int(sub.sum()))) % 4
    reps = np.ones(codes.size, dtype=np.int64)
    reps[dele] = 0
    reps[ins] = 2
    res = np.repeat(out, reps)
    res[(np.cumsum(reps) - 1)[ins]] = rng.integers(0, 4, int(ins.sum()))     # a random base after the original
    return res


def _mosaic(h1: np.ndarray, h2: np.ndarray, other: float, rng) -> np.ndarray:
    """A sequence that fits neither haplotype: at the sites where they differ, haplotype 2's base with chance
    `other`, else haplotype 1's, and a third base at _THIRD_SHARE of them."""
    out = h1.copy()
    d = np.flatnonzero(h1 != h2)
    u = rng.random(d.size) < other
    out[d[u]] = h2[d[u]]
    t = d[rng.random(d.size) < _THIRD_SHARE]
    for i in t:
        out[i] = next(b for b in rng.permutation(4) if b not in (h1[i], h2[i]))
    return out


class _Source:
    """Draws fragments of a haplotype, chromosomes weighted by length."""

    def __init__(self, haps: dict, rng):
        self.haps = haps
        self.names = list(haps[1])
        size = np.array([len(haps[1][c]) for c in self.names], dtype=np.float64)
        self.p = size / size.sum()
        self.rng = rng

    def place(self, length: int):
        c = self.names[int(self.rng.choice(len(self.names), p=self.p))]
        n = min(length, len(self.haps[1][c]))
        start = int(self.rng.integers(0, len(self.haps[1][c]) - n + 1))
        return c, start, n


def _reads(src: _Source, prefix: str, n_reads: int, read_len: int, error: float, co_rate: float,
           chimera_frac: float, conversions: bool, path: str, rng, artifacts=(), collapsed=(), foreign_ends=None,
           distortion=None, read_twice: float = 0.0, length_sd: float = 0.0) -> list[dict]:
    q = 41 if error <= 0 else int(np.clip(round(-10 * math.log10(error)), 2, 41))
    truth = []
    write = lambda fh, name, seq: fh.write(b"@" + name.encode() + b"\n" + _BASES[seq].tobytes() + b"\n+\n"
                                           + bytes([33 + q]) * seq.size + b"\n")
    with gzip.open(path, "wb", compresslevel=1) as fh:
        for j, (c, a, b, second) in enumerate(collapsed):       # reads of the second copy alone, between unrelated ones
            per_bp = n_reads * src.p[src.names.index(c)] / len(src.haps[1][c])
            around = [rng.integers(0, 4, read_len).astype(second.dtype) for _ in range(2)]
            copy = np.concatenate([around[0], second, around[1]])
            for i in range(int(round(per_bp * (b - a + read_len) / 4))):
                s = int(rng.integers(0, copy.size - read_len + 1))
                seq = copy[s:s + read_len]
                write(fh, f"{prefix}_copy{j}_{i}", _errors(_COMP[seq[::-1]] if rng.random() < 0.5 else seq, error, rng))
        for i in range(n_reads):
            name, n_truth = f"{prefix}_{i}", len(truth)
            want = read_len if not length_sd else max(_LOST_BP * 4, int(read_len * math.exp(length_sd * rng.normal())))
            if rng.random() < chimera_frac:
                n1 = int(want * rng.uniform(_CHIMERA_MIN, 1 - _CHIMERA_MIN))
                pieces = []
                for k, n in enumerate((n1, want - n1)):
                    c, s, n = src.place(n)
                    h = int(rng.integers(1, 3))
                    seg = src.haps[h][c][s:s + n]
                    pieces.append(_COMP[seg[::-1]] if rng.random() < 0.5 else seg)
                    if k == 1:
                        truth.append(dict(read=name, chrom=c, pos=s, end=s, kind="chimera", left=hl, right=h))
                    hl = h
                seq = np.concatenate(pieces)
            else:
                c, s, n = src.place(want)
                h = int(rng.integers(1, 3))
                if distortion and c == distortion[0]:
                    _, at, share, scale = distortion
                    h = 1 if rng.random() < 0.5 + (share - 0.5) * math.exp(-abs(s + n / 2 - at) / scale) else 2
                lab = np.full(n, h, dtype=np.int8)           # haplotype of each base of the read
                events = []
                if co_rate > 0 and n > 1 and rng.random() < min(1.0, co_rate * n):
                    x = int(rng.integers(1, n))
                    lab[x:] = 3 - h
                    events.append(dict(read=name, chrom=c, pos=s + x, end=s + x, kind="crossover", left=h,
                                       right=3 - h))
                elif conversions and rng.random() < _CONVERSION_FRAC:
                    t = int(rng.integers(*_TRACT_BP))
                    x = int(rng.integers(1 - t, n))          # every tract overlapping the read, equally likely
                    a, b = max(0, x), min(n, x + t)
                    lab[a:b] = 3 - h
                    events.append(dict(read=name, chrom=c, pos=s + a, end=s + b, kind="conversion", left=h,
                                       right=3 - h))
                for ac, ax, share in artifacts:
                    if ac == c and s < ax < s + n and rng.random() < share:
                        lab[ax - s:] = 3 - lab[ax - s:]      # flip whatever the read carries from ax on
                        for ev in events:
                            if ev["pos"] >= ax:
                                ev["left"], ev["right"] = 3 - ev["left"], 3 - ev["right"]
                        events.append(dict(read=name, chrom=c, pos=ax, end=ax, kind="artifact",
                                           left=int(lab[ax - s - 1]), right=int(lab[ax - s])))
                truth += events
                seq = np.where(lab == 1, src.haps[1][c][s:s + n], src.haps[2][c][s:s + n])
                for cc, a0, b0, second in collapsed:
                    if cc == c and s < b0 and s + n > a0 and rng.random() < 0.5:
                        a, b = max(a0, s), min(b0, s + n)
                        x = a + np.flatnonzero(lab[a - s:b - s] == 1)
                        seq[x - s] = second[x - a0]
                if foreign_ends and rng.random() < foreign_ends[0]:
                    k = min(n, foreign_ends[1])
                    part = slice(0, k) if rng.random() < 0.5 else slice(n - k, n)
                    h1, h2 = (src.haps[v][c][s:s + n][part] for v in (1, 2))
                    seq[part] = _mosaic(h1, h2, foreign_ends[2], rng)
                    truth.append(dict(read=name, chrom=c, pos=s + (k if part.start == 0 else n - k), end=s + n,
                                      kind="foreign_end", left=h, right=h))
                if rng.random() < 0.5:
                    seq = _COMP[seq[::-1]]
            molecule, seq = seq, _errors(seq, error, rng)
            if read_twice:
                lost = lambda x: x[int(rng.integers(_LOST_BP)):x.size - int(rng.integers(_LOST_BP))]
                if rng.random() < read_twice:
                    write(fh, name + "_again", _errors(lost(_COMP[molecule[::-1]]), error, rng))
                    truth += [dict(t, read=name + "_again") for t in truth[n_truth:]]
                    truth.append(dict(read=name + "_again", chrom=c, pos=s, end=s + n, kind="read_twice", left=h, right=h))
                seq = lost(seq)
            write(fh, name, seq)
    return truth


def _bad_sites(n: int, share: float, runs: tuple, rng) -> np.ndarray:
    """Indices (of n sorted sites) of round(share x n) bad sites, split evenly among the run lengths in
    `runs`; runs of one length do not overlap or touch one another."""
    bad = np.zeros(n, dtype=bool)
    total = int(round(share * n))
    for i, L in enumerate(runs):
        want = (total // len(runs) + (i < total % len(runs))) // L
        for _ in range(want):
            for _try in range(100):
                j = int(rng.integers(0, max(1, n - L + 1)))
                if not bad[max(0, j - 1):j + L + 1].any():
                    bad[j:j + L] = True
                    break
    return np.flatnonzero(bad)


def simulate_pool(ref: dict[str, str], hap_div: float, n_reads: int, read_len: int, error: float,
                  co_rate_per_bp: float, chimera_frac: float, seed: int, outdir: str, bad_marker_share: float = 0.0,
                  bad_marker_runs: tuple = (1,), one_hap_segments: tuple = (), artifact_sites: tuple = (),
                  collapsed: tuple = (), foreign_ends: tuple | None = None, distortion: tuple | None = None,
                  read_twice: float = 0.0, length_sd: float = 0.0) -> dict:
    """Write ref.fa, hap1.fa, hap2.fa, pool.fq.gz, control.fq.gz (n_reads each), truth.tsv and
    bad_markers.tsv into outdir; return their paths (keys ref, hap1, hap2, pool, control, truth,
    bad_markers). truth.tsv: read, chrom, pos, end, kind ('crossover' | 'chimera' | 'conversion' | 'artifact'), left,
    right. pos is 0-based: for a crossover the first base of the right-hand haplotype, for a conversion the
    tract start, for a chimera the start of the second fragment (left, right = haplotypes of the two
    fragments). end: the end of a conversion tract (exclusive; tract clipped to the read), else pos.
    bad_marker_share of the sites where the haplotypes differ are written with their alleles swapped in
    hap1.fa and hap2.fa (the reads keep the true alleles), split evenly among runs of the lengths in
    bad_marker_runs (1 = single sites); bad_markers.tsv lists them: chrom, pos (0-based).
    one_hap_segments: (chrom, start, end) stretches (0-based half-open) where every read of haplotype 1
    carries haplotype 2's sequence, pool and control alike, while hap1.fa keeps haplotype 1.
    artifact_sites: (chrom, pos, share): that share of the pool reads spanning pos have their haplotype
    flipped from pos on (truth kind 'artifact'); left and right of every truth row are the haplotypes the
    read shows on either side of the event.
    collapsed: (chrom, start, end, other) stretches with a second copy that hap1.fa does not have, a mosaic with
    haplotype 2's base at a share `other` of the differing sites (pool and control alike). foreign_ends: (share of
    reads, bp, other), read ends that are such a mosaic (pool and control alike; truth kind 'foreign_end', pos = where
    it begins, seen from the rest of the read). distortion: (chrom, pos, share, bp): the share of haplotype 1's reads
    at pos, and the distance over which its excess over 1/2 falls to 1/e (pool only).
    read_twice: share of the molecules read twice, pool and control alike: the second read is named <read>_again and has
    its own rows in truth.tsv, one of kind 'read_twice' (pos and end: the molecule). length_sd: spread of the read lengths
    (standard deviation of their natural log; read_len is then the median)."""
    rng = np.random.default_rng(seed)
    os.makedirs(outdir, exist_ok=True)
    hap1, hap2, out1, out2, bad = {}, {}, {}, {}, []
    for c, s in ref.items():
        k = int(round(hap_div * len(s)))
        pos = np.sort(rng.choice(len(s), size=k, replace=False))
        to1 = rng.random(k) < 0.5
        hap1[c] = mutate(s, pos[to1], rng)
        hap2[c] = mutate(s, pos[~to1], rng)
        out1[c], out2[c] = hap1[c], hap2[c]
        if bad_marker_share > 0:
            b = pos[_bad_sites(k, bad_marker_share, tuple(bad_marker_runs), rng)]
            a1, a2 = _codes(hap1[c]).copy(), _codes(hap2[c]).copy()
            a1[b], a2[b] = a2[b].copy(), a1[b].copy()
            out1[c], out2[c] = _text(a1), _text(a2)
            bad += [(c, int(x)) for x in b]
    paths = {k: os.path.join(outdir, f) for k, f in (("ref", "ref.fa"), ("hap1", "hap1.fa"), ("hap2", "hap2.fa"),
                                                       ("pool", "pool.fq.gz"), ("control", "control.fq.gz"),
                                                       ("truth", "truth.tsv"), ("bad_markers", "bad_markers.tsv"))}
    write_fasta(ref, paths["ref"])
    write_fasta(out1, paths["hap1"])
    write_fasta(out2, paths["hap2"])
    pd.DataFrame(bad, columns=["chrom", "pos"]).to_csv(paths["bad_markers"], sep="\t", index=False, lineterminator="\n")
    src = _Source({1: {c: _codes(s).copy() for c, s in hap1.items()}, 2: {c: _codes(s) for c, s in hap2.items()}}, rng)
    for c, a, b in one_hap_segments:
        src.haps[1][c][a:b] = src.haps[2][c][a:b]
    copies = tuple((c, a, b, _mosaic(src.haps[1][c][a:b], src.haps[2][c][a:b], other, rng)) for c, a, b, other in collapsed)
    truth = _reads(src, "pool", n_reads, read_len, error, co_rate_per_bp, chimera_frac, True, paths["pool"], rng,
                   tuple(artifact_sites), copies, foreign_ends, distortion, read_twice, length_sd)
    truth += _reads(src, "control", n_reads, read_len, error, 0.0, chimera_frac, False, paths["control"], rng, (),
                    copies, foreign_ends, None, read_twice, length_sd)
    pd.DataFrame(truth, columns=["read", "chrom", "pos", "end", "kind", "left", "right"]).to_csv(
        paths["truth"], sep="\t", index=False, lineterminator="\n")
    return paths
