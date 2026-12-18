"""Mosaic haplotypes for the genomes command: SNV positions along one pair, and whole assemblies of lines
built from founder haplotypes."""
import numpy as np
import pandas as pd

from .genome import _codes, _text

PRIVATE_SHARE = 1 / 40
# Default private SNV rate of each line as a share of the founder divergence: in pairs of real inbred
# lines the observed SNV rates of the identical and divergent blocks (rate_i about 2e-4, rate_d about 8e-3
# per bp) differ about 40-fold, whichever decoder labels the blocks (class model or two rates).


def mosaic_pair(length: int, switches: list[int], lam_i: float, lam_d: float, seed: int) -> tuple[np.ndarray, int]:
    """SNV positions along one unit of `length` callable bases whose state switches at each 0-based
    position in `switches`. The unit starts divergent (rate lam_d per bp) and alternates with identical
    (rate lam_i). Returns (sorted unique int64 positions in [0, length), length)."""
    rng = np.random.default_rng(seed)
    edges = [0] + sorted(int(s) for s in switches) + [int(length)]
    pos = []
    for k in range(len(edges) - 1):
        a, b = edges[k], edges[k + 1]
        lam = lam_d if k % 2 == 0 else lam_i
        pos.append(rng.integers(a, b, rng.poisson(lam * (b - a))) if b > a else np.zeros(0, dtype=np.int64))
    return np.unique(np.concatenate(pos)).astype(np.int64), int(length)


def mosaic_assemblies(ref: dict[str, str], blocks_per_line: dict, div: float, seed: int,
                      private: float | None = None) -> tuple[dict[str, dict[str, str]], pd.DataFrame]:
    """Assemblies of lines that are mosaics of founder haplotypes.

    blocks_per_line: {line: {chrom: [(start, founder), ...]}}: from each 0-based `start` (the first must
    be 0, starts increasing) to the next, the line carries `founder`. Founder 0 is the reference; founder
    k >= 1 differs from the reference by SNVs at rate `div` per bp, the same SNVs in every line carrying
    it (so two non-reference founders differ at about 2 x div). A chromosome not listed is founder 0
    throughout. On top, every line has its own private SNVs at rate `private` (default div / 40).

    Returns (seqs, truth):
      seqs: {line: {chrom: sequence}} with every chromosome of `ref`, same lengths and names as `ref`;
      truth: pandas DataFrame with one row per planted switch and columns line, chrom, pos, left, right:
        pos is the 0-based reference position of the first base of the new block (the switch lies
        between pos - 1 and pos), left and right the founders before and after it.
    """
    if private is None:
        private = div * PRIVATE_SHARE
    chroms = list(ref)
    rows = []
    seqs = {}
    founder_snvs = {}

    def founder(k, ci):
        if (k, ci) not in founder_snvs:
            rng = np.random.default_rng([seed, 1, k, ci])
            L = len(ref[chroms[ci]])
            p = np.unique(rng.integers(0, L, rng.poisson(div * L)))
            founder_snvs[(k, ci)] = (p, rng.integers(1, 4, p.size).astype(np.uint8))
        return founder_snvs[(k, ci)]

    for li, (line, per_chrom) in enumerate(blocks_per_line.items()):
        unknown = set(per_chrom) - set(ref)
        if unknown:
            raise ValueError(f"mosaic_assemblies: line {line}: chromosomes not in ref: {sorted(unknown)}")
        seqs[line] = {}
        for ci, c in enumerate(chroms):
            L = len(ref[c])
            segs = per_chrom.get(c, [(0, 0)])
            starts = [int(s) for s, _ in segs]
            if starts[0] != 0 or any(b <= a for a, b in zip(starts, starts[1:])) or starts[-1] >= L:
                raise ValueError(f"mosaic_assemblies: line {line}, {c}: starts must begin at 0, increase "
                                 f"and lie inside the chromosome")
            codes = _codes(ref[c]).copy()
            ends = starts[1:] + [L]
            for (s, f), e in zip(segs, ends):
                if f:
                    p, shift = founder(int(f), ci)
                    m = (p >= s) & (p < e)
                    codes[p[m]] = np.where(codes[p[m]] < 4, (codes[p[m]] + shift[m]) % 4, codes[p[m]])
            rng = np.random.default_rng([seed, 2, li, ci])
            pp = np.unique(rng.integers(0, L, rng.poisson(private * L)))
            codes[pp] = np.where(codes[pp] < 4, (codes[pp] + rng.integers(1, 4, pp.size)) % 4, codes[pp])
            seqs[line][c] = _text(codes)
            for k in range(1, len(segs)):
                if segs[k][1] != segs[k - 1][1]:
                    rows.append((line, c, starts[k], int(segs[k - 1][1]), int(segs[k][1])))
    truth = pd.DataFrame(rows, columns=["line", "chrom", "pos", "left", "right"])
    return seqs, truth
