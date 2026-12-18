"""Allele shares of the markers: sites that do not show them as the offspring's genotypes say leave the tracks."""
import numpy as np
import pytest

from xocall.family import decode, markers, phase, shares
from xocall.family.observe import Obs


def _reads(genotype, share, depth, rng):
    """(reads, alternative reads) for genotypes (markers, offspring) with the ALT share per marker and genotype."""
    n = rng.poisson(depth, genotype.shape)
    return n, rng.binomial(n, np.take_along_axis(share, genotype, axis=1))


def _f2(n, pos, rng, rate=1.0):
    """Dosage of parent 2 (loci, offspring) along a chromosome of `rate` Morgans."""
    r = rate / (pos[-1] + 1)
    out = np.zeros((pos.size, n), dtype=np.int64)
    for _ in range(2):
        p = 0.5 * (1 - np.exp(-2 * r * np.diff(pos)))
        jump = rng.random((pos.size - 1, n)) < p[:, None]
        out += (rng.integers(0, 2, n)[None, :] + np.r_[np.zeros((1, n), int), np.cumsum(jump, axis=0)]) % 2
    return out


def test_beyond_leaves_out_what_is_near():
    rng = np.random.default_rng(1)
    pos, r = np.array([0, 1000, 2000, 3000, 50_000]), 1e-6
    lik = rng.random((5, 3, 2)) + 0.1
    got = shares.beyond(lik, pos, r, 1500)
    for t in range(5):
        far = np.where((np.abs(pos - pos[t]) > 1500)[:, None, None], lik, 1.0)
        assert np.allclose(got[t], decode.posterior_batch(far, pos, r)[t], atol=1e-5)


@pytest.mark.parametrize("n,depth", [(24, 1.0), (192, 1.0), (40, 20.0)])
def test_sites_in_several_copies_are_odd_and_sound_ones_are_not(n, depth):
    rng = np.random.default_rng(2)
    genotype = np.repeat(rng.choice(3, (1, n), p=[0.25, 0.5, 0.25]), 2000, axis=0)
    odd = np.zeros(2000, dtype=bool)
    odd[900:1100] = True                                      # a stretch of them
    share = np.where(odd[:, None], [0.005, 0.14, 0.28], [0.005, 0.46, 0.995])    # (0.46: some bias to the reference)
    reads, alt = _reads(genotype, share, depth, rng)
    p, fit = shares.odd_markers(reads, alt, genotype.astype(np.int8), np.zeros(2000, np.int8), 0.2)
    assert (p[odd] > 0.5).mean() > 0.97 and (p[~odd] > 0.5).mean() < 0.01
    assert abs(fit["het_share"] - 0.46) < 0.03
    if n * depth > 100:
        assert fit["het_dispersion"] < 0.05                   # the reads of the sound ones are binomial


def test_expression_of_one_allele_is_not_odd_in_rna():
    rng = np.random.default_rng(3)
    genotype = np.repeat(rng.integers(0, 2, (1, 60)), 600, axis=0)
    share = np.column_stack([np.full(600, 0.005), rng.uniform(0.1, 0.9, 600), np.full(600, 0.995)])
    share[:60, 0] = 0.3                                       # the allele that homozygous offspring lack is there
    reads, alt = _reads(genotype, share, 8, rng)
    p, _ = shares.odd_markers(reads, alt, genotype.astype(np.int8), np.zeros(600, np.int8), 0.2, free_het=True)
    assert (p[:60] > 0.5).all() and (p[60:] > 0.5).mean() < 0.01


def _classified(pos, reads, alt, parent=None):
    n = reads.shape[1]
    names, roles = [f"s{i}" for i in range(n)], {f"s{i}": "offspring" for i in range(n)}
    r, a = reads - alt, alt
    if parent is not None:
        names, roles["p2"] = names + ["p2"], "parent2"
        r, a = np.c_[r, 10 * (parent == 0)], np.c_[a, 10 * (parent == 1)]
    obs = Obs("c1", pos, np.full(pos.size, "A"), np.full(pos.size, "C"), r.astype(np.int32), a.astype(np.int32), names)
    return markers.classify(obs, roles, "f2", 150, "dna")


def test_a_parent_taken_to_carry_an_allele_it_lacks():
    """Parent 2 has the reference allele, so parent 1 is taken to carry the other one, which shows in a fifth of the reads
    of every offspring: copies elsewhere."""
    rng = np.random.default_rng(4)
    pos = np.arange(1500) * 2000
    genotype = _f2(24, pos, rng)
    wrong = rng.random(1500) < 0.2
    share = np.where(wrong[:, None], [0.22, 0.22, 0.22], [0.005, 0.5, 0.995])
    reads, alt = _reads(genotype, share, 1.5, rng)
    m = _classified(pos, reads, alt, (~wrong).astype(int))
    track = phase.phase_chrom(m, "f2")[0]
    held = np.isin(m.pos, m.pos[track.idx])
    bad = np.isin(m.pos, pos[wrong])
    assert held[bad].mean() < 0.02 and held[~bad].mean() > 0.97
    assert m.dropped["allele_shares"] > 0


def test_without_parents_a_stretch_of_copies_leaves():
    rng = np.random.default_rng(5)
    pos = np.arange(2000) * 2000
    genotype = _f2(100, pos, rng)
    copies = (pos > 1_500_000) & (pos < 1_900_000) & (rng.random(2000) < 0.7)
    share = np.where(copies[:, None], [0.005, 0.14, 0.28], [0.005, 0.5, 0.995])
    reads, alt = _reads(genotype, share, np.where(copies, 3.6, 2.0)[:, None], rng)
    m = _classified(pos, reads, alt)
    tracks = phase.phase_chrom(m, "f2")
    held = np.isin(m.pos, np.concatenate([m.pos[t.idx] for t in tracks]))
    bad = np.isin(m.pos, pos[copies])
    assert held[bad].mean() < 0.03 and held[~bad].mean() > 0.95


def test_markers_of_another_place_are_left_to_the_linkage_tests():
    rng = np.random.default_rng(6)
    genotype = np.repeat(rng.choice(3, (1, 60), p=[0.25, 0.5, 0.25]), 800, axis=0)
    there = genotype.copy()
    there[400:440] = rng.permutation(genotype[0])
    reads, alt = _reads(there, np.tile([0.005, 0.5, 0.995], (800, 1)), 8, rng)
    p, _ = shares.odd_markers(reads, alt, genotype.astype(np.int8), np.zeros(800, np.int8), 0.0)
    assert (p[400:440] < 0.5).mean() > 0.95 and (p < 0.5).mean() > 0.98
