"""Stretches that the reference has in the wrong place: the test itself on decoded states, then whole families."""
import dataclasses
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pysam
import pytest

from xocall import cli, hmm, model
from xocall.family import _constants as fc
from xocall.family import markers, observe, phase, pipeline, qc, relocate
from xocall.simulate.family import simulate_family
from xocall.simulate.genome import random_genome, write_fasta

EPS = 0.01


def _liks(states, eps=EPS):
    """Likelihoods (loci, offspring, 2) of clean observations of the given states (loci, offspring)."""
    s = np.asarray(states, dtype=np.int64)
    return np.where(s[:, :, None] == np.arange(2), 1.0 - eps, eps)


def _family(n=20, loci=300, gap=10_000, crossovers=2, seed=1):
    """States of one track without interference, one crossover per `loci / crossovers` loci and offspring."""
    rng = np.random.default_rng(seed)
    switch = rng.random((loci, n)) < crossovers / loci
    switch[0] = rng.random(n) < 0.5
    return np.cumsum(switch, axis=0) % 2, np.arange(loci, dtype=np.int64) * gap


def _find(states, pos, cuts=None, mirror=False, swap=False):
    tracks = states if isinstance(states, list) else [states]
    return relocate.misplaced([_liks(s) for s in tracks], pos, cuts or [[] for _ in tracks], 1e-8, mirror, swap)


@pytest.mark.parametrize("mirror", [False, True])
def test_a_fragment_moved_along_the_chromosome_is_found_with_its_place(mirror):
    s, pos = _family()
    order = np.r_[np.arange(80), np.arange(200, 206), np.arange(80, 200), np.arange(206, 300)]
    got = _find(s[order], pos, mirror=mirror)
    assert len(got) == 1 and got[0]["kind"] == "place"
    assert abs(got[0]["first"] - 80) <= 1 and abs(got[0]["last"] - 85) <= 1
    lo, hi = got[0]["place"]
    assert lo - 1 <= 205 <= hi + 1 and hi - lo < 40      # where it was cut out: now between loci 205 and 206
    assert got[0]["agree"] >= 18 and got[0]["lod"] >= fc.LOD_MIN


def test_a_chromosome_as_it_is_has_no_misplaced_stretch():
    for seed in range(20):
        s, pos = _family(seed=seed)
        assert _find([s, _family(seed=100 + seed)[0]], pos, mirror=True, swap=True) == []


def test_one_offspring_with_a_double_crossover_is_not_a_misplaced_stretch():
    # two crossovers of one offspring 5 loci apart: they fall into the two gaps as easily as two junctions do
    for seed in range(10):
        s, pos = _family(seed=seed)
        s[150:155, 3] ^= 1
        assert _find(s, pos) == []


def test_an_inverted_stretch_is_turned_not_moved():
    s, pos = _family(n=40, seed=3)
    s[100:160] = s[100:160][::-1]
    got = _find(s, pos, mirror=True)
    assert [f["kind"] for f in got] == ["turned"]
    assert abs(got[0]["first"] - 100) <= 2 and abs(got[0]["last"] - 159) <= 2


def test_a_stretch_of_another_chromosome_is_linked_to_nothing():
    s, pos = _family(n=40, seed=4)
    s[100:160] = _family(n=40, seed=5)[0][:60]
    got = _find(s, pos, mirror=True)
    assert [f["kind"] for f in got] == ["none"] and (got[0]["first"], got[0]["last"]) == (100, 159)


def test_of_two_neighbors_that_change_places_the_smaller_moves():
    # loci 100-109 belong behind 110-159: moving either mends the order, and the fragment is the smaller
    s, pos = _family(n=40, seed=6, crossovers=4)
    order = np.r_[np.arange(100), np.arange(150, 160), np.arange(100, 150), np.arange(160, 300)]
    got = _find(s[order], pos)
    assert len(got) == 1 and got[0]["kind"] == "place"
    assert got[0]["last"] - got[0]["first"] < 15


def test_a_block_moved_far_is_the_one_stretch_found():
    # the last third of the chromosome put behind its first sixth: it is the block that moves, not its neighbors
    s, pos = _family(n=40, seed=7, crossovers=3)
    order = np.r_[np.arange(50), np.arange(200, 300), np.arange(50, 200)]
    got = _find(s[order], pos)
    assert len(got) == 1
    if got[0]["kind"] == "none":                         # an end that is cut off first: then the block is free to go
        got = _find(s[order], pos, cuts=[[int(pos[got[0]["last"] + 1])]])
    assert len(got) == 1 and got[0]["kind"] == "place"
    assert abs(got[0]["first"] - 50) <= 1 and abs(got[0]["last"] - 149) <= 1 and got[0]["place"][1] == 299


def test_a_stretch_whose_place_moves_too_waits_for_the_next_round():
    def stretch(first, last, lod, place):
        return dict(a=first - 1, b=last, first=first, last=last, lod=lod, kind="place" if place else "none",
                    place=place, agree=None)
    apart = [stretch(10, 12, 5.0, (80, 81)), stretch(40, 44, 9.0, (100, 101)), stretch(60, 61, 4.0, None)]
    assert relocate._choose(apart) == apart
    # the first belongs inside the second, which leaves as well: where the first goes is then not known yet
    inside = [stretch(10, 12, 5.0, (42, 43)), *apart[1:]]
    assert relocate._choose(inside) == [inside[1]]


def _every(world, pay, any_cut, bar, far):
    """All stretches of at most half the chromosome, as _candidates would give them if it left none out."""
    last = pay.size
    a, b = np.nonzero(np.arange(last + 1)[:, None] < np.arange(last + 1)[None, :] + 1)
    rows = np.stack([a - 1, b], 1)
    keep = (rows[:, 1] > rows[:, 0]) & (rows[:, 1] - rows[:, 0] <= (last + 1) // 2) & ~(
        (rows[:, 0] < 0) & (rows[:, 1] == last))
    return rows[keep]


@pytest.mark.parametrize("seed", range(6))
def test_the_stretches_not_looked_at_have_nothing_to_say(seed, monkeypatch):
    # a moved fragment, an inverted stretch, a foreign one and a chromosome as it is: looking at every stretch there is
    # gives the same answer
    s, pos = _family(n=30, loci=70, seed=seed)
    other = _family(n=30, loci=70, seed=seed + 50)[0]
    for order in (np.arange(70), np.r_[np.arange(15), np.arange(40, 44), np.arange(15, 40), np.arange(44, 70)],
                  np.r_[np.arange(20), np.arange(20, 45)[::-1], np.arange(45, 70)]):
        tracks = [s[order], other[order]]
        got = _find(tracks, pos, mirror=True, swap=True)
        with monkeypatch.context() as mp:
            mp.setattr(relocate, "_candidates", _every)
            assert _find(tracks, pos, mirror=True, swap=True) == got
    tracks = [np.r_[x[:30], _family(n=30, loci=70, seed=seed + 90)[0][:8], x[38:]] for x in (s, other)]
    got = _find(tracks, pos, mirror=True, swap=True)
    monkeypatch.setattr(relocate, "_candidates", _every)
    assert _find(tracks, pos, mirror=True, swap=True) == got and got[0]["kind"] == "none"


@pytest.mark.parametrize("seed", range(3))
def test_the_places_of_a_stretch_are_skipped_only_when_none_can_be_enough(seed, monkeypatch):
    # the shortcut that skips weighing every place of a stretch rests on an upper bound of what a place gives: no place
    # gives more, and weighing the places of every stretch gives the same answer
    s, pos = _family(n=30, loci=120, seed=seed)
    other = _family(n=30, loci=120, seed=seed + 50)[0]
    order = np.r_[np.arange(30), np.arange(80, 88), np.arange(30, 80), np.arange(88, 120)]
    real, below = relocate._Map.place_most, []

    def most(world, mats, sides):
        got = real(world, mats, sides)
        below.append(world.at_places(mats, sides, -np.inf).max() <= got + 1e-9)
        return got
    for mirror, swap in ((True, True), (False, False)):
        tracks = [x[order] for x in (s, other)]
        with monkeypatch.context() as mp:
            mp.setattr(relocate._Map, "place_most", most)
            got = _find(tracks, pos, mirror=mirror, swap=swap)
        assert below and all(below)
        with monkeypatch.context() as mp:
            mp.setattr(relocate._Map, "place_most", lambda *a: np.inf)
            assert _find(tracks, pos, mirror=mirror, swap=swap) == got


@pytest.mark.parametrize("size,eps,at,home,seed", [(5, 0.2, 34, 80, 2), (24, 0.1, 18, 80, 71), (50, 0.02, 20, 140, 1)])
def test_a_fragment_that_few_offspring_show_at_both_ends_is_found(size, eps, at, home, seed):
    # a few loci, or wrong genotypes in them, are cheaper as errors than as two crossovers, so that no offspring seems to
    # switch at either end; and in a long fragment many have a crossover of their own, and switch at one end only
    loci, rng = home + size + 40, np.random.default_rng(seed)
    s, pos = _family(n=20, loci=loci, crossovers=loci / 60, seed=seed)
    s = s[np.r_[np.arange(at), np.arange(home, home + size), np.arange(at, home), np.arange(home + size, loci)]]
    inside = np.isin(np.arange(loci), np.arange(at, at + size))
    lik = _liks(s, 0.05)
    lik[inside] = _liks(np.where(rng.random(s.shape) < eps, 1 - s, s), eps)[inside]
    (f, *_) = relocate.misplaced([lik], pos, [[]], 1e-8, False, False)
    assert f["kind"] == "place" and abs(f["first"] - at) <= 1 and abs(f["last"] - (at + size - 1)) <= 1


def test_the_stretches_looked_at_do_not_outgrow_the_loci(monkeypatch):
    # 150 inbred lines, a third of each chromosome without data in stretches: a line with its one crossover somewhere
    # in such a stretch could have it in any of its gaps, so nearly every pair of gaps has lines that might switch at
    # both. A line with one crossover says nothing for a stretch between two
    rows = []
    real = relocate._candidates
    monkeypatch.setattr(relocate, "_candidates", lambda *a: rows.append(real(*a)) or rows[-1])
    for loci in (800, 1600):
        rng = np.random.default_rng(1)
        s, pos = _family(n=150, loci=loci, seed=2, gap=2_000_000 // loci)
        lik = _liks(s)
        for i in range(150):
            a = rng.integers(0, loci * 2 // 3)
            lik[a:a + loci // 3, i] = 1.0
        assert relocate.misplaced([lik], pos, [[]], 1e-8, True, False) == []
        assert len(rows[-1]) < 2 * loci


def _loglik(lik, gap, r):
    """log10 likelihood of loci (loci, offspring, 2) in the order given, with the gaps between them."""
    p = hmm.haldane_switch(np.asarray(gap, dtype=float), r)
    f, out = lik[0] * 0.5, 0.0
    for x, q in zip(lik[1:], p):
        f = (f * (1 - q) + f[:, ::-1] * q) * x
        out += np.log10(f.sum(axis=1)).sum()
        f = f / f.sum(axis=1, keepdims=True)
    return out


@pytest.mark.parametrize("seed", range(3))
def test_the_lod_is_that_of_the_two_orders_less_what_the_choice_costs(seed):
    # six loci of 80-85 at 30. Both orders of the chromosome written out, the likelihood of one over that of the other,
    # at the family's crossover rate; less the price of the two ends (the chance that a junction falls into a given
    # gap), of the choice among as many places as the family has crossovers, and of the two directions
    n, loci, gap = 30, 120, 10_000
    s, pos = _family(n=n, loci=loci, seed=seed)
    lik = _liks(s[np.r_[np.arange(30), np.arange(80, 86), np.arange(30, 80), np.arange(86, loci)]])
    (f,) = relocate.misplaced([lik], pos, [[]], 1e-8, False, False)
    count = relocate._Map([lik], pos, [[]], 1e-8, False, False).switches().sum()
    span = float(pos[-1] - pos[0])
    r = (1.0 + count) / (n * span)
    rest, best = np.r_[np.arange(30), np.arange(36, loci)], -np.inf
    for y in range(30, loci - 7):
        for moved in (np.arange(30, 36), np.arange(30, 36)[::-1]):
            gaps = np.full(loci - 1, gap)
            gaps[29], gaps[y], gaps[y + 6] = 2 * gap, gap / 2, gap / 2        # closed behind it, split around it
            best = max(best, _loglik(lik[np.r_[rest[:y + 1], moved, rest[y + 1:]]], gaps, r))
    lod = best - _loglik(lik, np.diff(pos), r) - 2 * np.log10(span / gap) - np.log10(1.0 + count) - np.log10(2.0)
    assert f["kind"] == "place" and (f["first"], f["last"]) == (30, 35) and f["lod"] == pytest.approx(lod, abs=0.01)


def test_a_locus_is_no_witness_for_its_own_place():
    # 400 offspring, one genotype in seven wrong, every locus where it belongs. What the map says of the gap beside the
    # last but one locus comes in part from the last one; counted twice, its errors would move it there
    n, loci, rng = 400, 20, np.random.default_rng(3)
    tracks = [_family(n, loci, crossovers=0.4, seed=x)[0] for x in (3, 5003)]
    tracks = [np.where(rng.random(s.shape) < 0.15, 1 - s, s) for s in tracks]
    pos = np.arange(loci, dtype=np.int64) * 10_000
    assert relocate.misplaced([_liks(s, 0.15) for s in tracks], pos, [[], []], 1e-8, True, True) == []


@pytest.mark.parametrize("at", [60, 240])
def test_of_the_two_sides_of_a_junction_the_smaller_is_the_odd_one(at):
    s, pos = _family(n=40, seed=8)
    s = np.r_[s[:at], _family(n=40, seed=9)[0][:300 - at]]
    (f,) = _find(s, pos, mirror=True)
    assert f["kind"] == "none" and (f["first"], f["last"]) == ((0, 59) if at == 60 else (240, 299))


def test_the_home_is_every_place_that_fits_about_as_well():
    # six loci from 200-205 moved to 80. Between 195 and 235 one offspring has a crossover, at 216, and nobody else: the
    # best fit is on the near side of it, but one crossover is no evidence for one side against the other
    s, pos = _family(seed=3, crossovers=2)
    s[195:235] = s[195]
    s[216:, 4] = 1 - s[216:, 4]
    (f,) = _find(s[np.r_[np.arange(80), np.arange(200, 206), np.arange(80, 200), np.arange(206, 300)]], pos)
    assert f["kind"] == "place" and f["place"][1] == 216 and f["home"][1] == 235
    assert f["agree"] == f["data"] == 20


def test_offspring_without_data_are_not_counted_as_agreeing():
    s, pos = _family()
    order = np.r_[np.arange(80), np.arange(200, 206), np.arange(80, 200), np.arange(206, 300)]
    lik = _liks(s[order])
    lik[78:88, :5] = 1.0
    (f,) = relocate.misplaced([lik], pos, [[]], 1e-8, False, False)
    assert f["kind"] == "place" and f["data"] == 15 and 13 <= f["agree"] <= 15


def test_boundaries_of_two_tracks_meet_in_one_gap():
    liks = [_liks(np.zeros((10, 4), dtype=int)) for _ in range(2)]
    liks[0][[3, 4, 5]] = 1.0                             # track 1 has no marker at loci 3-5, track 2 none at 1-3
    liks[1][[1, 2, 3]] = 1.0
    pos = np.arange(10, dtype=np.int64) * 100
    cut = relocate._aligned(liks, pos, [[600], [400]])
    assert np.nonzero(cut[0])[0].tolist() == np.nonzero(cut[1])[0].tolist() == [3]
    apart = relocate._aligned(liks, pos, [[200], [800]])
    assert np.nonzero(apart[0])[0].tolist() == [1] and np.nonzero(apart[1])[0].tolist() == [7]


# ---------------------------------------------------------------------------------------------------
# whole families

def _obs(tmp_path, cross, n, seed, parents=False, sizes=None, depth=10.0):
    vcf, truth = simulate_family(cross, n, sizes or {"c1": 3_000_000}, 5e-4, depth, 0.005, seed=seed,
                                 parents_in_vcf=parents, out=str(tmp_path / f"f{seed}.vcf.gz"))
    roles = truth.attrs["roles"]
    return {c: observe.read_vcf_chrom(vcf, c, list(roles)) for c in (sizes or {"c1": 0})}, roles


def _rearranged(o, to, more=None, at=None):
    """The sites of o at the positions to(pos); more: sites of another chromosome, put at positions `at`."""
    cols = {k: getattr(o, k) if more is None else np.concatenate([getattr(o, k), getattr(more, k)])
            for k in ("ref", "alt", "ad_ref", "ad_alt")}
    pos = to(o.pos) if more is None else np.r_[to(o.pos), at]
    order = np.argsort(pos, kind="stable")
    return dataclasses.replace(o, pos=pos[order], **{k: v[order] for k, v in cols.items()})


def _tracks(o, roles, cross):
    m = markers.classify(o, roles, cross, 150, "dna")
    return m, phase.phase_chrom(m, cross)


@pytest.mark.parametrize("cross,n,parents,seed", [("f1", 40, False, 1), ("f1", 20, False, 3), ("f2", 30, True, 1)])
def test_a_misplaced_fragment_leaves_the_tracks_and_is_reported(tmp_path, cross, n, parents, seed):
    # 1.60-1.63 Mb put at 1.2 Mb
    o, roles = _obs(tmp_path, cross, n, seed, parents)

    def to(p):
        return np.where((p >= 1_600_000) & (p < 1_630_000), p - 400_000, np.where(
            (p >= 1_200_000) & (p < 1_600_000), p + 30_000, p))
    m, tracks = _tracks(_rearranged(o["c1"], to), roles, cross)
    assert len(m.fit["misplaced"]) == 1
    f = m.fit["misplaced"][0]
    assert 1_190_000 < f["start"] < f["end"] < 1_240_000
    assert f["place_start"] - 100_000 < 1_630_000 < f["place_end"] + 100_000
    assert f["offspring_agree"] >= 0.9 * n and f["offspring"] == n
    assert m.dropped["misplaced"] == (m.reason == "misplaced").sum() > 5
    for t in tracks:
        assert (t.segment == 0).all()                    # joined across it
        pos = m.pos[t.idx]
        assert not ((pos >= f["start"]) & (pos < f["end"])).any()


def test_a_large_block_of_another_chromosome_is_a_segment_of_its_own(tmp_path):
    # 1 Mb of c2 in the middle of c1, parents unknown: the linkage search phases c1 and jumps the block. It is
    # phased on its own, with a boundary at each end, so that the crossovers inside it are found
    o, roles = _obs(tmp_path, "f1", 40, 3, sizes={"c1": 3_000_000, "c2": 1_000_000})
    a, b = 1_500_000, 2_500_000
    m, tracks = _tracks(_rearranged(o["c1"], lambda p: np.where(p >= a, p + (b - a), p), o["c2"], o["c2"].pos + a),
                        roles, "f1")
    assert m.fit["misplaced"] == []
    for t in tracks:
        pos = m.pos[t.idx]
        inside = (pos >= a) & (pos < b)
        assert inside.mean() > 0.2
        assert len(set(t.segment[inside])) == 1 and not set(t.segment[inside]) & set(t.segment[~inside])


@pytest.mark.parametrize("parents", [False, True])
def test_scattered_markers_from_elsewhere_are_no_segment(tmp_path, parents):
    # ten markers of c2 spread over 0.8 Mb of c1 without markers of its own: they are linked to each other, but far
    # thinner than sequence is. Jumped by the tracks (parents unknown) they stay out; in the tracks at first (phase
    # given by the parents) they leave. The two sides stay joined
    o, roles = _obs(tmp_path, "f1", 40, 4, parents, sizes={"c1": 3_000_000, "c2": 1_000_000})
    a, b = 1_100_000, 1_900_000
    c1, c2 = o["c1"], o["c2"]
    keep = (c1.pos < a) | (c1.pos >= b)
    c1 = dataclasses.replace(c1, pos=c1.pos[keep], **{k: getattr(c1, k)[keep] for k in ("ref", "alt", "ad_ref",
                                                                                      "ad_alt")})
    src = np.linspace(100, c2.pos.size - 100, 10).astype(int)
    few = dataclasses.replace(c2, pos=c2.pos[src], **{k: getattr(c2, k)[src] for k in ("ref", "alt", "ad_ref",
                                                                                     "ad_alt")})
    at = np.linspace(a + 50_000, b - 50_000, 10).astype(np.int64)
    m, tracks = _tracks(_rearranged(c1, lambda p: p, few, at), roles, "f1")
    for t in tracks:
        assert (t.segment == 0).all() and not np.isin(m.pos[t.idx], at).any()


@pytest.mark.parametrize("n,seed,parents", [(40, 5, True), (20, 6, False), (20, 7, False)])
def test_an_inverted_contig_keeps_its_markers(tmp_path, n, seed, parents):
    # its crossovers are real, and the offspring that have one inside seem to have two more, at its ends: those are
    # no crossovers, however few offspring show them, so both its ends are boundaries in every track
    o, roles = _obs(tmp_path, "f1", n, seed, parents)
    a, b = 1_000_000, 1_600_000
    m, tracks = _tracks(_rearranged(o["c1"], lambda p: np.where((p >= a) & (p < b), a + b - 1 - p, p)), roles, "f1")
    assert m.fit["misplaced"] == [] and m.dropped["misplaced"] == 0
    for t in tracks:
        pos = m.pos[t.idx]
        inside = (pos >= a + 10_000) & (pos < b - 10_000)
        assert inside.sum() > 100 and len(set(t.segment[inside])) == 1
        assert not set(t.segment[inside]) & set(t.segment[(pos < a - 10_000) | (pos >= b + 10_000)])


@pytest.mark.parametrize("cross", ["f1", "f2"])
def test_a_single_junction_is_left_to_the_calls(tmp_path, cross):
    # half the offspring switch at 1.0 Mb: what lies behind it is linked to nothing before it. The calls there are
    # made, and named as a shared breakpoint by the filters, so no boundary hides them
    vcf, truth = simulate_family(cross, 30, {"c1": 2_000_000}, 5e-4, 10.0, 0.005, seed=9,
                                 decoys={"shared_break": 1, "shared_break_frac": 0.5}, parents_in_vcf=True,
                                 out=str(tmp_path / "a.vcf.gz"))
    assert len(truth.attrs["shared_breaks"]) == 1
    roles = truth.attrs["roles"]
    m, tracks = _tracks(observe.read_vcf_chrom(vcf, "c1", list(roles)), roles, cross)
    assert tracks and all((t.segment == 0).all() for t in tracks)
    assert m.fit["misplaced"] == []


def test_a_line_that_is_still_heterozygous_places_nothing(tmp_path):
    # a recombinant inbred line shows both haplotypes where it is still heterozygous. Read as one or the other it
    # switches from marker to marker, and a few such lines made a stretch look as if it belonged nowhere
    o, roles = _obs(tmp_path, "ril", 40, 8, True)
    m, (t,) = _tracks(o["c1"], roles, "ril")
    assert m.fit["misplaced"] == [] and (t.segment == 0).all()
    track = [t.name, t.idx, t.phase, np.zeros(0, dtype=np.int64), []]
    held = phase._heterozygous(m, track, fc.MORGANS_PER_CHROM / 3e6)[m.locus[t.idx]]
    one = (m.k[t.idx] == 0) | (m.k[t.idx] == m.n[t.idx])                    # reads of one allele only
    assert 0.005 < held.mean() < 0.1 and one[held].mean() < 0.1 and one[~held].mean() > 0.9


def test_a_large_misplaced_block_is_found_beside_larger_parts(tmp_path):
    # 2.0-3.0 Mb put at 0.5 Mb, parents known: the part up to the chromosome end is linked to nothing either, and
    # setting it apart must not keep the block from being placed
    o, roles = _obs(tmp_path, "f1", 40, 12, True)

    def to(p):
        return np.where((p >= 2_000_000) & (p < 3_000_000), p - 1_500_000, np.where(
            (p >= 500_000) & (p < 2_000_000), p + 1_000_000, p))
    m, tracks = _tracks(_rearranged(o["c1"], to), roles, "f1")
    (f,) = m.fit["misplaced"]
    assert 480_000 < f["start"] < 530_000 and 1_470_000 < f["end"] < 1_520_000
    assert all((t.segment == 0).all() for t in tracks)


def _clean(s, pos, cross="bc"):
    """Markers that show the states s (markers, offspring) without error, the phase given."""
    x = np.where(s == 1, 1.0, -1.0).astype(np.float32)
    n = np.full(s.shape, 10, dtype=np.int32)
    return markers.Markers(chrom="c1", pos=pos, cls=np.full(pos.size, "ab", dtype=object), x=x, n=n,
                           k=np.where(x > 0, n // 2 if cross == "bc" else n, 0).astype(np.int32), locus=np.arange(pos.size, dtype=np.int64),
                           dropped={}, samples=[f"o{i}" for i in range(s.shape[1])],
                           allele=np.ones(pos.size, np.int8), reason=np.full(pos.size, "", dtype=object),
                           fit=dict(phase_known=True))


def test_one_individual_sequenced_twice_is_one_vote():
    # offspring 3 has two crossovers 0.5 Mb apart, and is in the family twice: both copies switch at the same two
    # gaps, which no two sibs do. Counted as two offspring they make the stretch between look foreign, and its markers
    # leave; counted once they say nothing against it
    s, pos = _family(n=12, loci=2000, crossovers=1, seed=5)
    s[800:850, 3] ^= 1
    s = np.c_[s, s[:, 3]]
    m = _clean(s, pos)
    phase.phase_chrom(m, "bc")
    assert (m.reason[800:850] == "unlinked").all() and m.fit["left_out"]
    m = _clean(s, pos)
    (t,) = phase.phase_chrom(m, "bc", once={"o12": "o3"})
    assert m.fit["counted_once"] == {"o12": "o3"} and t.idx.size == pos.size and (t.segment == 0).all()
    assert m.fit["left_out"] == m.fit["set_apart"] == m.fit["misplaced"] == []


def test_one_chromosome_alone_never_makes_two_samples_one():
    # however alike two samples are on one chromosome, whether they are one individual is decided over the whole genome
    # (pipeline._copies): until then both count in the linkage
    s, pos = _family(n=12, loci=2000, crossovers=1, seed=5)
    s[800:850, 3] ^= 1
    s = np.c_[s, s[:, 3]]
    m = _clean(s, pos)
    phase.phase_chrom(m, "bc", copies=[("o12", "o3")])
    ((*_, x),) = m.fit["same_crossovers"]
    assert x >= phase.copy_lod(13) and "counted_once" not in m.fit
    assert (m.reason[800:850] == "unlinked").all()


def test_sibs_with_the_same_haplotypes_stay_two():
    # without a crossover two sibs can have the same genotypes, and one in the same long gap can be chance too; with
    # different ones the pair is no copy at all
    s, pos = _family(n=12, loci=500, crossovers=1, seed=3)
    pos = np.where(np.arange(500) >= 100, pos + 2_000_000, pos)
    s[:, 1] = s[:, 0] = 0
    s[:, 3] = s[:, 2] = np.arange(500) >= 100
    s[:, 4] = (np.arange(500) >= 250) ^ (np.arange(500) >= 400)
    s[:, 5] = (np.arange(500) >= 250) ^ (np.arange(500) >= 405)                      # 50 kb further
    pairs = [("o1", "o0"), ("o3", "o2"), ("o5", "o4")]
    m = _clean(s, pos)
    phase.phase_chrom(m, "bc", copies=pairs)
    (*_, none), (*_, gap), (*_, differ) = m.fit["same_crossovers"]
    assert max(none, gap) < phase.copy_lod(12) and differ is None
    s[:, 5] = s[:, 4]
    m = _clean(s, pos)
    phase.phase_chrom(m, "bc", copies=pairs)
    assert m.fit["same_crossovers"][2][2] >= phase.copy_lod(12)


def test_sibs_whose_crossovers_lie_apart_are_no_copy():
    # seen from the loci where both are sure, two sibs switch together; but each one's own loci place its crossover
    # 20 kb from the other's, which one individual cannot show. Where both are sure they disagree over less than
    # SHORT_TRACT_BP
    s, pos = _family(n=12, loci=600, gap=5_000, crossovers=1, seed=4)
    s[:, 0] = np.arange(600) >= 300
    s[:, 1] = np.arange(600) >= 304
    m = _clean(s, pos)
    phase.phase_chrom(m, "bc", copies=[("o1", "o0")])
    assert m.fit["same_crossovers"] == [("o1", "o0", None)]
    s[:, 1] = s[:, 0]
    m = _clean(s, pos)
    phase.phase_chrom(m, "bc", copies=[("o1", "o0")])
    assert m.fit["same_crossovers"][0][2] is not None


def test_a_crossover_that_many_sibs_share_says_little_of_a_copy():
    # at two hotspots many offspring switch in the same gaps: two sibs whose two crossovers are there are no copy, while
    # two with them in gaps where no other offspring switches are
    s, pos = _family(n=16, loci=500, crossovers=0.5, seed=6)
    for o in range(8):
        s[:, o] = ((np.arange(500) >= 150) ^ (np.arange(500) >= 350)) ^ (o % 2 == 1 and o > 1)
    m = _clean(s, pos)
    phase.phase_chrom(m, "bc", copies=[("o1", "o0")])
    ((*_, hot),) = m.fit["same_crossovers"]
    s[:, 2:8] = _family(n=16, loci=500, crossovers=0.5, seed=7)[0][:, 2:8]
    m = _clean(s, pos)
    phase.phase_chrom(m, "bc", copies=[("o1", "o0")])
    ((*_, cold),) = m.fit["same_crossovers"]
    assert hot < phase.copy_lod(16) <= cold


def test_the_evidence_for_a_copy_adds_up_over_the_chromosomes():
    res = [dict(same_crossovers=[("a", "b", 2.0), ("c", "d", 1.0), ("e", "f", 9.0)]), dict(),
           dict(same_crossovers=[("a", "b", 1.5), ("c", "d", 0.5), ("e", "f", None)])]
    assert pipeline._copies(res, 10) == {"a": "b"}


@pytest.mark.parametrize("cross,depth", [("f1", 10.0), ("f1", 2.0), ("bc", 1.5), ("f2", 2.0)])
def test_copies_are_found_in_the_reads(tmp_path, cross, depth):
    sizes = {f"c{i}": 2_000_000 for i in range(1, 6)}
    vcf, truth = simulate_family(cross, 20, sizes, 1e-3, depth, 0.005, seed=5, decoys={"duplicate_sample": True},
                                 parents_in_vcf=False, out=str(tmp_path / "a.vcf.gz"))
    roles = truth.attrs["roles"]
    obs = [observe.read_vcf_chrom(vcf, c, list(roles)) for c in sizes]
    got = markers.copies(obs, roles, False)
    pair = set(truth.attrs["duplicates"][0])
    assert [set(x) for x in got] == [pair]
    (copy, kept), = got
    reads = {x: sum(int(o.ad_ref[:, o.samples.index(x)].sum() + o.ad_alt[:, o.samples.index(x)].sum()) for o in obs)
             for x in (copy, kept)}
    assert reads[kept] >= reads[copy]
    assert markers.copies(obs, {k: v for k, v in roles.items() if k != copy}, False) == []


def test_a_few_turned_markers_in_a_desert_part_nothing(monkeypatch):
    # 1 Mb without markers but for four, which seem to fit only the other way around. Four markers are no sequence of
    # their own: they leave, and the two sides of the desert stay joined
    s, pos = _family(n=40, loci=300, seed=3)
    keep = np.r_[np.arange(100), [110, 135, 160, 185], np.arange(200, 300)]
    calls = []

    def once(*a):
        calls.append(1)
        return [dict(first=100, last=103, kind="turned", lod=9.0, place=None, home=None, agree=None,
                     data=None)] if len(calls) == 1 else []
    monkeypatch.setattr(relocate, "misplaced", once)
    m = _clean(s[keep], pos[keep])
    (t,) = phase.phase_chrom(m, "bc")
    assert (t.segment == 0).all() and t.idx.size > 190 and not np.isin(np.arange(100, 104), t.idx).any()
    assert "unlinked" in m.reason[100:104] and m.fit["set_apart"] == []


def test_a_long_stretch_a_little_less_dense_is_sequence_not_scattered_markers(monkeypatch):
    # 1,800 loci where the rest of the chromosome would have 2,000: the density of sound sequence varies by more than
    # that. The stretch stays, as a segment of its own, and the crossovers inside it are called
    s, pos = _family(n=40, loci=6000, seed=3)
    keep = np.r_[np.arange(2000), np.setdiff1d(np.arange(2000, 4000), np.arange(2005, 4000, 10)), np.arange(4000, 6000)]
    calls = []

    def once(*a):
        calls.append(1)
        return [dict(first=2000, last=3799, kind="turned", lod=5.5, place=None, home=None, agree=None,
                     data=None)] if len(calls) == 1 else []
    monkeypatch.setattr(relocate, "misplaced", once)
    m = _clean(s[keep], pos[keep])
    (t,) = phase.phase_chrom(m, "bc")
    assert np.isin(np.arange(2000, 3800), t.idx).mean() > 0.99 and not (m.reason == "unlinked").any()
    assert [f["kind"] for f in m.fit["set_apart"]] == ["turned"]


def test_a_long_stretch_that_left_is_listed_though_a_little_less_dense():
    pos = np.arange(6000) * 10_000
    keep = np.setdiff1d(np.arange(6000), np.arange(5, 2000, 10))            # the first 2,000 loci, 1 in 10 missing
    m = _clean(np.zeros((keep.size, 4), dtype=int), pos[keep])
    m.reason[:1800] = "unlinked"
    (f,) = phase._gone(m, [["h", np.nonzero(m.reason == "")[0]]], np.ones(keep.size, dtype=bool))
    assert f["markers"] == 1800 and f["kind"] == "unlinked"


def test_a_stretch_found_again_ends_the_search(monkeypatch):
    # a stretch that was set apart and comes back as odd must not be set apart for ever
    s, pos = _family(n=40, loci=300, seed=3)
    calls = []

    def again(*a):
        calls.append(1)
        assert len(calls) < 10
        return [dict(first=100, last=199, kind="turned", lod=9.0, place=None, home=None, agree=None, data=None)]
    monkeypatch.setattr(relocate, "misplaced", again)
    m = _clean(s, pos)
    (t,) = phase.phase_chrom(m, "bc")
    assert len(calls) == 2 and t.segment.tolist() == [0] * 100 + [1] * 100 + [2] * 100
    assert [(f["start"], f["end"], f["markers"], f["kind"]) for f in m.fit["set_apart"]] == [
        (1_000_000, 1_990_001, 100, "turned")]


def test_stretches_that_left_are_listed_but_not_single_markers():
    # 30 foreign loci in a row (0.3 Mb, less than the reach of linkage) leave and are listed; three single ones and a
    # pair leave without a line
    s, pos = _family(n=12, loci=1000, crossovers=1, seed=4)
    rng = np.random.default_rng(5)
    s[400:430] = rng.permutation(12) % 2
    for at in ([100], [200], [700, 701], [800]):
        s[at] = rng.permutation(12) % 2
    m = _clean(s, pos)
    phase.phase_chrom(m, "bc")
    (f,) = m.fit["left_out"]
    assert abs(f["start"] - pos[400]) <= 20_000 and abs(f["end"] - pos[429]) <= 20_000 and 26 <= f["markers"] <= 32


def test_scattered_markers_over_a_desert_are_no_stretch():
    # 8 bad markers are the only ones in 3 Mb between two dense halves: nothing shows that they belong together
    pos = np.r_[np.arange(500) * 10_000, 5_300_000 + np.arange(8) * 300_000, 8_000_000 + np.arange(500) * 10_000]
    for spread, listed in ((1, 0), (30, 1)):
        at = pos.copy()
        at[500:508] = 5_300_000 + (pos[500:508] - 5_300_000) // spread
        m = _clean(np.zeros((1008, 4), dtype=int), at)
        m.reason[500:508] = "unlinked"
        assert len(phase._gone(m, [["h", np.nonzero(m.reason == "")[0]]], np.ones(1008, dtype=bool))) == listed


def test_one_locus_out_of_place_is_no_stretch_to_report(monkeypatch):
    s, pos = _family(n=20, seed=4)
    for last, listed in ((100, 0), (101, 1)):
        found = [[dict(first=100, last=last, kind="place", lod=9.0, place=(250, 251), home=(250, 251), agree=20,
                       data=20)]]
        monkeypatch.setattr(relocate, "misplaced", lambda *a: found.pop() if found else [])
        m = _clean(s, pos)
        phase.phase_chrom(m, "bc")
        assert (m.reason[100:last + 1] == "misplaced").all() and len(m.fit["misplaced"]) == listed


def test_overlapping_stretches_are_listed_once():
    def rec(start, end, lod, place):
        return dict(start=start, end=end, place_start=place, place_end=place + 5, offspring_agree=9, offspring=10,
                    markers=3, lod=lod)
    got = phase._merged([rec(500, 600, 5.0, 10), rec(100, 200, 4.0, 900), rec(150, 260, 8.0, 950)])
    assert [(f["start"], f["end"], f["lod"], f["place_start"]) for f in got] == [(100, 260, 8.0, 950),
                                                                                (500, 600, 5.0, 10)]


# ---------------------------------------------------------------------------------------------------
# what the user is told

def test_the_notes_say_where_a_stretch_fits():
    def said(f):
        (note,) = pipeline._stretch_notes([f], [], [], {"c8": 70_000_000})
        return note
    f = dict(chrom="c8", start=14_933_510, end=14_938_382, markers=20, place_start=20_511_000, place_end=22_020_000,
             offspring_agree=19, offspring=19, lod=5.0)
    assert said(f) == ("The stretch c8:14,933,511-14,938,382 (0.0049 Mb, 20 markers) is inherited like 20.5-22.0 Mb in "
                       "all 19 offspring with data, not like its neighbors. The reference may have it in the wrong "
                       "place; no crossovers are called in it.")
    assert "inherited like 20.511 Mb in 17 of 19 offspring" in said(dict(f, offspring_agree=17, place_end=20_511_100))
    assert "inherited like the chromosome start to 1.2 Mb in" in said(dict(f, place_start=300, place_end=1_200_000))
    assert "inherited like the chromosome start in" in said(dict(f, place_start=0, place_end=1))
    assert "inherited like a place elsewhere on c8 (the offspring do not say which) in" in said(
        dict(f, place_start=20_000_000, place_end=60_000_000))
    many = pipeline._stretch_notes([dict(f, end=f["end"] + i) for i in range(fc.MISPLACED_LIST_MAX + 3)], [], [],
                                   {"c8": 70_000_000})
    assert len(many) == fc.MISPLACED_LIST_MAX + 1
    assert many[-1].startswith("3 shorter stretch(es), 0.015 Mb and 60 markers together, are also inherited like")
    rest = dict(chrom="c8", start=0, end=1_500_000, markers=1010, kind="unlinked")
    out, turned, alone, unclear = pipeline._stretch_notes([], [rest, dict(rest, end=1_000_000, kind="phase_ambiguous")],
                                                             [dict(rest, kind="turned", lod=4.0),
                                                              dict(rest, kind="none", lod=4.0)], {"c8": 70_000_000})
    assert out.startswith("The stretch c8:1-1,500,000 (1.5 Mb, 1,010 markers) is not inherited like the chromosome")
    assert unclear.startswith("1 stretch(es), 1 Mb and 1,010 markers together, have only markers whose phase or parent")
    assert "only the other way around" in turned and "linked to no other part" in alone


def test_a_family_too_small_for_its_reads_is_named():
    sizes = {"c1": 60_000_000, "c2": 40_000_000}
    away = dict(chrom="c1", start=0, end=800_000, markers=500, place_start=5_000_000, place_end=9_000_000,
                offspring_agree=12, offspring=12, lod=5.0)
    loose = dict(chrom="c2", start=0, end=300_000, markers=90, kind="unlinked")
    dim = dict(chrom="c2", start=0, end=4_000_000, markers=900, kind="phase_ambiguous")
    # 1% of the sequence not inherited like its surroundings is still a reference with a few errors
    assert pipeline._small_family(sizes, [away], [dict(loose, end=200_000)], [], 12, True) is None
    msg = pipeline._small_family(sizes, [away], [loose], [], 12, True)
    assert msg.startswith("Caution: 2 stretches, 1.1 Mb together (1.1% of the chromosomes), are not inherited like the "
                          "sequence around them.")
    assert "12 offspring" in msg and "More offspring or deeper reads" in msg and "parent" not in msg
    one = pipeline._small_family(sizes, [dict(away, end=2_000_000)], [], [], 12, True)
    assert one.startswith("Caution: 1 stretch of 2 Mb (2% of the chromosomes) is not inherited like the sequence around "
                          "it. A sound reference has less sequence than that in the wrong place, so it is probably not")
    # 5% of the sequence without a phase is what a sound family can leave; more, or a chromosome without any, is not
    assert pipeline._small_family(sizes, [], [dict(dim, end=5_000_000)], [], 30, False) is None
    msg = pipeline._small_family(sizes, [], [dict(dim, end=5_000_001)], [], 30, False)
    assert msg.startswith("Caution: on 5% of the chromosomes (5 Mb in 1 stretch) the 30 offspring do not show which "
                          "alleles travel together")
    assert "Data of a parent, more offspring or deeper reads" in msg
    msg = pipeline._small_family(sizes, [], [dict(dim, chrom="c1")], ["c2"], 16, False)
    assert "on 44% of the chromosomes (c2 as a whole and 4 Mb in 1 stretch)" in msg
    both = pipeline._small_family(sizes, [away], [loose, dict(dim, end=6_000_000)], [], 16, True)
    assert both.count("Caution:") == 1 and "are not inherited like" in both and "do not show which alleles" in both
    # then the reference is not blamed for each stretch
    (note,) = pipeline._stretch_notes([away], [], [], sizes, doubt=True)
    assert "reference" not in note and note.endswith("not like its neighbors; no crossovers are called in it.")
    (note,) = pipeline._stretch_notes([away], [], [], sizes)
    assert "The reference may have it in the wrong place" in note
    turned = dict(loose, kind="turned", lod=4.0)
    assert "reference" not in "".join(pipeline._stretch_notes([], [], [turned, dict(turned, kind="none")], sizes, doubt=True))
    assert "the reference may have it inverted" in pipeline._stretch_notes([], [], [turned], sizes)[0]


def _run(tmp_path, rows, head, sizes, *more):
    """xocall family on the given VCF rows; its folder and run.json."""
    vcf = str(tmp_path / "m.vcf")
    with open(vcf, "w") as fh:
        fh.write(head + "".join(x for *_, x in sorted(rows, key=lambda x: x[:2])))
    pysam.tabix_index(vcf, preset="vcf", force=True)
    ref, out = str(tmp_path / "ref.fa"), str(tmp_path / "out")
    write_fasta(random_genome(sizes, seed=1), ref)
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "xocall.report.pipeline", None)
        assert cli.main(["family", "-r", ref, "--vcf", vcf + ".gz", "-o", out, *more]) == 0
    with open(os.path.join(out, "details", "run.json")) as fh:
        return out, json.load(fh)


def test_a_stretch_of_unclear_phase_is_in_nocall_but_counts_as_observed(tmp_path):
    ex = model.Exposure({"c1": 1000})
    ex.add("c1", 0, 600, 1.0)
    away = [dict(chrom="c1", start=100, end=200, reason="phase_ambiguous"),
            dict(chrom="c1", start=550, end=700, reason="phase_ambiguous")]
    pipeline._nocall(ex, {}, {}, away, str(tmp_path))
    lines = (tmp_path / "details" / "nocall.bed").read_text().splitlines()
    head = " ".join(x[2:] for x in lines if x.startswith("#"))
    assert "except phase_ambiguous ones" in head and "The stretch counts as observed" in head
    assert [x.split("\t") for x in lines if not x.startswith("#")] == [
        ["c1", "100", "200", "phase_ambiguous"], ["c1", "550", "600", "phase_ambiguous"],
        ["c1", "600", "700", "phase_ambiguous"], ["c1", "700", "1000", "no_observed_offspring"]]


def test_a_foreign_stretch_is_in_nocall_and_in_the_notes(tmp_path):
    # 60 kb of c2 put at 1.2 Mb of c1: too short to be a segment of its own, so its markers leave. The user is told
    sizes = {"c1": 3_000_000, "c2": 1_000_000}
    vcf, truth = simulate_family("f1", 30, sizes, 1e-3, 10.0, 0.005, seed=13, parents_in_vcf=False,
                                 out=str(tmp_path / "a.vcf.gz"))
    rows = []
    with pysam.VariantFile(vcf) as fh:
        head = str(fh.header)
        for rec in fh:
            f = str(rec).split("\t")
            c, p = f[0], int(f[1])
            if c == "c2" and 400_000 < p <= 460_000:
                c, p = "c1", p + 800_000
            elif c == "c1" and p > 1_200_000:
                p += 60_000
            rows.append((c, p, "\t".join([c, str(p)] + f[2:])))
    out, meta = _run(tmp_path, rows, head.replace("length=3000000", "length=3060000"),
                     {"c1": 3_060_000, "c2": 1_000_000}, "--cross", "f1")
    (f,) = meta["extra"]["left_out_stretches"]
    assert f["chrom"] == "c1" and 1_198_000 < f["start"] < 1_210_000 and 1_250_000 < f["end"] < 1_262_000
    said = f"The stretch c1:{f['start'] + 1:,}-{f['end']:,} "
    assert any(x.startswith(said) and "not inherited like the chromosome around it" in x for x in meta["notes"])
    nocall = pd.read_csv(os.path.join(out, "details", "nocall.bed"), sep="\t", header=None, comment="#",
                         names=["chrom", "start", "end", "reason"])
    assert nocall.loc[nocall["reason"] == "unlinked", ["chrom", "start", "end"]].values.tolist() == [
        ["c1", f["start"], f["end"]]]


def test_a_copy_does_not_make_a_shared_breakpoint(tmp_path, monkeypatch):
    # 8 offspring and a copy of one: the copy shows its crossovers a second time, which would look like two offspring
    # with a crossover at the same place, and like more crossovers per offspring in the test of close pairs
    close, seen = qc.close_pairs, []
    monkeypatch.setattr(qc, "close_pairs", lambda *a: seen.append(a) or close(*a))
    sizes = {"c1": 3_000_000, "c2": 3_000_000}
    vcf, truth = simulate_family("bc", 8, sizes, 1e-3, 5.0, 0.005, seed=12, decoys={"duplicate_sample": True},
                                 parents_in_vcf=False, out=str(tmp_path / "a.vcf.gz"))
    with pysam.VariantFile(vcf) as fh:
        head, rows = str(fh.header), [(r.contig, r.pos, str(r)) for r in fh]
    out, meta = _run(tmp_path, rows, head, sizes, "--cross", "bc")
    (copy, orig), = truth.attrs["duplicates"]
    assert set(sum(meta["extra"]["counted_once_in_linkage"].items(), ())) == {copy, orig}
    xo = model.read_crossovers(out)
    assert (xo["unit"].isin([copy, orig])).sum() >= 2 and not (xo["filter"] == "shared_breakpoint").any()
    (table, _, n, twice), = seen
    (out_of_two, _), = meta["extra"]["counted_once_in_linkage"].items()
    assert n == 8 and (twice == (table["unit"] == out_of_two)).all()


def test_only_the_step_that_changed_is_redone(tmp_path, monkeypatch, caplog):
    vcf, truth = simulate_family("bc", 10, {"c1": 1_000_000}, 1e-3, 10.0, 0.005, seed=3, parents_in_vcf=False,
                                 out=str(tmp_path / "a.vcf.gz"))
    with pysam.VariantFile(vcf) as fh:
        head, rows = str(fh.header), [(r.contig, r.pos, str(r)) for r in fh]
    _run(tmp_path, rows, head, {"c1": 1_000_000}, "--cross", "bc")
    ref, again = str(tmp_path / "ref.fa"), ["--vcf", str(tmp_path / "m.vcf.gz"), "-o", str(tmp_path / "out")]
    monkeypatch.setitem(sys.modules, "xocall.report.pipeline", None)
    for what, kept in (("_CALLS_VERSION", {"counts"}), ("_COUNTS_VERSION", set())):
        monkeypatch.setattr(pipeline, what, 10 ** 6)
        assert cli.main(["family", "-r", ref, *again, "--cross", "bc"]) == 0
        with open(tmp_path / "out" / "xocall.log") as fh:
            last = fh.read().split("reading" if not kept else "reusing finished step 'counts'")
        assert len(last) == (3 if not kept else 2), what


def test_a_misplaced_fragment_is_reported_and_left_out_of_the_map(tmp_path):
    # 1.60-1.63 Mb put at 1.2 Mb, from the command line: no crossover at its ends, and nobody observed in it
    size, n = 3_000_000, 30
    vcf, truth = simulate_family("f1", n, {"c1": size}, 5e-4, 10.0, 0.005, seed=11, parents_in_vcf=False,
                                 out=str(tmp_path / "a.vcf.gz"))
    moved, rows = str(tmp_path / "m.vcf"), []
    with pysam.VariantFile(vcf) as fh:
        head = str(fh.header)
        for rec in fh:
            f = str(rec).split("\t")
            p = int(f[1])
            p = p - 400_000 if 1_600_000 < p <= 1_630_000 else p + 30_000 if 1_200_000 < p <= 1_600_000 else p
            rows.append((p, "\t".join([f[0], str(p)] + f[2:])))
    with open(moved, "w") as fh:
        fh.write(head + "".join(x for _, x in sorted(rows, key=lambda x: x[0])))
    pysam.tabix_index(moved, preset="vcf", force=True)
    ref = str(tmp_path / "ref.fa")
    write_fasta(random_genome({"c1": size}, seed=1), ref)
    out = str(tmp_path / "out")
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "xocall.report.pipeline", None)
        assert cli.main(["family", "-r", ref, "--vcf", moved + ".gz", "-o", out, "--cross", "f1"]) == 0
    with open(os.path.join(out, "details", "run.json")) as fh:
        meta = json.load(fh)
    (f,) = meta["extra"]["misplaced"]
    assert f["chrom"] == "c1" and 1_190_000 < f["start"] < f["end"] < 1_240_000
    said = f"The stretch c1:{f['start'] + 1:,}-{f['end']:,} "
    assert any(x.startswith(said) and "is inherited like 1." in x for x in meta["notes"])
    nocall = pd.read_csv(os.path.join(out, "details", "nocall.bed"), sep="\t", header=None, comment="#",
                         names=["chrom", "start", "end", "reason"])
    assert set(nocall["reason"]) == {"misplaced", "no_observed_offspring"}              # every stretch has its reason
    hit = nocall[nocall["reason"] == "misplaced"]
    assert hit[["start", "end"]].values.tolist() == [[f["start"], f["end"]]]
    xo = model.read_crossovers(out)
    ok = xo[xo["filter"] == "PASS"]
    assert len(ok) > 20 and not ((ok["start"] > 1_190_000) & (ok["end"] < 1_240_000)).any()
    status = pd.read_csv(os.path.join(out, "details", "markers.tsv.gz"), sep="\t")["status"]
    assert (status == "misplaced").sum() > 5


def test_large_numbers_in_the_notes_are_plain():
    """Stretches over 100 Mb and a share of 100% are written as plain numbers, not 1.5e+02 or 1e+02%."""
    big = {"c1": 3_400_000_000}
    f = dict(chrom="c1", start=0, end=150_000_000, markers=500, place_start=1_000_000_000, place_end=1_100_000_000,
             offspring_agree=12, offspring=12, lod=5.0)
    (note,) = pipeline._stretch_notes([f], [], [], big)
    assert "(150 Mb, 500 markers)" in note
    msg = pipeline._small_family(big, [f, dict(f, start=200_000_000, end=3_400_000_000)], [], [], 12, True)
    assert "2 stretches, 3,350 Mb together (99% of the chromosomes)" in msg
    one = pipeline._small_family({"c1": 150_000_000}, [f], [], [], 12, True)
    assert one.startswith("Caution: 1 stretch of 150 Mb (100% of the chromosomes) is not inherited")
    whole = pipeline._small_family({"c1": 150_000_000}, [], [], ["c1"], 12, True)
    assert "on 100% of the chromosomes (c1 as a whole)" in whole
    assert not re.search(r"e[+-]\d", msg + one + whole + note)
    assert pipeline._plain(0.0049) == "0.0049" and pipeline._plain(1.1) == "1.1" and pipeline._plain(99.75) == "100"
