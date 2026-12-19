"""Molecules read twice (pool/copies.py): found by both ends, against what chance gives at the depth of the pool."""
import os

import numpy as np
import pandas as pd
import pytest

from xocall import cli, model
from xocall.pool import _constants as K
from xocall.pool import copies, pipeline
from xocall.simulate.genome import random_genome
from xocall.simulate.pool import simulate_pool


def _molecules(n, size, rng, length=10_000, sd=0.5):
    """Starts, ends and strands of independent molecules: starts anywhere, lengths log-normal (all alike at sd 0)."""
    s = rng.integers(0, size, n)
    return s, s + np.maximum(100, length * np.exp(sd * rng.normal(size=n))).astype(np.int64), rng.random(n) < 0.5


def _copies(s, e, rev, share, rng, spread=30, opposite=True):
    """The molecules with a second read of a share of them, both ends up to `spread` bp off; and for each read the number
    of its molecule."""
    i = np.flatnonzero(rng.random(s.size) < share)
    off = lambda: rng.integers(-spread, spread + 1, i.size)
    return (np.r_[s, s[i] + off()], np.r_[e, e[i] + off()], np.r_[rev, ~rev[i] if opposite else rev[i]],
            np.r_[np.arange(s.size), i])


def _run(parts, error=None):
    """Second copies of one or more sequences, each given as (starts, ends, strands)."""
    nears = [copies.near(*p) for p in parts]
    f = copies.fit(nears)
    out = [copies.second_copies(n, f, p[1] - p[0], np.full(p[0].size, np.nan) if error is None else error)
           for n, p in zip(nears, parts)]
    return [k for k, _ in out], sum(x for _, x in out), f


@pytest.mark.parametrize("depth, length, sd", [(40, 10_000, 0.5), (2000, 5000, 0.3), (1000, 5000, 0.0), (300, 15_000, 0.1)])
def test_no_copies(depth, length, sd):
    """Pools without copies, also deep ones of short fragments and of fragments all of one length: the pairs near each
    other are as many as chance is said to give, and reads are lost only where a count scatters beyond its 95%
    interval, fewer than one in a thousand."""
    rng = np.random.default_rng(depth)
    lost, seen, chance, n = 0, 0, 0.0, 0
    for _ in range(5):
        size = 3_000_000 if depth < 1000 else 200_000
        mol = _molecules(int(depth * size / length), size, rng, length, sd)
        (kept,), _, f = _run([mol])
        lost += (kept >= 0).sum()
        seen += np.bincount(copies.near(*mol).pairs[:, 2], minlength=2 * copies.SHELLS).sum()
        chance += f.chance.sum() * mol[0].size / 2
        n += mol[0].size
    assert abs(seen - chance) <= 5 * np.sqrt(chance) + 0.02 * chance and lost <= 1e-3 * n, (seen, chance, lost, n)


@pytest.mark.parametrize("depth, opposite", [(10, True), (40, True), (40, False), (200, True)])
def test_copies_found(depth, opposite):
    """7% of the molecules read twice, on either strand: nearly all second copies are found, and the reads lost with them
    that are molecules of their own are as few as expected."""
    rng = np.random.default_rng(depth + opposite)
    size = 20_000_000
    s, e, rev, mol = _copies(*_molecules(int(depth * size / 10_000), size, rng), 0.07, rng, opposite=opposite)
    (kept,), lost, _ = _run([(s, e, rev)])
    again = np.flatnonzero(kept >= 0)
    right = mol[again] == mol[kept[again]]
    n = mol.size - np.unique(mol).size
    assert right.sum() >= 0.95 * n
    wrong = int((~right).sum())
    assert wrong <= lost + 4 * np.sqrt(lost + 1) and lost <= 0.01 * mol.size, (wrong, lost, mol.size)
    assert np.unique(mol[kept < 0]).size >= np.unique(mol).size - wrong           # one read of each molecule is left


def test_chance_follows_the_local_depth():
    """As many reads again in one place, 400 times as deep: reads there end alike by chance, and are not taken for copies,
    while the copies among all other reads are found, as if that place were not there."""
    rng = np.random.default_rng(8)
    s, e, rev, mol = _copies(*_molecules(8000, 20_000_000, rng, 5000, 0.1), 0.05, rng)
    ds, de, drev = _molecules(8000, 100_000, rng, 5000, 0.1)
    (kept,), _, _ = _run([(np.r_[s, ds + 30_000_000], np.r_[e, de + 30_000_000], np.r_[rev, drev])])
    assert (kept[:s.size] >= 0).sum() > 0.9 * (s.size - np.unique(mol).size)
    assert (kept[s.size:] >= 0).mean() < 0.01


def test_the_better_read_stays():
    """Of a molecule read three times the read with the fewest expected errors stays; without base qualities the longest."""
    rng = np.random.default_rng(4)
    s, e, rev, mol = _copies(*_molecules(3000, 30_000_000, rng), 0.3, rng)
    i = np.flatnonzero(np.bincount(mol, minlength=3000) == 2)[:100]                # a third read of some
    first = np.array([np.flatnonzero(mol == x)[0] for x in i])
    s, e, rev, mol = np.r_[s, s[first] + 5], np.r_[e, e[first] - 5], np.r_[rev, ~rev[first]], np.r_[mol, i]
    error = rng.random(s.size) * 0.1
    for err, key in ((error, error), (None, -(e - s))):
        (kept,), _, _ = _run([(s, e, rev)], err)
        three = [np.flatnonzero(mol == x) for x in i]
        assert np.mean([kept[x].max() in x and kept[x[np.argmin(key[x])]] == -1 and (kept[x] >= 0).sum() == 2
                        for x in three]) > 0.95


def test_only_reads_that_can_show_a_crossover(tmp_path):
    """Copies are looked for among reads in one piece and longer than two shortest sides: the others show no crossover,
    and many short ones would change what chance is said to give."""
    rng = np.random.default_rng(6)
    s, e, rev, _ = _copies(*_molecules(3000, 30_000_000, rng, 9000, 0.1), 0.3, rng)
    short, split = np.arange(s.size) % 3 == 1, np.arange(s.size) % 3 == 2
    e = np.where(short, s + 2 * K.MIN_SIDE_BP, e)
    path = str(tmp_path / "a.npz")
    np.savez(path, first=np.array([0, s.size]), supp=split, start=s, end=e, mol_start=s, mol_end=e, reverse=rev,
             error=np.full(s.size, 0.01), names=np.array([f"r{i}".encode() for i in range(s.size)]))
    piece = pipeline.Piece("c", 0, 40_000_000, 0, 0, 0, 0)
    rows, _, looked = pipeline._mark_copies("x", {path: [piece]})
    assert looked == (~short & ~split).sum() and len(rows) > 30
    assert all((~short & ~split)[int(x[k][1:])] for x in rows for k in (1, 5))


def test_few_reads():
    """No reads, one read and two reads alike: nothing is left out, for two alike are no evidence of a habit."""
    none = np.zeros(0, np.int64)
    assert _run([(none, none, none.astype(bool))])[0][0].size == 0
    assert (_run([(np.array([5]), np.array([9000]), np.array([True]))])[0][0] == -1).all()


@pytest.fixture(scope="module")
def twice(tmp_path_factory):
    d = tmp_path_factory.mktemp("twice")
    p = simulate_pool(random_genome({"a": 600_000, "b": 300_000}, seed=81), hap_div=0.005, n_reads=1500, read_len=15_000,
                      error=0.01, co_rate_per_bp=1e-5, chimera_frac=0.02, seed=82, outdir=str(d / "sim"), read_twice=0.15,
                      length_sd=0.4)
    out = str(d / "out")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipeline.K, "CHUNK_READS", 300)                   # the two reads of some molecules fall in two jobs
        assert cli.main(["pool", "-r", p["ref"], "--pool", f"pollen={p['pool']}", "--control", f"leaf={p['control']}",
                         "--parent1", p["hap1"], "--parent2", p["hap2"], "-o", out, "-t", "4"]) == 0
    return p, out


def test_run_with_molecules_read_twice(twice):
    """A pool with 15% of its molecules read twice: the second reads are listed, a crossover on such a molecule is called
    once, and the rate's interval holds the planted rate."""
    p, out = twice
    truth = pd.read_csv(p["truth"], sep="\t")
    s = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").set_index("sample")
    t = pd.read_csv(os.path.join(out, "details", "read_twice.tsv"), sep="\t")
    assert list(t.columns) == pipeline.COPY_COLUMNS
    mol = lambda x: x.str.removesuffix("_again")
    assert t.groupby("sample").size().to_dict() == s["read_twice"].to_dict() and (s["read_twice"] > 100).all()
    assert (mol(t["read"]) == mol(t["kept"])).mean() > 0.97 and (t["read"] != t["kept"]).all()
    long = truth[(truth["kind"] == "read_twice") & (truth["end"] - truth["pos"] > 8000)]
    cx = pd.read_csv(os.path.join(out, "details", "complex_reads.tsv"), sep="\t", comment="#")
    split = set(mol(cx.loc[cx["reason"] == "supplementary", "read"]))
    long = long[~mol(long["read"]).isin(split)]
    assert mol(long["read"]).isin(mol(t["read"])).mean() > 0.95
    xo = model.read_crossovers(out)
    planted = truth[truth["kind"] == "crossover"]
    assert mol(xo["unit"]).is_unique and len(xo) > 40
    both = planted[planted["read"].str.endswith("_again")]
    assert mol(both["read"]).isin(mol(xo["unit"])).sum() >= 4               # some crossovers were there to count twice
    m, r = model.read_meta(out), s.loc["pollen"]
    assert r["crossovers_per_mb_lower"] < 10 < r["crossovers_per_mb_upper"]
    assert m.extra["read_twice"] == r["read_twice"] and any("read_twice.tsv" in n for n in m.notes)
