import numpy as np
import pytest

from xocall.family import call, power
from xocall.simulate.family import simulate_family

from test_family_call import SIZES, TOL, run_calls


def test_planted_recall_reported(tmp_path):
    vcf, truth = simulate_family("bc", 30, SIZES, 1e-3, 10.0, 0.005, seed=51, out=str(tmp_path / "p.vcf.gz"))
    res = run_calls(vcf, truth, "bc")
    rows = []
    for c, (m, tracks, tc) in res.items():
        em = call.fit_emissions(m, tracks, "bc")
        pw = power.planted(m, tracks, tc, "bc", em, 100, seed=7)
        assert list(pw.columns) == power.COLUMNS
        assert pw["chrom"].tolist() == [c] and pw["n_planted"].iloc[0] == 100
        again = power.planted(m, tracks, tc, "bc", em, 100, seed=7)
        assert again.equals(pw)
        rows.append(pw)
    for pw in rows:
        r = pw.iloc[0]
        assert 30 <= r["n_detectable"] <= 70                 # about half of the joins change haplotype
        assert r["recall"] >= 0.9
        assert r["false_hit"] <= 0.05
        assert 0 < r["median_width"] < 5_000


def test_planted_without_calls_is_empty():
    import pandas as pd
    from xocall.family.markers import Markers
    m = Markers(chrom="c1", pos=np.zeros(0, np.int64), cls=np.zeros(0, dtype=object), x=np.zeros((0, 3), np.float32),
                n=np.zeros((0, 3), np.int32), k=np.zeros((0, 3), np.int32), locus=np.zeros(0, np.int64), dropped={},
                samples=["a", "b", "c"], fit={"het_dispersion": 0.0, "gt_only": False, "phase_error": 0.01})
    em = call.fit_emissions(m, [], "bc")
    tc = call.call_chrom(m, [], "bc", em, 1e-6)
    pw = power.planted(m, [], tc, "bc", em, 50, seed=1)
    assert list(pw.columns) == power.COLUMNS and len(pw) == 1 and pw["n_planted"].iloc[0] == 0
    assert isinstance(pw, pd.DataFrame)


def _real_recall(res, truth, cross):
    """True crossovers inside each offspring's own exposure that got a PASS call of that offspring and track
    within TOL: (found, total)."""
    found = total = 0
    for c, (_, _, tc) in res.items():
        p = tc.crossovers[tc.crossovers["filter"] == "PASS"]
        t = truth[truth["chrom"] == c]
        for u, tr, s0, e0, _ in tc.observable:
            want = t["track"] if cross == "f1" else call.track_label(cross, "cross")
            x = t[(t["unit"] == u) & (want == tr) & (t["pos"] >= s0) & (t["pos"] < e0)]["pos"].to_numpy()
            q = p[(p["unit"] == u) & (p["track"] == tr)]
            s, e = q["start"].to_numpy(), q["end"].to_numpy()
            used = np.zeros(len(q), dtype=bool)
            for v in x:
                d = np.where(v < s, s - v, np.where(v > e, v - e, 0)).astype(float)
                d[used] = np.inf
                total += 1
                if d.size and d.min() <= TOL:
                    used[int(d.argmin())] = True
                    found += 1
    return found, total


@pytest.mark.parametrize("cross", ["f1", "f2"])
def test_power_matches_truth_in_thin_data(tmp_path, cross):
    """1x, one marker per 10 kb: joins where a donor's state is not known (inside its own crossover interval,
    or a weak stretch) are the hard ones. Scored with the chance that the two donors differ, the planted
    recall is within 5 points of the share of real crossovers found inside the offspring's own exposure
    (left out, they make it read 8-11 points high). Three families are pooled: how many real
    crossovers lie close to another one of the same meiosis (pairs closer than about 300 kb are not seen here)
    varies between families by chance, by 3-4 points of recall."""
    sizes = {f"c{i}": 3_000_000 for i in range(1, 5)}
    hits = det = 0.0
    found = total = 0
    for seed in (401, 402, 403):
        vcf, truth = simulate_family(cross, 60, sizes, 1e-4, 1.0, 0.005, seed=seed,
                                     out=str(tmp_path / f"t{seed}.vcf.gz"))
        res = run_calls(vcf, truth, cross, chroms=sizes)
        for c, (m, tracks, tc) in res.items():
            em = call.fit_emissions(m, tracks, cross)
            pw = power.planted(m, tracks, tc, cross, em, 200, seed=1).iloc[0]
            if pw["n_detectable"] > 0:
                hits += pw["recall"] * pw["n_detectable"]
                det += pw["n_detectable"]
        f, t = _real_recall(res, truth, cross)
        found, total = found + f, total + t
    assert total >= 900
    assert abs(hits / det - found / total) <= 0.05, (hits / det, found / total)


def test_unknown_states_weighted_by_the_chance_they_differ():
    assert power.differ_chance("bc") == 0.5 and power.differ_chance("f1") == 0.5
    assert power.differ_chance("f2") == 5 / 8
    h = 1 / 32
    assert np.isclose(power.differ_chance("ril", h), 1 - 2 * ((1 - h) / 2) ** 2 - h ** 2)
