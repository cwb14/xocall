import numpy as np
import pandas as pd
import pytest
from scipy import stats

from xocall import model
from xocall.family import _constants as fc
from xocall.family import call, qc
from xocall.simulate.family import simulate_family

from test_family_call import SIZES, all_calls, run_calls


def _exposure(res, sizes):
    ex = {}
    for c, (_, _, tc) in res.items():
        for unit, track, s, e, w in tc.observable:
            ex.setdefault(track, model.Exposure(sizes)).add(c, s, e, w)
    return ex


def _per_unit(res):
    """The per-offspring table the pipeline hands to qc.flag: reads and loci of the allele an offspring should
    lack in its long homozygous blocks, and its exposure (meioses x bp it could show a crossover in)."""
    units = sorted({u for _, _, tc in res.values() for u in tc.crossovers["unit"]} |
                   {o[0] for _, _, tc in res.values() for o in tc.observable})
    acc = {u: [0, 0, 0.0, 0] for u in units}
    het = {u: [0.0] * len(call.HET_EVIDENCE) for u in units}
    expo = {u: 0.0 for u in units}
    for _, _, tc in res.values():
        for u, v in tc.params["allele_balance"].items():
            if u in acc:
                for i, x in enumerate(v):
                    acc[u][i] += x
        for u, v in tc.params["het_evidence"].items():
            if u in het:
                for i, x in enumerate(v):
                    het[u][i] += x
        for u, _, s, e, w in tc.observable:
            expo[u] += (e - s) * w
    out = pd.DataFrame({"unit": units, "wrong_reads": [acc[u][0] for u in units],
                        "hom_reads": [acc[u][1] for u in units], "wrong_loci": [acc[u][2] for u in units],
                        "hom_loci": [acc[u][3] for u in units], "exposure": [expo[u] for u in units]})
    for i, col in enumerate(call.HET_EVIDENCE):
        out[col] = [het[u][i] for u in units]
    return out


def _morgans(res):
    """Genetic length per meiosis of each chromosome (fitted rate times its marked stretch), as the pipeline
    hands it to qc.flag."""
    return [call.genetic_length(tc, m.pos) for m, _, tc in res.values()]


def _error(res):
    """The fitted genotype error the pipeline passes to qc.flag: the median over chromosomes and tracks."""
    return float(np.median([v["error"] for _, _, tc in res.values() for v in tc.params.values()
                            if isinstance(v, dict) and "error" in v]))


def _joints(res):
    return [(c,) + tuple(j) for c, (_, _, tc) in res.items() for j in tc.params["joints"]]


@pytest.mark.parametrize("cross", ["bc", "f1", "f2"])
def test_shared_breakpoint_flagged(tmp_path, cross):
    n = 40 if cross != "f2" else 30
    vcf, truth = simulate_family(cross, n, SIZES, 1e-3, 10.0, 0.005, seed=41,
                                 decoys={"shared_break": 2, "shared_break_frac": 0.5}, out=str(tmp_path / "s.vcf.gz"))
    res = run_calls(vcf, truth, cross)
    xo, units = qc.flag(all_calls(res), _per_unit(res), _exposure(res, SIZES), cross, joints=_joints(res))
    brk = truth.attrs["shared_breaks"]
    assert len(brk) == 2
    for _, b in brk.iterrows():
        at = xo[(xo["chrom"] == b["chrom"]) & (xo["start"] <= b["pos"]) & (xo["end"] >= b["pos"])]
        assert len(at) >= 0.5 * b["n_units"]
        assert (at["filter"] == "shared_breakpoint").mean() >= 0.9
    # real crossovers away from the planted points keep their filter
    away = np.ones(len(xo), dtype=bool)
    for _, b in brk.iterrows():
        away &= ~((xo["chrom"] == b["chrom"]) & (xo["start"] <= b["pos"] + 20_000) & (xo["end"] >= b["pos"] - 20_000))
    assert (xo.loc[away, "filter"] == "shared_breakpoint").mean() < 0.02
    # the flagged sites are listed, and the exposure loses them
    _, sites = qc.shared_sites(all_calls(res), _exposure(res, SIZES), _joints(res))
    assert list(sites.columns) == qc.SITE_COLUMNS
    assert sites["flagged"].sum() >= 2


def _table(rng, n_units, per_unit, size, morgans, pieces, spacing, track="A"):
    """Crossovers of n_units offspring (per_unit meioses each) along a landscape, each called in the marker gap
    holding it (markers every `spacing` bp); and the exposure of the family."""
    mk = np.arange(spacing // 2, size, spacing)
    x = np.array(sorted({0, size} | {v for a, b, _ in pieces for v in (a, b)}), dtype=np.float64)
    mid = (x[:-1] + x[1:]) / 2
    rate = np.ones(mid.size)
    for a, b, f in pieces:
        rate[(mid >= a) & (mid < b)] = f
    cum = np.r_[0.0, np.cumsum(rate * np.diff(x))]
    rows = []
    for u in range(n_units):
        for _ in range(per_unit):
            for g in rng.random(rng.poisson(morgans)):
                pos = int(np.interp(g, cum / cum[-1], x))
                i = int(np.searchsorted(mk, pos))
                if 0 < i < mk.size:
                    s, e = int(mk[i - 1]) + 1, int(mk[i])
                    rows.append(dict(chrom="c1", start=s, end=e, mid=(s + e) // 2, width=e - s, design="family",
                                     unit=f"u{u:04d}", track=track, left_state="a", right_state="b", support_left=10,
                                     support_right=10, lod=8.0, filter="PASS", event_id=f"{u}:{len(rows)}", pos=pos))
    ex = model.Exposure({"c1": size})
    ex.add("c1", np.array([mk[0] + 1]), np.array([mk[-1]]), float(n_units * per_unit))
    return pd.DataFrame(rows), {track: ex}


@pytest.mark.parametrize("n_units,per_unit,hot_cm,width,spacing,pieces_of", [
    (200, 2, 1.0, 2_000, 5_000, None),         # F2, 1 cM hotspot in 2 kb, 5-kb intervals
    (500, 2, 1.0, 2_000, 5_000, None),
    (1000, 1, 0.5, 2_000, 5_000, None),        # backcross of 1,000, 0.5 cM hotspot
    (500, 2, None, None, 5_000, "arms"),       # distal arms at 8x the mean
])
def test_hotspots_are_not_shared_breakpoints(n_units, per_unit, hot_cm, width, spacing, pieces_of):
    """Real hotspots and high-rate arms; 20 replicate chromosomes pooled, as a hotspot holds only a few
    crossovers of one chromosome."""
    rng = np.random.default_rng(7)
    size, morgans = 4_000_000, 1.0
    if pieces_of == "arms":
        pieces = [(0, 400_000, 8.0), (size - 400_000, size, 8.0)]
        hot = [(0, 400_000), (size - 400_000, size)]
    else:
        share = hot_cm / 100 / morgans          # of the genetic length, at rate f in `width` bp
        f = share * (size - width) / ((1 - share) * width)
        pieces = [(2_000_000, 2_000_000 + width, f)]
        hot = [(2_000_000, 2_000_000 + width)]
    n_hot = n_hot_flagged = n_all = n_flagged = 0
    for _ in range(20):
        xo, ex = _table(rng, n_units, per_unit, size, morgans, pieces, spacing)
        in_hot = np.zeros(len(xo), dtype=bool)
        for a, b in hot:
            in_hot |= ((xo["pos"] >= a) & (xo["pos"] < b)).to_numpy()
        flagged, _ = qc.shared_sites(xo.drop(columns="pos"), ex)
        n_hot += in_hot.sum()
        n_hot_flagged += flagged[in_hot].sum()
        n_all += flagged.size
        n_flagged += flagged.sum()
    assert n_hot >= 60
    assert n_hot_flagged / n_hot <= 0.05 and n_flagged / n_all <= 0.05


def test_four_of_nineteen_in_one_gap_flagged():
    rng = np.random.default_rng(8)
    xo, ex = _table(rng, 19, 1, 30_000_000, 1.0, [], 20_000)
    s, e = 15_000_001, 15_020_000
    extra = [dict(chrom="c1", start=s, end=e, mid=(s + e) // 2, width=e - s, design="family", unit=f"u{u:04d}",
                  track="A", left_state="a", right_state="b", support_left=10, support_right=10, lod=8.0,
                  filter="PASS", event_id=f"x{u}", pos=s + 5) for u in (1, 4, 9, 13)]
    xo = pd.concat([xo[(xo["end"] <= s) | (xo["start"] >= e)], pd.DataFrame(extra)], ignore_index=True)
    flagged, sites = qc.shared_sites(xo.drop(columns="pos"), ex)
    assert flagged[xo["start"] == s].all() and flagged.sum() == 4
    row = sites[sites["flagged"]].iloc[0]
    assert row["k"] == 4 and row["n"] == 19 and row["p"] < 0.05


def test_artifacts_do_not_raise_the_background():
    """19 sibs, about one crossover each on a 30-Mb chromosome, plus ten shared artifacts (9 sibs each, 20-kb
    intervals) and one in a marker-poor stretch (8 sibs, 1.2-Mb intervals). The ten narrow ones are flagged
    although each has others in its flanks. The wide one is tested, but its flanks reach the other artifacts
    (the flank rate counts every other crossover, so that it cannot cascade): in a gap of 4 cM at the mean
    rate, a share of 8 in 19 is not told from recombination there, and it is not flagged (a stated limit)."""
    rng = np.random.default_rng(9)
    xo, ex = _table(rng, 19, 1, 30_000_000, 1.0, [], 20_000)
    extra = []
    for j, (s, w) in enumerate([(1_000_001 + 2_000_000 * i, 20_000) for i in range(10)] + [(26_000_001, 1_200_000)]):
        for u in rng.choice(19, 8 if w > 20_000 else 9, replace=False):
            extra.append(dict(chrom="c1", start=s, end=s + w - 1, mid=s + w // 2, width=w - 1, design="family",
                              unit=f"u{u:04d}", track="A", left_state="a", right_state="b", support_left=10,
                              support_right=10, lod=8.0, filter="PASS", event_id=f"x{j}{u}", pos=s + 5))
    xo = pd.concat([xo, pd.DataFrame(extra)], ignore_index=True)
    flagged, sites = qc.shared_sites(xo.drop(columns="pos"), ex)
    wide = (xo["start"] == 26_000_001).to_numpy()
    narrow = np.r_[np.zeros(len(xo) - len(extra), dtype=bool), np.ones(len(extra), dtype=bool)] & ~wide
    assert flagged[narrow].all() and narrow.sum() == 90
    assert flagged[:len(xo) - len(extra)].mean() < 0.1
    assert (sites["start"] == 26_000_001).sum() == 1


def _arms_table(rng, n_units, per_unit, size, morgans, pieces, n_markers, track="A"):
    """As _table, with markers at random positions (exponential gaps, as in array or GBS maps)."""
    mk = np.sort(rng.choice(size, n_markers, replace=False))
    x = np.array(sorted({0, size} | {v for a, b, _ in pieces for v in (a, b)}), dtype=np.float64)
    mid = (x[:-1] + x[1:]) / 2
    rate = np.ones(mid.size)
    for a, b, f in pieces:
        rate[(mid >= a) & (mid < b)] = f
    cum = np.r_[0.0, np.cumsum(rate * np.diff(x))]
    rows = []
    for u in range(n_units):
        for _ in range(per_unit):
            for g in rng.random(rng.poisson(morgans)):
                pos = int(np.interp(g, cum / cum[-1], x))
                i = int(np.searchsorted(mk, pos))
                if 0 < i < mk.size:
                    rows.append(_row(u, int(mk[i - 1]) + 1, int(mk[i]), track, len(rows), pos))
    ex = model.Exposure({"c1": size})
    ex.add("c1", np.array([mk[0] + 1]), np.array([mk[-1]]), float(n_units * per_unit))
    return pd.DataFrame(rows), {track: ex}, mk


def _row(u, s, e, track, j, pos, filt="PASS"):
    return dict(chrom="c1", start=s, end=e, mid=(s + e) // 2, width=e - s, design="family", unit=f"u{u:04d}",
                track=track, left_state="a", right_state="b", support_left=10, support_right=10, lod=8.0,
                filter=filt, event_id=f"x{u}:{j}", pos=pos)


def _misjoin(xo, s, e, units, track="A", tag="m"):
    """Rows of a misjoin: the listed meioses (unit index; two meioses of one unit count twice) all switch in
    [s, e). Returns the table and the mask of the misjoin's rows."""
    extra = pd.DataFrame([_row(u, s, e, track, f"{tag}{j}", s + 5) for j, u in enumerate(units)])
    out = pd.concat([xo, extra], ignore_index=True)
    mask = np.zeros(len(out), dtype=bool)
    mask[len(xo):] = True
    return out, mask


@pytest.mark.parametrize("arm_x,n_markers,n_units", [(5.0, 100, 500), (3.0, 50, 500), (5.0, 50, 200)])
def test_sparse_markers_and_high_rate_arms_not_flagged(arm_x, n_markers, n_units):
    """A crop map: 100 Mb and 100 cM, markers 1-2 Mb apart at random (array or GBS), the distal 15 Mb at
    each end at 3-5x the rest, F2-like (two meioses per unit), no artifact. A marker gap in an arm holds several
    cM of real recombination: the background of a cluster is its own neighborhood's rate, so real crossovers
    there are not taken for an artifact (the chromosome mean flagged 8-13% of them)."""
    rng = np.random.default_rng(10)
    size = 100_000_000
    pieces = [(0, 15_000_000, arm_x), (size - 15_000_000, size, arm_x)]
    fl = tot = 0
    for _ in range(3):
        xo, ex, _ = _arms_table(rng, n_units, 2, size, 1.0, pieces, n_markers)
        flagged, _ = qc.shared_sites(xo.drop(columns="pos"), ex)
        fl += int(flagged.sum())
        tot += flagged.size
    assert fl / tot <= 0.05, fl / tot


@pytest.mark.parametrize("arm_x", [1.0, 5.0])
def test_misjoin_in_sparse_markers_flagged(arm_x):
    """Half of 400 meioses switching in one 1-Mb marker gap in the middle of the chromosome (a misjoin), with
    and without high-rate arms elsewhere: flagged in every replicate."""
    rng = np.random.default_rng(11)
    size = 100_000_000
    pieces = [(0, 15_000_000, arm_x), (size - 15_000_000, size, arm_x)] if arm_x != 1 else []
    for _ in range(5):
        xo, ex, mk = _arms_table(rng, 200, 2, size, 1.0, pieces, 100)
        i = int(np.searchsorted(mk, 50_000_000))
        who = rng.choice(400, 200, replace=False) // 2
        xo, mj = _misjoin(xo, int(mk[i - 1]) + 1, int(mk[i]), who)
        flagged, _ = qc.shared_sites(xo.drop(columns="pos"), ex)
        assert flagged[mj].mean() >= 0.9


def test_two_misjoins_300_kb_apart_flagged():
    """Two misjoins, each in half of 80 meioses, 300 kb apart on a 4-Mb chromosome with markers every 5 kb:
    the neighbor of each is in the other's flank, and both are still flagged."""
    rng = np.random.default_rng(12)
    for _ in range(5):
        xo, ex = _table(rng, 40, 2, 4_000_000, 1.0, [], 5_000)
        xo, m1 = _misjoin(xo, 1_500_001, 1_505_000, rng.choice(80, 40, replace=False) // 2, tag="a")
        xo, m2 = _misjoin(xo, 1_800_001, 1_805_000, rng.choice(80, 40, replace=False) // 2, tag="b")
        m1 = np.r_[m1, np.zeros(len(xo) - len(m1), dtype=bool)]
        flagged, sites = qc.shared_sites(xo.drop(columns="pos"), ex)
        assert flagged[m1].all() and flagged[m2].all()
        assert flagged[~(m1 | m2)].mean() < 0.05


def test_only_rows_the_exposure_vouches_for_are_tested():
    """A thin end: nine offspring have a call in one wide interval near the end of the chromosome, but only three
    are PASS (five low_support, one near_end), and the exposure there counts only the few offspring whose own
    loci reach the evidence. Only PASS rows are tested and counted, against the exposure that holds them: no
    site. A cluster with more switching meioses than the exposure observes there is not tested at all."""
    rng = np.random.default_rng(13)
    size = 3_000_000
    rows = []
    for u in range(40):                                        # one crossover each in the well observed part
        p = int(rng.integers(0, 2_000_000))
        rows.append(_row(u, p - 2_500, p + 2_500, "A", 0, p))
    s, e = 2_151_688, 2_559_556
    for j, f in enumerate(["PASS"] * 3 + ["near_end"] + ["low_support"] * 5):
        rows.append(_row(40 + j, s, e, "A", 1, s + 1000, filt=f))
    ex = model.Exposure({"c1": size})
    ex.add("c1", np.zeros(40, np.int64), np.full(40, 2_100_000))
    ex.add("c1", np.full(5, 2_100_000), np.full(5, size))       # few offspring observe the end
    xo = pd.DataFrame(rows).drop(columns="pos")
    flagged, sites = qc.shared_sites(xo, {"A": ex})
    assert not flagged.any()
    at = sites[(sites["start"] < e) & (sites["end"] > s)]
    assert len(at) == 1 and at["k"].iloc[0] == 3 and at["n"].iloc[0] == 5
    # five PASS rows where the exposure counts three meioses: the two counts disagree, nothing is tested
    ex2 = model.Exposure({"c1": size})
    ex2.add("c1", np.zeros(40, np.int64), np.full(40, 2_100_000))
    ex2.add("c1", np.full(3, 2_100_000), np.full(3, size))
    xo2 = pd.DataFrame(rows[:40] + [_row(60 + j, s, e, "A", 1, s) for j in range(5)]).drop(columns="pos")
    flagged, sites = qc.shared_sites(xo2, {"A": ex2})
    assert not flagged.any() and not ((sites["start"] < e) & (sites["end"] > s)).any()


def test_joint_test():
    # half of 19 offspring switching at a joint with no support: the joint is wrong
    assert qc.joint_test(9, 19, 20_000, 3e-8, 0.0)
    # one offspring switching at a well supported joint: a crossover
    assert not qc.joint_test(1, 19, 20_000, 3e-8, 6.0)


def test_duplicate_samples_merged(tmp_path):
    sizes = {f"c{i}": 600_000 for i in range(1, 6)}           # five chromosomes
    vcf, truth = simulate_family("f1", 30, sizes, 1e-3, 10.0, 0.005, seed=42, decoys={"duplicate_sample": True},
                                 out=str(tmp_path / "d.vcf.gz"))
    res = run_calls(vcf, truth, "f1", chroms=sizes)
    grid = qc.grid({c: m.pos[np.concatenate([t.idx for t in tr])] for c, (m, tr, _) in res.items()})
    blocks = pd.concat([tc.blocks for _, _, tc in res.values()], ignore_index=True)
    xo = all_calls(res)
    pairs = qc.duplicates(qc.states_on_grid(blocks, grid))
    (copy, orig), = truth.attrs["duplicates"]
    assert {pairs[0][0], pairs[0][1]} == {copy, orig}
    v = qc.same_individual(blocks, copy, orig, "f1")
    assert v["verdict"] == "duplicate" and v["contradicted_bp"] == 0 and v["chance"] < 1e-3
    # every other pair that passes the screen is told apart, or left as it is
    for a, b, _ in pairs[1:]:
        assert qc.same_individual(blocks, a, b, "f1")["verdict"] != "duplicate"


@pytest.mark.parametrize("cross,n_chrom,morgans", [("f2", 1, 1.0), ("f1", 1, 1.0), ("f1", 2, 0.5)])
def test_sibs_are_not_merged(tmp_path, cross, n_chrom, morgans):
    """Sibs alike over one or two chromosomes are never called one individual."""
    sizes = {f"c{i}": 1_000_000 for i in range(1, n_chrom + 1)}
    vcf, truth = simulate_family(cross, 40, sizes, 1e-3, 10.0, 0.005, seed=45, morgans=morgans,
                                 out=str(tmp_path / "sb.vcf.gz"))
    res = run_calls(vcf, truth, cross, chroms=sizes)
    grid = qc.grid({c: m.pos[np.concatenate([t.idx for t in tr])] for c, (m, tr, _) in res.items()})
    blocks = pd.concat([tc.blocks for _, _, tc in res.values()], ignore_index=True)
    xo = all_calls(res)
    pairs = qc.duplicates(qc.states_on_grid(blocks, grid))
    assert pairs                                           # sibs that pass the identity screen exist here
    verdicts = [qc.same_individual(blocks, a, b, cross)["verdict"] for a, b, _ in pairs]
    assert "duplicate" not in verdicts


def test_sibs_alike_chance():
    assert qc.sibs_alike_chance(10, "bc") == 0.5 ** 10
    assert qc.sibs_alike_chance(7, "f2") == (3 / 8) ** 7
    assert qc.sibs_alike_chance(9, "f1") > 1e-3 > qc.sibs_alike_chance(10, "f1")


def _count_rows(counts: dict, size=2_000_000, rng=None):
    rng = rng or np.random.default_rng(0)
    rows = []
    for u, k in counts.items():
        for j in range(k):
            s = int(rng.integers(0, size - 100_000))
            rows.append(dict(chrom="c1", start=s, end=s + 5_000, mid=s + 2_500, width=5_000, design="family",
                             unit=u, track="cross", left_state="a", right_state="b", support_left=10,
                             support_right=10, lod=8.0, filter="PASS", event_id=f"{u}:{j}"))
    return pd.DataFrame(rows)


def _clean_balance(units, loci=2_000):
    return pd.DataFrame({"unit": units, "wrong_reads": 20, "hom_reads": 10 * loci, "wrong_loci": 2.0,
                         "hom_loci": loci})


@pytest.mark.parametrize("excess", [7.5, 5.0])
def test_outlier_sample_flagged(excess):
    """An offspring with 5 or 7.5 times the family's mean count of crossovers is flagged, and nobody else."""
    rng = np.random.default_rng(1)
    units = [f"o{i:02d}" for i in range(30)]
    counts = dict(zip(units, rng.poisson(4, 30)))
    counts["o07"] = int(excess * 4)                        # a sample with far too many switches
    xo = _count_rows(counts, rng=rng)
    ex = model.Exposure({"c1": 2_000_000})
    ex.add("c1", np.zeros(30), np.full(30, 2_000_000))
    out, pu = qc.flag(xo, _clean_balance(units), {"cross": ex}, "bc")
    flagged = pu.set_index("unit")["outlier_count"]
    assert flagged["o07"] and flagged.sum() == 1
    assert (out.loc[out["unit"] == "o07", "filter"] == "outlier_count").all()
    assert (out.loc[out["unit"] != "o07", "filter"] == "PASS").all()
    assert "outlier_count" in pu.set_index("unit").loc["o07", "flags"]
    assert pu.set_index("unit").loc["o07", "count_p"] < 0.05 / 30


def test_high_count_sibs_are_not_outliers():
    """Clean families with few crossovers per offspring (a backcross of 80 on three chromosomes: 3 on average):
    the top of the Poisson tail is not an outlier. Bonferroni at 0.05 over the offspring flags at most 1 family
    in 20 (a robust z with a floor flags about 14% of such families, which biases maps low)."""
    rng = np.random.default_rng(2)
    fam = 0
    for _ in range(200):
        _, flagged = qc.outliers(rng.poisson(3, 80), np.ones(80))
        fam += bool(flagged.any())
    assert fam / 200 <= 0.08
    # offspring observed over different shares of the genome: each is compared at its own exposure
    fam = 0
    for _ in range(200):
        e = rng.uniform(0.3, 1.0, 80)
        _, flagged = qc.outliers(rng.poisson(6 * e), e)
        fam += bool(flagged.any())
    assert fam / 200 <= 0.08
    # a family whose counts vary three times more than Poisson: 24 where the mean is 10 is inside its spread
    # (the Poisson tail alone would flag it, p 1e-4 against 0.05 / 80)
    spread = stats.nbinom.ppf((np.arange(79) + 0.5) / 79, 5, 5 / 15)
    p, flagged = qc.outliers(np.r_[spread, 24], np.ones(80))
    assert stats.poisson.sf(23, 10) < 0.05 / 80 and not flagged.any()
    # the expectation follows the offspring's own exposure: 12 where the family has 10 per genome is no outlier
    # when it was seen over the whole genome, and 30 is one when it was seen over half of it
    _, flagged = qc.outliers(np.r_[rng.poisson(10, 39), 12], np.ones(40))
    assert not flagged[-1]
    _, flagged = qc.outliers(np.r_[rng.poisson(10, 39), 30], np.r_[np.ones(39), 0.5])
    assert flagged[-1] and flagged.sum() == 1


def test_outliers_take_the_spread_of_the_other_offspring():
    """Families whose offspring truly differ in rate (variance 1.4 times the mean, as in simulated recombinant
    inbred lines; or rates that vary by 30% around a mean of 10): the spread of the other offspring is the
    yardstick, with the uncertainty of an estimate from few offspring, so a clean family has a flag about 1 time
    in 20. An offspring with 5 times the family mean is still flagged."""
    rng = np.random.default_rng(5)
    size = 2.3 / 0.4
    for draw in (lambda: rng.negative_binomial(size, size / (size + 2.3), 60),
                 lambda: rng.poisson(10 * rng.gamma(1 / 0.09, 0.09, 40))):
        fam = 0
        for _ in range(300):
            c = draw()
            fam += bool(qc.outliers(c, np.ones(c.size))[1].any())
        assert fam / 300 <= 0.08
    size = 10 / 0.4
    hit = 0
    for _ in range(100):
        c = rng.negative_binomial(size, size / (size + 10), 40)
        c[0] = rng.poisson(50)
        hit += bool(qc.outliers(c, np.ones(40))[1][0])
    assert hit >= 95


@pytest.mark.parametrize("k,power", [(1, 0.99), (2, 0.99), (3, 0.97), (4, 0.85)])
def test_artifacts_do_not_hide_each_other(k, power):
    """Up to one offspring in ten is an artifact (5 times the family's mean of 10 crossovers, 40 offspring): they
    are flagged, though each belongs to the others the spread is measured on. At one in ten the artifacts also
    raise the family's rate, and one in ten of them is missed."""
    c = np.r_[np.full(k, 50), np.full(40 - k, 10)]
    _, flagged = qc.outliers(c, np.ones(40))
    assert flagged[:k].all() and flagged.sum() == k
    rng = np.random.default_rng(20 + k)
    caught = clean = 0
    for _ in range(100):
        c = np.r_[rng.poisson(50, k), rng.poisson(10, 40 - k)]
        _, flagged = qc.outliers(c, np.ones(40))
        caught += flagged[:k].sum()
        clean += flagged[k:].sum()
    assert caught / (100 * k) >= power and clean <= 10


def test_genotype_errors_that_differ_between_offspring_are_not_mixtures():
    """DNA quality differs between plants: genotype error rates that vary by 25% around 0.5% (6,000 loci, 30 wrong
    ones on average) flag a clean family about 1 time in 20, where a Poisson tail flags half of them. Two
    offspring with a second genome (5 times the wrong loci) are both flagged."""
    rng = np.random.default_rng(6)
    loci = np.full(40, 6_000.0)
    fam = poisson = both = 0
    for _ in range(200):
        x = rng.poisson(30 * rng.gamma(16, 1 / 16, 40)).astype(float)
        _, rate, flagged = qc.mixed(x, loci, 0.005)
        fam += bool(flagged.any())
        poisson += bool((stats.poisson.sf(x - 1, rate * loci) < 0.05 / 40).any())
        x[:2] = rng.poisson(150, 2)
        both += bool(qc.mixed(x, loci, 0.005)[2][:2].all())
    assert poisson / 200 > 0.3 and fam / 200 <= 0.08 and both / 200 >= 0.98


def test_a_few_more_genotype_errors_are_not_a_second_genome():
    """Error rates with a long upper tail (0.5% everywhere plus a gamma-distributed 0.3% on average, shape 4): the
    worst of 40 clean offspring shows significantly more wrong loci than its sibs, but fewer than a second genome in
    2% of its reads would add (1% of the loci, since two sibs differ at half of them). Not flagged; a second genome
    in 10% of the reads (5% more wrong loci) is, in two offspring of one family."""
    rng = np.random.default_rng(16)
    loci = np.full(40, 6_000.0)
    fam = both = 0
    for _ in range(100):
        x = rng.poisson(30 + 18 * rng.gamma(4, 1 / 4, 40)).astype(float)
        fam += bool(qc.mixed(x, loci, 0.008)[2].any())
        x[:2] += rng.poisson(300, 2)
        both += bool(qc.mixed(x, loci, 0.008)[2][:2].all())
    assert fam <= 5 and both >= 98


def _bursts(rng, n, loci, depth, gt_err, share_wrong=1.0, read_err=0.001, mix=None):
    """Clean offspring whose wrong reads come one locus at a time: at a wrong genotype (chance gt_err per locus)
    a share share_wrong of that locus's reads show the absent allele (1 for hom <-> hom designs, 1/2 for presence
    designs). mix = (index, share of reads from a second genome that carries the absent allele at half the loci).
    Returns the per-offspring table of qc.flag."""
    rows = []
    for i in range(n):
        dep = rng.poisson(depth * rng.lognormal(-0.045, 0.3), loci)
        p = np.where(rng.random(loci) < gt_err, share_wrong, read_err)
        if mix is not None and i == mix[0]:
            p = np.where(rng.random(loci) < 0.5, np.maximum(p, mix[1]), p)
        wr = rng.binomial(dep, p)
        seen = dep > 0
        rows.append((f"o{i:02d}", int(wr.sum()), int(dep.sum()), float((wr[seen] / dep[seen]).sum()), int(seen.sum())))
    return pd.DataFrame(rows, columns=["unit", "wrong_reads", "hom_reads", "wrong_loci", "hom_loci"])


def _mixed_flags(pu, error):
    _, out = qc.flag(model.empty_crossovers(), pu, {"cross": model.Exposure({"c1": 1_000_000})}, "dh", error=error)
    return out.set_index("unit")["mixed_sample"]


@pytest.mark.parametrize("depth", [3, 10, 30])
def test_bursts_of_wrong_reads_are_not_a_mixed_sample(depth):
    """A wrong genotype puts all reads of its locus on the wrong allele, so wrong reads come in bursts, one locus
    at a time: the evidence is counted in loci. Clean families of 40 at the fitted genotype error: at most 1 family
    in 20 with a flag (the read-level test flagged 4-11 of 40 offspring per family)."""
    rng = np.random.default_rng(3)
    fam = 0
    for _ in range(20):
        fam += bool(_mixed_flags(_bursts(rng, 40, 3_000, depth, 0.005), 0.005).any())
    assert fam <= 1


@pytest.mark.parametrize("depth,share", [(3, 0.05), (10, 0.05), (30, 0.05), (10, 0.2)])
def test_mixed_sample_flagged(depth, share):
    """A second genome in one offspring (5% or 20% of its reads, from a sib that differs at half the loci) is
    flagged, and nobody else."""
    rng = np.random.default_rng(4)
    for _ in range(5):
        flagged = _mixed_flags(_bursts(rng, 40, 3_000, depth, 0.005, mix=(3, share)), 0.005)
        assert flagged["o03"] and flagged.sum() == 1


def test_one_stray_read_is_not_a_mixed_sample():
    units = [f"o{i:02d}" for i in range(40)]
    pu = pd.DataFrame({"unit": units, "wrong_reads": 0, "hom_reads": 50, "wrong_loci": 0.0, "hom_loci": 5})
    pu.loc[[5, 17], ["wrong_reads", "wrong_loci"]] = [1, 0.1]  # one wrong read in a locus of 10, family median 0
    assert not _mixed_flags(pu, 0.01).any()
    assert not _mixed_flags(pu, None).any()                # no fitted error given: the family share and the prior


def _sib_mix(victim: str, donor: str, share: float, seed: int):
    """edit for run_calls: a share of the victim's reads come from the donor sib (binomial thinning of both)."""
    rng = np.random.default_rng(seed)

    def edit(obs):
        i, j = obs.samples.index(victim), obs.samples.index(donor)
        r, a = np.asarray(obs.ad_ref).copy(), np.asarray(obs.ad_alt).copy()
        r[:, i] = rng.binomial(r[:, i], 1 - share) + rng.binomial(r[:, j], share)
        a[:, i] = rng.binomial(a[:, i], 1 - share) + rng.binomial(a[:, j], share)
        obs.ad_ref, obs.ad_alt = r, a
    return edit


@pytest.mark.parametrize("cross,depth", [(c, d) for c in ("f2", "dh", "gametes") for d in (10.0, 30.0)]
                         + [("ril", 10.0)])
def test_clean_family_is_not_mixed(tmp_path, cross, depth):
    """Through the caller: a clean family (genotype error 0.005, which the error model represents exactly) has
    no mixed_sample flag (a test that counts reads as independent flags 10-28% of such offspring: one wrong
    genotype puts every read of its locus on the wrong allele). dh and gametes draw the same genotypes at one
    seed, hence a seed per design."""
    seed = {"f2": 71, "dh": 73, "gametes": 74, "ril": 77}[cross]
    vcf, truth = simulate_family(cross, 30, SIZES, 1e-3, depth, 0.005, seed=seed, out=str(tmp_path / "m.vcf.gz"),
                                 **({"ril_selfings": 5} if cross == "ril" else {}))
    res = run_calls(vcf, truth, cross)
    _, pu = qc.flag(all_calls(res), _per_unit(res), _exposure(res, SIZES), cross, error=_error(res),
                    morgans=_morgans(res))
    assert not pu["mixed_sample"].any(), pu.loc[pu["mixed_sample"], ["unit", "wrong_share", "mixed_p"]]


@pytest.mark.parametrize("cross,share", [("dh", 0.05), ("dh", 0.2), ("f2", 0.05), ("gametes", 0.2), ("bc", 0.05),
                                         ("bc", 0.2)])
def test_second_genome_is_mixed(tmp_path, cross, share):
    """Through the caller: 5% or 20% of one offspring's reads come from a sib; that offspring is flagged and
    nobody else."""
    vcf, truth = simulate_family(cross, 30, SIZES, 1e-3, 10.0, 0.005, seed=72, out=str(tmp_path / "x.vcf.gz"))
    a, b = ("g03", "g07") if cross == "gametes" else ("o03", "o07")
    res = run_calls(vcf, truth, cross, edit=_sib_mix(a, b, share, 5))
    _, pu = qc.flag(all_calls(res), _per_unit(res), _exposure(res, SIZES), cross, error=_error(res))
    flagged = pu.set_index("unit")["mixed_sample"]
    assert flagged[a] and flagged.sum() == 1


def _tracts(unit, starts, width):
    """edit for run_calls: the unit's reads swap alleles at the sites of [start, start + width): a short tract
    of the other parent's haplotype (a conversion or a close double crossover), at every site, all reads."""
    def edit(obs):
        i = obs.samples.index(unit)
        r, a = np.asarray(obs.ad_ref).copy(), np.asarray(obs.ad_alt).copy()
        pos = np.asarray(obs.pos)
        for s0 in starts:
            at = (pos >= s0) & (pos < s0 + width)
            r[at, i], a[at, i] = a[at, i], r[at, i].copy()
        obs.ad_ref, obs.ad_alt = r, a
    return edit


def test_decoded_short_tracts_are_not_wrong_alleles(tmp_path):
    """A short tract the caller decodes (a conversion or two crossovers a few kb apart) puts every read of its
    loci on the other allele. Its loci leave the offspring, so they are not evidence of a second genome: three
    6-kb tracts in one doubled haploid line add nothing to its wrong loci and raise no flag."""
    vcf, truth = simulate_family("dh", 30, SIZES, 1e-3, 10.0, 0.005, seed=75, out=str(tmp_path / "t.vcf.gz"))
    unit = next(u for u in sorted(truth.attrs["roles"]) if truth.attrs["roles"][u] == "offspring"
                and not ((truth["unit"] == u) & (truth["chrom"] == "c1")).any())
    starts = (400_000, 1_000_000, 1_600_000)
    base = _per_unit(run_calls(vcf, truth, "dh")).set_index("unit")
    res = run_calls(vcf, truth, "dh", edit=_tracts(unit, starts, 6_000))
    short = pd.concat([tc.short_tracts for _, _, tc in res.values()])
    assert ((short["unit"] == unit) & (short["chrom"] == "c1")).sum() == 3
    pu = _per_unit(res).set_index("unit")
    assert abs(pu.loc[unit, "wrong_loci"] - base.loc[unit, "wrong_loci"]) < 1.0
    _, flagged = qc.flag(all_calls(res), pu.reset_index(), _exposure(res, SIZES), "dh", error=_error(res))
    assert not flagged["mixed_sample"].any()


@pytest.mark.parametrize("share", [0.2, 0.5])
def test_ril_mixture_flagged(tmp_path, share):
    """Through the caller: a sib's reads in a recombinant inbred line make it look heterozygous where the two
    lines differ, so the allele it should lack hides in heterozygous blocks. Read balance inside its own
    heterozygous blocks (off 1/2 at a 20% mixture) or its heterozygous share against its sibs (at 50%) flags it,
    and nobody else."""
    vcf, truth = simulate_family("ril", 30, SIZES, 1e-3, 10.0, 0.005, seed=76, out=str(tmp_path / "r.vcf.gz"),
                                 ril_selfings=5)
    res = run_calls(vcf, truth, "ril", edit=_sib_mix("o03", "o07", share, 5))
    _, pu = qc.flag(all_calls(res), _per_unit(res), _exposure(res, SIZES), "ril", error=_error(res),
                    morgans=_morgans(res))
    pu = pu.set_index("unit")
    assert pu.loc["o03", "mixed_sample"] and pu["mixed_sample"].sum() == 1
    assert pu.loc["o03", "flag_note"]


def _het_blocks(rng, sizes, share, depth=10):
    """call.HET_EVIDENCE of heterozygous blocks of the given numbers of loci whose reads carry `share` of the
    counted allele (at most 1.5x binomial spread, from loci that differ slightly in balance)."""
    nb, nr, o_s, sat, off = 0, 0, 0, 0.0, 0.0
    for size in sizes:
        k = rng.poisson(depth, int(size))
        q = np.clip(rng.normal(share, 0.05, int(size)), 0, 1)
        n, o = int(k.sum()), int(rng.binomial(k, q).sum())
        if n == 0:
            continue
        x = [v * np.log(v) if v > 0 else 0.0 for v in (o, n - o, n)]
        nb, nr, o_s, sat, off = nb + 1, nr + n, o_s + o, sat + x[0] + x[1] - x[2], off + abs(o - n / 2)
    return [nb, nr, o_s, sat, off, float(sum(sizes))]


def _selfed(rng, n, t, morgans):
    """(number of heterozygous segments, heterozygous length in Morgans) of n lines after t selfings, on chromosomes
    of the given genetic lengths, drawn meiosis by meiosis: a place stays heterozygous when the two gametes of a
    selfing carry different homologs there."""
    k, het = np.zeros(n, dtype=int), np.zeros(n)
    for i in range(n):
        for length in morgans:
            x = np.array([0.0, length])
            on = np.array([True])
            for _ in range(t):
                cut = np.sort(rng.random(rng.poisson(2 * length)) * length)        # both gametes: 2 per Morgan
                first = rng.integers(0, 2)
                new = np.unique(np.r_[x, cut])
                mid = (new[:-1] + new[1:]) / 2
                on = on[np.searchsorted(x, mid) - 1] & ((np.searchsorted(cut, mid) + first) % 2 == 1)
                x = new
            k[i] += int((np.diff(np.r_[0, on.astype(int)]) == 1).sum())
            het[i] += float((np.diff(x) * on).sum())
    return k, het


@pytest.mark.parametrize("t,morgans", [(5, [1.0, 1.0, 1.0]), (7, [0.6, 1.5])])
def test_number_of_heterozygous_segments_after_selfing(t, morgans):
    """The exact distribution of the heterozygous segments left in a line after t selfings, against lines drawn
    meiosis by meiosis."""
    k, het = _selfed(np.random.default_rng(3), 2_000, t, morgans)
    p = qc.segments_after_selfing(t, tuple(morgans))
    assert np.isclose(p.sum(), 1.0) and np.isclose((p * np.arange(p.size)).sum(), k.mean(), rtol=0.1)
    for j in range(4):
        assert abs(p[j] - (k == j).mean()) < 0.035
    # and of the heterozygous length
    p = qc.length_after_selfing(t, tuple(morgans))
    at = np.arange(p.size) / (p.size - 1) * sum(morgans)
    assert np.isclose(p.sum(), 1.0) and np.isclose((p * at).sum(), sum(morgans) / 2 ** t, rtol=0.02)
    for x in (0.05, 0.15, 0.3):
        assert abs(p[at >= x].sum() - (het >= x).mean()) < 0.035


def test_generations_and_the_mixture_null():
    """What the test of the number of segments rests on: the family's own generation (a heterozygous share of 1 / 32
    is 5 selfings), and the segments of a mixture of two sibs, which are fixed for either parent in stretches that end
    at 2 breakpoints per Morgan in each sib: two lines drawn that way differ in as many segments as the model says."""
    n = 41
    k, loci = np.ones(n), np.full(n, 1_000.0)
    het = np.full(n, 1_000.0 * n / 32 / n)
    _, mean, _ = qc.het_segments(k, het, loci, [1.0, 1.0, 1.0])
    d = qc.segments_after_selfing(5, (1.0, 1.0, 1.0))
    assert np.allclose(mean, (d * np.arange(d.size)).sum(), rtol=0.02)
    rng = np.random.default_rng(12)
    count = np.zeros(3_000, dtype=int)
    for i in range(count.size):
        for _ in range(3):
            differ = (rng.integers(0, 2) + np.arange(rng.poisson(4.0) + 1)) % 2       # two sibs x 2 per Morgan
            count[i] += int(differ.sum())
    k = np.arange(n, dtype=float)
    _, _, p = qc.het_segments(k, np.maximum(k, 1.0), loci, [1.0, 1.0, 1.0])
    for j in (3, 5, 8, 11):
        assert abs(p[j] - (count <= j).mean()) < 0.03


def _ril_table(rng, n, t, morgans, loci_per_morgan=2_000):
    """Evidence table of a clean family of inbred lines after t selfings, heterozygous blocks balanced at 1/2."""
    k, het = _selfed(rng, n, t, morgans)
    rows = []
    for i in range(n):
        size = int(het[i] * loci_per_morgan)
        rows.append([f"o{i:02d}"] + _het_blocks(rng, [max(size // k[i], 2)] * k[i] if k[i] else [], 0.5))
    pu = pd.DataFrame(rows, columns=["unit"] + list(call.HET_EVIDENCE[:6]))
    pu["decoded_loci"] = float(sum(morgans) * loci_per_morgan)
    pu["het_morgans"], pu["seen_morgans"] = het, float(sum(morgans))
    pu["wrong_reads"], pu["hom_reads"], pu["exposure"] = 0, 50_000, 1.0
    pu["wrong_loci"] = rng.poisson(30, n).astype(float)
    pu["hom_loci"] = pu["decoded_loci"] - pu["het_loci"]
    return pu


def _ril_flags(pu, morgans):
    _, out = qc.flag(pd.DataFrame(columns=model.CROSSOVER_COLUMNS), pu, model.Exposure({"c1": 1}), "ril",
                     error=0.005, morgans=morgans)
    return out.set_index("unit")


@pytest.mark.parametrize("t", [5, 8])
def test_residual_heterozygosity_is_not_a_mixture(t):
    """A line that kept one or two heterozygous segments while its sibs are fixed is what incomplete inbreeding
    gives, however much sequence they hold: clean families of 40 lines on three chromosomes of 1 Morgan are
    flagged at most 1 time in 20 (a test of the heterozygous share flags half of them after 8 selfings)."""
    rng = np.random.default_rng(30 + t)
    fam = sum(bool(_ril_flags(_ril_table(rng, 40, t, [1.0] * 3), [1.0] * 3)["left_out"].any()) for _ in range(30))
    assert fam <= 4                                     # P(more than 4 of 30 | 5%) = 0.02


def test_mixture_is_told_by_its_many_segments():
    """Reads of two sibs in equal parts (balanced at 1/2) are heterozygous in many segments on every chromosome:
    flagged. One balanced segment of a third of a chromosome is residual heterozygosity: the line stays in.
    Reads off 1/2 in few segments are a second genome. Sibs in which heterozygous segments are common for another
    reason (blocks of collapsed repeats in every line) are the yardstick as well."""
    rng = np.random.default_rng(8)
    morgans = [1.0] * 10
    pu = _ril_table(rng, 40, 7, morgans)
    cols = list(call.HET_EVIDENCE[:6])
    pu.loc[0, cols] = _het_blocks(rng, [400] * 24, 0.5)
    pu.loc[1, cols] = _het_blocks(rng, [400, 300], 0.2)
    pu.loc[2, cols] = _het_blocks(rng, [700], 0.5)
    pu.loc[[0, 1, 2], "het_morgans"] = [4.8, 0.35, 0.35]
    out = _ril_flags(pu, morgans)
    assert out.loc["o00", "flags"] == "mixed_sample" and "24 segments" in out.loc["o00", "flag_note"]
    assert out.loc["o01", "flags"] == "mixed_sample" and "second genome" in out.loc["o01", "flag_note"]
    assert out.loc["o02", "flags"] == "none" and out.loc["o02", "flag_note"] == ""
    assert out["mixed_sample"].sum() == 2
    every = _ril_table(rng, 40, 7, morgans)
    for i in range(40):
        every.loc[i, cols] = _het_blocks(rng, [20] * int(rng.poisson(15)), 0.5)
    assert not _ril_flags(every, morgans)["mixed_sample"].any()


@pytest.mark.parametrize("chroms,segments,share", [(3, 3, 1.0), (10, 10, 1.0), (3, 3, 0.45)])
def test_line_that_is_not_inbred_is_flagged(chroms, segments, share):
    """An F1 among inbred lines (heterozygous throughout, one segment per chromosome) has balanced reads and few
    segments, and no crossovers: only the heterozygous length gives it away. So it does for a line heterozygous over
    half of the map in three segments. Flagged not_inbred with the reason in words, left out, and its crossovers
    carry the flag; kept when the user says so."""
    morgans = [1.0] * chroms
    pu = _ril_table(np.random.default_rng(9), 40, 6, morgans)
    size = int(2_000 * chroms * share / segments)
    pu.loc[4, list(call.HET_EVIDENCE[:6])] = _het_blocks(np.random.default_rng(1), [size] * segments, 0.5)
    pu.loc[4, "het_morgans"] = share * chroms
    out = _ril_flags(pu, morgans)
    assert out.loc["o04", "flags"] == "not_inbred" and out["left_out"].sum() == 1 and out.loc["o04", "left_out"]
    note = out.loc["o04", "flag_note"]
    assert f"over {share:.0%} of its genetic map" in note and "an F1, an outcross, or fewer generations" in note
    assert "mixture of two sibs" not in note                       # two sibs would differ in about 8 segments or more
    xo = pd.DataFrame([dict(chrom="c1", start=10, end=20, unit="o04", track="both", filter="PASS")])
    for keep, flags, filt in (((), "not_inbred", "not_inbred"), (("o04",), "not_inbred,kept", "PASS")):
        x, p = qc.flag(xo, pu, model.Exposure({"c1": 1}), "ril", error=0.005, morgans=morgans, keep=keep)
        assert x["filter"].tolist() == [filt] and p.set_index("unit").loc["o04", "flags"] == flags


def test_several_f1_lines_in_a_small_family():
    """Three F1 among ten lines: each is compared with the generation of the others, not with one its own length
    has shifted."""
    pu = _ril_table(np.random.default_rng(21), 10, 6, [1.0] * 3)
    for i in (2, 5, 8):
        pu.loc[i, list(call.HET_EVIDENCE[:6])] = _het_blocks(np.random.default_rng(i), [2_000] * 3, 0.5)
        pu.loc[i, "het_morgans"] = 3.0
    h, a, k = (pu[c].to_numpy(dtype=float) for c in ("het_morgans", "seen_morgans", "het_blocks"))
    _, expected = qc.het_length(h, a, k, [1.0] * 3)
    for i in range(10):
        assert np.isclose(expected[i], (np.delete(h, i).sum() + a[i] / 1e9) / np.delete(a, i).sum(), rtol=0.25)
    out = _ril_flags(pu, [1.0] * 3)
    assert sorted(out.index[out["not_inbred"]]) == ["o02", "o05", "o08"]


def _calls(pos: dict, width=2_000):
    """Crossover table (filter PASS) from {(chrom, unit, track): positions}."""
    rows = [dict(chrom=c, unit=u, track=t, start=int(x) - width // 2, end=int(x) + width // 2, filter="PASS")
            for (c, u, t), v in pos.items() for x in v]
    return pd.DataFrame(rows).sort_values(["chrom", "start"], kind="stable").reset_index(drop=True)


def _spread_calls(rng, n, size, per_unit, track="cross", ends=False):
    """Independent crossovers of n offspring on one chromosome; ends: nine in ten within the outer tenths."""
    out = {}
    for i in range(n):
        u = rng.random(rng.poisson(per_unit))
        if ends:
            u = np.interp(u, [0, 0.45, 0.55, 1], [0, 0.1, 0.9, 1])
        out[("c1", f"o{i:02d}", track)] = u * size
    return out


def test_close_pairs_around_genes_are_flagged():
    """Nine genes that show the other parent, 12 to 60 kb long, in nine of 40 offspring: 18 false crossovers among about
    100. All are flagged and nobody else. One true pair 50 kb apart is left alone, and so are pairs of two tracks, of
    two offspring or of crossovers already flagged."""
    size = 90_000_000
    pos = _spread_calls(np.random.default_rng(2), 40, size, 2.5)
    seen = {"cross": 40.0 * size}
    clean = _calls(pos)
    mask, k = qc.close_pairs(clean, seen, 40)
    assert not mask.any() and not k["flagged"] and k["expected_crossovers"] < 2
    for i, length in enumerate(np.linspace(12_000, 60_000, 9)):
        at = 9_000_000 * i + 5_000_000
        key = ("c1", f"o{3 * i:02d}", "cross")
        old = pos[key]
        pos[key] = np.r_[old[np.abs(old - at) > 300_000], at, at + length]
    xo = _calls(pos)
    mask, k = qc.close_pairs(xo, seen, 40)
    assert mask.sum() == k["crossovers"] == 18 and k["pairs"] == 9 and k["flagged"]
    assert ((xo.loc[mask, "start"] + 1_000 - 5_000_000) % 9_000_000 <= 60_000).all()
    xo.loc[mask, "filter"] = np.where(np.arange(18) % 2 == 0, "PASS", "low_support")       # one of each pair is left
    assert qc.close_pairs(xo, seen, 40)[1]["pairs"] == 0
    shared = _spread_calls(np.random.default_rng(2), 40, size, 2.5)             # one gene wrong in ten sibs
    shared.update({("c2", f"o{i:02d}", "cross"): [30_000_000, 30_020_000] for i in range(10)})
    mask, k = qc.close_pairs(_calls(shared), seen, 40)
    assert mask.sum() == 20 and k["expected_crossovers"] < 2               # they do not count as expected themselves
    one = _calls({**_spread_calls(np.random.default_rng(2), 40, size, 2.5),
                  ("c2", "o03", "cross"): [15_000_000, 15_050_000], ("c2", "o04", "a"): [15_010_000],
                  ("c2", "o04", "cross"): [15_020_000]})
    mask, k = qc.close_pairs(one, {**seen, "a": seen["cross"]}, 40)
    assert k["pairs"] == 1 and k["crossovers"] == 2 and not mask.any()


def test_the_close_pairs_of_a_sample_sequenced_again_count_once():
    """One true pair of crossovers 50 kb apart in an offspring that is in the family four times is one pair, not four.
    Where the pairs of nine offspring are flagged, those of a copy are too."""
    size = 90_000_000
    pos = _spread_calls(np.random.default_rng(2), 40, size, 2.5)
    seen = {"cross": 40.0 * size}
    pos.update({("c2", u, "cross"): [15_000_000, 15_050_000] for u in ("o03", "x1", "x2", "x3")})
    xo = _calls(pos)
    again = xo["unit"].str.startswith("x").to_numpy()
    assert qc.close_pairs(xo, seen, 40)[0].any()
    mask, k = qc.close_pairs(xo, seen, 40, again)
    assert not mask.any() and k["pairs"] == 1
    pos.update({("c3", f"o{i:02d}", "cross"): [30_000_000, 30_020_000] for i in range(9)})
    xo = _calls(pos)
    mask, k = qc.close_pairs(xo, seen, 40, xo["unit"].str.startswith("x").to_numpy())
    assert k["pairs"] == 10 and mask[xo["chrom"] == "c2"].all()


@pytest.mark.parametrize("ends", [False, True])
def test_independent_crossovers_are_not_close_pairs(ends):
    """Clean families without interference, also when crossovers crowd toward the chromosome ends, where four times as
    many pairs lie close as the mean rate expects: flagged about 1 time in 100."""
    rng = np.random.default_rng(31)
    size = 90_000_000
    got = [qc.close_pairs(_calls(_spread_calls(rng, 40, size, 9.0, ends=ends)), {"cross": 40.0 * size}, 40)
           for _ in range(60)]
    assert sum(k["flagged"] for _, k in got) <= 3                       # P(more than 3 of 60 | 1%) = 0.003
    ratio = sum(k["crossovers"] for _, k in got) / sum(k["expected_crossovers"] for _, k in got)
    assert 0.8 < ratio < 1.3


def test_heterozygous_length_is_measured_on_the_map():
    """A heterozygous centromere that never recombines is half of the chromosome in bp and almost nothing on the
    family's map; the arm, where all crossovers fall, is the map."""
    blocks = pd.DataFrame([("c1", "o0", 0, 500, "het", 9.0), ("c1", "o0", 500, 1_000, "a", 9.0),
                           ("c1", "o1", 0, 500, "a", 9.0), ("c1", "o1", 500, 1_000, "het", 9.0),
                           ("c1", "o2", 0, 1_000, "het", 1.0)],
                          columns=["chrom", "unit", "start", "end", "state", "lod"])
    xo = pd.DataFrame(dict(chrom="c1", mid=np.linspace(501, 999, 49)))
    got = qc.het_lengths(blocks, xo, {"c1": 1.5})
    assert np.allclose(got["o0"], (0.015, 1.5)) and np.allclose(got["o1"], (1.485, 1.5)) and "o2" not in got


def test_second_artifact_is_seen_once_the_first_is_out():
    """Four artifacts are more than the spread leaves out: the mildest is found only after the others have left the
    rate and the spread of the rest."""
    c = np.r_[90.0, 80.0, 70.0, 60.0, 27.0, np.tile([8.0, 9.0, 10.0, 11.0, 12.0], 7)]
    _, flagged = qc.outliers(c, np.ones(c.size))
    assert flagged[:5].all() and flagged.sum() == 5


def test_real_differences_in_error_rate_are_proportional():
    """Error rates with a coefficient of variation of 1 (gamma distributed, 1% of 6,000 loci on average): a spread
    proportional to the expected count holds clean families near 5%. A failed library with few loci among large ones
    costs neither time nor memory."""
    rng = np.random.default_rng(18)
    loci = np.full(40, 6_000.0)
    fam = sum(bool(qc.mixed(rng.poisson(60 * rng.gamma(1, 1, 40)).astype(float), loci, 0.01)[2].any())
              for _ in range(150))
    assert fam / 150 <= 0.08
    x, loci = rng.poisson(50_000, 1_000).astype(float), np.full(1_000, 1e7)
    x[:3], loci[:3] = 2.0, 500.0
    assert not qc.mixed(x, loci, 0.005)[2].any()


@pytest.mark.parametrize("wrong,hedged", [(150, True), (569, False)])
def test_second_genome_hedge_ends_at_ten_times_the_sibs_error(wrong, hedged):
    """Wrong alleles at 5 times the sibs' rate may still be a poor library; at 20 times they are a second genome."""
    units = [f"o{i:02d}" for i in range(40)]
    pu = _clean_balance(units, loci=6_000)
    pu["wrong_loci"] = 28.0
    pu.loc[3, "wrong_loci"] = float(wrong)
    _, out = qc.flag(pd.DataFrame(columns=model.CROSSOVER_COLUMNS), pu, None, "dh", error=0.005)
    note = out.set_index("unit").loc["o03", "flag_note"]
    assert "second genome" in note and ("or more genotype errors than its sibs" in note) == hedged


def test_excess_too_small_for_a_flag_is_noted():
    """75 wrong loci where the sibs show 28 is no chance, but less than a second genome in 2% of the reads would add:
    not flagged, with a note (a mixture with a sib that inherited nearly the same haplotypes looks like this)."""
    units = [f"o{i:02d}" for i in range(40)]
    pu = _clean_balance(units, loci=6_000)
    pu["wrong_loci"] = 28.0
    pu.loc[3, "wrong_loci"] = 75.0
    _, out = qc.flag(pd.DataFrame(columns=model.CROSSOVER_COLUMNS), pu, None, "dh", error=0.005)
    out = out.set_index("unit")
    assert (out["flags"] == "none").all() and not out["left_out"].any()
    assert out.loc["o03", "flag_note"].startswith("not flagged: the allele it should lack shows at 75 loci")
    assert (out["flag_note"] != "").sum() == 1


def test_segregation_finds_distortion(tmp_path):
    sizes = {"c1": 2_000_000, "c2": 2_000_000}
    vcf, truth = simulate_family("bc", 60, sizes, 1e-3, 10.0, 0.005, seed=43, out=str(tmp_path / "sd.vcf.gz"),
                                 distortion={"chrom": "c1", "pos": 1_000_000, "ratio": 0.85})
    res = run_calls(vcf, truth, "bc", chroms=sizes)
    blocks = pd.concat([tc.blocks for _, _, tc in res.values()], ignore_index=True)
    edges = np.arange(0, 2_000_001, 100_000)
    win = pd.concat([pd.DataFrame({"chrom": c, "start": edges[:-1], "end": edges[1:]}) for c in sizes],
                    ignore_index=True)
    seg = qc.segregation(blocks, win, "bc")
    assert list(seg.columns[:8]) == ["chrom", "start", "end", "track", "n_a", "n_b", "share_a", "p"]
    at = seg[(seg["chrom"] == "c1") & (seg["start"] <= 1_000_000) & (seg["end"] > 1_000_000)].iloc[0]
    assert at["p"] < 1e-4 and max(at["share_a"], 1 - at["share_a"]) > 0.7
    # the distorted window is the most extreme of its chromosome; the unlinked chromosome is not distorted
    c1 = seg[seg["chrom"] == "c1"]
    assert abs(c1["share_a"] - 0.5).idxmax() in c1.index[(c1["start"] >= 800_000) & (c1["end"] <= 1_200_000)]
    assert (seg.loc[seg["chrom"] == "c2", "p"] > 1e-3).all()


def test_segregation_null_is_uniform(tmp_path):
    sizes = {f"c{i}": 1_000_000 for i in range(1, 5)}
    vcf, truth = simulate_family("bc", 40, sizes, 1e-3, 10.0, 0.005, seed=44, out=str(tmp_path / "sn.vcf.gz"))
    res = run_calls(vcf, truth, "bc", chroms=sizes)
    blocks = pd.concat([tc.blocks for _, _, tc in res.values()], ignore_index=True)
    win = pd.concat([pd.DataFrame({"chrom": c, "start": np.arange(0, s, 250_000), "end": np.arange(250_000, s + 1, 250_000)})
                     for c, s in sizes.items()], ignore_index=True)
    seg = qc.segregation(blocks, win, "bc")
    assert len(seg) == 16
    assert (seg["p"] < 0.01).sum() <= 2                  # about 1 in 100 by chance under the null
    assert seg["p"].median() > 0.2
