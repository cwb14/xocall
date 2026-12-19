import os

import numpy as np
import pandas as pd
import pysam
import pytest

from xocall import model
from xocall.family import _constants as fc
from xocall.family import pipeline
from xocall.simulate.family import simulate_family

from test_family_e2e import OUTPUTS, _inner, _recall, _ref, _run

MAP_TOL = 0.05                   # map length against the same family's simulated crossovers. Calls miss 1.5-3%
                                 # of them (pairs a few marker gaps apart), and a family of 40 holds 80-170, a
                                 # binomial spread of 1-1.6%: 5% holds that and fails a bias like dropping the
                                 # top of the count distribution (9%)


@pytest.fixture(scope="module")
def f1_parents(tmp_path_factory):
    d = tmp_path_factory.mktemp("f1p")
    sizes = {"c1": 2_000_000, "c2": 1_500_000}
    ref, _ = _ref(d, sizes)
    vcf, truth = simulate_family("f1", 30, sizes, 1e-3, 15.0, 0.005, seed=61, out=str(d / "f1.vcf.gz"))
    out = str(d / "out")
    rc = _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", out, "-t", "2"], report=True)
    return dict(out=out, truth=truth, sizes=sizes, rc=rc, vcf=vcf, ref=ref)


def test_vcf_with_parents_cli(f1_parents):
    out, truth, sizes = f1_parents["out"], f1_parents["truth"], f1_parents["sizes"]
    assert f1_parents["rc"] == 0
    for f in OUTPUTS + ["work/exposure.parent1.npz", "work/exposure.parent2.npz", "work/phased.c1.npz",
                        "summary.md"]:
        assert os.path.exists(os.path.join(out, f)), f
    xo = model.read_crossovers(out)
    assert set(xo["track"]) == {"parent1", "parent2"}
    assert _recall(xo, _inner(truth, sizes)) >= 0.9
    assert model.read_meta(out).extra["parent_names"] == {"parent1": "P1", "parent2": "P2"}
    with open(os.path.join(out, "xocall.log")) as fh:
        last = fh.read().rstrip().splitlines()[-1]
    n_pass = int((xo["filter"] == "PASS").sum())
    assert last.endswith(f"done: {n_pass:,} crossovers in {os.path.join(out, 'crossovers.tsv')}")
    meta = model.read_meta(out)
    assert meta.design == "family" and meta.cross == "f1" and meta.rate_unit == "cM/Mb"
    assert meta.n_units == 30 and sorted(meta.extra["tracks"]) == ["parent1", "parent2"]
    bed = pd.read_csv(os.path.join(out, "crossovers.bed"), sep="\t", header=None)
    passed = xo[xo["filter"] == "PASS"]                 # the BED holds the calls that passed every filter
    assert (bed[1] < bed[2]).all() and (bed[[1, 2]].to_numpy() == passed[["start", "end"]].to_numpy()).all()
    st = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t")
    assert len(st) == 30 and {"sample", "crossovers", "flags"} <= set(st.columns)
    assert (st["crossovers"].sum() == (xo["filter"] == "PASS").sum())
    pw = pd.read_csv(os.path.join(out, "details", "power.tsv"), sep="\t")
    assert list(pw.columns) == ["chrom", "n_planted", "n_detectable", "recall", "recall_lo", "recall_hi",
                                "median_width", "real_median_width", "false_hit"]
    assert (pw["recall"] >= 0.85).all() and (pw["recall_lo"] <= pw["recall"]).all()
    assert (pw["recall_hi"] >= pw["recall"]).all() and (pw["real_median_width"] > 0).all()
    assert {"duplicate_of", "mixed_p", "informative_reads"} <= set(st.columns)
    sh = pd.read_csv(os.path.join(out, "details", "short_tracts.tsv"), sep="\t", comment="#")
    assert {"outer_start", "outer_end", "kind", "n_at_site"} <= set(sh.columns)
    with open(os.path.join(out, "details", "short_tracts.tsv")) as fh:
        assert any(x.startswith("# undecided = ") for x in fh.readlines()[:6])
    # every planted crossover behind power.tsv is a row of work/planted.tsv, and their sums agree
    with open(os.path.join(out, "work", "planted.tsv")) as fh:
        assert fh.readline().startswith("# planted crossovers")
    pl = pd.read_csv(os.path.join(out, "work", "planted.tsv"), sep="\t", comment="#")
    assert list(pl.columns) == ["chrom", "track", "unit_left", "unit_right", "pos", "weight", "found", "start", "end"]
    for _, p in pw.iterrows():
        j = pl[pl["chrom"] == p["chrom"]]
        hit = j[j["found"] & (j["weight"] > 0)]
        assert len(j) == p["n_planted"] and np.isclose(j["weight"].sum(), p["n_detectable"], rtol=1e-5)
        assert np.isclose(hit["weight"].sum() / j["weight"].sum(), p["recall"], rtol=1e-5)
        assert np.isclose((hit["end"] - hit["start"]).median(), p["median_width"], rtol=1e-5)
        assert np.isclose(j.loc[j["weight"] == 0, "found"].mean(), p["false_hit"], atol=1e-5)
    f = pl[pl["found"]]
    assert ((f["start"] <= f["pos"]) & (f["pos"] <= f["end"])).all() and pl.loc[~pl["found"], "start"].isna().all()
    assert set(pl["unit_left"]) <= set(st["sample"]) and (pl["unit_left"] != pl["unit_right"]).all()
    sites = pd.read_csv(os.path.join(out, "details", "shared_sites.tsv"), sep="\t")
    assert list(sites.columns) == ["chrom", "start", "end", "track", "k", "n", "share", "expected_max", "p", "flagged",
                                   "joint_support"]
    mk = pd.read_csv(os.path.join(out, "details", "markers.tsv.gz"), sep="\t")
    assert {"chrom", "pos", "class", "track", "phase", "status"} <= set(mk.columns)
    assert (mk["status"] == "kept").sum() > 0.8 * 3500
    # per-track exposure: one meiosis per offspring
    e1 = model.Exposure.load(os.path.join(out, "work", "exposure.parent1.npz"))
    s, e, w = e1.segments("c1")
    assert 25 <= w.max() <= 30
    tot = model.Exposure.load(os.path.join(out, "work", "exposure.npz"))
    assert 50 <= tot.segments("c1")[2].max() <= 60


def test_evidence_files(f1_parents):
    out = f1_parents["out"]
    bl = pd.read_csv(os.path.join(out, "details", "blocks.tsv.gz"), sep="\t", comment="#")
    assert list(bl.columns) == ["chrom", "unit", "track", "start", "end", "state", "n_loci", "lod"]
    assert set(bl["state"]) == {"a", "b"} and (bl["start"] < bl["end"]).all()
    with np.load(os.path.join(out, "work", "phased.c1.npz"), allow_pickle=False) as z:
        pos, track, units, cl = z["pos"], z["track"], z["units"], z["call"]
    assert cl.shape == (pos.size, units.size) and track.size == pos.size and units.size == 30
    assert set(np.unique(track)) == {"parent1", "parent2"}
    assert set(np.unique(cl)) <= {-1, 0, 1} and (cl != 0).mean() > 0.5
    # the phased calls agree with the decoded blocks of that unit and track
    b = bl[(bl["chrom"] == "c1") & (bl["unit"] == units[0]) & (bl["track"] == "parent1") & (bl["lod"] >= 3)]
    sel = track == "parent1"
    agree = tot = 0
    for _, r in b.iterrows():
        inb = sel & (pos >= r["start"]) & (pos < r["end"]) & (cl[:, 0] != 0)
        want = 1 if r["state"] == "b" else -1
        agree += int((cl[inb, 0] == want).sum())
        tot += int(inb.sum())
    assert tot > 100 and agree / tot > 0.97


def test_segregation_table(f1_parents):
    seg = pd.read_csv(os.path.join(f1_parents["out"], "details", "segregation.tsv"), sep="\t", comment="#")
    assert list(seg.columns[:8]) == ["chrom", "start", "end", "track", "n_a", "n_b", "share_a", "p"]
    assert len(seg) > 4 and (seg["start"] < seg["end"]).all()
    assert ((seg["n_a"] + seg["n_b"]) <= 30).all() and ((seg["n_a"] + seg["n_b"]) >= 20).all()
    assert (seg["p"] < 0.001).mean() <= 0.05          # no distortion simulated


def test_single_offspring_with_parents(tmp_path):
    sizes = {"c1": 2_000_000, "c2": 1_500_000}
    ref, _ = _ref(tmp_path, sizes)
    vcf, truth = simulate_family("bc", 1, sizes, 1e-3, 10.0, 0.005, seed=63, morgans=2.0,
                                 out=str(tmp_path / "one.vcf.gz"))
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", out, "--cross", "bc"]) == 0
    xo = model.read_crossovers(out)
    t = _inner(truth, sizes)
    assert len(t) >= 1
    assert _recall(xo, t) >= 0.75
    assert (xo["unit"] == "o1").all()


def test_ril_residual_heterozygosity_reported(tmp_path):
    sizes = {"c1": 1_500_000}
    ref, _ = _ref(tmp_path, sizes)
    vcf, truth = simulate_family("ril", 30, sizes, 1e-3, 10.0, 0.005, seed=65, ril_selfings=4,
                                 out=str(tmp_path / "ril.vcf.gz"))
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", out, "--cross", "ril"]) == 0
    meta = model.read_meta(out)
    assert meta.meioses_per_unit == 2 and 0.01 < meta.extra["residual_het"] < 0.2
    assert any("reads long" in n for n in meta.notes)
    xo = model.read_crossovers(out)
    assert set(xo["track"]) == {"both"}
    assert os.path.exists(os.path.join(out, "work", "exposure.both.npz"))


@pytest.mark.parametrize("cross", ["f2", "ril"])
def test_combined_track_map_and_misjoin(tmp_path, cross):
    """f2 and ril: the exposure carries the track name of the calls, the map recovers the simulated length
    through the report, and a misjoin shared by half the offspring is flagged and left out."""
    sizes = {"c1": 2_000_000, "c2": 1_500_000}
    ref, _ = _ref(tmp_path, sizes)
    kw = dict(ril_selfings=6) if cross == "ril" else {}
    vcf, truth = simulate_family(cross, 40, sizes, 1e-3, 10.0, 0.005, seed=66, morgans=1.0,
                                 decoys={"shared_break": 1, "shared_break_frac": 0.5}, out=str(tmp_path / "x.vcf.gz"),
                                 **kw)
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", out, "--cross", cross, "-t", "1"],
                report=True) == 0
    meta = model.read_meta(out)
    assert meta.extra["tracks"] == ["both"]
    sh = pd.read_csv(os.path.join(out, "details", "short_tracts.tsv"), sep="\t", comment="#")
    sh = sh[sh["kind"] == "undecided"]                             # the bound on what the undecided ones could add
    switch = (sh["state"] - sh["flank_state"]).abs().sum() if cross == "f2" else len(sh)
    counted = meta.n_units - len(meta.extra["left_out"])
    assert meta.extra["undecided_stretches"] == len(sh)
    assert np.isclose(meta.extra["undecided_map_cm"], 100 * 2 * switch / (2 * counted))
    st = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t")
    assert st["het_p"].notna().all()                               # both can be heterozygous over too much of the map
    both = model.Exposure.load(os.path.join(out, "work", "exposure.both.npz"))
    tot = model.Exposure.load(os.path.join(out, "work", "exposure.npz"))
    assert not os.path.exists(os.path.join(out, "work", "exposure.cross.npz"))
    for c in sizes:
        b1, e1, w1 = both.segments(c)
        b2, e2, w2 = tot.segments(c)
        assert (w1 * (e1 - b1)).sum() > 0.8 * 2 * 40 * sizes[c]
        assert np.isclose((w1 * (e1 - b1)).sum(), (w2 * (e2 - b2)).sum())
    # the misjoin
    xo = model.read_crossovers(out)
    brk = truth.attrs["shared_breaks"].iloc[0]
    at = xo[(xo["chrom"] == brk["chrom"]) & (xo["start"] <= brk["pos"]) & (xo["end"] >= brk["pos"])]
    assert len(at) >= 0.5 * brk["n_units"] and (at["filter"] == "shared_breakpoint").mean() >= 0.9
    assert ((xo["filter"] == "shared_breakpoint") & (xo["chrom"] != brk["chrom"])).sum() == 0
    sites = pd.read_csv(os.path.join(out, "details", "shared_sites.tsv"), sep="\t")
    hit = sites[sites["flagged"]]
    assert len(hit) >= 1 and ((hit["start"] <= brk["pos"] + fc.SHORT_TRACT_BP)
                              & (hit["end"] >= brk["pos"] - fc.SHORT_TRACT_BP)).any()
    for _, r in hit.iterrows():                           # the flagged core is no longer observed
        b0, e0, w0 = both.segments(r["chrom"])
        mid = (r["start"] + r["end"]) // 2
        i = np.searchsorted(b0, mid, side="right") - 1
        assert i < 0 or mid >= e0[i] or w0[i] == 0
    # map length through the report against the true crossovers (per meiosis, cM)
    _map_matches_truth(out, truth, sizes, {"both": None}, 40 * 2)


def _map_matches_truth(out, truth, sizes, tracks, meioses):
    """The map (map.tsv of the report step, summed over each track's chromosomes) against the simulated
    crossovers of the same family per meiosis where the family was observed, which is what the map covers: all but
    the ends (10 kb each, where one gene would be the only evidence) and flagged sites, at most 4% of these short
    chromosomes. tracks: {output track: truth track or None for all}. Within MAP_TOL of the truth."""
    gm = pd.read_csv(os.path.join(out, "map.tsv"), sep="\t", comment="#")
    ex = model.Exposure.load(os.path.join(out, "work", "exposure.npz"))
    seen = np.zeros(len(truth), dtype=bool)
    bp = 0
    for c in sizes:
        b, e, w = ex.segments(c)
        b, e = b[w > 0], e[w > 0]
        bp += int((e - b).sum())
        i = np.searchsorted(b, truth["pos"].to_numpy(), side="right") - 1
        seen |= (truth["chrom"] == c).to_numpy() & (i >= 0) & (truth["pos"].to_numpy() < e[np.maximum(i, 0)])
    assert bp >= 0.96 * sum(sizes.values())
    t = truth[seen].copy()
    t.attrs = {}
    for name, true_track in tracks.items():
        cm = sum(float(gm[(gm["chrom"] == c) & (gm["track"] == name)]["cM"].iloc[-1]) for c in sizes)
        sel = t if true_track is None else t[t["track"] == true_track]
        true_cm = 100.0 * len(sel) / meioses
        assert abs(cm - true_cm) <= MAP_TOL * true_cm, (name, cm, true_cm)


def test_map_length_through_report(tmp_path):
    """A clean backcross: the map recovers the simulated length. No offspring is left out for having many
    crossovers."""
    sizes = {"c1": 2_000_000, "c2": 1_500_000}
    ref, _ = _ref(tmp_path, sizes)
    vcf, truth = simulate_family("bc", 40, sizes, 1e-3, 10.0, 0.005, seed=69, out=str(tmp_path / "m.vcf.gz"))
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", out, "--cross", "bc", "-t", "1"],
                report=True) == 0
    _map_matches_truth(out, truth, sizes, {"cross": None}, 40)
    st = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t")
    assert (st["flags"] == "none").all()


def test_f1_map_length_per_parent(f1_parents):
    """A clean f1 family with parents: each parent's own map, over that parent's own exposure, recovers its
    simulated length, and no offspring is left out."""
    out, truth, sizes = f1_parents["out"], f1_parents["truth"], f1_parents["sizes"]
    _map_matches_truth(out, truth, sizes, {"parent1": "parent1", "parent2": "parent2"}, 30)
    st = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t")
    assert (st["flags"] == "none").all()


def test_duplicate_sample_merged_cli(tmp_path):
    sizes = {f"c{i}": 600_000 for i in range(1, 6)}
    ref, _ = _ref(tmp_path, sizes)
    vcf, truth = simulate_family("f1", 30, sizes, 1e-3, 10.0, 0.005, seed=67, decoys={"duplicate_sample": True},
                                 out=str(tmp_path / "d.vcf.gz"))
    out = str(tmp_path / "out")
    assert _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", out, "-t", "1"]) == 0
    (copy, orig), = truth.attrs["duplicates"]
    st = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").set_index("sample")
    gone = st[st["duplicate_of"].notna()]
    assert len(gone) == 1 and {gone.index[0], gone["duplicate_of"].iloc[0]} == {copy, orig}
    kept = gone["duplicate_of"].iloc[0]
    assert st.loc[kept, "informative_reads"] >= st.loc[gone.index[0], "informative_reads"]
    meta = model.read_meta(out)
    assert meta.n_units == 30
    xo = model.read_crossovers(out)
    assert gone.index[0] not in set(xo["unit"])
    e1 = model.Exposure.load(os.path.join(out, "work", "exposure.parent1.npz"))
    assert e1.segments("c1")[2].max() <= 30
    assert [(x["sample"], x["flags"]) for x in meta.extra["left_out"]] == [(gone.index[0], "duplicate")]
    # named by the user, the second copy is counted too
    assert _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", out, "-t", "1",
                 "--keep-sample", gone.index[0]]) == 0
    st = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").set_index("sample")
    assert st.loc[gone.index[0], "flags"] == "duplicate,kept" and kept in st.loc[gone.index[0], "flag_note"]
    assert st["duplicate_of"].isna().all() and model.read_meta(out).n_units == 31
    assert gone.index[0] in set(model.read_crossovers(out)["unit"])


def _write_mixed_vcf(src: str, dst: str, victim: str, donor: str, share: float, seed: int) -> None:
    """Copy of a simulated VCF in which a share of the victim's reads come from the donor sib."""
    rng = np.random.default_rng(seed)
    with pysam.VariantFile(src) as vin, pysam.VariantFile(dst, "wz", header=vin.header) as vout:
        for rec in vin:
            a, b = rec.samples[victim]["AD"], rec.samples[donor]["AD"]
            if a is not None and b is not None and None not in a and None not in b:
                rec.samples[victim]["AD"] = tuple(int(rng.binomial(x, 1 - share) + rng.binomial(y, share))
                                                  for x, y in zip(a, b))
            vout.write(rec)
    pysam.tabix_index(dst, preset="vcf", force=True)


def _homozygous(vcf: str, chrom: str, pos: int, units) -> list:
    """Offspring homozygous for either parent in the 8 kb from pos on."""
    with pysam.VariantFile(vcf) as fh:
        seen = [[rec.samples[u]["GT"] in ((0, 0), (1, 1)) for u in units] for rec in fh.fetch(chrom, pos, pos + 8_000)]
    return [u for u, ok in zip(units, np.all(seen, axis=0)) if ok]


def test_whole_gene_errors_in_an_f2_are_not_counted(tmp_path):
    """Genes whose reads all show the other parent in one offspring (allele counts swapped). Six genes of 25 kb, each in
    another F2 plant, look like two crossovers each in both meioses: all are flagged close_pair, leave the map and the
    per-sample counts, and summary.md says so. One gene of 4 kb between marker gaps is undecided in three plants, one of
    which is left out as a mixture: the bound counts the other two, two copies at each side."""
    sizes = {"c1": 12_000_000, "c2": 4_000_000}
    ref, _ = _ref(tmp_path, sizes)
    gene = 2_000_000
    vcf, truth = simulate_family("f2", 40, sizes, 8e-4, 12.0, 0.002, seed=77, morgans=0.35,
                                 out=str(tmp_path / "f2.vcf.gz"),
                                 deserts={"c2": [(gene - 12_000, gene), (gene + 8_000, gene + 20_000)]})
    units = [u for u, x in truth.attrs["roles"].items() if x == "offspring"]

    def far(u, c, p):
        return not ((truth["unit"] == u) & (truth["chrom"] == c) & ((truth["pos"] - p).abs() < 1e6)).any()
    short = [u for u in _homozygous(vcf, "c2", gene, units) if far(u, "c2", gene)][:3]
    swaps, used = [(u, "c2", gene, gene + 8_000) for u in short], set(short)
    for p in range(1_500_000, 12_000_000, 1_800_000):
        u = next(u for u in _homozygous(vcf, "c1", p, units) if u not in used and far(u, "c1", p))
        used.add(u)
        swaps.append((u, "c1", p, p + 25_000))
    donor = next(u for u in units if u not in used)
    mixed, edited, out = (str(tmp_path / x) for x in ("m.vcf.gz", "e.vcf.gz", "out"))
    _write_mixed_vcf(vcf, mixed, short[0], donor, 0.4, 1)
    with pysam.VariantFile(mixed) as vin, pysam.VariantFile(edited, "wz", header=vin.header) as vout:
        for rec in vin:
            for u, c, s, e in swaps:
                if rec.chrom == c and s <= rec.start < e and rec.samples[u]["AD"][0] is not None:
                    rec.samples[u]["AD"] = rec.samples[u]["AD"][::-1]
            vout.write(rec)
    pysam.tabix_index(edited, preset="vcf", force=True)
    assert _run(["family", "-r", ref, "--vcf", edited, "--parents", "P1,P2", "-o", out, "--cross", "f2", "-t", "1"],
                report=True) == 0
    meta, xo = model.read_meta(out), model.read_crossovers(out)
    close = xo[xo["filter"] == "close_pair"]
    assert {(r.unit, (r.start - 1_480_000) // 1_800_000) for r in close.itertuples()} \
        == {(u, (s - 1_480_000) // 1_800_000) for u, c, s, _ in swaps if c == "c1"}
    assert meta.extra["close_pairs"]["flagged"] and meta.extra["close_pairs"]["crossovers"] == len(close) == 24
    st = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").set_index("sample")
    assert st["crossovers"].sum() == (xo["filter"] == "PASS").sum()
    assert st["crossovers_flagged"].sum() == (xo["filter"] != "PASS").sum()
    with open(os.path.join(out, "summary.md")) as fh:
        assert "24 crossovers lie less than 100 kb from another one" in " ".join(fh.read().split())
    assert [x["sample"] for x in meta.extra["left_out"]] == [short[0]]
    assert meta.extra["undecided_stretches"] == 2
    assert np.isclose(meta.extra["undecided_map_cm"], 100 * 2 * (2 * 2) / (2 * 39))


def test_mixed_sample_cli(tmp_path):
    """A doubled-haploid family in which 20% of one line's reads come from a sib: that line is flagged
    mixed_sample, its crossovers leave the rates, and no other line is flagged."""
    sizes = {"c1": 1_500_000}
    ref, _ = _ref(tmp_path, sizes)
    vcf, truth = simulate_family("dh", 30, sizes, 1e-3, 10.0, 0.005, seed=70, out=str(tmp_path / "dh.vcf.gz"))
    mixed = str(tmp_path / "mixed.vcf.gz")
    _write_mixed_vcf(vcf, mixed, "o03", "o07", 0.2, 1)
    out = str(tmp_path / "out")
    argv = ["family", "-r", ref, "--vcf", mixed, "--parents", "P1,P2", "-o", out, "--cross", "dh"]
    assert _run(argv) == 0
    st = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").set_index("sample")
    assert st.loc["o03", "flags"] == "mixed_sample" and (st.drop(index="o03")["flags"] == "none").all()
    assert "second genome" in st.loc["o03", "flag_note"]
    assert set(model.read_meta(out).extra["undecided_map_cm_by_track"]) == {"cross"}        # 0 for a track without any
    xo = model.read_crossovers(out)
    assert (xo.loc[xo["unit"] == "o03", "filter"] != "PASS").all()
    meta = model.read_meta(out)
    assert [(x["sample"], x["flags"]) for x in meta.extra["left_out"]] == [("o03", "mixed_sample")]
    assert meta.extra["flagged_samples"] == ["o03"] and meta.extra["kept_samples"] == []
    before = model.Exposure.load(os.path.join(out, "work", "exposure.npz")).segments("c1")[2].max()

    # the user overrules: same folder, calls reused; o03 counts like the others and its flag stays visible
    assert _run(argv + ["--keep-sample", "o03,o05"], report=True) == 0
    st = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t").set_index("sample")
    assert st.loc["o03", "flags"] == "mixed_sample,kept" and "second genome" in st.loc["o03", "flag_note"]
    assert st.loc["o05", "flags"] == "none"
    xo = model.read_crossovers(out)
    assert not xo["filter"].isin(["mixed_sample"]).any()
    assert st.loc["o03", "crossovers"] == (xo.loc[xo["unit"] == "o03", "filter"] == "PASS").sum()
    assert model.Exposure.load(os.path.join(out, "work", "exposure.npz")).segments("c1")[2].max() == before + 1
    meta = model.read_meta(out)
    assert meta.extra["left_out"] == [] and [x["sample"] for x in meta.extra["kept_samples"]] == ["o03", "o05"]
    with open(os.path.join(out, "summary.md")) as fh:
        text = fh.read()
    assert "o03 was counted as asked with --keep-sample, although flagged (mixed sample)" in text
    assert "in 30 doubled haploid lines" in text
    argv[argv.index("-o") + 1] = str(tmp_path / "never")
    for bad in ("nobody", "P1"):
        with pytest.raises(SystemExit, match=f"--keep-sample: {bad} is not an offspring"):
            _run(argv + ["--keep-sample", bad])
    assert not os.path.exists(tmp_path / "never")                 # a wrong name is found before anything is written


def test_mixture_that_is_mostly_a_sib_is_named_as_one(tmp_path):
    """70% of the reads of o03 come from o07: it inherits like o07 and is left out as its duplicate, and the reason
    names the second genome. o07, the clean one, stays although o03 has more reads."""
    sizes = {f"c{i}": 600_000 for i in range(1, 6)}
    ref, _ = _ref(tmp_path, sizes)
    vcf, _ = simulate_family("dh", 30, sizes, 1e-3, 10.0, 0.005, seed=73, out=str(tmp_path / "dh.vcf.gz"))
    mixed, out = str(tmp_path / "mixed.vcf.gz"), str(tmp_path / "out")
    _write_mixed_vcf(vcf, mixed, "o03", "o07", 0.7, 1)
    assert _run(["family", "-r", ref, "--vcf", mixed, "--parents", "P1,P2", "-o", out, "--cross", "dh", "-t", "1"]) == 0
    (x,), meta = model.read_meta(out).extra["left_out"], model.read_meta(out)
    assert (x["sample"], x["flags"]) == ("o03", "duplicate") and meta.n_units == 29
    assert "a mixture that is mostly o07" in x["reason"]


def test_sibs_alike_by_chance_are_not_announced(tmp_path):
    """Sibs on one chromosome often agree wherever both are decoded. That is no finding: no note and no warning, only
    the number in run.json, and the pairs one by one with -v."""
    sizes = {"c1": 1_000_000}
    ref, _ = _ref(tmp_path, sizes)
    vcf, truth = simulate_family("bc", 60, sizes, 1e-3, 10.0, 0.005, seed=233, out=str(tmp_path / "d.vcf.gz"))
    for more, lines in (([], False), (["-v"], True)):
        out = str(tmp_path / f"out{len(more)}")
        assert _run(["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", out, "--cross", "bc", *more]) == 0
        meta = model.read_meta(out)
        dup = meta.extra["duplicates"]
        assert dup["possible"] > 20 and dup["compared"] == 60 * 59 // 2 and dup["listed"] == []
        assert not any("one individual" in n for n in meta.notes)
        with open(os.path.join(out, "xocall.log")) as fh:
            assert sum("as sibs may on so few" in line for line in fh) == lines * dup["possible"]


def test_a_pair_alike_beyond_chance_is_named():
    """Eight offspring on two chromosomes, one of them twice: too little genome to merge the two, and more alike than
    any of the 36 pairs should be."""
    row = dict(merged=False, verdict="possible", samples=["o1", "o2"], chance=1.1e-3, lod=2.96)
    rest = [dict(row, samples=["o3", "o4"], chance=0.25, lod=0.6)]
    d = pipeline._duplicate_summary([row] + rest, 2, 36)
    assert d["possible"] == 2 and d["possible_rare"] == 1 and d["listed"] == [row]
    note = pipeline._duplicate_note(d)
    assert "o1 and o2 (LOD 3.0)" in note and "below LOD 3" in note and "o3" not in note


def test_folder_from_older_code_is_recomputed(tmp_path, monkeypatch):
    """A rerun into a folder written by earlier code (cache version 2: wrong alleles counted in reads, no
    heterozygous-block evidence, older markers and phasing) recomputes the calls instead of reusing them, so
    no sample is left untested; the same code reuses them."""
    sizes = {"c1": 1_000_000}
    ref, _ = _ref(tmp_path, sizes)
    vcf, _ = simulate_family("dh", 20, sizes, 1e-3, 10.0, 0.005, seed=78, out=str(tmp_path / "c.vcf.gz"))
    out = str(tmp_path / "out")
    argv = ["family", "-r", ref, "--vcf", vcf, "--parents", "P1,P2", "-o", out, "--cross", "dh", "-t", "1"]
    log = os.path.join(out, "xocall.log")

    def text():
        with open(log) as fh:
            return fh.read()
    with monkeypatch.context() as mp:
        mp.setattr(pipeline, "_COUNTS_VERSION", 2)
        mp.setattr(pipeline, "_CALLS_VERSION", 2)
        assert _run(argv) == 0
    seen = len(text())
    assert _run(argv) == 0
    second = text()[seen:]
    assert "reusing finished step 'calls_c1'" not in second and "reusing finished step 'counts'" not in second
    seen += len(second)
    assert _run(argv) == 0
    assert "reusing finished step 'calls_c1'" in text()[seen:]
    st = pd.read_csv(os.path.join(out, "samples.tsv"), sep="\t")
    assert st["mixed_p"].notna().all()
