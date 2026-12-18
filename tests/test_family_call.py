import numpy as np
import pandas as pd
import pytest

from xocall import model
from xocall.family import _constants as fc
from xocall.family import call, markers, observe, phase
from xocall.family.phase import Track
from xocall.simulate.family import simulate_family

SIZES = {"c1": 2_000_000, "c2": 1_500_000}
TOL = fc.SHORT_TRACT_BP          # a call is about a true crossover when the truth lies this close to its interval


def run_calls(vcf, truth, cross, chroms=SIZES, drop=(), edit=None):
    """classify -> phase -> fit_emissions -> call_chrom on every chromosome; returns per chromosome
    (Markers, tracks, TrackCalls). edit(obs), if given, changes the allele counts before classify."""
    roles = {s: r for s, r in truth.attrs["roles"].items() if s not in drop}
    out = {}
    for c in chroms:
        obs = observe.read_vcf_chrom(vcf, c, list(roles))
        if edit is not None:
            edit(obs)
        m = markers.classify(obs, roles, cross, 150)
        tracks = phase.phase_chrom(m, cross)
        em = call.fit_emissions(m, tracks, cross)
        r0 = fc.MORGANS_PER_CHROM / (m.pos[-1] - m.pos[0])
        out[c] = (m, tracks, call.call_chrom(m, tracks, cross, em, r0))
    return out


def visible_truth(truth, res, cross):
    """True crossovers a caller could see: inside the chromosome's kept markers (away from both ends by
    the near-end distance), not paired with another one of the same unit inside one marker gap."""
    rows = []
    for c, (m, tracks, _) in res.items():
        pos = np.unique(np.concatenate([m.pos[t.idx] for t in tracks]))
        lo, hi = pos[0] + fc.SHORT_TRACT_BP, pos[-1] - fc.SHORT_TRACT_BP
        t = truth[(truth["chrom"] == c)].copy()
        t.attrs = {}
        t["gap"] = np.searchsorted(pos, t["pos"].to_numpy())
        if cross != "f2":
            n = t.groupby(["unit", "track", "gap"])["pos"].transform("size")
            t = t[n % 2 == 1].drop_duplicates(["unit", "track", "gap"])
        rows.append(t[(t["pos"] > lo) & (t["pos"] < hi)])
    return pd.concat(rows, ignore_index=True)


def score(xo, truth, track_map=None):
    """(recall, precision, coverage, n_truth, n_calls): truth and PASS calls matched one to one within the
    same unit (and track for f1), a call matching a true crossover at most TOL from its interval;
    coverage = share of matched pairs whose interval contains the true switch (start <= pos <= end)."""
    p = xo[xo["filter"] == "PASS"]
    use_track = track_map is not None
    found = inside = 0
    for key, tg in truth.groupby(["chrom", "unit"] + (["track"] if use_track else [])):
        sel = (p["chrom"] == key[0]) & (p["unit"] == key[1])
        if use_track:
            sel &= p["track"].map(track_map) == key[2]
        cg = p[sel]
        used = np.zeros(len(cg), dtype=bool)
        s, e = cg["start"].to_numpy(), cg["end"].to_numpy()
        for x in tg["pos"].to_numpy():
            d = np.where(x < s, s - x, np.where(x > e, x - e, 0)).astype(float)
            d[used] = np.inf
            if d.size and d.min() <= TOL:
                j = int(d.argmin())
                used[j] = True
                found += 1
                inside += d[j] == 0
    n_t, n_c = len(truth), len(p)
    return found / max(n_t, 1), found / max(n_c, 1), inside / max(found, 1), n_t, n_c


def all_calls(res):
    return pd.concat([r[2].crossovers for r in res.values()], ignore_index=True)


def test_bc_recall_precision(tmp_path):
    vcf, truth = simulate_family("bc", 40, SIZES, 1e-3, 10.0, 0.005, seed=31, out=str(tmp_path / "bc.vcf.gz"))
    res = run_calls(vcf, truth, "bc")
    xo = all_calls(res)
    assert list(xo.columns[:len(model.CROSSOVER_COLUMNS)]) == model.CROSSOVER_COLUMNS
    recall, precision, coverage, n_t, n_c = score(xo, visible_truth(truth, res, "bc"))
    assert n_t > 80
    assert recall >= 0.97 and precision >= 0.97 and coverage >= 0.95
    assert set(xo["track"]) == {"cross"} and set(xo["design"]) == {"family"}
    for c, (m, tracks, tc) in res.items():
        assert tc.params["cross"]["iterations"] >= 1
        # the fitted rate is near the simulated one Morgan per chromosome
        rate = tc.params["cross"]["rate_per_bp"] * SIZES[c]
        assert 0.6 < rate < 1.5


def test_f2_low_coverage(tmp_path):
    vcf, truth = simulate_family("f2", 40, SIZES, 4e-3, 0.5, 0.005, seed=32, parent_depth=20.0,
                                 out=str(tmp_path / "f2.vcf.gz"))
    res = run_calls(vcf, truth, "f2")
    xo = all_calls(res)
    recall, precision, coverage, n_t, n_c = score(xo, visible_truth(truth, res, "f2"))
    assert n_t > 80
    assert recall >= 0.9 and precision >= 0.9
    assert set(xo["track"]) == {"both"}
    bl = pd.concat([r[2].blocks for r in res.values()])
    assert set(bl["state"]) == {"0", "1", "2"}
    # a change of dosage by two is two crossovers, one in each meiosis
    two = xo[(xo["left_state"].isin(["0", "2"])) & (xo["right_state"].isin(["0", "2"]))]
    assert len(two) % 2 == 0


def test_f1_two_tracks_counts(tmp_path):
    vcf, truth = simulate_family("f1", 30, SIZES, 1e-3, 15.0, 0.005, seed=33, out=str(tmp_path / "f1.vcf.gz"))
    res = run_calls(vcf, truth, "f1")
    xo = all_calls(res)
    assert set(xo["track"]) == {"parent1", "parent2"}
    vis = visible_truth(truth, res, "f1")
    recall, precision, coverage, n_t, n_c = score(xo, vis, track_map={"parent1": "parent1", "parent2": "parent2"})
    assert recall >= 0.95 and precision >= 0.95
    # per offspring, per parent and chromosome the count of calls equals the count of visible crossovers
    p = xo[xo["filter"] == "PASS"]
    got = p.groupby(["chrom", "unit", "track"]).size()
    want = vis.groupby(["chrom", "unit", "track"]).size()
    both = pd.concat([got.rename("got"), want.rename("want")], axis=1).fillna(0)
    assert (both["got"] == both["want"]).mean() >= 0.9
    for c, (m, tracks, tc) in res.items():
        names = {o[1] for o in tc.observable}
        assert names == {"parent1", "parent2"}
        assert all(o[4] == 1 for o in tc.observable)          # one meiosis per offspring and parent


def test_ril_het_state_rare(tmp_path):
    vcf, truth = simulate_family("ril", 40, SIZES, 1e-3, 10.0, 0.005, seed=34, ril_selfings=5,
                                 out=str(tmp_path / "ril.vcf.gz"))
    res = run_calls(vcf, truth, "ril")
    xo = all_calls(res)
    recall, precision, coverage, n_t, n_c = score(xo, visible_truth(truth, res, "ril"))
    assert recall >= 0.9 and precision >= 0.9
    bl = pd.concat([r[2].blocks for r in res.values()])
    assert set(bl["state"]) == {"a", "b", "het"}
    share = (bl.loc[bl["state"] == "het", "end"] - bl.loc[bl["state"] == "het", "start"]).sum() / \
        (bl["end"] - bl["start"]).sum()
    assert 0.002 < share < 0.15                           # F6: about 3% of the genome still heterozygous
    for c, (m, tracks, tc) in res.items():
        assert 0 < tc.params["both"]["het_share"] < 0.15
        assert all(o[4] == 2 for o in tc.observable)          # two meiosis equivalents per line


def test_gametes_haploid(tmp_path):
    vcf, truth = simulate_family("gametes", 40, SIZES, 1e-3, 1.0, 0.005, seed=35, parents_in_vcf=False,
                                 out=str(tmp_path / "g.vcf.gz"))
    res = run_calls(vcf, truth, "gametes")
    xo = all_calls(res)
    recall, precision, coverage, n_t, n_c = score(xo, visible_truth(truth, res, "gametes"))
    assert recall >= 0.9 and precision >= 0.9
    bl = pd.concat([r[2].blocks for r in res.values()])
    assert set(bl["state"]) == {"a", "b"}


def test_conversion_goes_to_short_tracts(tmp_path):
    vcf, truth = simulate_family("bc", 30, SIZES, 3e-3, 15.0, 0.0, seed=36, decoys={"conversion": 40},
                                 out=str(tmp_path / "conv.vcf.gz"))
    res = run_calls(vcf, truth, "bc")
    xo = all_calls(res)
    st = pd.concat([r[2].short_tracts for r in res.values()], ignore_index=True)
    conv = truth.attrs["conversions"]
    assert len(st) >= 1
    # every short tract is a planted conversion of that offspring
    for _, r in st.iterrows():
        c = conv[(conv["chrom"] == r["chrom"]) & (conv["unit"] == r["unit"])]
        assert ((c["start"] < r["end"]) & (c["end"] > r["start"])).any()
        assert r["end"] - r["start"] < fc.SHORT_TRACT_BP and r["state"] != r["flank_state"]
    # and no conversion shows up as a crossover
    p = xo[xo["filter"] == "PASS"]
    tp = truth
    for _, cv in conv.iterrows():
        near = p[(p["chrom"] == cv["chrom"]) & (p["unit"] == cv["unit"]) & (p["start"] < cv["end"] + 5_000)
                 & (p["end"] > cv["start"] - 5_000)]
        real = tp[(tp["chrom"] == cv["chrom"]) & (tp["unit"] == cv["unit"])
                  & (tp["pos"] > cv["start"] - 20_000) & (tp["pos"] < cv["end"] + 20_000)]
        assert len(near) <= len(real)


def test_short_tract_needs_more_than_one_wrong_locus():
    """A run of loci inside a block that favors the other haplotype is a short tract only when its LOD clears
    LOD_MIN after correction for the places such a run could start; one contradicting locus never does."""
    n, m = 4, 400
    pos = (np.arange(m) * 1_000 + 500).astype(np.int64)
    state = np.zeros((m, n), dtype=np.int8)
    state[200:, :] = 1
    state[100:104, 0] = 1                     # a four-locus tract in o0 (3 kb)
    state[300, 1] = 0                         # one wrong locus in o1
    x = np.where(state == 1, 1.0, -1.0).astype(np.float32)
    mk = markers.Markers(chrom="c1", pos=pos, cls=np.full(m, "ab", dtype=object), x=x,
                         n=np.full(x.shape, 10, np.int32), k=np.where(state == 1, 5, 0).astype(np.int32),
                         locus=np.arange(m), dropped={}, samples=[f"o{i}" for i in range(n)],
                         fit={"het_dispersion": 0.0, "gt_only": False, "phase_error": 1e-3})
    t = Track("c1", "cross", np.arange(m), np.zeros(m, dtype=np.int8))
    tc = call.call_chrom(mk, [t], "bc", call.fit_emissions(mk, [t], "bc"), 1e-6)
    st = tc.short_tracts
    assert len(st) == 1 and st.iloc[0]["unit"] == "o0"
    assert st.iloc[0]["start"] == pos[100] and st.iloc[0]["end"] == pos[103] + 1 and st.iloc[0]["n_loci"] == 4
    xo = tc.crossovers
    assert (xo.groupby("unit").size() == 1).all() and len(xo) == n


def _bc_markers(pos, state, depth=10):
    m, n = state.shape
    x = np.where(state == 1, 1.0, -1.0).astype(np.float32)
    return markers.Markers(chrom="c1", pos=pos, cls=np.full(m, "ab", dtype=object), x=x,
                           n=np.full(x.shape, depth, np.int32), k=np.where(state == 1, depth // 2, 0).astype(np.int32),
                           locus=np.arange(m), dropped={}, samples=[f"o{i}" for i in range(n)],
                           fit={"het_dispersion": 0.0, "gt_only": False, "phase_error": 1e-3})


def _bc_call(pos, state, depth=10):
    mk = _bc_markers(np.asarray(pos, dtype=np.int64), state, depth)
    t = Track("c1", "cross", np.arange(len(pos)), np.zeros(len(pos), np.int8))
    return call.call_chrom(mk, [t], "bc", call.fit_emissions(mk, [t], "bc"), 1e-6)


def _genes(*groups):
    """Marker positions of genes: (first position, number of loci, distance between loci) each."""
    return np.concatenate([a + np.arange(k) * d for a, k, d in groups]).astype(np.int64)


def test_pair_of_crossovers_needs_a_long_block():
    """A block that leaves and returns is two crossovers only when its own loci, first to last, span
    SHORT_TRACT_BP. With markers 6 kb apart, two loci of the other haplotype (6 kb) could be a tract of 6 kb or
    of up to 18 kb: undecided, no crossover. Three loci span 12 kb: two crossovers. Two loci with flanking loci
    2 kb away (outer 6 kb) are short."""
    pos = (np.arange(200) * 6_000 + 500).astype(np.int64)
    state = np.zeros((200, 3), dtype=np.int8)
    state[100:102, 0] = 1                              # own loci 6 kb, outer bounds 18 kb
    state[100:103, 1] = 1                              # own loci 12 kb
    tc = _bc_call(pos, state)
    assert (tc.crossovers["unit"] == "o1").sum() == 2 and len(tc.crossovers) == 2
    r, = tc.short_tracts.itertuples()
    assert (r.unit, r.start, r.end, r.kind) == ("o0", pos[100], pos[101] + 1, "undecided")
    assert (r.outer_start, r.outer_end) == (pos[99] + 1, pos[102])
    # the offspring does not vouch for the undecided stretch, and the others do
    spans = {u: [(s, e) for v, _, s, e, _ in tc.observable if v == u] for u in ("o0", "o1", "o2")}
    assert len(spans["o1"]) == len(spans["o2"]) == 1
    assert [x[1] for x in spans["o0"]][0] == pos[99] + 1 and [x[0] for x in spans["o0"]][1] == pos[102]
    pos2 = pos.copy()
    pos2[99:103] = [600_000, 602_000, 604_000, 606_000]  # the same two loci, flanking loci now 2 kb away
    state[:, 1] = 0
    tc = _bc_call(np.sort(pos2), state)
    r, = tc.short_tracts.itertuples()
    assert len(tc.crossovers) == 0 and r.kind == "short" and r.n_at_site == 1
    assert (r.start, r.end, r.outer_start, r.outer_end) == (602_000, 604_001, 600_001, 606_000)


@pytest.mark.parametrize("n_loci,step,left,right", [(12, 440, 720_000, 107_000), (4, 820, 60, 80_000)])
def test_one_gene_in_a_marker_desert_is_not_two_crossovers(n_loci, step, left, right):
    """The other haplotype at every locus of one gene (4.9 kb, LOD above 20; or 2.5 kb, LOD above 7), with the next
    markers 720 and 107 kb (60 bp and 80 kb) away: the evidence covers one gene, so it is set aside as undecided
    however high its LOD. The same loci spread over more than 10 kb are two crossovers."""
    def family(step):
        g0 = 2_000_000
        g1 = g0 + (n_loci - 1) * step
        pos = np.r_[_genes((1_000, 300, 6_000)), _genes((g0 - left - 20_000, 40, 500)), _genes((g0, n_loci, step)),
                    _genes((g1 + right, 400, 4_000))]
        pos = np.r_[pos[pos < g0 - left], g0 - left, _genes((g0, n_loci, step)), pos[pos >= g1 + right]]
        state = np.zeros((pos.size, 8), dtype=np.int8)
        state[(pos >= g0) & (pos <= g1), 0] = 1
        return pos, state, g0, g1
    pos, state, g0, g1 = family(step)
    tc = _bc_call(pos, state)
    assert len(tc.crossovers) == 0
    r, = tc.short_tracts.itertuples()
    assert (r.start, r.end, r.kind, r.n_loci) == (g0, g1 + 1, "undecided", n_loci) and r.lod > 7
    assert r.outer_start == g0 - left + 1 and r.outer_end == g1 + right
    pos, state, g0, g1 = family(11_000 // (n_loci - 1) + 1)
    tc = _bc_call(pos, state)
    assert len(tc.short_tracts) == 0 and (tc.crossovers["filter"] == "PASS").sum() == 2


@pytest.mark.parametrize("contrary", [True, False])
def test_locus_merged_across_contrary_ones_does_not_make_a_gene_long(contrary):
    """A block of one gene (6 loci over 1.5 kb) and a locus 38 kb away that also shows the other haplotype. With
    a contrary locus between them, which is merged away, the block is still one gene: undecided, no crossover. With
    none, all loci over 38 kb agree: two crossovers."""
    g = 3_000_000
    left, gene = _genes((1_000, 290, 10_000)), _genes((g, 6, 300))
    far = np.array([g + 38_000])
    pos = np.r_[left, gene, [g + 20_000] if contrary else [], far, _genes((g + 60_000, 290, 10_000))].astype(np.int64)
    state = np.zeros((pos.size, 3), dtype=np.int8)
    state[np.isin(pos, np.r_[gene, far]), 0] = 1
    tc = _bc_call(pos, state)
    assert len(tc.crossovers) == (0 if contrary else 2)
    assert tc.short_tracts["kind"].tolist() == (["undecided"] if contrary else [])


def test_choice_between_tied_blocks_does_not_depend_on_direction():
    """Haplotype a, one gene of b, one gene of a with the same evidence, then b: the crossover lies left or right of
    both genes with the same chance, so its interval covers both, read from either end."""
    size = 6_000_000
    left, right = _genes((1_000, 290, 10_000)), _genes((3_109_000, 289, 10_000))
    pos = np.r_[left, _genes((3_000_000, 4, 500), (3_050_000, 4, 500)), right]
    state = np.zeros((pos.size, 2), dtype=np.int8)
    k = left.size
    state[k:k + 4, 0] = state[k + 8:, 0] = 1
    for flip in (False, True):
        p, s = ((size - 1 - pos)[::-1], state[::-1]) if flip else (pos, state)
        x, = _bc_call(p, s).crossovers.itertuples()
        a, b = (size - x.end, size - x.start) if flip else (x.start, x.end)
        assert x.filter == "PASS" and a <= 3_000_000 and b >= 3_051_501


def test_ties_inside_a_block_do_not_depend_on_direction():
    """Two loci of a gene for the state, two against it, then two for it 15 kb away: either pair alone favors the
    state as much as all six do. The shortest counts, read from either end."""
    first = np.array([0, 300, 5_000, 9_000, 14_700, 14_900])
    gain = np.array([3.0, 3.0, -3.0, -3.0, 3.0, 3.0])
    for at, g in ((first, gain), (15_000 - first[::-1], gain[::-1])):
        assert call._own_span(np.column_stack([np.zeros(6), g]), at, at, 1, {0}) == 201


@pytest.mark.parametrize("cross,states,gaps", [("bc", (1, 0), (1_000, 4_000, 2_000)),
                                               ("bc", (1, 0), (2_000, 4_000, 1_000)),
                                               ("f2", (1,), (1_000, 3_000)), ("f2", (1,), (3_000, 1_000))])
def test_single_loci_of_equal_weight_merge_the_same_way_from_either_end(cross, states, gaps):
    """Between a long block of the first state and one of the last, single loci of equal weight: two that contradict
    their sides (bc), or one of dosage 1 that fits 0 and 2 equally badly (f2). Which goes first, and to which side,
    follows the distances and not the direction of reading."""
    last = 1 if cross == "bc" else 2
    path = np.r_[np.zeros(10, int), states, np.full(10, last)]
    pos = np.cumsum(np.r_[0, np.full(9, 1_500), gaps, np.full(9, 1_500)])
    ll = np.full((path.size, last + 1), -9.0)
    ll[np.arange(path.size), path] = 0.0
    blocks = call.call_unit(ll, pos, pos, 1e-4, cross)[0]
    back = call.call_unit(ll[::-1], pos[-1] - pos[::-1], pos[-1] - pos[::-1], 1e-4, cross)[0]
    n = path.size - 1
    assert [(b[0], b[1], b[2]) for b in blocks] == [(n - b[1], n - b[0], b[2]) for b in back[::-1]]
    assert len(blocks) == 2


def test_chain_counts_f2_switches_in_copies():
    """Dosage 0, genes of 2 and 1, dosage 2: through the gene of 1 the two crossovers are one step each, through the
    gene of 2 both at once; both ways change two copies, so the gene with more evidence stays."""
    args = np.array([0, 2, 1, 2]), np.array([10 ** 6, 3_000, 3_000, 10 ** 6])
    assert [x[0] for x in call._set_aside(*args, np.array([50.0, 5.0, 20.0, 50.0]))] == [1]
    assert [x[0] for x in call._set_aside(*args, np.array([50.0, 20.0, 5.0, 50.0]))] == [2]


def test_tract_inside_a_block_is_judged_by_its_own_loci():
    """A one-gene run of the other haplotype that the rate keeps out of the decoded path, with the next loci 20 kb away:
    still a tract (undecided), not passed over because its outer bounds exceed SHORT_TRACT_BP."""
    pos = np.r_[_genes((1_000, 100, 20_000)), _genes((2_020_000, 4, 500)), _genes((2_041_000, 100, 20_000))]
    ll = np.tile([0.0, -6.0], (pos.size, 1))
    ll[100:104] = [-6.0, 0.0]
    blocks, tracts, _ = call.call_unit(ll, pos, pos, 1e-30, "bc")
    assert len(blocks) == 1 and [(t[0], t[1], t[2]) for t in tracts] == [(100, 103, 1)]
    assert call._kind(*tracts[0][-2:]) == "undecided"


def test_neighboring_one_gene_blocks():
    """Blocks of one gene next to each other, 100 kb apart. Other haplotype in genes 1 and 3, the offspring's own in
    gene 2 between them: both are set aside and no long block is made of them. In genes 1 of 2 before a real
    switch: one crossover and one tract, the weaker gene set aside."""
    g = 3_000_000
    flank_l, flank_r = _genes((1_000, 290, 10_000)), _genes((g + 300_000, 290, 10_000))
    genes = _genes((g, 6, 800), (g + 100_000, 3, 500), (g + 200_000, 6, 800))
    pos = np.r_[flank_l, genes, flank_r]
    state = np.zeros((pos.size, 4), dtype=np.int8)
    k = flank_l.size
    state[k:k + 6, 0] = state[k + 9:k + 15, 0] = 1                 # o0: genes 1 and 3
    state[k:k + 6, 1] = 1                                          # o1: gene 1, then the switch after gene 2
    state[k + 9:, 1] = 1
    tc = _bc_call(pos, state)
    st = tc.short_tracts
    assert (tc.crossovers["unit"] == "o0").sum() == 0
    assert sorted(st.loc[st["unit"] == "o0", "start"]) == [g, g + 200_000]
    assert (tc.crossovers["unit"] == "o1").sum() == 1
    one, = st[st["unit"] == "o1"].itertuples()
    assert one.start == g + 100_000 and one.n_loci == 3            # 3 loci against 6: gene 2 is the odd one
    assert set(st["kind"]) == {"undecided"} and len(st) == 3


def test_one_gene_at_a_chromosome_end_is_near_end():
    """One gene of the other haplotype at the very end of the markers (5 loci over 2 kb, the next marker 200 kb
    away) is the evidence of one gene as well: its switch is near_end, and the exposure of an offspring starts
    only where its own loci have spanned SHORT_TRACT_BP. A terminal block of 12 kb passes."""
    pos = np.r_[_genes((1_000, 5, 500)), _genes((203_000, 300, 4_000))]
    state = np.zeros((pos.size, 4), dtype=np.int8)
    state[:5, 0] = 1
    state[-4:, 1] = 1                                              # the last 12 kb
    tc = _bc_call(pos, state)
    xo = tc.crossovers.set_index("unit")["filter"].to_dict()
    assert xo == {"o0": "near_end", "o1": "PASS"}
    for u, _, s, e, _ in tc.observable:
        assert s >= 203_000 and s - pos[0] >= fc.SHORT_TRACT_BP and pos[-1] + 1 - e >= fc.SHORT_TRACT_BP


@pytest.mark.parametrize("spacing", [1_000, 20_000])
def test_single_decoy_marker_makes_no_crossover(spacing):
    """A decoy marker in a track (about a quarter of its genotypes wrong) disagrees with its neighbors in a
    quarter of the offspring, with full read support, at the end of the chromosome or inside it, with markers
    dense (an interior block of one locus would be a short tract) or sparse (it would be two crossovers).
    It never makes a crossover or a short tract, even with a small fitted error."""
    m_, n = 120, 40
    pos = (np.arange(m_) * spacing + 500).astype(np.int64)
    state = np.zeros((m_, n), dtype=np.int8)
    state[:, n // 2:] = 1                                   # half the offspring on the other haplotype
    rng = np.random.default_rng(3)
    for d in (0, 60, m_ - 1):                               # decoys: first marker, middle, last marker
        wrong = rng.choice(n, n // 4, replace=False)
        state[d, wrong] = 1 - state[d, wrong]
    mk = _bc_markers(pos, state, depth=30)
    mk.fit["phase_error"] = 1e-6
    t = Track("c1", "cross", np.arange(m_), np.zeros(m_, np.int8))
    tc = call.call_chrom(mk, [t], "bc", call.fit_emissions(mk, [t], "bc"), 1e-6)
    assert len(tc.crossovers) == 0 and len(tc.short_tracts) == 0
    # two neighboring loci of the other haplotype are still a short tract (dense) or two crossovers (sparse)
    state2 = state.copy()
    state2[[0, 60, m_ - 1]] = state[[1, 61, m_ - 2]]
    state2[60:62, 0] = 1
    tc = call.call_chrom(_bc_markers(pos, state2, depth=30), [t], "bc", call.fit_emissions(mk, [t], "bc"), 1e-6)
    if spacing < fc.SHORT_TRACT_BP / 3:
        assert len(tc.short_tracts) == 1 and len(tc.crossovers) == 0
    else:
        assert len(tc.short_tracts) == 0 and (tc.crossovers["unit"] == "o0").sum() == 2


def test_parents_named_per_segment():
    """A track in two separately phased segments, each named for a parent: every call carries the name of its
    segment, and the fitted rate is under both names."""
    m_, n = 200, 20
    pos = (np.arange(m_) * 2_000 + 500).astype(np.int64)
    rng = np.random.default_rng(5)
    state = np.repeat(rng.integers(0, 2, (1, n)), m_, axis=0).astype(np.int8)
    state[50:, :5] = 1 - state[50:, :5]                    # a crossover in five offspring in segment 0
    state[150:, 5:9] = 1 - state[150:, 5:9]                # and in four in segment 1
    mk = _bc_markers(pos, state)
    seg = (np.arange(m_) >= 100).astype(np.int64)
    t = Track("c1", "A", np.arange(m_), np.zeros(m_, np.int8), segment=seg)
    names = {("A", 0): "parent1", ("A", 1): "parent2"}
    tc = call.call_chrom(mk, [t], "f1", call.fit_emissions(mk, [t], "f1"), 1e-6, names)
    xo = tc.crossovers
    assert len(xo) == 9
    assert set(xo.loc[xo["start"] < pos[100], "track"]) == {"parent1"}
    assert set(xo.loc[xo["start"] >= pos[100], "track"]) == {"parent2"}
    assert {o[1] for o in tc.observable} == {"parent1", "parent2"} and set(tc.blocks["track"]) == {"parent1", "parent2"}
    assert tc.params["parent1"]["rate_per_bp"] == tc.params["parent2"]["rate_per_bp"]


def test_at_site_counts_offspring():
    st = pd.DataFrame({"chrom": ["c1"] * 4 + ["c2"], "outer_start": [100, 150, 150, 5_000, 100],
                       "outer_end": [200, 260, 260, 6_000, 200], "unit": ["a", "b", "b", "c", "d"]})
    assert list(call.at_site(st)) == [2, 2, 2, 1, 1]


def test_interval_half_open_between_flanking_loci(tmp_path):
    vcf, truth = simulate_family("bc", 20, {"c1": 1_000_000}, 1e-3, 10.0, 0.0, seed=37,
                                 out=str(tmp_path / "iv.vcf.gz"))
    res = run_calls(vcf, truth, "bc", chroms={"c1": 1_000_000})
    m, tracks, tc = res["c1"]
    xo = tc.crossovers
    assert len(xo) > 5
    pos = m.pos[tracks[0].idx]
    clean = 0
    for _, r in xo.iterrows():
        # start is one past a marker, end is a marker: the loci that flank the credible interval
        assert r["start"] - 1 in set(pos) and r["end"] in set(pos)
        assert r["width"] == r["end"] - r["start"] and r["mid"] == (r["start"] + r["end"]) // 2
        col = m.samples.index(r["unit"])
        between = (pos >= r["start"]) & (pos < r["end"])
        clean += not (m.x[tracks[0].idx][between, col] != 0).any()     # no informative marker inside
        bl = tc.blocks[(tc.blocks["unit"] == r["unit"])]
        assert ((bl["end"] == r["start"]).sum() == 1) and ((bl["start"] == r["end"]).sum() == 1)
    # without genotype errors most intervals are just the gap between two clear loci
    assert clean >= 0.8 * len(xo)
    # blocks are half-open: the end of a block is one past its last marker
    assert tc.blocks["end"].isin(pos + 1).all() and tc.blocks["start"].isin(pos).all()


def test_rna_like_ase_no_false_crossovers(tmp_path):
    vcf, truth = simulate_family("f1", 24, SIZES, 1e-3, 20.0, 0.005, seed=38, parents_in_vcf=False,
                                 ase_dispersion=0.3, out=str(tmp_path / "ase.vcf.gz"))
    res = run_calls(vcf, truth, "f1")
    xo = all_calls(res)
    p = xo[xo["filter"] == "PASS"]
    assert len(p) > 40
    # parents unknown: match each call to a true crossover of the same offspring on either parent
    recall, precision, coverage, n_t, n_c = score(xo, visible_truth(truth, res, "f1").drop_duplicates(["chrom", "unit", "pos"]))
    assert precision >= 0.95


def test_segments_are_called_apart():
    """Markers of two separately phased segments: no crossover across their joint, no exposure over it."""
    n, per = 12, 60
    pos = np.r_[np.arange(per) * 2_000 + 1_000, np.arange(per) * 2_000 + 500_000].astype(np.int64)
    state = np.zeros((2 * per, n), dtype=np.int8)
    state[per:] = 1                                            # every offspring flips at the joint
    x = np.where(state == 1, 1.0, -1.0).astype(np.float32)
    m = markers.Markers(chrom="c1", pos=pos, cls=np.full(pos.size, "ab", dtype=object), x=x,
                        n=np.full(x.shape, 10, np.int32), k=np.where(state == 1, 10, 0).astype(np.int32),
                        locus=np.arange(pos.size), dropped={}, samples=[f"o{i}" for i in range(n)],
                        fit={"het_dispersion": 0.0, "gt_only": False, "phase_error": 0.01})
    t = Track("c1", "cross", np.arange(pos.size), np.zeros(pos.size, dtype=np.int8))
    em = call.fit_emissions(m, [t], "bc")
    joined = call.call_chrom(m, [t], "bc", em, 1e-6)
    assert (joined.crossovers["unit"].nunique()) == n          # one segment: every offspring switches
    t.segment = np.r_[np.zeros(per, np.int64), np.ones(per, np.int64)]
    apart = call.call_chrom(m, [t], "bc", em, 1e-6)
    assert len(apart.crossovers) == 0
    spans = [(o[2], o[3]) for o in apart.observable]
    assert all(e <= pos[per - 1] + 1 or s >= pos[per] for s, e in spans)
    assert apart.params["segment_gaps"] == [(int(pos[per - 1]) + 1, int(pos[per]))]


def test_ambiguous_parent_where_tracks_coincide():
    """Without parents, a stretch where the two tracks are inherited alike cannot tell whose crossover
    a switch is: no exposure there, and calls there are flagged."""
    n, m_per = 40, 300
    pos = np.arange(m_per) * 3_000 + 1_000
    # haplotype of each offspring along track A and B; B copies A over [300 kb, 600 kb)
    def path(seed):
        r = np.random.default_rng(seed)
        out = np.zeros((m_per, n), dtype=np.int8)
        for i in range(n):
            s = r.integers(0, 2)
            cut = sorted(r.integers(10, m_per - 10, r.poisson(1.2)))
            v = np.full(m_per, s)
            for c in cut:
                v[c:] ^= 1
            out[:, i] = v
        return out
    a, b = path(1), path(2)
    same = (pos >= 300_000) & (pos < 600_000)
    b[same] = a[same]
    xa = np.where(a == 1, 1.0, -1.0)
    xb = np.where(b == 1, 1.0, -1.0)
    allpos = np.r_[pos, pos + 1_000]
    o = np.argsort(allpos, kind="stable")
    x = np.r_[xa, xb][o].astype(np.float32)
    mk = markers.Markers(chrom="c1", pos=allpos[o].astype(np.int64), cls=np.full(2 * m_per, "u", dtype=object),
                         x=x, n=np.full(x.shape, 10, np.int32), k=np.where(x > 0, 5, 0).astype(np.int32),
                         locus=np.arange(2 * m_per), dropped={}, samples=[f"o{i}" for i in range(n)],
                         fit={"het_dispersion": 0.0, "gt_only": False, "phase_error": 0.01})
    rows = np.arange(2 * m_per)
    ta = Track("c1", "A", np.sort(rows[o < m_per]), np.zeros(m_per, dtype=np.int8))
    tb = Track("c1", "B", np.sort(rows[o >= m_per]), np.zeros(m_per, dtype=np.int8))
    em = call.fit_emissions(mk, [ta, tb], "f1")
    tc = call.call_chrom(mk, [ta, tb], "f1", em, 1e-6)
    amb = tc.params["ambiguous"]
    assert len(amb) >= 1
    s, e = amb[0]
    assert abs(s - 300_000) < 20_000 and abs(e - 600_000) < 20_000
    xo = tc.crossovers
    inside = (xo["start"] < e) & (xo["end"] > s)
    assert (xo.loc[inside, "filter"] == "ambiguous_parent").all() and inside.any()
    assert (xo.loc[~inside, "filter"] != "ambiguous_parent").all()
    for o_ in tc.observable:
        assert o_[3] <= s or o_[2] >= e


def test_decode_states_ril_het():
    """The RIL chain takes three columns (homozygous a, heterozygous, homozygous b) and returns 0, 1, 2."""
    n = 60
    ll = np.full((n, 3), np.log(0.01))
    ll[:20, 0] = 0.0
    ll[20:35, 1] = 0.0
    ll[35:, 2] = 0.0
    path = call.decode_states(ll, np.arange(n) * 1000, 1e-5, "ril")
    assert list(np.unique(path)) == [0, 1, 2]
    assert (path[:20] == 0).all() and (path[20:35] == 1).all() and (path[35:] == 2).all()
    two = call.decode_states(ll[:, [0, 2]], np.arange(n) * 1000, 1e-5, "bc")
    assert set(np.unique(two)) <= {0, 1}


def test_marker_desert_no_false_crossovers(tmp_path):
    """A long stretch without markers (parents unknown): crossovers are not invented across it, and when the
    phasing splits the chromosome there, the split is recorded and nothing is called across it."""
    sizes = {"c1": 3_000_000}
    vcf, truth = simulate_family("f1", 30, sizes, 1e-3, 15.0, 0.005, seed=39, parents_in_vcf=False, morgans=2.0,
                                 deserts={"c1": [(1_000_000, 2_000_000)]}, out=str(tmp_path / "ds.vcf.gz"))
    res = run_calls(vcf, truth, "f1", chroms=sizes)
    m, tracks, tc = res["c1"]
    xo = tc.crossovers
    p = xo[xo["filter"] == "PASS"]
    recall, precision, coverage, n_t, n_c = score(xo, visible_truth(truth, res, "f1").drop_duplicates(["chrom", "unit", "pos"]))
    assert precision >= 0.9 and n_c > 20
    for s, e in tc.params["segment_gaps"]:
        assert not ((p["start"] < s) & (p["end"] > e)).any()
    for t in tracks:                                       # nothing is observed across a track's own split
        seg = np.asarray(t.segment)
        pos = m.pos[np.asarray(t.idx)]
        for k in np.flatnonzero(np.diff(seg)):
            s, e = pos[k] + 1, pos[k + 1]
            assert all(oe <= s or os_ >= e for _, name, os_, oe, _ in tc.observable if name == t.name)


def test_expression_skew_no_false_crossovers(tmp_path):
    """RNA-like counts: genes of very different expression and a per-gene allelic bias shared by all
    offspring."""
    vcf, truth = simulate_family("f1", 24, SIZES, 1e-3, 20.0, 0.005, seed=40, parents_in_vcf=False,
                                 expression={"gene_bp": 5_000, "level_sd": 1.0, "skew": 0.3},
                                 out=str(tmp_path / "ex.vcf.gz"))
    res = run_calls(vcf, truth, "f1")
    xo = all_calls(res)
    recall, precision, coverage, n_t, n_c = score(xo, visible_truth(truth, res, "f1").drop_duplicates(["chrom", "unit", "pos"]))
    assert precision >= 0.95 and n_c > 30
