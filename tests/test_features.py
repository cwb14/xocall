import gzip

import numpy as np
import pandas as pd
import pytest

from xocall import intervals, model
from xocall.biology import _constants as K
from xocall.biology import features, landscape

SIZE = 1_000_000


def _xo(starts, width=200, chrom="c"):
    s = np.asarray(starts, dtype=np.int64)
    n = s.size
    return pd.DataFrame({"chrom": chrom, "start": s, "end": s + width, "mid": s + width // 2, "width": width,
                         "design": "family", "unit": [f"u{i}" for i in range(n)], "track": "parent1",
                         "left_state": "a", "right_state": "b", "support_left": 5, "support_right": 5,
                         "lod": 10.0, "filter": "PASS", "event_id": [f"x{i}" for i in range(n)]})


def _bed(path, rows):
    with open(path, "w") as fh:
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")
    return str(path)


def test_enrichment_detected(tmp_path):
    rng = np.random.default_rng(1)
    feat = [("c", i * 20_000, i * 20_000 + 2_000) for i in range(50)]          # 10% of the chromosome
    bed = _bed(tmp_path / "genes.bed", feat)
    inside = [rng.integers(s, e - 200) for _, s, e in feat]                    # half planted in features
    outside = rng.integers(0, SIZE - 200, size=50)                               # half anywhere
    ex = model.Exposure({"c": SIZE})
    ex.add("c", [0], [SIZE], 10)
    res = features.enrichment(_xo(np.r_[inside, outside]), ex, [bed], n_null=300, seed=2)
    assert list(res.columns) == ["class", "observed_share", "null_share", "fold", "lo", "hi", "p", "n_crossovers",
                                 "median_feature_bp", "median_interval_bp", "file"]
    r = res.iloc[0]
    assert r["class"] == "genes" and r["n_crossovers"] == 100
    assert r["null_share"] == pytest.approx(0.10, abs=0.01)
    assert r["observed_share"] == pytest.approx(0.55, abs=0.05)
    assert r["fold"] > 3 and r["lo"] > 1


def test_null_respects_exposure(tmp_path):
    rng = np.random.default_rng(3)
    bed = _bed(tmp_path / "f.bed", [("c", 0, 50_000, "seen"), ("c", 600_000, 700_000, "unseen")])
    ex = model.Exposure({"c": SIZE})
    ex.add("c", [0], [500_000], 10)                                             # second half never observed
    xo = _xo(rng.integers(0, 500_000 - 200, size=400))
    res = features.enrichment(xo, ex, [bed], n_null=300, seed=4).set_index("class")
    assert res.loc["seen", "null_share"] == pytest.approx(0.10, abs=0.01)      # 10% of the observed half, not 5%
    assert res.loc["seen", "lo"] < 1 < res.loc["seen", "hi"]
    assert res.loc["unseen", "null_share"] == 0 and res.loc["unseen", "observed_share"] == 0
    assert np.isnan(res.loc["unseen", "fold"])


@pytest.mark.parametrize("n,feature_bp,expected", [(10, 2_000, 1), (20, 2_000, 2), (200, 1_000, 10)])
def test_poisson_interval_covers_fold_one(tmp_path, n, feature_bp, expected):
    # crossovers placed with no regard to features (true fold 1); classes of 10% and 5% of the chromosome;
    # seeds 1000-1039: the exact Poisson interval covers 1 in at least 36 of 40 (a calibrated 95% interval does
    # so with probability 0.95; Garwood intervals cover at least 95%)
    bed = _bed(tmp_path / "f.bed", [("c", i * 20_000, i * 20_000 + feature_bp) for i in range(50)])
    ex = model.Exposure({"c": SIZE})
    ex.add("c", [0], [SIZE], 10)
    hits = 0
    for seed in range(40):
        rng = np.random.default_rng(1000 + seed)
        r = features.enrichment(_xo(rng.integers(0, SIZE - 200, size=n)), ex, [bed], n_null=200, seed=seed).iloc[0]
        assert r["null_share"] * n == pytest.approx(expected, rel=0.25)       # null mean of 200 draws
        hits += r["lo"] <= 1 <= r["hi"]
    assert hits >= 36


def test_no_overlap_gives_zero_with_an_upper_limit(tmp_path):
    bed = _bed(tmp_path / "f.bed", [("c", 900_000, 950_000)])
    ex = model.Exposure({"c": SIZE})
    ex.add("c", [0], [SIZE], 10)
    r = features.enrichment(_xo(np.arange(10) * 10_000), ex, [bed], n_null=200, seed=1).iloc[0]
    assert r["observed_share"] == 0 and r["fold"] == 0 and r["lo"] == 0
    assert r["hi"] == pytest.approx(3.689 / (10 * r["null_share"]), rel=1e-3)   # Garwood upper limit for 0


def test_effective_count_interval():
    whole = np.array([1.0, 0.0, 1.0, 1.0, 0.0])                         # every share 0 or 1: plain Garwood
    lo, hi = landscape.garwood(np.array([3.0]))
    assert features._interval(whole) == pytest.approx((lo[0], hi[0]))
    shares = np.full(400, 0.1)                                           # 400 crossovers each 10% in the class
    lo, hi = features._interval(shares)
    assert lo < 40 < hi and (hi - lo) / 40 < 0.25                        # n_eff 400, not 40
    assert features._interval(np.zeros(3)) == pytest.approx((0.0, 3.689), abs=1e-3)


def test_a_sliver_of_overlap_is_not_stronger_evidence_than_none(tmp_path):
    # 50 crossovers of 200 bp, features over 10% of the chromosome (5 crossovers expected in them): none overlaps,
    # then one overlaps by 12% of its interval. The upper limit stays at the limit for no overlap.
    bed = _bed(tmp_path / "f.bed", [("c", i * 20_000, i * 20_000 + 2_000) for i in range(50)])
    ex = model.Exposure({"c": SIZE})
    ex.add("c", [0], [SIZE], 10)
    starts = np.arange(50) * 20_000 + 10_000
    none = features.enrichment(_xo(starts), ex, [bed], n_null=200, seed=1).iloc[0]
    starts[3] = 3 * 20_000 - 176                                         # 24 of its 200 bp inside a feature
    sliver = features.enrichment(_xo(starts), ex, [bed], n_null=200, seed=1).iloc[0]
    assert none["observed_share"] == 0 and sliver["observed_share"] == pytest.approx(0.12 / 50)
    assert sliver["null_share"] == none["null_share"]
    assert none["hi"] == pytest.approx(3.689 / (50 * none["null_share"]), rel=1e-3)
    assert sliver["hi"] == pytest.approx(none["hi"])
    one = landscape.garwood(np.array([1.0]))[0][0]                       # lower limit: effective count of 1
    assert sliver["lo"] == pytest.approx(0.12 * one / (50 * sliver["null_share"]))


def test_upper_limit_is_never_below_the_limit_for_no_overlap():
    zero = features._interval(np.zeros(20))[1]
    for shares in ([0.12], [0.6], [0.05] * 20, [0.3, 0.3, 0.3]):
        f = np.r_[shares, np.zeros(20)]
        s, n_eff = f.sum(), f.sum() ** 2 / np.sum(f * f)
        lo, hi = features._interval(f)
        assert landscape.garwood(np.array([n_eff]))[1][0] * s / n_eff < zero   # the effective-count limit is lower
        assert hi == pytest.approx(zero)
        assert lo == pytest.approx(landscape.garwood(np.array([n_eff]))[0][0] * s / n_eff)
    for shares, n_eff in ([0.9], 1.0), ([0.1] * 400, 400.0):             # above the floor: nothing changes
        lo, hi = features._interval(np.r_[shares, np.zeros(20)])
        assert hi == pytest.approx(landscape.garwood(np.array([n_eff]))[1][0] * shares[0]) and hi > zero


def _placement(fs, feature_bp, w, target):
    """Crossover intervals of width w placed like the null (uniform midpoint, clipped to the chromosome) and
    tilted by exp(beta x overlap share) until the fold is target: the interval start for each midpoint, the
    probability of each midpoint, the exact true fold and the overlap share for each midpoint."""
    cover = np.zeros(SIZE + 1)
    np.add.at(cover, fs, 1)
    np.add.at(cover, fs + feature_bp, -1)
    cum = np.r_[0, np.cumsum(np.minimum(np.cumsum(cover)[:-1], 1))]
    start = np.clip(np.arange(SIZE) - w // 2, 0, SIZE - w)
    f = (cum[start + w] - cum[start]) / w
    lo_b, hi_b = (0.0, 200.0) if target > 1 else (-200.0, 0.0)
    beta = 0.0
    while target != 1 and hi_b - lo_b > 1e-6:
        beta = (lo_b + hi_b) / 2
        q = np.exp(beta * (f - f.max()))
        lo_b, hi_b = (beta, hi_b) if (q * f).sum() / q.sum() / f.mean() < target else (lo_b, beta)
    q = np.exp(beta * (f - f.max()))
    q /= q.sum()
    true = float((q * f).sum() / f.mean())
    assert true == pytest.approx(target, abs=1e-3)
    return start, q, true, f


@pytest.mark.parametrize("target", [1.0, 1.14])
def test_interval_covers_the_true_fold_when_intervals_are_wide(tmp_path, target):
    # 500 features of 200 bp in 25 clusters (10% of the chromosome), 400 crossovers with 20-kb intervals placed
    # like the null (uniform midpoint, clipped to the chromosome) and, for 1.14, tilted toward feature-rich
    # stretches; the true fold is computed exactly over every midpoint. Seeds 5000-5039: covered in >= 36 of 40.
    rng = np.random.default_rng(77)
    blocks = rng.choice(np.arange(0, SIZE - 10_000, 10_000), size=25, replace=False)
    fs = np.sort(np.concatenate([b + rng.choice(np.arange(0, 10_000, 200), size=20, replace=False) for b in blocks]))
    bed = _bed(tmp_path / "f.bed", [("c", int(x), int(x) + 200) for x in fs])
    w = 20_000
    start, q, true, _ = _placement(fs, 200, w, target)
    ex = model.Exposure({"c": SIZE})
    ex.add("c", [0], [SIZE], 10)
    hits = 0
    for seed in range(40):
        mid = np.random.default_rng(5000 + seed).choice(SIZE, size=400, p=q)
        r = features.enrichment(_xo(start[mid], width=w), ex, [bed], n_null=200, seed=seed).iloc[0]
        hits += r["lo"] <= true <= r["hi"]
        assert (r["hi"] - r["lo"]) / r["fold"] < 0.45                    # plain Garwood on S of about 40 gives 0.65
    assert hits >= 36


@pytest.mark.parametrize("target", [0.5, 1.0])
def test_interval_covers_the_true_fold_when_overlap_is_under_one_crossover(tmp_path, target):
    # 50 features of 2 kb (10% of the chromosome) and 10 crossovers with 2-kb intervals: one crossover's worth of
    # overlap is expected at fold 1, mostly as parts of one or two intervals. Crossovers are placed like the null
    # and, for 0.5, tilted away from the features; the true fold is exact. Seeds 7000-7039: covered in >= 36 of
    # 40, and the summed overlap S is below 1 in at least half of the runs.
    fs = np.arange(50) * 20_000 + 5_000
    bed = _bed(tmp_path / "f.bed", [("c", int(x), int(x) + 2_000) for x in fs])
    w, n = 2_000, 10
    start, q, true, f = _placement(fs, 2_000, w, target)
    ex = model.Exposure({"c": SIZE})
    ex.add("c", [0], [SIZE], 10)
    hits = below = 0
    for seed in range(40):
        mid = np.random.default_rng(7000 + seed).choice(SIZE, size=n, p=q)
        r = features.enrichment(_xo(start[mid], width=w), ex, [bed], n_null=200, seed=seed).iloc[0]
        assert r["observed_share"] * n == pytest.approx(f[mid].sum())
        hits += r["lo"] <= true <= r["hi"]
        below += f[mid].sum() < 1
    assert below >= 20
    assert hits >= 36


def test_feature_and_interval_sizes_reported(tmp_path):
    bed = _bed(tmp_path / "f.bed", [("c", i * 20_000, i * 20_000 + 150) for i in range(50)])
    ex = model.Exposure({"c": SIZE})
    ex.add("c", [0], [SIZE], 10)
    r = features.enrichment(_xo(np.arange(30) * 30_000, width=5_000), ex, [bed], n_null=50, seed=1).iloc[0]
    assert r["median_feature_bp"] == 150 and r["median_interval_bp"] == 5_000


def test_wide_interval_counts_by_its_overlap(tmp_path):
    bed = _bed(tmp_path / "f.bed", [("c", 1000, 1100)])
    ex = model.Exposure({"c": SIZE})
    ex.add("c", [0], [SIZE], 1)
    res = features.enrichment(_xo([1000, 900], width=400), ex, [bed], n_null=50, seed=1)
    assert res["observed_share"].iloc[0] == pytest.approx((100 / 400 + 100 / 400) / 2)


def test_gff_is_one_based(tmp_path):
    gff = tmp_path / "a.gff3.gz"
    with gzip.open(gff, "wt") as fh:
        fh.write("##gff-version 3\n")
        fh.write("c\tsrc\tgene\t11\t20\t.\t+\t.\tID=g1\n")             # 1-based closed 11..20 = [10, 20)
        fh.write("c\tsrc\texon\t11\t15\t.\t+\t.\tParent=g1\n")
        fh.write("c\tsrc\ttRNA\t500\t600\t.\t+\t.\tID=t1\n")
        for i in range(200):                                          # tRNA is under 1% of the records
            fh.write(f"c\tsrc\tgene\t{1000 + 100 * i}\t{1050 + 100 * i}\t.\t+\t.\tID=g{i + 2}\n")
            fh.write(f"c\tsrc\texon\t{1000 + 100 * i}\t{1010 + 100 * i}\t.\t+\t.\tParent=g{i + 2}\n")
        fh.write("##FASTA\n>c\nACGT\n")
    iv = features.read_features(str(gff), {"c": SIZE})
    gene = iv["gene"]["c"]
    assert gene[0][0] == 10 and gene[1][0] == 20
    assert "tRNA" not in iv
    ex = model.Exposure({"c": SIZE})
    ex.add("c", [0], [SIZE], 1)
    res = features.enrichment(_xo([10, 9, 20], width=1), ex, [str(gff)], n_null=20, seed=1).set_index("class")
    assert res.loc["gene", "observed_share"] == pytest.approx(1 / 3)         # base 10 in, bases 9 and 20 out


def test_bed_classes_from_name_column(tmp_path):
    rows = [("c", i * 1000, i * 1000 + 100, "TE" if i % 2 else "gene") for i in range(100)]
    rows.append(("other", 0, 10, "TE"))                                        # unknown sequence: ignored
    bed = _bed(tmp_path / "anno.bed", rows)
    iv = features.read_features(bed, {"c": SIZE})
    assert set(iv) == {"TE", "gene"}
    many = _bed(tmp_path / "ids.bed", [("c", i * 1000, i * 1000 + 10, f"id{i}") for i in range(50)])
    assert set(features.read_features(many, {"c": SIZE})) == {"ids"}


def test_no_shared_names_fails(tmp_path):
    bed = _bed(tmp_path / "x.bed", [("chrZ", 0, 10)])
    with pytest.raises(SystemExit, match="no sequence names shared"):
        features.read_features(bed, {"c": SIZE})


# ---------------------------------------------------------------- reading feature files in chunks

def _whole_file(path, chrom_sizes):
    """Reference: the whole file in memory at once, then merged per class and chromosome (the rules of
    read_features: GFF types under 1% of the records dropped; a BED name column with a missing name or more
    than K.MAX_BED_CLASSES names makes one class named after the file)."""
    gff = features._is_gff(path)
    rows = []
    with features._open(path) as fh:
        for line in fh:
            if gff and line.startswith("##FASTA"):
                break
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            f = line.rstrip("\n").split("\t")
            try:
                s, e, c = (int(f[3]) - 1, int(f[4]), f[2]) if gff else (int(f[1]), int(f[2]), f[3] if len(f) > 3
                                                                       else None)
            except (IndexError, ValueError):
                continue
            if e > s >= 0:
                rows.append((f[0], c, s, e))
    df = pd.DataFrame(rows, columns=["chrom", "cls", "start", "end"])
    if gff:
        share = df["cls"].value_counts() / len(df)
        df = df[df["cls"].isin(share[share >= K.MIN_CLASS_SHARE].index)]
    elif df["cls"].isna().any() or df["cls"].nunique() > K.MAX_BED_CLASSES:
        df["cls"] = features._stem(path)
    df = df[df["chrom"].isin(set(chrom_sizes))]
    out = {}
    for (c, chrom), g in df.groupby(["cls", "chrom"], sort=True):
        size = chrom_sizes[chrom]
        out.setdefault(str(c), {})[chrom] = intervals.merge_iv(np.minimum(g["start"].to_numpy(np.int64), size),
                                                               np.minimum(g["end"].to_numpy(np.int64), size))
    return out


def _same(a, b):
    assert list(a) == list(b)
    for c in a:
        assert list(a[c]) == list(b[c])
        for chrom in a[c]:
            assert np.array_equal(a[c][chrom][0], b[c][chrom][0]) and np.array_equal(a[c][chrom][1], b[c][chrom][1])
            assert a[c][chrom][0].dtype == np.int64


def _messy_gff(path, rng):
    """Unsorted records on two known and one unknown sequence, overlapping and touching features, features past
    the chromosome end, malformed lines, a rare type (under 1%) and a FASTA section."""
    lines = []
    for i in range(400):
        chrom = ("c", "d", "scaffold_9")[i % 3]
        s = int(rng.integers(1, SIZE + 5_000))
        kind = ("exon", "CDS", "mRNA")[int(rng.integers(0, 3))]
        lines.append(f"{chrom}\tsrc\t{kind}\t{s}\t{s + int(rng.integers(0, 3_000))}\t.\t+\t.\tID=x{i};Note=\"a b\"\n")
    lines += ["c\tsrc\texon\t100\t200\t.\t+\t.\tID=t1\n", "c\tsrc\texon\t201\t300\t.\t+\t.\tID=t2\n",  # touching
              "c\tsrc\ttRNA\t50\t60\t.\t+\t.\tID=r\n", "c\tsrc\texon\tten\t20\t.\t+\t.\n", "c\tsrc\texon\t5\n",
              "c\tsrc\texon\t30\t20\t.\t+\t.\n", "\n", "# a comment\n"]
    order = rng.permutation(len(lines))
    with gzip.open(path, "wt") as fh:
        fh.write("##gff-version 3\n" + "".join(lines[i] for i in order) + "##FASTA\n>c\nACGT\n")
    return str(path)


@pytest.mark.parametrize("chunk", [1, 7, 64, 1_000_000])
def test_features_read_in_chunks_equal_the_whole_file(tmp_path, monkeypatch, chunk):
    monkeypatch.setattr(K, "CHUNK_ROWS", chunk)
    rng = np.random.default_rng(5)
    sizes = {"c": SIZE, "d": SIZE // 2}
    gff = _messy_gff(tmp_path / "genes.gff3.gz", rng)
    _same(features.read_features(gff, sizes), _whole_file(gff, sizes))
    few = _bed(tmp_path / "few.bed", [("c" if i % 4 else "d", int(s), int(s) + 500, ("TE", "gene", "LTR")[i % 3])
                                      for i, s in enumerate(rng.integers(0, SIZE // 2, size=300))])
    _same(features.read_features(few, sizes), _whole_file(few, sizes))
    # more than K.MAX_BED_CLASSES names, only after 200 records with 3 classes: one class named after the file
    many = _bed(tmp_path / "many.bed", [("c", int(s), int(s) + 200, ("TE", "gene", "LTR")[i % 3] if i < 200
                                         else f"id{i}") for i, s in enumerate(rng.integers(0, SIZE, size=300))])
    _same(features.read_features(many, sizes), _whole_file(many, sizes))
    assert set(features.read_features(many, sizes)) == {"many"}
    # a line without a name late in the file: one class as well
    rows = [("c", int(s), int(s) + 300, "gene") for s in rng.integers(0, SIZE, size=150)] + [("c", 7, 90)]
    plain = _bed(tmp_path / "plain.bed", rows)
    _same(features.read_features(plain, sizes), _whole_file(plain, sizes))
    assert set(features.read_features(plain, sizes)) == {"plain"}


def test_feature_records_held_in_chunks(tmp_path, monkeypatch):
    """Records of a feature file are held at most K.CHUNK_ROWS at a time (a gene annotation of a large genome
    has tens of millions of records); only the merged features are kept."""
    monkeypatch.setattr(K, "CHUNK_ROWS", 50)
    gff = _messy_gff(tmp_path / "genes.gff3.gz", np.random.default_rng(6))
    seen, real = [], features._add_chunk

    def spy(store, cls, chrom, starts, ends):
        seen.append(len(starts))
        return real(store, cls, chrom, starts, ends)

    monkeypatch.setattr(features, "_add_chunk", spy)
    sizes = {"c": SIZE, "d": SIZE // 2}
    got = features.read_features(gff, sizes)
    assert max(seen) <= 50 and sum(seen) == 403                        # every well-formed record, once
    _same(got, _whole_file(gff, sizes))


def test_records_waiting_are_bounded_over_all_classes_and_sequences(tmp_path, monkeypatch):
    """An unsorted annotation spread thinly over many sequences and types: the records waiting to be merged are
    bounded over all classes and sequences together (at most K.CHUNK_ROWS or K.WAIT_SHARE of the merged
    intervals, whichever is more), not for each one; the result equals reading the whole file."""
    monkeypatch.setattr(K, "CHUNK_ROWS", 50)
    rng = np.random.default_rng(8)
    sizes = {f"s{i}": 200_000 for i in range(300)}
    path = tmp_path / "spread.gff3"
    with open(path, "w") as fh:
        for i in range(6_000):                                        # about 5 records per type and sequence
            s = int(rng.integers(1, 199_000))
            fh.write(f"s{rng.integers(0, 300)}\tsrc\t{('exon', 'CDS', 'mRNA', 'gene')[i % 4]}\t{s}\t"
                     f"{s + int(rng.integers(50, 500))}\t.\t+\t.\tID=x{i}\n")
    seen, real = [], features._add_chunk

    def spy(store, *args):
        real(store, *args)
        seen.append((store.n_wait, store.n_done))

    monkeypatch.setattr(features, "_add_chunk", spy)
    got = features.read_features(str(path), sizes)
    assert len(seen) == 120 and all(w <= max(50, K.WAIT_SHARE * d) for w, d in seen)
    assert max(d for _, d in seen) > 4_000                            # most records are merged before the end
    _same(got, _whole_file(str(path), sizes))


# ---------------------------------------------------------------- the p-value when gaps between markers follow features

PERIOD, FEATURE = 20_000, 2_000          # features every 20 kb, 2 kb long: 10% of the chromosome


def _gap_layout(tmp_path, seed, markers_at):
    """Crossovers uniform along a 2-Mb chromosome (no enrichment); each one's interval is the gap between the two
    markers around it, as a family or pool door reports it. markers_at: 'ends' puts a marker at both ends of every
    feature, so a gap is either a whole feature or a whole stretch between features; 'middle' puts one marker in
    the middle of every feature, so every gap spans exactly one period; 'random' scatters markers independently."""
    size = 2_000_000
    rng = np.random.default_rng(seed)
    starts = np.arange(0, size, PERIOD)
    m = {"ends": np.sort(np.r_[starts, starts + FEATURE]), "middle": starts + FEATURE // 2,
         "random": np.sort(rng.choice(size, size=2 * starts.size, replace=False))}[markers_at]
    x = rng.integers(m[0], m[-1], size=200)
    j = np.searchsorted(m, x, side="right")
    s, e = m[j - 1], m[j]
    xo = _xo(s).assign(end=e, width=e - s, mid=(s + e) // 2, chrom="c")
    ex = model.Exposure({"c": size})
    ex.add("c", [m[0]], [m[-1]], 1)
    bed = _bed(tmp_path / "f.bed", [("c", a, a + FEATURE) for a in starts])
    return features.enrichment(xo, ex, [bed], n_null=1000, seed=seed).iloc[0]


def test_p_value_holds_its_level_when_marker_gaps_follow_the_features(tmp_path):
    """With a marker at each end of every feature, a crossover's interval is a whole feature or a whole stretch
    between features (share 1 or 0). Moving that interval to a random place (the null) gives fractional shares
    with far less spread, so a p-value from the null's spread calls 'enrichment' in most runs without any."""
    p = np.array([_gap_layout(tmp_path, seed, "ends")["p"] for seed in range(40)])
    assert np.sum(p < 0.05) <= 4                                    # a 5% test: about 2 of 40, rarely over 4


@pytest.mark.parametrize("markers_at", ["ends", "middle", "random"])
def test_p_value_is_the_test_of_the_reported_interval(tmp_path, markers_at):
    """p < 0.05 exactly when the 95% interval of the fold leaves out 1, whatever the layout."""
    for seed in range(12):
        r = _gap_layout(tmp_path, seed, markers_at)
        assert (r["p"] < 0.05) == (r["lo"] > 1 or r["hi"] < 1), (seed, r["p"], r["lo"], r["hi"])
        assert 0 < r["p"] <= 1


def test_p_value_when_every_interval_spans_one_period(tmp_path):
    """Every interval covers exactly one feature and one gap, so every crossover overlaps the features by exactly
    10%: the data cannot tell enrichment from none, and p must say so (no decision by rounding)."""
    r = _gap_layout(tmp_path, 3, "middle")
    assert r["observed_share"] == pytest.approx(0.1) and r["fold"] == pytest.approx(1.0)
    assert r["p"] > 0.5


def test_p_value_of_a_sliver_is_no_smaller_than_of_none():
    """Depletion: a sliver of overlap is not stronger evidence than no overlap at all (as for the interval)."""
    none = features._p_value(np.zeros(100), 2.0)
    sliver = features._p_value(np.r_[0.01, np.zeros(99)], 2.0)
    assert none == pytest.approx(min(1.0, 2 * np.exp(-2.0))) and sliver >= none
    assert features._p_value(np.zeros(100), 5.0) < 0.05                  # 5 expected, none seen: depleted
    assert np.isnan(features._p_value(np.zeros(10), 0.0))               # nothing expected: no test
