"""Assembly-to-reference PAF -> one-to-one callable track: cs parsing, chaining, coordinates, masking."""
import gzip

import numpy as np

from xocall.genomes import paf_tracks as P


def paf_line(q, ql, qs, qe, st, t, tl, ts, te, cs, tp="P"):
    nm = sum(int(x) for x in __import__("re").findall(r":(\d+)", cs))
    return "\t".join(map(str, [q, ql, qs, qe, st, t, tl, ts, te, nm, te - ts, 60, f"tp:A:{tp}", f"cs:Z:{cs}"])) + "\n"


def test_parse_cs():
    bl, sn, ind = P.parse_cs(":10*ag:5+tt:3-cc:2", 100, 0, "+")
    assert bl == [(100, 116, 0), (116, 119, 18), (121, 123, 21)]
    assert sn == [(110, 0, 2)]
    assert ind == [(116, 2), (119, -2)]


def test_chain():
    recs = [
        dict(q="c", qs=0, qe=100, st="+", t="X", ts=1000, te=1100, nm=100),
        dict(q="c", qs=120, qe=200, st="+", t="X", ts=1150, te=1230, nm=80),
        dict(q="c", qs=100, qe=120, st="+", t="Y", ts=5, te=25, nm=20),
        dict(q="c", qs=300, qe=400, st="-", t="X", ts=50, te=150, nm=100),
    ]
    ch = P.chain_records(recs, 10_000, 10)
    assert sorted(map(tuple, ch), key=len, reverse=True)[0] == (0, 1)


def test_snv_coordinates_zero_based(tmp_path):
    paf = tmp_path / "a.paf"
    # alignment starts at 0-based reference position 100; 5 matches, then a mismatch: reference position 105
    paf.write_text(paf_line("ctg1", 70_000, 0, 60_000, "+", "chr1", 100_000, 100, 60_100, ":5*ag:59994"))
    cal = P.paf_to_track(str(paf), ["chr1", "chr2"], str(tmp_path / "a.npz"))
    assert cal == {"chr1": 60_000, "chr2": 0}
    tr = np.load(tmp_path / "a.npz")
    assert tr["chr1|snv_pos"].tolist() == [105]
    assert tr["chr1|snv_ref"].tolist() == [0] and tr["chr1|snv_alt"].tolist() == [2]
    assert tr["chr1|bs"].tolist() == [100] and tr["chr1|be"].tolist() == [60_100]
    assert tr["chr1|het_pos"].size == 0 and "chr2|bs" not in tr
    assert (tmp_path / "a.chains.tsv").exists()


def test_one_to_one_masks_double_coverage(tmp_path):
    paf = tmp_path / "b.paf.gz"
    with gzip.open(paf, "wt") as fh:
        # reference side: two contigs over chr1 [0,100k) and [80k,180k): [80k,100k) is covered twice
        fh.write(paf_line("ctgA", 100_000, 0, 100_000, "+", "chr1", 500_000, 0, 100_000, ":90000*ct:9999"))
        fh.write(paf_line("ctgB", 100_000, 0, 100_000, "+", "chr1", 500_000, 80_000, 180_000, ":100000"))
        # contig side: ctgC [0,100k) -> chr2 [0,100k) (+) and ctgC [50k,150k) -> chr3 [0,100k) (-):
        # contig bases [50k,100k) align twice
        fh.write(paf_line("ctgC", 150_000, 0, 100_000, "+", "chr2", 300_000, 0, 100_000, ":100000"))
        fh.write(paf_line("ctgC", 150_000, 50_000, 150_000, "-", "chr3", 300_000, 0, 100_000, ":100000"))
        fh.write(paf_line("ctgD", 100_000, 0, 100_000, "+", "chr1", 500_000, 300_000, 400_000, ":100000", tp="S"))
    cal = P.paf_to_track(str(paf), ["chr1", "chr2", "chr3"], str(tmp_path / "b.npz"))
    tr = np.load(tmp_path / "b.npz")
    assert tr["chr1|bs"].tolist() == [0, 100_000] and tr["chr1|be"].tolist() == [80_000, 180_000]
    assert tr["chr1|snv_pos"].size == 0                  # the SNV at 90,000 lies in the doubly covered stretch
    assert tr["chr2|bs"].tolist() == [0] and tr["chr2|be"].tolist() == [50_000]
    # minus strand: contig 50k..100k pairs with reference 50k..100k (contig end aligns to reference start)
    assert tr["chr3|bs"].tolist() == [0] and tr["chr3|be"].tolist() == [50_000]
    assert cal == {"chr1": 160_000, "chr2": 50_000, "chr3": 50_000}


def test_tandem_repeat_snv_counted_once(tmp_path):
    """One contig segment aligned twice within one chain (a tandem repeat): record A maps contig [0,60k) to
    chr1 [0,60k), record B maps contig [50k,110k) to chr1 [45k,105k). Contig bases [50k,60k) align twice
    and are masked: A keeps chr1 [0,50k), B keeps chr1 [55k,105k) (contig [60k,110k)). A difference counts
    only if the record that carries it still covers it."""
    paf = tmp_path / "t.paf"
    paf.write_text(
        # A: SNVs at chr1 57,000 (contig 57,000) and 58,000 (contig 58,000), both in A's masked piece
        paf_line("ctgT", 120_000, 0, 60_000, "+", "chr1", 200_000, 0, 60_000, ":57000*ag:999*ct:1999")
        # B: SNVs at chr1 52,000 (contig 57,000, masked) and 57,000 (contig 62,000, kept)
        + paf_line("ctgT", 120_000, 50_000, 110_000, "+", "chr1", 200_000, 45_000, 105_000, ":7000*ga:4999*ac:47999"))
    cal = P.paf_to_track(str(paf), ["chr1"], str(tmp_path / "t.npz"))
    with np.load(tmp_path / "t.npz") as tr:
        assert tr["chr1|bs"].tolist() == [0, 55_000] and tr["chr1|be"].tolist() == [50_000, 105_000]
        assert tr["chr1|bchain"].tolist() == [0, 0]
        assert tr["chr1|snv_pos"].tolist() == [57_000]           # B's difference, once; A's two are gone
        assert tr["chr1|snv_ref"].tolist() == [0] and tr["chr1|snv_alt"].tolist() == [1]
    assert cal == {"chr1": 100_000}


def test_short_chain_dropped(tmp_path):
    paf = tmp_path / "c.paf"
    paf.write_text(paf_line("ctg1", 30_000, 0, 30_000, "+", "chr1", 100_000, 0, 30_000, ":30000"))
    assert P.paf_to_track(str(paf), ["chr1"], str(tmp_path / "c.npz")) == {"chr1": 0}


def test_missing_cs_fails(tmp_path):
    paf = tmp_path / "d.paf"
    paf.write_text("ctg1\t1000\t0\t1000\t+\tchr1\t5000\t0\t1000\t1000\t1000\t60\ttp:A:P\n")
    try:
        P.paf_to_track(str(paf), ["chr1"], str(tmp_path / "d.npz"))
    except SystemExit as e:
        assert "cs" in str(e) and "d.paf" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_no_primary_records_fails(tmp_path):
    """An empty PAF, or one whose records carry no tp:A:P tag (not minimap2 -c output), is refused with a
    plain message instead of giving a track with no callable bases."""
    cases = {"empty.paf": "",
             "notp.paf": "ctg1\t1000\t0\t1000\t+\tchr1\t5000\t0\t1000\t1000\t1000\t60\tcs:Z::1000\n",
             "second.paf": paf_line("ctg1", 1000, 0, 1000, "+", "chr1", 5000, 0, 1000, ":1000", tp="S")}
    for name, text in cases.items():
        paf = tmp_path / name
        paf.write_text(text)
        try:
            P.paf_to_track(str(paf), ["chr1"], str(tmp_path / "x.npz"))
        except SystemExit as e:
            assert "no primary alignment" in str(e) and name in str(e)
        else:
            raise AssertionError(f"expected SystemExit for {name}")
