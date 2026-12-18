import gzip
import json
import os
import re
import shutil
import socket
import subprocess

import numpy as np
from matplotlib.colors import to_rgb
import pandas as pd
import pytest

from xocall import __version__, model
from xocall.biology import summary
from xocall.report import figure as F
from xocall.report import layout_family, pipeline, tables

pytestmark = pytest.mark.filterwarnings("error")

W = 500_000            # landscape window of the synthetic runs (bp)
SPACING = 2_000        # mean distance between loci of one track (bp)
AXIS_LABELS = {"crossovers on a chromosome pair"}
# the only on-figure lines of five words or more


def _path_blocks(pos, states):
    """Blocks of equal state along loci: (first locus index, last locus index + 1, state)."""
    cut = np.flatnonzero(np.diff(states)) + 1
    a = np.r_[0, cut]
    b = np.r_[cut, states.size]
    return list(zip(a, b, states[a]))


def make_family_run(path, sizes, n_units, *, cross="f1", tracks=("A", "B"), seed=0, flag_unit=None,
                    crossovers_per_chrom=1.0, one_crossover=False, files=("blocks", "phased", "power", "nocall"),
                    planted=False, kept_unit=None, dup_unit=None):
    """A finished family run written from scratch: per offspring, track and chromosome a haplotype path with
    Poisson crossovers (f1, bc, gametes: states a/b; f2: dosages 0/1/2 from two meioses), loci of each track at
    random positions, decoded blocks between them, crossovers as the intervals between blocks (all PASS but
    for a shared breakpoint on the first chromosome), locus evidence with 1% errors in work/phased.<chrom>.npz,
    and the door tables. flag_unit: that offspring is flagged outlier_count and its crossovers filtered so.
    one_crossover: exactly one crossover in the whole run."""
    rng = np.random.default_rng(seed)
    path = str(path)
    os.makedirs(os.path.join(path, "work"), exist_ok=True)
    width = len(str(n_units))
    units = [f"s{i + 1:0{width}d}" for i in range(n_units)]
    f2 = cross == "f2"
    tracks = ["both"] if f2 else list(tracks)
    labels = ("0", "1", "2") if f2 else ("a", "b")
    blocks, xo, power = [], [], []
    for c, size in sizes.items():
        loci = {t: np.unique(rng.integers(1_000, size - 1_000, size=size // SPACING)) for t in tracks}
        pos_all = np.concatenate([loci[t] for t in tracks])
        trk_all = np.concatenate([np.full(loci[t].size, t) for t in tracks])
        o = np.argsort(pos_all, kind="stable")
        pos_all, trk_all = pos_all[o], trk_all[o]
        call = np.zeros((pos_all.size, n_units), np.int8)
        for t in tracks:
            p = loci[t]
            rows = np.flatnonzero(trk_all == t)
            for u, unit in enumerate(units):
                if one_crossover:
                    k = 1 if (u == 0 and c == next(iter(sizes)) and t == tracks[0]) else 0
                    m = 2 if f2 else 1
                    xs = [np.array([size // 2])] + [np.array([], int)] * (m - 1) if k else [np.array([], int)] * m
                else:
                    xs = [np.sort(rng.integers(0, size, rng.poisson(crossovers_per_chrom)))
                          for _ in range(2 if f2 else 1)]
                hap = [(rng.integers(0, 2) + np.searchsorted(x, p, side="right")) % 2 for x in xs]
                st = (hap[0] + hap[1]) if f2 else hap[0]
                ev = np.where(st == 0, -1, np.where(st == 2 if f2 else st == 1, 1, 2)).astype(np.int8)
                ev = np.where(rng.random(p.size) < 0.01, -ev if not f2 else ev, ev)
                ev[rng.random(p.size) < 0.1] = 0
                call[rows, u] = ev
                bl = _path_blocks(p, st)
                for j, (a, b, s) in enumerate(bl):
                    blocks.append((c, unit, t, int(p[a]), int(p[b - 1]) + 1, labels[int(s)], int(b - a),
                                   float(2 * (b - a))))
                    if j:
                        a0, b0, s0 = bl[j - 1]
                        st_, en_ = int(p[b0 - 1]) + 1, int(p[a])
                        xo.append((c, st_, en_, (st_ + en_) // 2, en_ - st_, "family", unit, t, labels[int(s0)],
                                   labels[int(s)], int(b0 - a0), int(b - a), float(min(b0 - a0, b - a)), "PASS"))
        np.savez_compressed(os.path.join(path, "work", f"phased.{c}.npz"), pos=pos_all.astype(np.int64),
                            track=trk_all.astype(str), units=np.array(units, dtype=str), call=call)
        power.append((c, 200, 120, 0.95, 0.9, 0.98, 9_000.0, 8_000.0, 0.0))
    xot = pd.DataFrame(xo, columns=model.CROSSOVER_COLUMNS[:-1])
    xot["event_id"] = [f"{r.chrom}:{r.unit}:{r.track}:{i}" for i, r in enumerate(xot.itertuples())]
    first = next(iter(sizes))
    if len(xot) > 3 and not one_crossover:                  # a shared breakpoint: flagged, still drawn
        k = xot.index[xot["chrom"] == first][:1]
        xot.loc[k, "filter"] = "shared_breakpoint"
    if flag_unit is not None:
        xot.loc[xot["unit"] == flag_unit, "filter"] = "outlier_count"
    model.write_crossovers(xot, path)
    n_mei = {"f1": 2, "f2": 2, "bc": 1, "dh": 1, "gametes": 1}[cross]
    ex = model.Exposure(sizes)
    for c, size in sizes.items():
        ex.add(c, [0], [size], n_units * n_mei)
    ex.save(os.path.join(path, "work", "exposure.npz"))
    if not f2:
        for t in tracks:
            et = model.Exposure(sizes)
            for c, size in sizes.items():
                et.add(c, [0], [size], n_units)
            et.save(os.path.join(path, "work", f"exposure.{t}.npz"))
    flags = {u: "none" for u in units}
    if flag_unit is not None:
        flags[flag_unit] = "outlier_count"
    if kept_unit is not None:                               # flagged, but named with --keep-sample: counted
        flags[kept_unit] = "mixed_sample,kept"
    why = {u: dict(sample=u, flags=flags[u], reason="a check flagged it") for u in units}
    dup = [dict(sample=dup_unit, flags="duplicate", reason=f"the same individual as {units[0]}")] if dup_unit else []
    extra = {"tracks": tracks, "flagged_samples": [flag_unit] if flag_unit else [],
             "left_out": ([why[flag_unit]] if flag_unit else []) + dup,
             "kept_samples": [why[kept_unit]] if kept_unit else [],
             "dropped_duplicates": [dup_unit] if dup_unit else []}
    model.write_meta(model.RunMeta(design="family", cross=cross, n_units=n_units, meioses_per_unit=n_mei,
                                   rate_unit="cM/Mb", chrom_sizes=sizes, extra=extra), path)
    cnt = xot[xot["filter"] == "PASS"].groupby("unit").size()
    smp = pd.DataFrame({"sample": units, "role": "gametes" if cross == "gametes" else "offspring",
                        "crossovers": [int(cnt.get(u, 0)) for u in units], "flags": [flags[u] for u in units],
                        "flag_note": ["" if flags[u] == "none" else "too many crossovers" for u in units],
                        "duplicate_of": ""})
    if dup_unit:                                  # merged into its twin: listed, not among the run's offspring
        smp.loc[len(smp)] = (dup_unit, smp["role"].iloc[0], 0, "duplicate", "", units[0])
    smp.to_csv(os.path.join(path, "samples.tsv"), sep="\t", index=False)
    if "blocks" in files:
        with gzip.open(os.path.join(path, "blocks.tsv.gz"), "wt") as fh:
            pd.DataFrame(blocks, columns=["chrom", "unit", "track", "start", "end", "state", "n_loci", "lod"]).to_csv(
                fh, sep="\t", index=False)
    if "phased" not in files:
        for c in sizes:
            os.remove(os.path.join(path, "work", f"phased.{c}.npz"))
    if "power" in files:
        pd.DataFrame(power, columns=["chrom", "n_planted", "n_detectable", "recall", "recall_lo", "recall_hi",
                                     "median_width", "real_median_width", "false_hit"]).to_csv(
            os.path.join(path, "power.tsv"), sep="\t", index=False)
    if "nocall" in files:
        with open(os.path.join(path, "nocall.bed"), "w") as fh:
            for c, size in sizes.items():
                fh.write(f"{c}\t0\t1000\tno_observed_offspring\n")
                fh.write(f"{c}\t{size // 3}\t{size // 3 + 40_000}\tparents_alike\n")
    if planted:
        p = xot[xot["filter"] == "PASS"].head(30)
        rows = [(r.chrom, r.track, "s1", "s2", (r.start + r.end) // 2, 1.0, i % 6 != 0,
                 r.start if i % 6 else None, r.end if i % 6 else None) for i, r in enumerate(p.itertuples())]
        rows.append((first, tracks[0], "s1", "s2", 1_234, 0.0, False, None, None))       # nothing to find
        pt = pd.DataFrame(rows, columns=layout_family.PLANTED_COLUMNS)
        pt.to_csv(os.path.join(path, "work", "planted.tsv"), sep="\t", index=False, na_rep="NA")
    return path


def _build(d, interference=None):
    """Tables of the run (as 'xocall report' writes them), then the drawing; returns (run, drawing)."""
    pipeline.build([d], window=W)
    run = pipeline.load_run(d)
    if interference is not None:
        run["interference"] = interference
    with F.rc_context(F.style()):
        dr = layout_family.build(run)
        F.write(dr, os.path.join(d, "fig"))
    return run, dr


def _pdftext(path, page):
    if shutil.which("pdftotext") is None:
        pytest.skip("pdftotext not installed")
    return subprocess.run(["pdftotext", "-f", str(page), "-l", str(page), path, "-"], capture_output=True,
                          text=True, check=True).stdout


def _shown_numbers(dr):
    out = set()
    for v in dr.numbers.frame()["shown"].astype(str):
        out.update(F.numbers_in(v))
    return out


def _coincidence_table():
    rows = [dict(track="cross", n_chains=900, n_pairs=300, nu=3.9, nu_lo=3.5, nu_hi=4.3, nu_no_interference=1.02,
                 nu_no_interference_lo=0.9, nu_no_interference_hi=1.2, median_interval_cM=0.3, interference="yes",
                 method="gamma", reason="", kind="fit")]
    for d in range(5, 100, 5):
        c = min(1.0, d / 35)
        rows.append(dict(track="cross", kind="coincidence", distance_cM=float(d), observed=c * 100, expected=100.0,
                         coincidence=c, coincidence_lo=c * 0.8, coincidence_hi=c * 1.2 + 0.05))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    d = make_family_run(tmp_path_factory.mktemp("full"), {"c1": 3_000_000, "c2": 2_000_000}, 12, flag_unit="s07",
                        planted=True)
    run, dr = _build(d)
    return d, run, dr


def test_outputs_exist_and_open(full):
    d, run, dr = full
    from matplotlib.image import imread
    for f in ("xocall_report.pdf", "xocall_report.png", "xocall_report_numbers.tsv"):
        assert os.path.getsize(os.path.join(d, f)) > 0, f
    png = imread(os.path.join(d, "xocall_report.png"))
    assert png.shape[1] >= 180 / 25.4 * 300 - 2
    with open(os.path.join(d, "xocall_report.pdf"), "rb") as fh:
        pdf = fh.read()
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf)) == 2
    assert b"/FontFile2" in pdf and b"/Subtype /Type3" not in pdf      # TrueType text, not glyph outlines
    assert dr.page.height <= F.MAX_HEIGHT_MM
    tab = pd.read_csv(os.path.join(d, "xocall_report_numbers.tsv"), sep="\t")
    assert list(tab.columns) == ["key", "value", "shown", "source", "how"] and tab["key"].is_unique


def test_text_stays_text_and_names_only(full):
    d, run, dr = full
    pdf = os.path.join(d, "xocall_report.pdf")
    p1, p2 = _pdftext(pdf, 1), _pdftext(pdf, 2)
    assert "parent A" in p1 and "parent B" in p1 and "c1" in p1
    assert "crossovers" in p2 and f"xocall {__version__}" in p2
    long = [ln.strip() for ln in p1.splitlines() if sum(bool(re.search("[A-Za-z]{2}", w)) for w in ln.split()) >= 5]
    assert set(long) <= AXIS_LABELS, long


def test_panels_and_example(full):
    d, run, dr = full
    letters = [k for k, _ in dr.panels]
    assert letters == list("ABCDEF")[:len(letters)] and len(letters) == 5       # no interference panel here
    nums = dr.numbers
    xo = run["crossovers"]
    row = xo[xo["event_id"] == nums.get("example_event_id")].iloc[0]
    assert row["filter"] == "PASS" and row["unit"] != "s07"
    half = nums.get("display_half")
    size = run["meta"].chrom_sizes[row["chrom"]]
    assert row["start"] - 2 * half >= 0 and row["end"] + 2 * half <= size
    assert "the example offspring" in F.legend_text(dr) or row["unit"] in F.legend_text(dr)


def test_legend_numbers_are_in_the_table_and_match_sources(full):
    d, run, dr = full
    text = F.legend_text(dr)
    shown = _shown_numbers(dr)
    missing = [n for n in F.numbers_in(text) if n not in shown]
    assert not missing, missing
    nums = dr.numbers
    xo = model.read_crossovers(d)
    ok = (xo["filter"] == "PASS")
    assert nums.get("n_pass") == ok.sum() and nums.get("n_flagged") == (~ok).sum()
    assert nums.get("n_units") == 12 and nums.get("n_flagged_units") == 1
    assert nums.get("n_meioses") == 2 * 11                       # the flagged offspring's meioses are not counted
    assert nums.get("median_width") == pytest.approx(xo.loc[ok, "width"].median())
    pw = pd.read_csv(os.path.join(d, "power.tsv"), sep="\t")
    assert nums.get("recall") == pytest.approx((pw["recall"] * pw["n_detectable"]).sum() / pw["n_detectable"].sum())
    gm = tables.read_table(os.path.join(d, "map.tsv"))
    total = gm.groupby(["track", "chrom"])["cM"].max().groupby("track").sum()
    assert nums.get("map_total") == pytest.approx(float(total.iloc[0]))


def test_flagged_rows_are_drawn_and_not_counted(full):
    d, run, dr = full
    nums = dr.numbers
    xo = run["crossovers"]
    counted = xo[(xo["filter"] == "PASS") & (xo["unit"] != "s07")]
    assert nums.get("count_instances") == 11 * 2 * 2                 # 11 offspring x 2 parents x 2 chromosomes
    assert nums.get("count_crossovers") == len(counted)
    assert nums.get("rows_per_chrom") == 24                          # every offspring drawn, flagged ones too
    assert "s07" in F.legend_text(dr)


def test_offspring_counted_as_the_run_counts_them(tmp_path):
    d = make_family_run(tmp_path / "kept", {"c1": 600_000}, 12, flag_unit="s02", kept_unit="s05", dup_unit="s13",
                        seed=4, crossovers_per_chrom=3.0)
    smp = pd.read_csv(os.path.join(d, "samples.tsv"), sep="\t")
    smp.loc[smp["sample"] == "s07", "flags"] = "outlier_count"      # a flag the run did not act on: still counted
    smp.to_csv(os.path.join(d, "samples.tsv"), sep="\t", index=False)
    run, dr = _build(d)
    nums, meta = dr.numbers, run["meta"]
    assert layout_family._left_out("outlier_count") and not layout_family._left_out("mixed_sample,kept")
    assert not layout_family._left_out("none") and not layout_family._left_out(float("nan"))
    assert nums.get("n_units") == 12 and nums.get("n_flagged_units") == 1 and nums.get("n_counted_units") == 11
    assert nums.get("n_meioses") == 2 * summary._counted(meta) == 22         # as summary.md counts them
    assert nums.get("rows_per_chrom") == 24                                  # the merged duplicate is no row
    xo = run["crossovers"]
    assert nums.get("count_crossovers") == int((xo["filter"] == "PASS").sum())
    assert int((xo[xo["unit"] == "s05"]["filter"] == "PASS").sum()) > 0       # the kept one's crossovers count
    with open(os.path.join(d, "summary.md")) as fh:
        text = fh.read()
    assert "s05 was counted as asked" in text and "s02 was left out" in text
    assert f"{F.count(nums.get('n_pass'))} crossover" in F.legend_text(dr) and "s05" not in F.legend_text(dr)
    # a run.json from before left_out: the flags decide, without the word kept
    old = dict(run, meta=model.RunMeta(**{**vars(meta), "extra": {k: v for k, v in meta.extra.items()
                                                                  if k != "left_out"}}))
    with F.rc_context(F.style()):
        nums_old = layout_family.build(old).numbers
    assert nums_old.get("n_flagged_units") == 2 and nums_old.get("n_counted_units") == 10      # s02 and s07


def test_real_and_planted_precision_explained_only_when_they_differ(tmp_path):
    os.makedirs(tmp_path / "work")
    loci = np.r_[np.arange(0, 100_000, 1_000), np.arange(100_000, 1_000_000, 20_000)]   # dense, then sparse
    np.savez_compressed(tmp_path / "work" / "phased.c.npz", pos=loci, track=np.full(loci.size, "A"))
    run = {"work": str(tmp_path / "work")}

    def around(xs):                                   # the interval between the two loci flanking each place
        k = np.searchsorted(loci, xs)
        return pd.DataFrame({"chrom": "c", "track": "A", "start": loci[k - 1] + 1, "end": loci[k], "pos": xs,
                             "found": True, "weight": 1.0})
    rng = np.random.default_rng(1)
    dense, spread = rng.integers(1_000, 99_000, 40), rng.integers(1_000, 979_000, 40)
    for real_at, planted_at, side in ((dense, spread, "finer"), (spread, dense, "coarser"),
                                      (spread, rng.integers(1_000, 979_000, 40), None)):
        nums = F.Numbers()
        got = layout_family._real_vs_planted(run, ["c"], around(real_at), around(planted_at), nums)
        assert got == side
        nums.add("planted_detectable", 40, "40", "t", "t")
        nums.add("planted_share", 1.0, "100%", "t", "t")
        txt = layout_family._legend_precision(run, nums, 3, around(planted_at), got)
        clause = re.search(r"Planted crossovers are spread evenly[^.]*\.", txt)
        assert (clause is None) == (side is None)
        if clause:
            assert len(clause.group(0).split()) < 25
            assert clause.group(0).endswith("denser." if side == "finer" else "sparser.")


def test_row_order_rule():
    blk = {"u1": (np.array([0, 500]), np.array([400, 1000]), np.array([0, 2])),     # a, then b from 450
           "u2": (np.array([0, 200]), np.array([150, 1000]), np.array([0, 2])),     # a, then b from 175
           "u3": (np.array([0]), np.array([1000]), np.array([0])),                  # a only
           "u4": (np.array([0, 300]), np.array([250, 1000]), np.array([2, 0])),     # b, then a
           "u5": (np.array([0, 100]), np.array([90, 1000]), np.array([0, 2])),     # flagged
           "u7": (np.array([0, 502, 800]), np.array([400, 700, 1000]), np.array([0, 2, 0]))}  # b from 451, a again
    order = layout_family.row_order(blk, ["u1", "u2", "u3", "u4", "u5", "u6", "u7"], flagged={"u5"})
    # u7 switches where u1 does (to within 1/200 of the chromosome), then again: its second switch sorts it first
    assert order == ["u2", "u7", "u1", "u3", "u4", "u6", "u5"]      # u6: no blocks, after those with


def test_no_text_overlaps(full):
    d, run, dr = full
    assert F.overlapping_texts(dr.page.fig) == []
    assert F.overlapping_texts(F.legend_figure(dr)) == []


def test_no_path_or_host_name(full):
    d, run, dr = full
    host = socket.gethostname().encode()
    for f in ("xocall_report.pdf", "xocall_report.png", "xocall_report_numbers.tsv"):
        with open(os.path.join(d, f), "rb") as fh:
            b = fh.read()
        assert host not in b and os.path.dirname(os.path.abspath(d)).encode() not in b, f
    assert F.legend_text(dr).splitlines()[-1].startswith(f"xocall {__version__} · {os.path.basename(d)} · ")


def test_planted_curve_from_the_planted_table(full):
    d, run, dr = full
    pt = pd.read_csv(os.path.join(d, "work", "planted.tsv"), sep="\t")
    det = pt[pt["weight"] > 0]
    assert dr.numbers.get("planted_detectable") == pytest.approx(det["weight"].sum())
    assert dr.numbers.get("planted_found") == pytest.approx(det.loc[det["found"], "weight"].sum())


def test_absent_tables_leave_panels_out(tmp_path):
    d = make_family_run(tmp_path / "bare", {"c1": 2_000_000}, 6, files=())
    run, dr = _build(d)
    text = F.legend_text(dr)
    assert "painted" not in dr.page.boxes and "example" not in dr.page.boxes
    assert len(dr.panels) == 3                                  # counts, map, precision
    assert "recall" not in dr.numbers and "Not shown" in text
    assert F.overlapping_texts(dr.page.fig) == []


def test_f2_plants_and_coincidence(tmp_path):
    d = make_family_run(tmp_path / "f2", {"c1": 2_000_000, "c2": 1_500_000, "c3": 1_000_000}, 40, cross="f2")
    run, dr = _build(d, interference=_coincidence_table())
    text = F.legend_text(dr)
    assert "heterozygous" in text and "40 F2 plants" in _pdftext(os.path.join(d, "xocall_report.pdf"), 1)
    assert len(dr.panels) == 6 and "coincidence" in dr.page.boxes
    assert F.overlapping_texts(dr.page.fig) == []


def test_heterozygous_is_one_flat_hue_at_every_size():
    blk = (np.array([0, 300, 600]), np.array([300, 600, 1000]), np.array([0, 1, 2]))
    for n in (1, 190):
        d = {"blocks": {("c", "both"): {f"p{i}": blk for i in range(n)}}, "flagged": set()}
        img = layout_family._paint_rows(d, "c", "both", [f"p{i}" for i in range(n)], 10.0, 100, 0.0)
        m = layout_family._to_image(img, 40)               # 190 rows averaged into 40 pixel rows
        assert m.shape[1:] == (100, 3)
        assert np.allclose(m[:, :30], to_rgb(F.BLUE)) and np.allclose(m[:, 60:], to_rgb(F.VERMILLION))
        assert np.allclose(m[:, 30:60], to_rgb(layout_family.HET))     # yellow, never a mixture of neighbors


def test_family_example_rule(tmp_path):
    cols = ["chrom", "start", "end", "mid", "width", "unit", "track", "support_left", "support_right", "lod",
            "filter", "event_id"]

    def row(start, unit, track="A", filt="PASS", eid=None):
        return ("c", start, start + 2_000, start + 1_000, 2_000, unit, track, 20, 20, 30.0, filt, eid or unit)
    rows = [row(1_000_000 + 400_000 * i, f"u{i}", eid=f"x{i}") for i in range(12)]
    rows.append(row(1_000_000 + 400_000 * 3 + 10_000, "u3", eid="x3b"))         # the same chromatid, 10 kb on
    rows.append(row(1_000_000 + 400_000 * 4 + 10_000, "u4", "B", eid="x4b"))    # the other parent's: no matter
    rows.append(row(1_000_000 + 400_000 * 5 + 1_000, "t1", "A", eid="t1"))      # a sib on x5: may be chosen
    rows.append(row(1_000_000 + 400_000 * 6 + 5_000, "u6", filt="near_end", eid="x6b"))   # flagged, same chromatid
    xo = pd.DataFrame(rows, columns=cols)
    bed = tmp_path / "nocall.bed"
    bed.write_text("c\t4210000\t4220000\tparents_alike\nc\t9000000\t9001000\tno_observed_offspring\n")
    d = {"xo": xo, "flagged": {"u0"}, "files": {"nocall": str(bed)}, "sizes": {"c": 10_000_000}}
    nums = F.Numbers()
    ok = layout_family._eligible(d, 15_000, nums)
    out = set(xo.loc[~ok, "event_id"])
    # u0 left out; x3 and x3b share their chromatid's window, and so do x6 and its flagged neighbor; x8 (4.2 Mb) lies
    # within a display width of the phase break; x4 and x4b (two parents) and x5 and t1 (two sibs) stay eligible
    assert out == {"x0", "x3", "x3b", "x6", "x6b", "x8"}
    got = [nums.get(f"example_out_{k}") for k in ("chromatid", "phase")]
    assert got == [3, 1]


@pytest.mark.parametrize("case", ["one", "none", "many"])
def test_extreme_sizes_render(tmp_path, case):
    if case == "one":
        d = make_family_run(tmp_path / case, {"chr1": 1_500_000}, 1, cross="bc", tracks=("cross",),
                            one_crossover=True)
    elif case == "none":
        d = make_family_run(tmp_path / case, {"a": 800_000, "b": 600_000}, 3, cross="dh", tracks=("cross",),
                            crossovers_per_chrom=0.0)
    else:
        sizes = {f"chr{i:02d}": 400_000 + 20_000 * i for i in range(12)}
        d = make_family_run(tmp_path / case, sizes, 700, cross="gametes", tracks=("cross",), files=("blocks",))
    run, dr = _build(d)
    assert os.path.getsize(os.path.join(d, "xocall_report.png")) > 0
    assert dr.page.height <= F.MAX_HEIGHT_MM
    assert F.overlapping_texts(dr.page.fig) == []
    n = int((run["crossovers"]["filter"] == "PASS").sum())
    if case == "one":
        assert n == 1 and "1 crossover" in F.legend_text(dr)
    if case == "none":
        assert n == 0 and F.legend_text(dr).startswith("No crossover")
    if case == "many":
        assert dr.numbers.get("rows_per_chrom") == 700


def _scaffold_sizes(n, top, low=30_000, seed=1):
    rng = np.random.default_rng(seed)
    s = np.sort(np.exp(rng.uniform(np.log(low), np.log(top), n)))[::-1]
    return {f"scaffold_{i + 1}": int(v) for i, v in enumerate(s)}


@pytest.mark.parametrize("n", [40, 150, 2000])
def test_drafts_draw_their_longest_sequences(tmp_path, n):
    """A karyotype of up to 40 sequences is drawn whole; a draft of more, its longest sequences on a few shelves,
    the legend saying how many are left out and how many crossovers they hold; 2,000 scaffolds draw in seconds."""
    import time
    sizes = _scaffold_sizes(n, top=2_000_000 if n <= 150 else 900_000)
    d = make_family_run(tmp_path / f"s{n}", sizes, 10, cross="bc", tracks=("cross",), crossovers_per_chrom=0.3,
                        files=("blocks", "phased", "power"))
    pipeline.build([d], window=W)
    run = pipeline.load_run(d)
    t0 = time.time()
    with F.rc_context(F.style()):
        dr = layout_family.build(run)
        F.write(dr, os.path.join(d, "fig"))
    took = time.time() - t0
    assert dr.page.height <= F.MAX_HEIGHT_MM
    fig = dr.page.fig
    assert F.overlapping_texts(fig) == [] and F.texts_off_page(fig) == []
    text = F.legend_text(dr)
    drawn = dr.numbers.get("seq_drawn")
    xo = model.read_crossovers(d)
    if n <= F.GALLERY_ALL_MAX:
        assert drawn == n and "longest" not in text
    else:
        assert drawn < n and f"longest of {F.count(n)} sequences" in text
        kept = list(sizes)[:drawn]
        rest = int(((xo["filter"] == "PASS") & ~xo["chrom"].isin(kept)).sum())
        assert dr.numbers.get("xo_rest") == rest and f"hold {F.count(rest)} counted crossover" in text
        assert set(dr.page.gallery_where) == set(kept)
        assert dr.numbers.get("n_pass") == int((xo["filter"] == "PASS").sum())      # counts keep every sequence
        fl = int(((xo["filter"] != "PASS") & ~xo["chrom"].isin(kept)).sum())        # flagged on sequences not drawn
        assert dr.numbers.get("flagged_rest") == fl
        assert (f"and {F.count(fl)} flagged one" in text) == (fl > 0)
        for name, ax in dr.page.made.items():                                       # row names on every shelf
            if name.startswith("gallery"):
                assert any(t.get_text().startswith("s0") and t.get_visible() for t in ax.texts), name
    names = [t for t, _ in F.text_boxes(fig) if t.startswith("scaffold_")]
    assert len(names) == len(set(names))
    if n == 2000:
        assert took < 15, took


def _rename_units(d, names):
    """Rename offspring in every table of a family run, as a user's own sample names would come."""
    import json
    for f in ("crossovers.tsv", "samples.tsv"):
        p = os.path.join(d, f)
        with open(p) as fh:
            head = [ln for ln in fh if ln.startswith("#")]
        t = pd.read_csv(p, sep="\t", comment="#", dtype=str, keep_default_na=False)
        col = "unit" if "unit" in t.columns else "sample"
        t[col] = t[col].map(lambda u: names.get(u, u))
        with open(p, "w") as fh:
            fh.writelines(head)
            t.to_csv(fh, sep="\t", index=False)
    with gzip.open(os.path.join(d, "blocks.tsv.gz"), "rt") as fh:
        b = pd.read_csv(fh, sep="\t", dtype=str, keep_default_na=False)
    b["unit"] = b["unit"].map(lambda u: names.get(u, u))
    b.to_csv(os.path.join(d, "blocks.tsv.gz"), sep="\t", index=False)
    for npz in [f for f in os.listdir(os.path.join(d, "work")) if f.startswith("phased.")]:
        p = os.path.join(d, "work", npz)
        with np.load(p, allow_pickle=False) as z:
            z = dict(z)
        z["units"] = np.array([names.get(str(u), str(u)) for u in z["units"]])
        np.savez(p, **z)
    with open(os.path.join(d, "run.json")) as fh:
        m = json.load(fh)
    for e in m["extra"].get("left_out") or []:
        e["sample"] = names.get(e["sample"], e["sample"])
    for k in ("flagged_samples", "kept_samples"):
        m["extra"][k] = [names.get(u, u) for u in m["extra"].get(k) or []]
    with open(os.path.join(d, "run.json"), "w") as fh:
        json.dump(m, fh)


def _row_names(ax):
    """(y, text) of the offspring names beside the painted rows: right-aligned and centered on their row, left of
    the chromosomes."""
    return [(t.get_position()[1], t.get_text()) for t in ax.texts
            if t.get_text() and t.get_position()[0] < 0 and t.get_ha() == "right" and t.get_va() == "center"
            and t.get_text() != "cM/Mb"]


def _gallery_texts(page):
    return [n for ax in {id(a): a for a, _ in page.gallery_where.values()}.values() for _, n in _row_names(ax)]


def test_offspring_named_with_leading_zeros(tmp_path):
    """Offspring named 001 to 012 stay names, not numbers: each row drawn once and named, counts as the run's."""
    d = make_family_run(tmp_path / "z", {"c1": 2_000_000, "c2": 1_500_000}, 12, flag_unit="s07")
    names = {f"s{i:02d}": f"{i:03d}" for i in range(1, 13)}
    _rename_units(d, names)
    run, dr = _build(d)
    rows = [t for t in _gallery_texts(dr.page) if re.fullmatch(r"\d+", t)]
    assert sorted(rows) == sorted(list(names.values()) * 2)         # one row per offspring in each parent's block
    assert dr.numbers.get("n_units") == 12 and dr.numbers.get("n_flagged_units") == 1
    assert dr.numbers.get("n_meioses") == 22
    marks = _gallery_marks(dr.page)
    assert set(marks["unit"]) <= set(names.values())
    xo = model.read_crossovers(d)
    assert int((marks["kind"] == "pass").sum()) == int(((xo["filter"] == "PASS") & (xo["unit"] != "007")).sum())
    assert "007" in F.legend_text(dr)                                 # the flagged one, by its own name


ODD_CHROMS = ["chr_1$a$", "ctg%{2}", "染色体3", "Chr04_" + "x" * 53]
ODD_UNITS = ["s$1", "s$2", "plant%{3}", "Pflanze_ü4", "o_" + "y" * 58, "o_6"]


def test_long_and_odd_names_stay_on_the_page(tmp_path):
    d = make_family_run(tmp_path / "odd", dict(zip(ODD_CHROMS, [1_500_000, 1_200_000, 900_000, 700_000])), 6)
    _rename_units(d, dict(zip([f"s{i}" for i in range(1, 7)], ODD_UNITS)))
    run, dr = _build(d)
    fig = dr.page.fig
    assert F.texts_off_page(fig) == [] and F.overlapping_texts(fig) == []
    shown = [t for t, _ in F.text_boxes(fig)]
    assert "染色体3" in shown and "chr_1$a$" in shown and "Pflanze_ü4" in shown
    assert any(t.startswith("Chr04_x") for t in shown)
    assert any(t.startswith("o_yy") and "…" in t for t in shown)       # shortened in the middle, not dropped
    long_chrom = [c for c in ODD_CHROMS if len(c) > 50]
    for ax in fig.axes:                                              # whole or shortened, never cut at the edge
        for t in ax.texts:
            if t.get_text().startswith("Chr04_"):
                assert t.get_text() == long_chrom[0] or "…" in t.get_text()


def _gallery_marks(page):
    """The crossover marks of the painted chromosomes read back from the figure: chrom, start, end (bp), the row's
    offspring (from the row names beside it), kind ('pass' or 'flagged') and color."""
    rows = []
    for ax in {id(a): a for a, _ in page.gallery_where.values()}.values():
        placed = sorted((off, c) for c, (a, off) in page.gallery_where.items() if a is ax)
        offs = np.array([o for o, _ in placed])
        labels = _row_names(ax)
        for col in ax.collections:
            gid = col.get_gid() or ""
            if not gid.startswith("xo:"):
                continue
            kind = gid.split(":")[1]
            for path in col.get_paths():
                v = path.vertices
                x0, x1, ym = v[:, 0].min(), v[:, 0].max(), v[:, 1].mean()
                j = int(np.searchsorted(offs, x0, side="right") - 1)
                unit = min(labels, key=lambda lb: abs(lb[0] - ym))[1] if labels else ""
                rows.append((placed[j][1], x0 - offs[j], x1 - offs[j], unit, kind,
                             to_rgb(col.get_facecolor()[0])))
    return pd.DataFrame(rows, columns=["chrom", "start", "end", "unit", "kind", "color"])


def test_marks_read_back_from_the_figure(full):
    """Each crossover's mark is where crossovers.tsv puts it, in its offspring's row: black when counted, gray when
    flagged or of a flagged offspring; and each row's colors switch at its own crossovers."""
    d, run, dr = full
    marks = _gallery_marks(dr.page)
    xo = model.read_crossovers(d)
    counted = (xo["filter"] == "PASS") & (xo["unit"] != "s07")
    for kind, sel in (("pass", counted), ("flagged", ~counted)):
        got = marks[marks["kind"] == kind]
        want = xo[sel]
        assert len(got) == len(want), kind
        g = got.assign(mid=(got["start"] + got["end"]) / 2).sort_values(["chrom", "unit", "mid"])
        w = want.assign(mid=(want["start"] + want["end"]) / 2).sort_values(["chrom", "unit", "mid"])
        assert g["chrom"].tolist() == w["chrom"].astype(str).tolist()
        assert g["unit"].tolist() == w["unit"].tolist()
        assert np.allclose(g["mid"], w["mid"], atol=1.0)
        wide = (w["end"] - w["start"]).to_numpy() >= (g["end"] - g["start"]).to_numpy() - 1
        assert np.allclose(g["start"].to_numpy()[wide], w["start"].to_numpy()[wide], atol=1.0)
    assert {c for c in marks.loc[marks["kind"] == "pass", "color"]} == {to_rgb(F.INK)}
    assert {c for c in marks.loc[marks["kind"] == "flagged", "color"]} == {to_rgb(F.GRAY)}


def test_count_axis_has_thousands_separators(tmp_path):
    sizes = {f"chr{i:02d}": 400_000 + 20_000 * i for i in range(12)}
    d = make_family_run(tmp_path / "many", sizes, 700, cross="gametes", tracks=("cross",), files=("blocks",))
    run, dr = _build(d)
    ax = dr.page.made["counts"]
    labels = [t.get_text() for t in ax.get_yticklabels() if t.get_text()]
    big = [t for t in labels if len(t.replace(",", "")) >= 4]
    assert big and all("," in t for t in big), labels


def test_no_example_says_why(tmp_path):
    d = make_family_run(tmp_path / "zero", {"a": 800_000, "b": 600_000}, 4, cross="f1", crossovers_per_chrom=0.0)
    run, dr = _build(d)
    text = F.legend_text(dr)
    assert "an example crossover, since no crossover was counted" in text
    assert "none met the rule" not in text


def test_example_lead_counts_the_crossovers(tmp_path):
    d = make_family_run(tmp_path / "one", {"chr1": 1_500_000}, 1, cross="bc", tracks=("cross",), one_crossover=True)
    run, dr = _build(d)
    text = F.legend_text(dr)
    assert "The only crossover" in text and "typical" not in text.split("\nC ")[0].split("\nB ")[-1]


def test_flagged_calls_are_named_and_unknown_filters_stay_flagged(tmp_path):
    """close_pair is drawn gray and named in plain words like the other flags; a filter value the figure has never
    seen is drawn gray and named as written, never counted."""
    d = make_family_run(tmp_path / "f", {"c1": 3_000_000, "c2": 2_000_000}, 12, crossovers_per_chrom=3)
    p = os.path.join(d, "crossovers.tsv")
    with open(p) as fh:
        head = [ln for ln in fh if ln.startswith("#")]
    xo = pd.read_csv(p, sep="\t", comment="#")
    ok = np.flatnonzero((xo["filter"] == "PASS").to_numpy())
    xo.loc[ok[:2], "filter"] = "close_pair"
    xo.loc[ok[2], "filter"] = "made_up_value"
    with open(p, "w") as fh:
        fh.writelines(head)
        xo.to_csv(fh, sep="\t", index=False)
    run, dr = _build(d)
    text = F.legend_text(dr)
    assert "2 in pairs less than 100 kb apart, usually one gene read wrongly" in text
    assert "1 made up value" in text
    assert dr.numbers.shown("close_pair_bp") == "100 kb"    # the door's close-pair distance is in the table
    marks = _gallery_marks(dr.page)
    gray = marks[marks["kind"] == "flagged"]
    for i in ok[:3]:
        r = xo.iloc[i]
        hit = gray[(gray["chrom"] == r["chrom"]) & (gray["unit"] == r["unit"])
                   & (abs((gray["start"] + gray["end"]) / 2 - (r["start"] + r["end"]) / 2) < 1)]
        assert len(hit) == 1, r.to_dict()
    n_pass = int((xo["filter"] == "PASS").sum())
    assert dr.numbers.get("n_pass") == n_pass and int((marks["kind"] == "pass").sum()) == n_pass
    # what the counts, the map and the widths stand on: only PASS calls
    assert dr.numbers.get("count_crossovers") == n_pass
    w = xo.loc[xo["filter"] == "PASS", "width"]
    assert dr.numbers.get("median_width") == pytest.approx(float(np.median(w)))


def test_not_inbred_line_is_left_out_like_the_others(tmp_path):
    d = make_family_run(tmp_path / "ril", {"c1": 3_000_000, "c2": 2_000_000}, 12, cross="dh", tracks=("cross",),
                        flag_unit="s07", crossovers_per_chrom=3)
    for f in ("crossovers.tsv", "samples.tsv", "run.json"):
        p = os.path.join(d, f)
        with open(p) as fh:
            t = fh.read()
        with open(p, "w") as fh:
            fh.write(t.replace("outlier_count", "not_inbred"))
    run, dr = _build(d)
    text = F.legend_text(dr)
    xo = model.read_crossovers(d)
    k = int((xo["filter"] == "not_inbred").sum())
    assert k and f"{k} in a line less inbred than its family" in text
    assert dr.numbers.get("n_flagged_units") == 1 and dr.numbers.get("n_counted_units") == 11
    assert "s07" in text


def _name_parents(d, names):
    p = os.path.join(d, "run.json")
    with open(p) as fh:
        meta = json.load(fh)
    meta["extra"]["parent_names"] = names
    with open(p, "w") as fh:
        json.dump(meta, fh)


@pytest.mark.parametrize("cross, tracks", [("f2", ("cross",)), ("f1", ("parent1", "parent2"))])
def test_parents_are_called_by_their_names(tmp_path, cross, tracks):
    """The parents named on the command line (run.json parent_names) name the colors, blocks and map lines of
    the figure and its legend; 'parent 1' and 'parent 2' are left only when the run gives no names."""
    d = make_family_run(tmp_path / "f", {"c1": 3_000_000, "c2": 2_000_000}, 12, cross=cross, tracks=tracks,
                        crossovers_per_chrom=2)
    _name_parents(d, {"parent1": "Hil-2", "parent2": "Far-1"})
    run, dr = _build(d)
    shown = {t for t, _ in F.text_boxes(dr.page.fig)}
    text = F.legend_text(dr)
    assert {"Hil-2", "Far-1"} <= shown and "Hil-2" in text and "Far-1" in text
    assert "parent 1" not in shown and "parent 2" not in shown
    assert "parent 1" not in text and "parent 2" not in text


@pytest.mark.parametrize("n_chroms", [2, 12])
def test_map_lines_are_named_by_their_chromosome(tmp_path, n_chroms):
    """Each line of the map panel is one chromosome: named at its end when every name has room, and the legend
    says which; with too many to name, the legend still says what a line is."""
    sizes = ({"c1": 2_500_000, "c2": 1_500_000} if n_chroms == 2 else
             {f"c{i}": 3_000_000 - 150_000 * i for i in range(1, n_chroms + 1)})
    d = make_family_run(tmp_path / "f", sizes, 12, cross="f2", tracks=("cross",), crossovers_per_chrom=2)
    run, dr = _build(d)
    names = {t.get_text() for t in dr.page.made["map"].texts}
    text = F.legend_text(dr)
    if n_chroms == 2:
        assert {"c1", "c2"} <= names and "one line per chromosome, named at its end" in text
    else:
        assert not names & set(sizes) and "one line per chromosome" in text and "named at its end" not in text
    assert not F.overlapping_texts(dr.page.fig) and not F.texts_off_page(dr.page.fig)


def test_the_count_flag_reads_too_many_or_too_few():
    words = layout_family.FILTER_WORDS["outlier_count"]
    assert "more" in words and "fewer" in words
