import gzip
import os
import re
import shutil
import socket
import subprocess

import numpy as np
import pandas as pd
import pytest

from matplotlib.colors import to_rgb

from xocall import __version__, model
from xocall.report import figure as F
from xocall.report import layout_pool, pipeline, tables

pytestmark = pytest.mark.filterwarnings("error")

W = 100_000            # landscape window of the synthetic runs (bp)
READ = 18_000          # read length of the synthetic runs (bp)
SPACING = 700          # marker spacing (bp)
SIDE = 2_000           # no switch this close to a read's end
AXIS_LABELS = {"distance from the switch (kb)"}   # the only on-figure lines of five words or more
EVIDENCE = ["sample", "read", "chrom", "kind", "pos", "allele"]


def _alleles(rng, n, h, err=0.02):
    a = np.full(n, h, np.int64)
    flip = rng.random(n) < err
    a[flip] = 3 - a[flip]
    return a


POWER = 0.8                # chance that a crossover in the informative span is called


def make_pool_run(path, sizes, *, seed=0, per_mb=40, control=True, evidence=True, door_tables=True,
                  planted=None, n_flagged=2, n_parental=12, depth=80, n_crossovers=None, samples=("pollen",),
                  old_power=False, old_rate=False):
    """A finished pool run written from scratch: markers every ~SPACING bp, crossover reads (one switch each,
    at least SIDE from the read's ends) with their interval between the two loci around the switch, up to
    n_parental parental reads overlapping each interval, written read by read into reads_evidence.tsv.gz as
    the door does (a stretch's crossover reads, then its parental reads); n_flagged reads flagged
    recurrent_switch; complex reads of both reasons; samples.tsv with a leaf control when control; power.tsv
    with its row 'all'. n_crossovers: total crossover reads instead of per_mb (spread over the sequences).
    planted: None, or 'table' for work/planted.tsv (chrom, pos, detectable, found, start, end). power.tsv as the
    door writes it now (a '#' header line, a last column scope, the run row's recall weighted by span), or as
    older runs wrote it (old_power). old_rate: samples.tsv and the exposure of runs whose rate summed every read's
    crossover probability; now it is the called reads over the span and POWER, the chance of a call."""
    rng = np.random.default_rng(seed)
    path = str(path)
    os.makedirs(os.path.join(path, "work"), exist_ok=True)
    marks, xo, ev, cx, power, plant = {}, [], [], [], [], []
    total = sum(sizes.values())
    k = 0
    for c, size in sizes.items():
        m = np.arange(300, size - 300, SPACING) + rng.integers(-150, 150, size=len(range(300, size - 300, SPACING)))
        marks[c] = np.unique(np.clip(m, 0, size - 1))
        n = (int(round(per_mb * size / 1e6)) if n_crossovers is None
             else n_crossovers // len(sizes) + (k < n_crossovers % len(sizes)))
        k += 1
        if size < READ + 1000:
            n = 0
        par_rows = []
        for i in range(n):
            s = int(rng.integers(0, size - READ))
            loci = marks[c][(marks[c] >= s) & (marks[c] < s + READ)]
            x = int(rng.integers(s + SIDE, s + READ - SIDE))
            left, right = loci[loci < x], loci[loci >= x]
            if left.size < 3 or right.size < 3:
                continue
            h = int(rng.integers(1, 3))
            al = np.r_[_alleles(rng, left.size, h), _alleles(rng, right.size, 3 - h)]
            name = f"read_{c}_{i}"
            for p_, a_ in zip(loci, al):
                ev.append(("pollen", name, c, "crossover", int(p_), int(a_)))
            st, en = int(left[-1]) + 1, int(right[0]) + 1
            filt = "recurrent_switch" if k == 1 and i < n_flagged else "PASS"      # at one site of the first
            xo.append((c, st, en, (st + en) // 2, en - st, "pool", name, "", f"parent{h}", f"parent{3 - h}",
                       int(left.size), int(right.size), float(rng.uniform(3, 15)), filt, f"pollen:{name}",
                       "pollen", float(rng.uniform(0.96, 1.0))))
            for j in range(n_parental):
                ps = int(rng.integers(max(0, x - READ + 1000), max(1, x - 1000)))
                pl = marks[c][(marks[c] >= ps) & (marks[c] < ps + READ)]
                hp = int(rng.integers(1, 3))
                par_rows += [("pollen", f"par_{c}_{i}_{j}", c, "parental", int(p_), int(a_))
                             for p_, a_ in zip(pl, _alleles(rng, pl.size, hp))]
        ev += par_rows
        cx += [("pollen", f"cx_{c}_{j}", c, 1000 * j, 1000 * j + READ, "multiple_switches", 20) for j in range(3)]
        cx += [("pollen", f"sp_{c}_{j}", c, 2000 * j, 2000 * j + READ, "supplementary", 0) for j in range(2)]
        cx += [("leaf", f"lf_{c}_0", c, 0, READ, "supplementary", 0)]
        power.append((c, 200, 100, 0.6, 0.5, 0.7, 900.0, 0.0))
        for j in range(30):
            pos = int(rng.integers(SIDE, size - SIDE))
            det, found = j % 3 != 0, j % 3 == 1 or (j % 5 == 0 and k == 1)   # found: 60% on the first, else 50%
            found = det and found
            w = int(rng.integers(300, 4000))
            plant.append((c, pos, det, found, pos - w // 2 if found else None, pos + w // 2 if found else None))
    cols = model.CROSSOVER_COLUMNS + ["sample", "posterior"]
    xot = pd.DataFrame(xo, columns=cols) if xo else model.empty_crossovers().assign(sample="", posterior=0.0)
    model.write_crossovers(xot, path)
    ex = model.Exposure(sizes)
    for c, size in sizes.items():
        ex.add(c, [0], [size], depth if old_rate else depth * POWER)
    ex.save(os.path.join(path, "work", "exposure.npz"))
    span = depth * total
    n_pass = int((xot["filter"] == "PASS").sum()) if len(xot) else 0
    cm = 100 * (n_pass * (1.15 if old_rate else 1 / POWER)) / span * 1e6
    extra = {"read_n50": 20_000, "informative_span_bp": span, "cm_per_mb": cm, "crossover_reads": n_pass,
             "recurrent_switch_reads": int(min(n_flagged, len(xot))), "control_fp_per_Mb": 0.02 if control else None,
             "cm_per_mb_minus_control": max(0.0, cm - 2.0) if control else None, "posterior_odds": 20.0,
             "phase_breaks": [{"sample": "pollen", "chrom": list(sizes)[0], "start": 1, "end": 2}] if n_flagged else []}
    model.write_meta(model.RunMeta(design="pool", cross=None, n_units=int(span // READ), meioses_per_unit=1,
                                   rate_unit="cM/Mb", chrom_sizes=sizes, extra=extra,
                                   notes=[] if control else ["no control sample: rates include library chimeras"]),
                     path)
    with gzip.open(os.path.join(path, "markers.bed.gz"), "wt") as fh:
        fh.write("#chrom\tstart\tend\ta1\ta2\tphase_set\n")
        for c, m in marks.items():
            for p_ in m:
                fh.write(f"{c}\t{p_}\t{p_ + 1}\tA\tG\t0\n")
    with open(os.path.join(path, "nocall.bed"), "w") as fh:
        for c, size in sizes.items():
            fh.write(f"{c}\t0\t300\tno informative read span\n")
    if evidence:
        with gzip.open(os.path.join(path, "reads_evidence.tsv.gz"), "wt") as fh:
            pd.DataFrame(ev, columns=EVIDENCE).to_csv(fh, sep="\t", index=False)
    if door_tables:
        with open(os.path.join(path, "complex_reads.tsv"), "w") as fh:
            fh.write(model.TSV_HEADER + "\n")
            pd.DataFrame(cx, columns=["sample", "read", "chrom", "start", "end", "reason", "n_loci"]).to_csv(
                fh, sep="\t", index=False)
        # the door's upper limit: about 3 crossovers over the span with none called
        up = max(cm / 100 * 1.3, 3.0 / span * 1e6)
        rows = [("pollen", "pool", 9000, int(span // READ), n_pass, n_flagged, 5 * len(sizes), span,
                 cm / 100, n_pass / span * 1e6, 0.87, 0.01, 0.0, n_pass * 1.15, 0.1, 0.001, 20, up)]
        if control:
            rows.append(("leaf", "control", 9000, int(span // READ), 1, 0, len(sizes), span, 0.02,
                         1 / span * 1e6, 1.0, 0.01, 0.0, 0.02 * span / 1e6, 0.1, 0.001, 20, 0.05))
        st = pd.DataFrame(rows, columns=["sample", "role", "reads", "informative_reads", "crossover_reads",
                                    "recurrent_switch_reads", "complex_reads", "informative_span_bp",
                                    "crossovers_per_mb", "called_per_mb", "called_share", "fitted_error",
                                    "error_sd", "expected_crossovers", "expected_false_calls",
                                    "end_switch_rate", "em_iterations", "crossovers_per_mb_upper"])
        if not old_rate:
            st = st.drop(columns="called_share").assign(power=POWER, crossovers_per_mb_lower=0.7 * st["crossovers_per_mb"])
        st.to_csv(os.path.join(path, "samples.tsv"), sep="\t", index=False)
        pw = pd.DataFrame(power, columns=["chrom", "n_planted", "n_detectable", "recall", "recall_lo",
                                          "recall_hi", "median_width", "false_hit"])
        rec = 0.6
        if plant:
            # the run row as the door gives it: each sequence by its share of the informative span (depth x size)
            pt = pd.DataFrame(plant, columns=["chrom", "pos", "detectable", "found", "start", "end"])
            g = pt[pt["detectable"]].groupby("chrom")["found"].agg(["sum", "size"])
            sp = np.array([depth * sizes[c] for c in g.index], float)
            rec = float((sp * g["sum"] / g["size"]).sum() / sp.sum())
        tot = pd.DataFrame([("all", pw["n_planted"].sum(), pw["n_detectable"].sum(), rec, rec - 0.05, rec + 0.05,
                             900.0, 0.0)], columns=pw.columns)
        out = pd.concat([pw.assign(scope="sequence"), tot.assign(scope="run")])
        with open(os.path.join(path, "power.tsv"), "w") as fh:
            if old_power:
                out.drop(columns="scope").to_csv(fh, sep="\t", index=False)
            else:
                fh.write("# last row (all; scope run): the share of crossovers found if they were spread evenly over "
                         "the informative read span\n")
                out.to_csv(fh, sep="\t", index=False)
    if planted == "table":
        with open(os.path.join(path, "work", "planted.tsv"), "w") as fh:
            fh.write(model.TSV_HEADER + "\n")
            pd.DataFrame(plant, columns=["chrom", "pos", "detectable", "found", "start", "end"]).to_csv(
                fh, sep="\t", index=False, na_rep="NA")
    return path


def _build(d):
    """Tables of the run (as 'xocall report' writes them, which also draws xocall_report.*), then the
    drawing again for the checks; returns (run, drawing)."""
    pipeline.build([d], window=W)
    run = pipeline.load_run(d)
    with F.rc_context(F.style()):
        dr = layout_pool.build(run)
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


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    d = make_pool_run(tmp_path_factory.mktemp("full"), {"chr1": 1_500_000, "chr2": 900_000}, control=True)
    run, dr = _build(d)
    return d, run, dr


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    d = make_pool_run(tmp_path_factory.mktemp("plain"), {"c1": 1_200_000}, seed=3, control=False, planted="table")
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
    assert "parent 1" in p1 and "parent 2" in p1 and "crossover read" in p1
    assert "crossover" in p2 and f"xocall {__version__}" in p2
    long = [ln.strip() for ln in p1.splitlines() if sum(bool(re.search("[A-Za-z]{2}", w)) for w in ln.split()) >= 5]
    assert set(long) <= AXIS_LABELS, long


def test_panels_and_example(full):
    d, run, dr = full
    letters = [k for k, _ in dr.panels]
    assert letters == list("ABCDE")
    xo = run["crossovers"]
    row = xo[xo["event_id"] == dr.numbers.get("example_event_id")].iloc[0]
    assert row["filter"] == "PASS"
    half = dr.numbers.get("half_window")
    assert row["start"] - 2 * half >= 0 and row["end"] + 2 * half <= run["meta"].chrom_sizes[row["chrom"]]
    for _, f in xo[xo["filter"] != "PASS"].iterrows():                      # a display width from any flag
        assert f["chrom"] != row["chrom"] or f["end"] + 2 * half <= row["start"] or row["end"] + 2 * half <= f["start"]


def test_legend_numbers_are_in_the_table_and_match_sources(full):
    d, run, dr = full
    text = F.legend_text(dr)
    missing = [n for n in F.numbers_in(text) if n not in _shown_numbers(dr)]
    assert not missing, missing
    nums = dr.numbers
    xo = model.read_crossovers(d)
    assert nums.get("n_pass") == (xo["filter"] == "PASS").sum()
    assert nums.get("n_flagged") == (xo["filter"] != "PASS").sum()
    cx = tables.read_table(os.path.join(d, "complex_reads.tsv"))
    pool = cx[cx["sample"] == "pollen"]
    assert nums.get("complex_multi") == (pool["reason"] == "multiple_switches").sum()
    assert nums.get("complex_split") == (pool["reason"] == "supplementary").sum()
    st = pd.read_csv(os.path.join(d, "samples.tsv"), sep="\t")
    assert nums.get("rate_pollen") == pytest.approx(100 * st.loc[st["sample"] == "pollen", "crossovers_per_mb"].iloc[0])
    assert nums.get("rate_leaf") == pytest.approx(100 * st.loc[st["sample"] == "leaf", "crossovers_per_mb"].iloc[0])
    pw = tables.read_table(os.path.join(d, "power.tsv"))
    assert nums.get("recall") == pytest.approx(pw.loc[pw["chrom"] == "all", "recall"].iloc[0])
    assert nums.get("median_width") == pytest.approx(xo.loc[xo["filter"] == "PASS", "width"].median())
    assert "complex" in text and "chimer" in text
    assert "library chimeras" not in text.split("D ")[0]                     # a control was given


def test_rows_are_every_crossover_read_with_as_many_parental_reads(full):
    d, run, dr = full
    nums = dr.numbers
    assert nums.get("rows_crossover") == nums.get("n_pass")
    assert nums.get("rows_parental") == nums.get("n_pass")                   # every read has a neighbor here
    # parent-1 side left: the crossover reads' share of parent-2 alleles rises across the switch
    assert nums.get("profile_left") < 0.2 and nums.get("profile_right") > 0.8
    assert 0.2 < nums.get("profile_parental") < 0.8
    assert nums.get("rows_parental_p1") + nums.get("rows_parental_p2") <= nums.get("rows_parental")
    assert nums.get("rows_parental_p1") > 0 and nums.get("rows_parental_p2") > 0


def test_parental_block_sorted_by_parent_then_width():
    # four crossover reads, narrowest first; their parental reads alternate parent 2, 1, 2, 1
    p = pd.DataFrame({"chrom": "c", "start": [100, 90, 80, 70], "end": [110, 130, 150, 170], "mid": [105, 110, 115, 120],
                      "left_state": "parent1"})
    one = lambda a: (np.array([0, 50, 200]), np.full(3, a, dtype=np.int8))
    ev = {"crossover": [one(1)] * 4, "partner": [one(2), one(1), one(2), one(1)]}
    nums = F.Numbers()
    rows = layout_pool._aligned({"passed": p}, ev, 1_000, nums)
    par = [int(r[1][0]) for r in rows["par"]]
    assert par == [1, 1, 2, 2]                                       # parent 1 on top, then parent 2
    assert list(rows["par_mid"]) == [110, 120, 105, 115]             # each by interval width, narrowest first
    assert nums.get("rows_parental_p1") == 2 and nums.get("rows_parental_p2") == 2


def test_example_reads_split_by_parent(full):
    d, run, dr = full
    ev = pd.read_csv(os.path.join(d, "reads_evidence.tsv.gz"), sep="\t")
    xo = run["crossovers"]
    ex = xo[xo["event_id"] == dr.numbers.get("example_event_id")].iloc[0]
    par = ev[(ev["kind"] == "parental") & (ev["chrom"] == ex["chrom"])]
    span = par.groupby("read")["pos"].agg(["min", "max"])
    over = span[(span["min"] < ex["end"]) & (span["max"] >= ex["start"])]
    share2 = par[par["read"].isin(over.index)].groupby("read")["allele"].apply(lambda a: (a == 2).mean())
    assert dr.numbers.get("example_parent1") == (share2 < 0.5).sum()
    assert dr.numbers.get("example_parent2") == (share2 >= 0.5).sum()


def test_one_streamed_pass_whatever_the_chunk_size(full):
    d, run, dr = full
    passed = run["crossovers"][run["crossovers"]["filter"] == "PASS"].reset_index(drop=True)
    ex = passed.iloc[len(passed) // 2]
    path = run["files"]["reads_evidence"]
    a = layout_pool.read_evidence(path, passed, ex, 20_000)
    b = layout_pool.read_evidence(path, passed, ex, 20_000, chunksize=37)     # reads cut across chunks
    assert a["n_rows"] == b["n_rows"] > 0
    for k in range(len(passed)):
        for key in ("crossover", "partner"):
            x, y = a[key][k], b[key][k]
            assert (x is None) == (y is None)
            if x is not None:
                assert np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1])
    assert sorted(a["example"]) == sorted(b["example"]) and len(a["example"]) > 0


def test_no_text_overlaps(full, plain):
    for d, run, dr in (full, plain):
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


def test_without_control_the_rate_includes_chimeras(plain):
    d, run, dr = plain
    text = F.legend_text(dr)
    d_text = dict(dr.panels)["D"]
    assert "chimeric molecules" in d_text and "library" in d_text
    assert "no control" in _pdftext(os.path.join(d, "xocall_report.pdf"), 1)
    assert "rate_leaf" not in dr.numbers and "complex" in text


def test_planted_table_draws_the_planted_curve(plain):
    d, run, dr = plain
    pt = tables.read_table(os.path.join(d, "work", "planted.tsv"))
    det = pt[pt["detectable"]]
    assert dr.numbers.get("planted_detectable") == len(det)
    assert dr.numbers.get("planted_found") == det["found"].sum()
    # the curve ends at the run row's span-weighted recall, which the weighted planted rows reproduce
    rec = run["power_all"]["recall"]
    assert dr.numbers.get("planted_share") == pytest.approx(rec)
    assert dr.numbers.get("planted_share_span") == pytest.approx(rec)
    ax = next(a for a in dr.page.fig.axes if any(to_rgb(ln.get_color()) == to_rgb(F.PURPLE) for ln in a.lines))
    line = next(ln for ln in ax.lines if to_rgb(ln.get_color()) == to_rgb(F.PURPLE))
    assert line.get_ydata()[-1] == pytest.approx(rec)
    assert "inside the span the rate rests on" in dict(dr.panels)["E"]


def test_planted_curve_weights_each_sequence_by_its_span(tmp_path):
    # two sequences of very different length: the run row weights them by span, not by plantings
    d = make_pool_run(tmp_path / "two", {"c1": 3_000_000, "c2": 300_000}, seed=5, control=False, planted="table")
    run, dr = _build(d)
    pt = tables.read_table(os.path.join(d, "work", "planted.tsv"))
    det = pt[pt["detectable"]]
    plain_share = det["found"].mean()
    rec = run["power_all"]["recall"]
    assert dr.numbers.get("planted_share") == pytest.approx(rec)
    assert dr.numbers.get("planted_share_span") == pytest.approx(rec)
    assert abs(rec - plain_share) > 0.01          # the weighting matters here


def test_old_power_table_keeps_the_plain_share(tmp_path):
    d = make_pool_run(tmp_path / "old", {"c1": 1_200_000}, seed=3, control=False, planted="table", old_power=True)
    run, dr = _build(d)
    pt = tables.read_table(os.path.join(d, "work", "planted.tsv"))
    det = pt[pt["detectable"]]
    assert dr.numbers.get("planted_share") == pytest.approx(det["found"].mean())
    assert "planted_share_span" not in dr.numbers and "inside the span" not in dict(dr.panels)["E"]
    assert "Pink" in dict(dr.panels)["E"]


def test_without_planted_table_the_recall_comes_from_power(full):
    d, run, dr = full
    e = dict(dr.panels)["E"]
    assert "planted_found" not in dr.numbers and dr.numbers.shown("recall") in e


def test_absent_tables_leave_panels_out(tmp_path):
    d = make_pool_run(tmp_path / "bare", {"c1": 900_000}, evidence=False, door_tables=False)
    run, dr = _build(d)
    assert os.path.exists(os.path.join(d, "xocall_report.pdf"))
    assert [k for k, _ in dr.panels] == ["A", "B"]          # landscape and precision only
    text = F.legend_text(dr)
    assert "Not shown" in text and "single molecules" in text.split("Not shown")[1]
    assert "recall" not in dr.numbers and "rate_pollen" not in dr.numbers
    assert F.overlapping_texts(dr.page.fig) == []


@pytest.mark.parametrize("case", ["one", "none", "scaffolds", "many"])
def test_extreme_sizes_render(tmp_path, case):
    if case == "one":
        d = make_pool_run(tmp_path / case, {"chr1": 400_000}, n_crossovers=1, n_flagged=0)
    elif case == "none":
        d = make_pool_run(tmp_path / case, {"a": 300_000, "b": 200_000}, n_crossovers=0, n_flagged=0)
    elif case == "scaffolds":
        rng = np.random.default_rng(1)
        sizes = {f"scaffold_{i + 1}": int(s) for i, s in
                 enumerate(sorted(rng.integers(20_000, 300_000, 200), reverse=True))}
        d = make_pool_run(tmp_path / case, sizes, n_crossovers=150, n_parental=3)
    else:
        d = make_pool_run(tmp_path / case, {"c1": 2_000_000, "c2": 1_000_000}, n_crossovers=2_500, n_parental=2)
    run, dr = _build(d)
    assert os.path.getsize(os.path.join(d, "xocall_report.png")) > 0
    assert dr.page.height <= F.MAX_HEIGHT_MM
    assert F.overlapping_texts(dr.page.fig) == []
    assert F.overlapping_texts(F.legend_figure(dr)) == []
    n = int((run["crossovers"]["filter"] == "PASS").sum())
    assert dr.numbers.get("n_pass") == n
    if case == "one":
        assert n == 1 and "rows_crossover" in dr.numbers
        assert dr.page.boxes["rows_crossover"][3] <= layout_pool.ROW_MAX_MM      # one row, not a block of the page
        assert "profile" not in dr.page.boxes                                      # no mean of one row
    if case == "none":
        assert n == 0 and F.legend_text(dr).startswith("No crossover read")
        assert "rows_crossover" not in dr.page.boxes
        # no crossover read: the rate is drawn as its upper limit (a line and an arrow, no bar)
        up = 100 * run["samples"]["crossovers_per_mb_upper"].iloc[0]
        assert dr.numbers.get("rate_pollen_upper") == pytest.approx(up)
        assert f"at most {dr.numbers.shown('rate_pollen_upper')} cM/Mb" in F.legend_text(dr)
        rates_ax = [a for a in dr.page.fig.axes if "pollen" in [t.get_text() for t in a.get_xticklabels()]]
        assert len(rates_ax) == 1
        assert all(abs(b.get_x() + b.get_width() / 2) > 0.5 for b in rates_ax[0].patches)   # no bar for pollen
        assert any(np.allclose(ln.get_ydata(), up) for ln in rates_ax[0].lines)   # the limit
    if case == "many":
        assert dr.numbers.get("rows_crossover") == n and dr.numbers.get("row_group") > 1   # averaged, none dropped
    if case == "scaffolds":
        # a draft: its longest sequences on a few shelves, each named; the rest counted in the legend
        assert dr.numbers.get("seq_drawn") < dr.numbers.get("seq_all") == 200
        assert len([b for b in dr.page.boxes if b.startswith("gallery")]) <= F.GALLERY_DRAFT_SHELVES
        assert "n_unnamed" not in dr.numbers
        assert f"longest of {dr.numbers.shown('seq_all')} sequences" in F.legend_text(dr)
        rest = ~run["crossovers"]["chrom"].isin(F.gallery_sequences(run["meta"].chrom_sizes, dr.page.data_width))
        assert dr.numbers.get("xo_rest") == int((rest & (run["crossovers"]["filter"] == "PASS")).sum())
        k = int((~rest & (run["crossovers"]["filter"] != "PASS")).sum())       # flagged on the sequences drawn
        assert (f"gray: {k} flagged" in F.legend_text(dr)) if k else ("gray:" not in F.legend_text(dr))


def test_gallery_keeps_every_chromosome_of_a_karyotype():
    sizes = {f"chr{i}": 1_000_000 + 10_000 * i for i in range(F.GALLERY_ALL_MAX)}
    assert F.gallery_sequences(sizes, 154.0) == sizes


def test_reads_painted_between_markers_in_their_parents_pale_hue():
    # one crossover read (parent 1 then parent 2) and one parental read, 10 bins over -10..10 kb
    pos = np.array([-8000, -5000, -2000, 2000, 5000, 8000])
    xo = (pos, np.array([1, 1, 1, 2, 2, 2]))
    par = (pos, np.array([2, 2, 2, 2, 2, 2]))
    c1, c2, fill = layout_pool._counts([xo, par], np.zeros(2), np.zeros(2, bool), 10_000, 10, 1)
    img = layout_pool._image(c1, c2, fill, 1)
    pale1, pale2 = layout_pool._pale(F.BLUE), layout_pool._pale(F.VERMILLION)
    row_xo, row_par = img[0, :, :3], img[1, :, :3]
    # markers fall in bins 1, 2, 4, 6, 7 and 9; bins 3, 5 and 8 lie between markers
    assert np.allclose(row_xo[3], pale1) and np.allclose(row_xo[8], pale2)        # a blue half meets a vermillion half
    assert np.allclose(row_xo[5], F.to_rgb(F.LIGHT))                                # gray where the parent changes
    assert all(np.allclose(row_par[j], pale2) for j in (3, 5, 8))                   # one color from end to end
    assert img[0, 0, 3] == 0 and img[1, 0, 3] == 0                                  # nothing beyond the markers


def test_single_example_reason_is_the_true_one(tmp_path):
    """No example in no-call stretches, a missing example read, or no evidence: each says its own reason."""
    d = make_pool_run(tmp_path / "nc", {"chrA": 1_500_000, "chrB": 900_000}, seed=5)
    with open(os.path.join(d, "nocall.bed"), "w") as fh:
        for c, size in (("chrA", 1_500_000), ("chrB", 900_000)):
            fh.write(f"{c}\t0\t{size}\n")
    run, dr = _build(d)
    text = F.legend_text(dr)
    assert "not-callable" in text and "a single example" in text
    # the evidence lacks the example read: the example cannot be drawn, for that reason
    d2 = make_pool_run(tmp_path / "gone", {"chrA": 1_500_000, "chrB": 900_000}, seed=5)
    pipeline.build([d2], window=W)
    run = pipeline.load_run(d2)
    half = layout_pool._half(layout_pool._collect(run, F.Numbers()), F.Numbers())
    ex = F.choose_example(run["crossovers"], list(run["meta"].chrom_sizes), run["meta"].chrom_sizes, half,
                          F.run_files(run).get("nocall"))
    path = os.path.join(d2, "reads_evidence.tsv.gz")
    ev = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    ev = ev[ev["read"] != str(ex["unit"])]
    ev.to_csv(path, sep="\t", index=False, compression="gzip")
    with F.rc_context(F.style()):
        dr = layout_pool.build(pipeline.load_run(d2))
    text = F.legend_text(dr)
    assert "its read is not in reads_evidence.tsv.gz" in text
    assert "a window's width" not in text


def test_long_and_odd_names_stay_on_the_page(tmp_path):
    sizes = {"chr_1$a$": 1_500_000, "染色体2": 900_000, "Chr03_" + "x" * 53: 700_000}
    d = make_pool_run(tmp_path / "odd", sizes, seed=6, samples=("Pollen_" + "q" * 50, "plant%{3}"))
    run, dr = _build(d)
    fig = dr.page.fig
    assert F.texts_off_page(fig) == [] and F.overlapping_texts(fig) == []


def test_ticks_sit_where_the_crossover_reads_are(full):
    d, run, dr = full
    marks = F.gallery_marks(dr.page)
    xo = model.read_crossovers(d)
    drawn = F.gallery_sequences(run["meta"].chrom_sizes, dr.page.data_width)
    xo = xo[xo["chrom"].isin(drawn)]
    for kind, rows in (("pass", xo["filter"] == "PASS"), ("flagged", xo["filter"] != "PASS")):
        got = marks[marks["kind"] == kind].sort_values(["chrom", "pos"])
        want = xo[rows].assign(mid=(xo["start"] + xo["end"]) / 2).sort_values(["chrom", "mid"])
        assert got["chrom"].tolist() == want["chrom"].tolist(), kind
        assert np.allclose(got["pos"], want["mid"], atol=1.0), kind


def test_read_groups_say_what_their_count_is(full):
    """The parental reads beside the example are named with their parent and counted in words ('parent 1: 25
    reads'), never a bare number in brackets."""
    d, run, dr = full
    names = [t.get_text() for t in dr.page.made["molecule"].texts]
    groups = [n for n in names if n.startswith(("parent 1", "parent 2"))]
    assert groups and all(re.fullmatch(r"parent [12]: [\d,]+ reads?", n) for n in groups), groups


def test_example_round_legend_wording(tmp_path):
    """All crossovers called and a control with no crossover read: the windows are not said to run below the
    overall rate, D says nothing was subtracted, and A says why a parental read can carry the other parent's
    alleles."""
    d = make_pool_run(tmp_path / "all", {"c1": 1_200_000}, seed=3, control=True, old_rate=True)
    st = pd.read_csv(os.path.join(d, "samples.tsv"), sep="\t")
    pool = st["role"] == "pool"
    st.loc[pool, "expected_crossovers"] = st.loc[pool, "crossover_reads"]
    st.loc[~pool, ["crossover_reads", "crossovers_per_mb"]] = 0
    st.to_csv(os.path.join(d, "samples.tsv"), sep="\t", index=False)
    meta = model.read_meta(d)
    meta.extra.update(control_fp_per_Mb=0.0, cm_per_mb_minus_control=meta.extra["cm_per_mb"], min_side_bp=2000)
    model.write_meta(meta, d)
    run, dr = _build(d)
    panels = dict(dr.panels)
    assert "run below" not in panels["C"]
    assert "nothing was subtracted" in panels["D"] and "less it" not in panels["D"]
    assert "a run of them within 2 kb of a read's end is a switch too near the end to be called" in panels["A"]


def test_rate_from_called_reads_and_rate_of_older_runs(tmp_path):
    """Where the rate is the called reads over the span and the chance of a call, its interval is the one samples.tsv
    gives, and the windows average to it; the legend says both are corrected. A run folder made before that still draws,
    with the Poisson interval of its expected crossovers and windows said to run below the overall rate."""
    old, new = (make_pool_run(tmp_path / n, {"c1": 1_200_000}, seed=3, old_rate=o) for n, o in (("old", True), ("new", False)))
    for d, is_new in ((old, False), (new, True)):
        run, dr = _build(d)
        panels, r = dict(dr.panels), pd.read_csv(os.path.join(d, "samples.tsv"), sep="\t").set_index("sample").loc["pollen"]
        assert ("corrected, as the overall rate is" in panels["C"]) == is_new == ("corrected for crossovers" in panels["D"])
        assert ("run below the overall rate" in panels["C"]) != is_new
        lo, hi = (dr.numbers.get(f"rate_pollen_{x}") for x in ("lo", "hi"))
        if is_new:
            assert (lo, hi) == pytest.approx((100 * r["crossovers_per_mb_lower"], 100 * r["crossovers_per_mb_upper"]))
            land = run["landscape"]
            assert 100 * 1e6 * land["count"].sum() / land["exposure"].sum() == pytest.approx(
                100 * r["crossovers_per_mb"], rel=0.05)
        else:
            assert (lo, hi) == pytest.approx(layout_pool._rate_ci(r["expected_crossovers"], r["informative_span_bp"]))
        with open(os.path.join(d, "landscape.tsv")) as fh:
            head = [ln for ln in fh if ln.startswith("#")][-1]
        assert ("chance that a crossover in it is called" in head) == is_new == ("sum to less" not in head)


def test_parents_are_called_by_their_names(tmp_path):
    """A run that records the parents' names (run.json parent_names) is drawn and told with them."""
    d = make_pool_run(tmp_path / "named", {"c1": 1_200_000}, seed=3, control=True)
    meta = model.read_meta(d)
    meta.extra["parent_names"] = {"parent1": "Hil-2", "parent2": "Far-1"}
    model.write_meta(meta, d)
    run, dr = _build(d)
    shown = {t for t, _ in F.text_boxes(dr.page.fig)}
    text = F.legend_text(dr)
    assert {"Hil-2", "Far-1"} <= shown and "Far-1 (%)" in shown
    assert not any("parent 1" in s or "parent 2" in s for s in shown)
    assert "parent 1" not in text and "parent 2" not in text and "parent-1" not in text and "parent-2" not in text
