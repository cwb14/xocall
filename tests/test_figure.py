import gzip
import json
import logging
import os
import re
import shutil
import socket
import subprocess

import numpy as np
import pandas as pd
import pytest

from xocall import __version__, model
from xocall.report import figure as F
from xocall.report import layout_genomes, pipeline, tables

pytestmark = pytest.mark.filterwarnings("error")

LMIN = 20_000          # minimum block of the synthetic runs (bp)
W = 100_000            # landscape window of the synthetic runs (bp)
RATE_I, RATE_D = 0.2e-3, 6e-3   # SNVs per bp in identical and divergent stretches
AXIS_LABELS = {"distance from the switch (kb)"}   # the only on-figure lines of five words or more


def _snvs(rng, s, e, rate):
    n = rng.poisson((e - s) * rate)
    return np.sort(rng.integers(s, e, size=n))


PLANTED = ["pair", "chrom", "pos", "identical_side", "detectable", "found", "use", "start", "end", "core_start",
           "core_end"]                  # work/planted.tsv as the genomes door writes it


def _plantings(rng, p, c, edges, state, n=12):
    """Planted junctions of one pair and chromosome: a divergent place with LMIN of divergent sequence to its
    left joined to an identical place with LMIN to its right (and two that join like states: not detectable);
    found ones with an interval around the junction, a few missed."""
    d_blk = [(edges[j], edges[j + 1]) for j in range(len(edges) - 1) if (state + j) % 2 and
             edges[j + 1] - edges[j] > LMIN]
    i_blk = [(edges[j], edges[j + 1]) for j in range(len(edges) - 1) if not (state + j) % 2 and
             edges[j + 1] - edges[j] > LMIN]
    rows = []
    if not d_blk or not i_blk:
        return rows
    for k in range(n):
        s, e = d_blk[int(rng.integers(len(d_blk)))]
        a = int(rng.integers(s + LMIN, e))
        s, e = i_blk[int(rng.integers(len(i_blk)))]
        b = int(rng.integers(s, e - LMIN))
        det = k >= 2
        found = det and k % 5 != 0
        w = int(rng.integers(200, 3_000))
        st = a - w // 3 if found else None
        rows.append((p, c, a, "right" if det else "neither", det, found, "measure", st, st + w if found else None,
                     st + w // 4 if found else None, st + w // 2 if found else None, b))
    return rows


def make_genomes_run(path, sizes, haps, *, seed=0, mean_block=150_000, refused=(), one_crossover=False,
                     pair_files=True, door_tables=True, nocall=True, planted=None):
    """A finished genomes run written from scratch: every pair of haplotypes a mosaic of identical and
    divergent blocks (each at least LMIN), its switches as crossovers (with a core), the SNVs of each pair in
    work/pair.<X>__<Y>.npz, and the door tables (pairs, blocks, power, tracts, clock). refused: pairs
    ('X|Y') not called. one_crossover: one switch on the first pair, none elsewhere. planted: None (no
    work/planted.tsv), "plain" (its columns as the door writes them) or "source" (also the joined place)."""
    rng = np.random.default_rng(seed)
    path = str(path)
    os.makedirs(os.path.join(path, "work"), exist_ok=True)
    pairs = [f"{x}|{y}" for i, x in enumerate(haps) for y in haps[i + 1:]]
    blocks, xo, tracts, power, prow, plant = [], [], [], [], [], []
    for k, p in enumerate(pairs):
        called = p not in refused
        prow.append((p, *p.split("|"), "lines", called, "" if called else "no mosaic", RATE_I, RATE_D))
        if not called:
            continue
        npz = {}
        for c, size in sizes.items():
            gap = (size // 2, size // 2 + 5_000)                 # one not-callable stretch per chromosome
            cs, ce = np.array([0, gap[1]]), np.array([gap[0], size])
            if one_crossover:
                cuts = [size // 2 + 60_000] if k == 0 else []
            else:
                cuts, x = [], 0
                while True:
                    x += LMIN + int(rng.exponential(mean_block))
                    if x >= size - LMIN:
                        break
                    cuts.append(x)
            edges = [0, *cuts, size]
            state = int(rng.integers(0, 2))
            pos = []
            for j in range(len(edges) - 1):
                s, e = edges[j], edges[j + 1]
                st = "D" if (state + j) % 2 else "I"
                snv = _snvs(rng, s, e, RATE_D if st == "D" else RATE_I)
                snv = snv[(snv < gap[0]) | (snv >= gap[1])]
                pos.append(snv)
                blocks.append((c, p, c, s, e, st, snv.size, e - s, snv.size / (e - s), 20.0, e - s))
                if st == "I" and 0 < j < len(edges) - 2:
                    tracts.append((p, c, c, s, e, e - s, e - s, True))
            for j, b in enumerate(cuts):
                w = int(np.clip(rng.lognormal(np.log(700), 1.0), 20, 30_000))
                left = "D" if (state + j) % 2 else "I"
                filt = "PASS" if rng.random() > 0.03 else "near_gap"
                xo.append((c, b - w // 2, b - w // 2 + w, b, w, "genomes", p, rng.choice([*haps, "unresolved"]),
                           left, "I" if left == "D" else "D", int(rng.integers(5, 400)), int(rng.integers(5, 400)),
                           float(rng.uniform(5, 120)), filt, f"xo{len(xo)}", p, 1, b - w // 4, b + w // 4))
            plant += _plantings(rng, p, c, edges, state)
            pos = np.concatenate(pos)
            npz.update({f"{c}|pos": pos, f"{c}|cs": cs, f"{c}|ce": ce})
            n_det = int(rng.integers(10, 30))
            rec = float(rng.uniform(0.8, 1.0))
            power.append((p, c, n_det + 2, n_det, rec, rec - 0.1, min(1.0, rec + 0.05), 0.8, 650.0))
        if pair_files:
            x, y = p.split("|")
            np.savez(os.path.join(path, "work", f"pair.{x}__{y}.npz"), **npz)
    cols = model.CROSSOVER_COLUMNS + ["pairs", "n_pairs", "core_start", "core_end"]
    xot = pd.DataFrame(xo, columns=cols) if xo else model.empty_crossovers().assign(pairs="", n_pairs=0)
    xot = xot.assign(lineage=xot["track"])
    model.write_crossovers(xot, path)
    ex = model.Exposure(sizes)
    for c, size in sizes.items():
        ex.add(c, [0], [size], 1)
    ex.save(os.path.join(path, "work", "exposure.npz"))
    model.write_meta(model.RunMeta(design="genomes", cross=None, n_units=len(pairs), meioses_per_unit=None,
                                   rate_unit="crossovers/Mb", chrom_sizes=sizes,
                                   extra={"min_block": LMIN, "haplotypes": list(haps)}), path)
    if door_tables:
        pd.DataFrame(prow, columns=["pair", "x", "y", "type", "called", "reason", "rate_i", "rate_d"]).to_csv(
            os.path.join(path, "pairs.tsv"), sep="\t", index=False)
        with gzip.open(os.path.join(path, "blocks.tsv.gz"), "wt") as fh:
            pd.DataFrame(blocks, columns=["chrom", "pair", "unit", "start", "end", "state", "n_snv", "callable",
                                          "rate", "lod", "extent"]).to_csv(fh, sep="\t", index=False)
        pd.DataFrame(power, columns=["pair", "chrom", "n_planted", "n_detectable", "recall", "recall_lo",
                                     "recall_hi", "interval_coverage", "median_width"]).to_csv(
            os.path.join(path, "power.tsv"), sep="\t", index=False)
        pd.DataFrame(tracts, columns=["pair", "chrom", "unit", "start", "end", "length", "extent",
                                      "interior"]).to_csv(os.path.join(path, "tracts.tsv"), sep="\t", index=False)
        pd.DataFrame([("all", 0.004, 0.0035, 0.0046)], columns=["pair", "breakpoints_per_snv",
                     "breakpoints_per_snv_lo", "breakpoints_per_snv_hi"]).to_csv(
            os.path.join(path, "clock.tsv"), sep="\t", index=False)
    if planted:
        pt = pd.DataFrame(plant, columns=PLANTED + ["source"])
        if planted == "plain":
            pt = pt[PLANTED]
        with open(os.path.join(path, "work", "planted.tsv"), "w") as fh:
            fh.write("# intervals are 0-based, half-open; every planted junction of the recall\n")
            pt.to_csv(fh, sep="\t", index=False, na_rep="NA", lineterminator="\n")
    if nocall:
        with open(os.path.join(path, "nocall.bed"), "w") as fh:
            for c, size in sizes.items():
                fh.write(f"{c}\t{size // 2}\t{size // 2 + 5000}\tno_alignment\n")
    return path


def _build(d):
    """Tables of the run (as 'xocall report' writes them), then the drawing; returns (run, drawing)."""
    pipeline.build([d], window=W)
    run = pipeline.load_run(d)
    with F.rc_context(F.style()):
        dr = layout_genomes.build(run)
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


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    d = make_genomes_run(tmp_path_factory.mktemp("full"), {"c1": 1_200_000, "c2": 800_000}, ["H1", "H2", "ref"],
                         refused=("H2|ref",), planted="source")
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
    assert "H1 vs ref" in p1 and "H2 vs ref" in p1
    assert "crossovers" in p2 and f"xocall {__version__}" in p2
    long = [ln.strip() for ln in p1.splitlines() if sum(bool(re.search("[A-Za-z]{2}", w)) for w in ln.split()) >= 5]
    assert set(long) <= AXIS_LABELS, long


def test_panels_and_example(full):
    d, run, dr = full
    letters = [k for k, _ in dr.panels]
    assert letters == list("ABCDEFG")[:len(letters)] and len(letters) == 7
    ex = dr.numbers
    xo = run["crossovers"]
    row = xo[xo["event_id"] == ex.get("example_event_id")].iloc[0]
    assert row["filter"] == "PASS"
    size = run["meta"].chrom_sizes[row["chrom"]]
    half = layout_genomes.DISPLAY_HALF_BLOCKS * LMIN
    assert row["start"] - 2 * half >= 0 and row["end"] + 2 * half <= size
    assert not (row["start"] < run["meta"].chrom_sizes[row["chrom"]] // 2 + 5000
                and row["end"] > run["meta"].chrom_sizes[row["chrom"]] // 2)            # not in the no-call gap


def test_legend_numbers_are_in_the_table_and_match_sources(full):
    d, run, dr = full
    text = F.legend_text(dr)
    shown = _shown_numbers(dr)
    missing = [n for n in F.numbers_in(text) if n not in shown]
    assert not missing, missing
    nums = dr.numbers
    xo = model.read_crossovers(d)
    assert nums.get("n_pass") == (xo["filter"] == "PASS").sum()
    assert nums.get("n_flagged") == (xo["filter"] != "PASS").sum()
    pw = pd.read_csv(os.path.join(d, "power.tsv"), sep="\t")
    pooled = (pw["recall"] * pw["n_detectable"]).round().sum() / pw["n_detectable"].sum()
    assert nums.get("recall") == pytest.approx(pooled)
    tr = pd.read_csv(os.path.join(d, "tracts.tsv"), sep="\t")
    assert nums.get("n_tracts") == ((tr["extent"] - LMIN) > 0).sum()
    assert nums.get("clock") == pytest.approx(0.004)
    with open(os.path.join(d, "run.json")) as fh:
        assert nums.get("min_block") == json.load(fh)["extra"]["min_block"]
    hot = os.path.join(d, "hotspots.bed")
    n_hot = sum(1 for _ in open(hot)) if os.path.getsize(hot) else 0
    assert nums.get("n_hot") == n_hot
    assert nums.get("median_width") == pytest.approx(xo.loc[xo["filter"] == "PASS", "width"].median())
    pt = tables.read_table(os.path.join(d, "work", "planted.tsv"))
    det = pt[pt["detectable"]]
    assert nums.get("planted_detectable") == len(det) and nums.get("planted_found") == det["found"].sum()
    assert nums.get("planted_missed") == len(det) - det["found"].sum()
    assert nums.get("planted_rows") == det["found"].sum()          # every pair with plantings has its SNV file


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


def test_absent_tables_leave_panels_out(tmp_path):
    d = make_genomes_run(tmp_path / "bare", {"c1": 900_000}, ["H1", "ref"], pair_files=False, door_tables=False,
                         nocall=False)
    run, dr = _build(d)
    assert os.path.exists(os.path.join(d, "xocall_report.pdf"))
    text = F.legend_text(dr)
    assert len(dr.panels) == 3                       # painted chromosome (ticks only), lineage, precision
    assert "planted" not in text.split("Not shown")[0] and "planted crossovers" in text.split("Not shown")[1]
    assert "recall" not in dr.numbers and "n_tracts" not in dr.numbers
    assert F.overlapping_texts(dr.page.fig) == []


@pytest.mark.parametrize("case", ["one", "none", "many"])
def test_extreme_sizes_render(tmp_path, case):
    if case == "one":
        d = make_genomes_run(tmp_path / case, {"chr1": 500_000}, ["L1", "ref"], one_crossover=True)
    elif case == "none":
        d = make_genomes_run(tmp_path / case, {"a": 400_000, "b": 300_000}, ["L1", "L2", "ref"],
                             refused=("L1|L2", "L1|ref", "L2|ref"))
    else:
        haps = [f"L{i}" for i in range(1, 8)] + ["ref"]
        sizes = {f"chr{i:02d}": 300_000 + 20_000 * i for i in range(40)}
        d = make_genomes_run(tmp_path / case, sizes, haps, mean_block=400_000, pair_files=False)
    run, dr = _build(d)
    assert os.path.getsize(os.path.join(d, "xocall_report.png")) > 0
    assert dr.page.height <= F.MAX_HEIGHT_MM
    assert F.overlapping_texts(dr.page.fig) == []
    n = int((run["crossovers"]["filter"] == "PASS").sum())
    if case == "one":
        assert n == 1 and "1 crossover" in _pdftext(os.path.join(d, "xocall_report.pdf"), 1)
        assert dr.page.boxes["heat_real"][3] <= layout_genomes.ROW_MAX_MM      # one row, not a block of the page
        assert "prof_real" not in dr.page.boxes                                  # no mean of one row
        assert "too few for a curve" in F.legend_text(dr)
    if case == "none":
        assert n == 0 and len(dr.panels) == 1 and F.legend_text(dr).startswith("No historical crossover")


def test_other_designs_not_drawn_yet(full, tmp_path):
    d, run, dr = full
    other = dict(run, meta=model.RunMeta(design="made_up", cross=None, n_units=1, meioses_per_unit=1.0,
                                         rate_unit="cM/Mb", chrom_sizes=run["meta"].chrom_sizes))
    with pytest.raises(F.NotDrawnYet, match="made_up runs is not drawn yet"):
        F.draw([other], str(tmp_path / "x"))
    assert not os.path.exists(str(tmp_path / "x.pdf"))


def test_example_is_typical_and_away_from_flags():
    rows = [("c", 100_000 + 10_000 * i, 100_000 + 10_000 * i + w, 100_000 + 10_000 * i + w // 2, w, s, s, lod,
             "PASS", f"x{i}") for i, (w, s, lod) in enumerate([(50, 400, 200.0), (700, 60, 40.0), (700, 60, 40.0),
                                                                (9000, 6, 6.0), (720, 55, 38.0)])]
    xo = pd.DataFrame(rows, columns=["chrom", "start", "end", "mid", "width", "support_left", "support_right",
                                     "lod", "filter", "event_id"])
    xo.loc[len(xo)] = ("c", 121_000, 121_500, 121_250, 500, 5, 5, 3.0, "near_gap", "flag")
    nums = F.Numbers()
    ex = F.choose_example(xo, ["c"], {"c": 1_000_000}, 6_000, None, nums)
    assert ex["event_id"] == "x4"                  # x1, x2 are typical too, but within a display width of the flag
    assert nums.get("example_event_id") == "x4" and "example_rule" in nums
    assert F.choose_example(xo, ["c"], {"c": 150_000}, 50_000, None, F.Numbers()) is None     # all too near an end


def test_planted_rows_without_source_are_aligned_at_the_junction(tmp_path):
    d = make_genomes_run(tmp_path / "plain", {"c1": 1_000_000}, ["H1", "ref"], planted="plain")
    run, dr = _build(d)
    text = F.legend_text(dr)
    assert "aligned at the junction itself" in text and "planted_missed" not in dr.numbers
    pt = tables.read_table(os.path.join(d, "work", "planted.tsv"))
    det = pt[pt["detectable"]]
    assert dr.numbers.get("planted_share") == pytest.approx(det["found"].mean())


def test_planted_rows_with_source_are_drawn_at_the_called_switch(full):
    d, run, dr = full
    assert "at the switch the run called" in F.legend_text(dr)
    assert "planted_share" in dr.numbers and "recall" in dr.numbers


def test_one_shelf_holds_every_chromosome():
    sizes = {f"chr{i:02d}": (17 - i) * 1_000_000 for i in range(10)}     # gaps grow with the shelf
    shelf, gap, rows = F.shelves(sizes, 1)
    assert len(rows) == 1 and rows[0][-1][1] + sizes["chr09"] <= shelf + 1e-6


@pytest.mark.parametrize("where", ["right_end", "left_end", "middle"])
def test_box_label_never_meets_a_neighbors_name(where):
    """The bold size of the example box sits in the name row beside its box without touching the name of the
    next chromosome on the shelf (nor its own), wherever on its chromosome the box lies."""
    sizes = {"Pa4B": 60_000_000, "Pa5A": 58_000_000, "Pa6": 40_000_000, "Pa7": 30_000_000}
    plan = F.gallery_plan(sizes, 1, False, 20.0)                           # two chromosomes per shelf
    shelf = next(row for row in plan["rows"] if len(row) > 1)
    chrom = shelf[0][0]                                                    # has a neighbor to its right
    size = sizes[chrom]
    mid = {"right_end": size - 400_000, "left_end": 400_000, "middle": size / 2}[where]
    page = F.Page()
    track = F.Track("L1", {c: (np.array([0]), np.array([n]), np.array([0])) for c, n in sizes.items()}, (F.SKY,))
    nums = F.Numbers()
    geo = F.gallery(page, 0.5, plan, sizes, [track], {}, None, None, None, nums,
                    mark=(chrom, mid - 46_500, mid + 46_500), mark_label="93 kb")
    page.end = geo["bottom"]
    with F.rc_context(F.style()):
        page.figure()
        F.draw_gallery(page, geo)
        assert F.overlapping_texts(page.fig) == []
        renderer = page.fig.canvas.get_renderer()
        texts = {t.get_text(): t.get_window_extent(renderer) for ax in page.fig.axes for t in ax.texts
                 if t.get_visible()}
    lab = texts["93 kb"]
    for c, _ in shelf:
        box = texts[c]
        assert lab.x1 < box.x0 or lab.x0 > box.x1 or lab.y1 < box.y0 or lab.y0 > box.y1, c
    ax = page.fig.axes[[k for k, row in enumerate(plan["rows"]) if row is shelf][0]]
    x0 = ax.transData.transform((mid - 46_500, 0))[0]
    x1 = ax.transData.transform((mid + 46_500, 0))[0]
    mm = page.fig.dpi / 25.4
    beside_box = min(abs(lab.x0 - x1), abs(lab.x1 - x0)) < 3.0 * mm
    after_name = 0 <= lab.x0 - texts[chrom].x1 < 1.5 * mm                # a box at the very start: after the name
    assert beside_box or after_name


def test_landscape_expectation_in_the_rate_unit():
    from matplotlib.figure import Figure
    land = pd.DataFrame({"chrom": ["c"], "start": [0], "end": [1_000_000], "count": [10], "exposure": [2e8],
                         "expected": [10.0], "evaluable": [True]})
    for unit, rate in (("cM/Mb", 10 / 2e8 * 1e8), ("per Mb", 10 / 2e8 * 1e6)):
        land = land.assign(rate=rate, rate_lo=rate / 2, rate_hi=rate * 2)
        ax = Figure().add_subplot()
        F._landscape_strip(ax, land, 0, 1_000_000, 0.0, 5.0, 4 * rate, unit)
        steps = [p for p in ax.patches if hasattr(p, "get_data")]
        expected, observed = (p.get_data().values for p in steps)      # gray expectation, then green rate
        assert np.allclose(expected, observed)       # as many as expected: the two lines lie on each other


def test_a_fault_while_drawing_leaves_tables_and_one_warning(full, tmp_path, monkeypatch, caplog):
    d, run, dr = full
    work = str(tmp_path / "run")
    shutil.copytree(d, work)
    open(os.path.join(work, "xocall_report.pdf"), "w").close()           # a figure of an earlier report

    def broken(runs, prefix):
        raise RuntimeError("a fault in a layout")
    monkeypatch.setattr(F, "draw", broken)
    with caplog.at_level(logging.DEBUG, logger="xocall"):              # the log file's level
        pipeline.build([work], window=W)
    shown = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]       # the screen at default
    warned = [m for m in shown if "drawing failed" in m]
    assert len(warned) == 1 and "tables and summary are complete" in warned[0]
    assert not any("Traceback" in m for m in shown)
    with open(os.path.join(work, "xocall.log")) as fh:
        log = fh.read()
    assert "RuntimeError: a fault in a layout" in log                     # the traceback, for a bug report
    assert os.path.exists(os.path.join(work, "summary.md"))
    assert not os.path.exists(os.path.join(work, "xocall_report.pdf"))

    def refused(runs, prefix):
        raise SystemExit("xocall report: a bad option")                  # a user's error still stops
    monkeypatch.setattr(F, "draw", refused)
    with pytest.raises(SystemExit):
        pipeline.build([work], window=W)


def test_shelves_keep_the_reference_order():
    sizes = {"c1": 100, "c2": 900, "c3": 300, "c4": 800, "c5": 50}
    for k in (1, 2, 3, 5):
        shelf, gap, rows = F.shelves(sizes, k)
        assert [c for r in rows for c, _ in r] == list(sizes) and len(rows) <= k
        for r in rows:
            c, off = r[-1]
            assert off + sizes[c] <= shelf + 1e-6


def test_landscape_scale_holds_the_intervals_or_marks_them(full):
    d, run, dr = full
    land = run["landscape"]
    ev = land[land["evaluable"]]
    top = dr.numbers.get("landscape_scale")
    assert top >= ev["rate"].max()
    assert dr.numbers.get("landscape_cut") == int((ev["rate_hi"] > top * (1 + 1e-9)).sum())
    assert top >= min(ev["rate_hi"].max(), F.BAND_CAP * ev["rate"].max()) - 1e-9


def test_scale_bar_is_round_and_short(full):
    d, run, dr = full
    v = dr.numbers.get("scale_bar")
    m = v / 10 ** np.floor(np.log10(v))
    assert round(m, 6) in (1.0, 2.0, 5.0)


def test_zoom_lines_only_through_empty_space():
    page = F.Page()
    page.box("gallery0", page.left, 0.0, page.data_width, 20.0)
    page.box("gallery1", page.left, 22.0, page.data_width, 20.0)
    geo = {"rows": [[("a", 0.0), ("b", 600.0)], [("c", 0.0)]], "sizes": {"a": 500, "b": 400, "c": 300},
           "shelf_len": 1000.0}
    x = page.left + 0.1 * page.data_width
    geo["mark_mm"] = (x, x + 2.0, 12.0, "a", 0)          # first shelf: lines to a panel below cross chromosome c
    assert not F.zoom_path_clear(page, geo, 50.0)
    x = page.left + 0.1 * page.data_width
    geo["mark_mm"] = (x, x + 2.0, 34.0, "c", 1)          # last shelf, nothing beside or below
    assert F.zoom_path_clear(page, geo, 50.0)


def test_snvs_hold_one_chromosome_and_are_read_once(tmp_path, monkeypatch):
    """The SNVs of the pairs are held one chromosome at a time (a genome of many chromosomes never fills memory)
    and each pair's chromosome is read from its file once for the aligned rows, real and planted."""
    d = make_genomes_run(tmp_path / "r", {"c1": 900_000, "c2": 700_000, "c3": 600_000}, ["H1", "H2", "ref"],
                         planted="source")
    pipeline.build([d], window=W)
    run = pipeline.load_run(d)
    reads, most = [], [0]

    class Counting(layout_genomes._Snvs):
        def get(self, pair, chrom):
            if (pair, chrom) not in self._cache:
                reads.append((pair, chrom))
            got = super().get(pair, chrom)
            most[0] = max(most[0], len({c for _, c in self._cache}))
            return got

    monkeypatch.setattr(layout_genomes, "_Snvs", Counting)
    with F.rc_context(F.style()):
        layout_genomes.build(run)
    assert most[0] == 1
    from collections import Counter
    again = {c for (_, c), n in Counter(reads).items() if n > 1}
    assert len(again) <= 1, again                   # only the example's chromosome is read again, for its panel


def test_headline_when_every_switch_is_flagged(tmp_path):
    d = make_genomes_run(tmp_path / "f", {"c1": 1_200_000, "c2": 800_000}, ["H1", "H2", "ref"])
    xo = model.read_crossovers(d)
    xo["filter"] = np.where(np.arange(len(xo)) % 3 == 0, "near_gap;short_block", "near_gap")
    model.write_crossovers(xo, d)
    run, dr = _build(d)
    n = len(xo)
    assert dr.numbers.get("n_pass") == 0 and dr.numbers.get("n_flagged") == n
    assert "no pair switches" not in dr.headline
    assert f"{n} switches" in dr.headline.replace(",", "") and "flagged" in dr.headline
    assert "near_gap" in dr.headline.replace(" ", "_") or "near a gap" in dr.headline


def _scaffolds(n, top=2_000_000, low=45_000, seed=1):
    rng = np.random.default_rng(seed)
    s = np.sort(np.exp(rng.uniform(np.log(low), np.log(top), n)))[::-1]
    return {f"scaffold_{i + 1}": int(v) for i, v in enumerate(s)}


@pytest.mark.parametrize("n", [40, 150, 2000])
def test_drafts_draw_their_longest_sequences(tmp_path, n):
    """A karyotype of up to 40 sequences is drawn whole; a draft of more, its longest sequences on a few shelves,
    the legend saying how many are left out and how many crossovers they hold."""
    sizes = _scaffolds(n, top=2_000_000 if n <= 150 else 600_000)
    d = make_genomes_run(tmp_path / f"s{n}", sizes, ["H1", "ref"], mean_block=200_000, pair_files=n <= 150)
    run, dr = _build(d)
    assert dr.page.height <= F.MAX_HEIGHT_MM
    fig = dr.page.fig
    assert F.overlapping_texts(fig) == [] and F.texts_off_page(fig) == []
    text = F.legend_text(dr)
    drawn = dr.numbers.get("seq_drawn")
    if n <= F.GALLERY_ALL_MAX:
        assert drawn == n and "longest" not in text
    else:
        assert drawn < n and f"longest of {F.count(n)} sequences" in text
        xo = model.read_crossovers(d)
        kept = list(sizes)[:drawn]
        rest = int(((xo["filter"] == "PASS") & ~xo["chrom"].isin(kept)).sum())
        assert dr.numbers.get("xo_rest") == rest and "hold" in text
        k = int(((xo["filter"] != "PASS") & xo["chrom"].isin(kept)).sum())     # flagged on the sequences drawn
        assert (f"gray: {k} flagged" in text) if k else ("gray:" not in text)
        assert "every chromosome" not in text
    names = [t for t, _ in F.text_boxes(fig) if t.startswith("scaffold_")]
    assert len(names) == len(set(names))


def test_failed_figure_says_why(full, tmp_path, monkeypatch, caplog):
    d, run, dr = full
    work = str(tmp_path / "copy")
    shutil.copytree(d, work)

    def boom(r):
        raise ValueError("the page would be 975 mm tall")

    monkeypatch.setattr(layout_genomes, "build", boom)
    with caplog.at_level(logging.INFO, logger="xocall"):
        pipeline.build([work], window=W)
    warned = [r.getMessage() for r in caplog.records if "drawing failed" in r.getMessage()]
    assert len(warned) == 1 and "975 mm tall" in warned[0]


def test_example_words_follow_how_many_there_are(tmp_path):
    d = make_genomes_run(tmp_path / "one", {"chr1": 500_000}, ["L1", "ref"], one_crossover=True)
    run, dr = _build(d)
    text = F.legend_text(dr)
    assert "The only crossover" in text and "typical" not in text
    assert F.example_lead(3, "crossover", "x").startswith("One of the 3 crossovers")
    assert F.example_lead(40, "crossover read", "x").startswith("A typical crossover read")


def test_not_shown_gives_the_true_reason(tmp_path):
    d = make_genomes_run(tmp_path / "r", {"c1": 1_200_000, "c2": 800_000}, ["H1", "H2", "ref"])
    os.remove(os.path.join(d, "tracts.tsv"))
    os.remove(os.path.join(d, "pairs.tsv"))
    run, dr = _build(d)
    text = F.legend_text(dr)
    assert "tract lengths (no tracts.tsv)" in text
    assert "pair files absent" not in text
    assert "no pairs.tsv" in text
    painted = [t for t, _ in F.text_boxes(dr.page.fig) if " vs " in t]
    assert {"H1 vs H2", "H1 vs ref", "H2 vs ref"} <= set(painted)        # the pairs come from blocks.tsv.gz
    with open(os.path.join(d, "run.json")) as fh:
        meta = json.load(fh)
    meta["extra"].pop("min_block")
    with open(os.path.join(d, "run.json"), "w") as fh:
        json.dump(meta, fh)
    run, dr = _build(d)
    text = F.legend_text(dr)
    assert "minimum block" in text and "pair files absent" not in text


ODD_CHROMS = ["chr_1$a$", "ctg%{2}", "染色体3", "Chr04_" + "x" * 53]          # the last one: 60 characters
ODD_HAPS = ["Linie_ä{3}", "o_" + "y" * 58, "ref%"]


def test_long_and_odd_names_stay_on_the_page(tmp_path):
    sizes = dict(zip(ODD_CHROMS, [1_500_000, 1_200_000, 900_000, 700_000]))
    d = make_genomes_run(tmp_path / "odd", sizes, ODD_HAPS)
    run, dr = _build(d)
    fig = dr.page.fig
    assert F.texts_off_page(fig) == [] and F.overlapping_texts(fig) == []
    shown = [t for t, _ in F.text_boxes(fig)]
    assert "染色体3" in shown and "chr_1$a$" in shown and "Linie_ä{3} vs ref%" in shown
    assert any(t.startswith("o_yy") and "…" in t for t in shown)     # shortened in the middle, not dropped


def test_fit_name_keeps_both_ends():
    name = "o_" + "y" * 50 + "_end"
    t = F.fit_name(name, 15.0, F.FONT_PT)
    assert F.text_mm(t, F.FONT_PT) <= 15.0 and t.startswith("o_y") and t.endswith("end") and "…" in t
    assert F.fit_name("short", 15.0, F.FONT_PT) == "short"
    t = F.fit_pair("Linie_" + "a" * 40, "ref", 20.0, F.FONT_PT)
    assert t.endswith(" vs ref") and F.text_mm(t, F.FONT_PT) <= 20.0


def test_ticks_sit_where_the_crossovers_are(full):
    """Read back from the figure: each black tick at a PASS crossover's middle, each gray one at a flagged one."""
    d, run, dr = full
    marks = F.gallery_marks(dr.page)
    xo = model.read_crossovers(d)
    for kind, rows in (("pass", xo["filter"] == "PASS"), ("flagged", xo["filter"] != "PASS")):
        got = marks[marks["kind"] == kind].sort_values(["chrom", "pos"])
        want = xo[rows].assign(mid=(xo["start"] + xo["end"]) / 2).sort_values(["chrom", "mid"])
        assert got["chrom"].tolist() == want["chrom"].tolist(), kind
        assert np.allclose(got["pos"], want["mid"], atol=1.0), kind
    assert set(marks["color"]) == {F.INK.lower(), F.LIGHT.lower()}


def test_each_pair_file_is_opened_once(tmp_path, monkeypatch):
    """Opening a pair file reads its whole index (three entries per sequence): a draft of many sequences must
    not open it again for each sequence."""
    sizes = _scaffolds(60, top=900_000)
    d = make_genomes_run(tmp_path / "r", sizes, ["H1", "H2", "ref"], mean_block=150_000)
    pipeline.build([d], window=W)
    run = pipeline.load_run(d)
    opened = []
    real = np.load

    def counting(path, *a, **k):
        if str(path).endswith(".npz") and os.path.basename(str(path)).startswith("pair."):
            opened.append(os.path.basename(str(path)))
        return real(path, *a, **k)

    monkeypatch.setattr(layout_genomes.np, "load", counting)
    with F.rc_context(F.style()):
        layout_genomes.build(run)
    from collections import Counter
    assert opened and max(Counter(opened).values()) == 1, Counter(opened)


def _set_extra(d, **kw):
    with open(os.path.join(d, "run.json")) as fh:
        meta = json.load(fh)
    meta["extra"].update(kw)
    with open(os.path.join(d, "run.json"), "w") as fh:
        json.dump(meta, fh)


@pytest.mark.parametrize("cov, short", [((0.9362, 0.9264, 0.9451), True), ((0.951, 0.94, 0.96), False)])
def test_interval_coverage_is_that_of_the_calibrated_intervals(tmp_path, cov, short):
    """The crossovers' intervals are the calibrated ones: their coverage (run.json calibration_run) is given,
    not power.tsv interval_coverage (the core's), and the legend says when it falls short of the target."""
    d = make_genomes_run(tmp_path / "r", {"c1": 1_200_000, "c2": 800_000}, ["H1", "H2", "ref"])
    _set_extra(d, interval_coverage_target=0.95,
               calibration_run={"coverage": cov[0], "coverage_lo": cov[1], "coverage_hi": cov[2], "n_measure": 2729,
                                "coverage_core": 0.8139})
    pw = tables.read_table(os.path.join(d, "power.tsv"))
    pw["interval_coverage"] = 0.8218
    with open(os.path.join(d, "power.tsv"), "w") as fh:
        fh.write(model.TSV_HEADER + "\n")
        pw.to_csv(fh, sep="\t", index=False, na_rep="NA")
    run, dr = _build(d)
    text = F.legend_text(dr)
    assert dr.numbers.get("coverage") == pytest.approx(cov[0])
    assert F.share(cov[0], 1) in text and "82" not in text
    assert ("short of the 95% target" in text) == short
    assert "2,729 planted junctions" in text


def test_interval_coverage_from_pairs_when_the_run_gives_none(tmp_path):
    d = make_genomes_run(tmp_path / "r", {"c1": 1_200_000, "c2": 800_000}, ["H1", "H2", "ref"])
    pt = tables.read_table(os.path.join(d, "pairs.tsv"))
    pt["coverage"] = [0.94, 0.92, 0.90][:len(pt)]
    with open(os.path.join(d, "pairs.tsv"), "w") as fh:
        fh.write(model.TSV_HEADER + "\n")
        pt.to_csv(fh, sep="\t", index=False, na_rep="NA")
    _set_extra(d, interval_coverage_target=0.95)
    run, dr = _build(d)
    called = pt[pt["called"].astype(str).str.lower() == "true"]
    assert dr.numbers.get("coverage") == pytest.approx(called["coverage"].mean())
    assert "short of the 95% target" not in F.legend_text(dr)          # no count: nothing said about the target


@pytest.mark.parametrize("k, n, short", [(47, 50, False), (900, 1000, True)])
def test_coverage_without_its_interval_is_short_only_when_its_interval_says_so(tmp_path, k, n, short):
    """An older run's coverage with a count but no interval: the exact binomial interval decides, as for the
    others (47 of 50 is 94%, but 83.5% to 98.7% holds the 95% target)."""
    d = make_genomes_run(tmp_path / "r", {"c1": 1_200_000, "c2": 800_000}, ["H1", "H2", "ref"])
    _set_extra(d, interval_coverage_target=0.95, calibration_run={"coverage": k / n, "n_measure": n})
    run, dr = _build(d)
    lo, hi = F.binom_ci(k, n)
    assert dr.numbers.get("coverage_lo") == pytest.approx(lo) and dr.numbers.get("coverage_hi") == pytest.approx(hi)
    assert ("short of the 95% target" in F.legend_text(dr)) == short


def test_all_flagged_draft_counts_what_is_not_drawn(tmp_path):
    """A draft whose switches are all flagged: the headline says the gray ones are those on the drawn sequences
    and that one switch may carry several filters (the counts add up to more); the legend counts the flagged
    switches on the sequences not drawn."""
    sizes = _scaffolds(150)
    d = make_genomes_run(tmp_path / "f", sizes, ["H1", "H2", "ref"], mean_block=200_000, pair_files=False)
    xo = model.read_crossovers(d)
    xo["filter"] = np.where(np.arange(len(xo)) % 3 == 0, "near_gap;short_block", "near_gap")
    model.write_crossovers(xo, d)
    run, dr = _build(d)
    kept = list(sizes)[:int(dr.numbers.get("seq_drawn"))]
    rest = int((~xo["chrom"].isin(kept)).sum())
    assert rest > 0 and dr.numbers.get("flagged_rest") == rest
    text = F.legend_text(dr)
    assert f"{dr.numbers.shown('flagged_rest')} flagged" in text
    assert "on the drawn sequences" in dr.headline
    assert "may carry several filters" in dr.headline


def test_row_names_on_every_shelf(tmp_path):
    """Each shelf carries the row names, so a row can be read on any shelf without counting; the scale bar keeps
    its place in the second shelf's name column, clear of them."""
    sizes = {f"chr{i}": s for i, s in enumerate([2_400_000, 2_000_000, 1_900_000, 1_500_000, 1_400_000, 1_200_000,
                                                  1_100_000, 900_000, 800_000, 700_000], 1)}
    d = make_genomes_run(tmp_path / "s", sizes, ["H1", "H2", "ref"], mean_block=250_000)
    run, dr = _build(d)
    shelves = [ax for name, ax in dr.page.made.items() if name.startswith("gallery")]
    assert len(shelves) >= 2
    for ax in shelves:
        shown = {t.get_text() for t in ax.texts if t.get_visible()}
        assert {"H1 vs H2", "H1 vs ref", "H2 vs ref"} <= shown
    assert F.overlapping_texts(dr.page.fig) == [] and F.texts_off_page(dr.page.fig) == []


def test_recall_is_the_run_rows_and_pooled_sequences_are_no_chromosome(tmp_path):
    """power.tsv as the genomes door writes it now (rows per pair and sequence, a pair's other sequences pooled,
    the run's row last): the recall is the run row's, span-weighted with its interval, the pink curve ends
    there, and the range over pairs and chromosomes leaves out the run row and the pooled other sequences."""
    d = make_genomes_run(tmp_path / "r", {"c1": 1_200_000, "c2": 800_000}, ["H1", "H2", "ref"], planted="plain")
    pw = tables.read_table(os.path.join(d, "power.tsv"))
    other = pw.groupby("pair", as_index=False).first().assign(chrom="other", recall=0.2, n_detectable=50.0)
    pw = pd.concat([pw.assign(scope="sequence"), other.assign(scope="other sequences")], ignore_index=True)
    run_row = pw.iloc[[0]].assign(pair="all", chrom="all", recall=0.777, recall_lo=0.7, recall_hi=0.85, scope="run",
                                  n_detectable=pw["n_detectable"].sum())
    pw = pd.concat([pw, run_row], ignore_index=True)
    with open(os.path.join(d, "power.tsv"), "w") as fh:
        fh.write(model.TSV_HEADER + "\n")
        pw.to_csv(fh, sep="\t", index=False, na_rep="NA")
    run, dr = _build(d)
    nums = dr.numbers
    seq = pw[pw["scope"] == "sequence"]
    assert nums.get("recall") == pytest.approx(0.777) and nums.get("recall_lo") == pytest.approx(0.7)
    assert nums.get("recall_min") == pytest.approx(seq["recall"].min())
    assert nums.get("recall_rows") == len(seq)
    assert nums.get("planted_share") == pytest.approx(0.777) and "planted_share_raw" in nums
    sh = f"{F.share(0.777)} ({F.share(0.7)} to {F.share(0.85)})"
    assert f"weighted by its callable length, {sh}" in F.legend_text(dr)


def test_every_number_of_a_run_with_few_tracts_is_in_the_table(tmp_path):
    d = make_genomes_run(tmp_path / "one", {"c1": 1_200_000}, ["H1", "ref"], one_crossover=True)
    run, dr = _build(d)
    assert any("tract lengths (fewer than" in n for n in dr.notes)
    missing = [n for n in F.numbers_in(F.legend_text(dr)) if n not in _shown_numbers(dr)]
    assert not missing, missing


def test_rows_named_every_few_are_said_so(tmp_path):
    """Many pairs on thin rows: the names that fit are drawn every few rows, and the legend says that every pair
    has its row and how often one is named."""
    haps = [f"L{i}" for i in range(1, 10)] + ["ref"]                          # 45 pairs
    d = make_genomes_run(tmp_path / "many", {"c1": 1_200_000, "c2": 900_000}, haps, mean_block=300_000)
    run, dr = _build(d)
    names = [t.get_text() for t in dr.page.made["gallery0"].texts if " vs " in t.get_text()]
    assert 0 < len(names) < 45
    step = round(45 / len(names))
    word = {2: "second", 3: "third", 4: "fourth"}.get(step, f"{step}th")
    assert f"one row per pair, every {word} named" in F.legend_text(dr)
