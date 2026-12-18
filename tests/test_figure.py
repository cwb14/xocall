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
from xocall.report import figure_compare, figure_genomes, pipeline, tables

pytestmark = pytest.mark.filterwarnings("error")

LMIN = 20_000          # minimum block of the synthetic runs (bp)
W = 100_000            # landscape window of the synthetic runs (bp)
RATE_I, RATE_D = 0.2e-3, 6e-3   # SNVs per bp in identical and divergent stretches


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


def texts(fig):
    """Every text drawn on a figure."""
    from matplotlib.text import Text
    return [x.get_text().removeprefix("\u25a0 ") for x in fig.canvas.fig.findobj(Text) if x.get_text().strip()]


def pages(path):
    with open(path, "rb") as fh:
        return len(re.findall(rb"/Type /Page\b", fh.read()))


def check_files(d, stems):
    """Each figure is a two-page PDF (figure, caption) and a PNG, and summary.md says how to read it."""
    from PIL import Image
    with open(os.path.join(d, "summary.md")) as fh:
        summary = fh.read()
    assert summary.count("## Figures") == 1
    for stem in stems:
        assert pages(os.path.join(d, stem + ".pdf")) == 2, stem
        with Image.open(os.path.join(d, stem + ".png")) as im:
            assert im.width > 500 and im.height > 300, stem
        assert f"- **{stem}.pdf**: " in summary
    host = socket.gethostname().split(".")[0]
    figures = summary.split("## Figures")[1]
    assert str(d) not in figures and (len(host) < 4 or host not in figures)
    assert not [f for f in os.listdir(d) if ".tmp" in f]


def ticks(fig):
    """x of every tick drawn as a vertical line (crossovers along the chromosomes)."""
    from matplotlib.collections import LineCollection
    return sorted(float(seg[0][0]) for ax in fig.canvas.fig.axes for c in ax.collections
                  if isinstance(c, LineCollection) for seg in c.get_segments())


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    d = make_genomes_run(tmp_path_factory.mktemp("g") / "run", {"c1": 3_000_000, "c2": 2_000_000},
                         ["L1", "L2", "L3", "ref"], planted="source")
    for stale in ("xocall_report.png", "xocall_report.pdf", "xocall_report_numbers.tsv"):
        open(os.path.join(d, stale), "w").close()
    pipeline.build([d], window=W)
    return d, pipeline.load_run(d)


def test_report_writes_each_figure_and_removes_the_old_one(full):
    d, _ = full
    check_files(d, ["crossovers", "switches", "resolution"])
    assert not [f for f in os.listdir(d) if f.startswith("xocall_report")]


def test_every_crossover_is_a_tick_and_every_called_pair_a_row(full):
    d, run = full
    with F.rc_context(F.style()):
        fig = figure_genomes.crossovers(run)
    xo = F.passed(run)
    assert np.allclose(ticks(fig), sorted(xo["mid"].astype(float)))
    shown = texts(fig)
    assert {"c1", "c2", "identical", "divergent", "hot", "cold"} - set(shown) <= {"hot", "cold"}
    assert sum(" vs " in s for s in shown) == int(run["pairs"]["called"].astype(str).str.lower().eq("true").sum())
    assert f"{len(xo):,} distinct crossovers" in fig.caption


def test_switches_put_the_divergent_side_on_the_left(full):
    d, run = full
    xo = F.passed(run).reset_index(drop=True)
    cnt, cal = figure_genomes.aligned(run, xo, 20_000)
    left = cnt[:, :100].sum() / cal[:, :100].sum()
    right = cnt[:, 100:].sum() / cal[:, 100:].sum()
    assert left > 5 * right and abs(left - RATE_D) < 0.5 * RATE_D
    with F.rc_context(F.style()):
        fig = figure_genomes.switches(run)
    assert {"divergent", "identical", "SNVs per kb"} <= set(texts(fig))


def test_without_pair_files_there_is_no_switches_figure(tmp_path):
    d = make_genomes_run(tmp_path / "g", {"c1": 2_000_000}, ["L1", "L2", "ref"], pair_files=False)
    pipeline.build([d], window=W)
    assert os.path.exists(os.path.join(d, "crossovers.png")) and not os.path.exists(os.path.join(d, "switches.png"))
    with open(os.path.join(d, "summary.md")) as fh:
        assert "switches.pdf" not in fh.read()


@pytest.mark.parametrize("case", ["one", "drafts"])
def test_extreme_sizes_render(tmp_path, case):
    if case == "one":
        d = make_genomes_run(tmp_path / "g", {"c1": 1_000_000}, ["L1", "ref"], one_crossover=True)
    else:
        rng = np.random.default_rng(1)
        sizes = {f"s{i}": int(n) for i, n in enumerate(rng.integers(45_000, 2_000_000, size=150))}
        d = make_genomes_run(tmp_path / "g", sizes, ["L1", "L2", "ref"])
    pipeline.build([d], window=W)
    assert os.path.exists(os.path.join(d, "crossovers.pdf"))
    if case == "drafts":
        with open(os.path.join(d, "summary.md")) as fh:
            assert "The 40 longest of 150 sequences are drawn." in fh.read()


def test_plan_keeps_the_reference_order_and_one_scale():
    sizes = {"b": 30_000_000, "a": 20_000_000, "c": 25_000_000}
    pl = F.plan(sizes)
    assert pl.chroms == ["b", "a", "c"] and len(pl.shelves) == 1
    assert all(abs(w - sizes[c] * pl.mm_per_bp) < 1e-9 for c, x, w in pl.shelves[0])
    assert pl.shelves[0][-1][1] + pl.shelves[0][-1][2] <= F.PAGE_MM - F.RIGHT_MM + 1e-6
    many = {f"chr{i}": 50_000_000 - i * 1_000_000 for i in range(24)}
    pl = F.plan(many)
    assert pl.chroms == list(many) and 1 < len(pl.shelves) <= F.MAX_SHELVES            # a karyotype is drawn whole
    drafts = {f"s{i}": 1_000_000 + i for i in range(300)}
    pl = F.plan(drafts)
    assert len(pl.chroms) == F.MAX_SEQUENCES and pl.chroms == [f"s{i}" for i in range(260, 300)]
    assert "40 longest of 300" in pl.left_out()
    scaffolds = {"chr1": 5_000_000, **{f"sc{i}": 20_000 for i in range(60)}, "chr2": 4_000_000}
    pl = F.plan(scaffolds)                                      # scaffolds too small to draw beside chromosomes
    assert pl.chroms == ["chr1", "chr2"] and len(pl.shelves) == 1 and "2 longest of 62" in pl.left_out()
    human = {f"chr{i}": n * 1_000_000 for i, n in enumerate(
        (248, 242, 198, 190, 182, 171, 159, 145, 138, 134, 135, 133, 114, 107, 102, 90, 83, 80, 59, 64, 47, 51,
         156, 57), 1)}
    assert F.plan(human).chroms == list(human)                   # a karyotype with small chromosomes stays whole


def test_words_and_round_numbers():
    assert [F.length(x) for x in (132, 14_400, 1_000_000, 46_300, 2_500_000)] == ["132 bp", "14 kb", "1 Mb", "46 kb",
                                                                                 "2.5 Mb"]
    assert [F.nice_ceiling(x) for x in (0.9, 11.3, 105, 5700)] == [1.0, 12.0, 120.0, 6000.0]
    assert F.plural(1, "plant") == "1 plant" and F.plural(1454, "crossover") == "1,454 crossovers"
    assert F.sig(4.73873) == "4.7" and F.sig(0.00651) == "0.0065" and F.sig(409.2, 3) == "409"


ODD_CHROMS = ["chr_1$a$", "ctg%{2}", "\u67d3\u8272\u4f533", "Chr04_" + "x" * 53]          # the last one: 60 characters
ODD_HAPS = ["Linie_\u00e4{3}", "o_" + "y" * 58, "ref%"]


def test_long_and_odd_names_are_drawn_as_text(tmp_path):
    d = make_genomes_run(tmp_path / "g", {c: 1_500_000 for c in ODD_CHROMS}, ODD_HAPS)
    pipeline.build([d], window=W)
    with F.rc_context(F.style()):
        fig = figure_genomes.crossovers(pipeline.load_run(d))
    shown = texts(fig)
    assert "chr_1$a$" in shown and "ctg%{2}" in shown and "\u67d3\u8272\u4f533" in shown
    assert any(s.startswith("Chr04_xxx") and s.endswith("\u2026") for s in shown)       # cut to its chromosome's width


def test_a_fault_in_one_figure_leaves_the_others_and_one_warning(tmp_path, monkeypatch, caplog):
    d = make_genomes_run(tmp_path / "g", {"c1": 2_000_000}, ["L1", "L2", "ref"])

    def switches(run):
        raise RuntimeError("no such column\nsecond line")
    monkeypatch.setattr(figure_genomes, "FIGURES", (figure_genomes.crossovers, switches))
    with caplog.at_level(logging.WARNING, logger="xocall"):
        pipeline.build([d], window=W)
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "figure" in r.getMessage()]
    assert len(warned) == 1 and "figure switches: drawing failed (no such column)" in warned[0]
    assert os.path.exists(os.path.join(d, "crossovers.pdf")) and not os.path.exists(os.path.join(d, "switches.pdf"))
    assert os.path.exists(os.path.join(d, "summary.md")) and os.path.exists(os.path.join(d, "landscape.tsv"))


def test_names_given_once_are_shown_and_kept(tmp_path, caplog):
    d = make_genomes_run(tmp_path / "g", {"NC_1.1": 2_000_000, "NC_2.1": 1_500_000}, ["L1", "L2", "ref"])
    names = tmp_path / "names.tsv"
    names.write_text("# shown in figures\nNC_1.1\tChr1\nNC_2.1\tChr2\nL1\tLandsberg\nnobody\tx\n")
    with caplog.at_level(logging.WARNING, logger="xocall"):
        pipeline.build([d], window=W, names=str(names))
    assert any("--names: 1 name(s) are not in" in r.getMessage() and "nobody" in r.getMessage() for r in caplog.records)
    for again in (False, True):
        if again:
            pipeline.build([d], window=W)                        # a later report keeps the names
        with F.rc_context(F.style()):
            shown = texts(figure_genomes.crossovers(pipeline.load_run(d)))
        assert {"Chr1", "Chr2"} <= set(shown) and "NC_1.1" not in shown
        assert any(s.startswith("Landsberg vs ") for s in shown)
    assert set(pd.read_csv(os.path.join(d, "landscape.tsv"), sep="\t", comment="#")["chrom"]) == {"NC_1.1", "NC_2.1"}
    bad = tmp_path / "bad.tsv"
    bad.write_text("NC_1.1 Chr1\n")
    with pytest.raises(SystemExit, match="line 1: expected two tab-separated columns"):
        pipeline.build([d], window=W, names=str(bad))


def test_other_designs_have_no_figures_yet(full, tmp_path):
    d, run = full
    odd = dict(run, meta=run["meta"].__class__(**{**run["meta"].__dict__, "design": "other"}))
    with pytest.raises(F.NotDrawnYet):
        F.draw_run(odd)


# ---------------------------------------------------------------- several runs side by side

def test_relative_rates_average_one_on_every_chromosome(full):
    d, run = full
    land = figure_compare.relative_landscape(run)
    for _, g in land[land["evaluable"]].groupby("chrom"):
        assert abs(np.average(g["rel"], weights=g["exposure"]) - 1) < 1e-6
    assert (land["rel_lo"].dropna() <= land["rel"].dropna()).all()


def test_two_runs_are_drawn_side_by_side_on_shared_chromosomes(tmp_path):
    a = make_genomes_run(tmp_path / "lines", {"c1": 2_000_000, "c2": 1_500_000}, ["L1", "L2", "ref"])
    b = make_genomes_run(tmp_path / "more", {"c2": 1_500_000, "c9": 1_000_000}, ["L1", "L3", "ref"], seed=3)
    pipeline.build([a, b], window=W)
    check_files(a, ["crossovers", "compare"])
    assert os.path.exists(os.path.join(b, "crossovers.png")) and not os.path.exists(os.path.join(b, "compare.png"))
    runs = [pipeline.load_run(x) for x in (a, b)]
    with F.rc_context(F.style()):
        fig = figure_compare.compare(runs)
    shown = texts(fig)
    assert {"lines", "more", "c2"} <= set(shown) and "c1" not in shown and "c9" not in shown
    assert "2 runs of one species" in fig.caption


def test_no_shared_chromosome_writes_no_comparison(tmp_path, caplog):
    a = make_genomes_run(tmp_path / "a", {"c1": 2_000_000}, ["L1", "ref"])
    b = make_genomes_run(tmp_path / "b", {"x1": 2_000_000}, ["L1", "ref"])
    open(os.path.join(a, "compare.png"), "w").close()
    with caplog.at_level(logging.WARNING, logger="xocall"):
        pipeline.build([a, b], window=W)
    assert sum("share no chromosome names" in r.getMessage() for r in caplog.records) == 1
    assert not os.path.exists(os.path.join(a, "compare.png"))
    assert os.path.exists(os.path.join(a, "crossovers.png")) and os.path.exists(os.path.join(b, "crossovers.png"))
