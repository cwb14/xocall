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
from xocall.report import figure_family, pipeline, tables
from test_figure import check_files, texts

pytestmark = pytest.mark.filterwarnings("error")

W = 500_000            # landscape window of the synthetic runs (bp)
SPACING = 2_000        # mean distance between loci of one track (bp)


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


def _name_parents(d, names):
    p = os.path.join(d, "details", "run.json")
    with open(p) as fh:
        meta = json.load(fh)
    meta["extra"]["parent_names"] = names
    with open(p, "w") as fh:
        json.dump(meta, fh)


def _draw(d, make):
    run = pipeline.load_run(d)
    with F.rc_context(F.style()):
        return run, make(run)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    d = make_family_run(tmp_path_factory.mktemp("f") / "run", {"c1": 6_000_000, "c2": 4_000_000}, 40,
                        flag_unit="s03", crossovers_per_chrom=1.5)
    pipeline.build([d], window=W)
    return d


def test_report_writes_each_figure(full):
    check_files(full, ["crossovers", "map", "interference", "resolution"])


def test_flagged_rows_are_drawn_pale_and_not_counted(full):
    run, fig = _draw(full, figure_family.crossovers)
    d = figure_family.collect(run)
    assert d["flagged"] == ["s03"] and len(d["counted"]) == 39 and "s03" not in set(d["passed"]["unit"])
    assert "The pale row was left out of every count" in fig.caption
    assert f"{len(d['passed']):,} in 39 offspring" in fig.caption
    shown = texts(fig)
    assert "1 left out" in shown and {"haplotype 1", "haplotype 2", "c1", "c2", "cM per Mb"} <= set(shown)
    # two parents: a block of rows each, named
    assert {"parent A\n39 offspring", "parent B\n39 offspring"} <= set(shown)


def test_rows_are_painted_by_the_decoded_blocks():
    a, b = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    img = F.paint([[(0, 500, a), (500, 1000, b)], [(250, 750, b)]], 1000, 100)
    assert img.shape == (2, 100, 3)
    assert (img[0, :50] == a).all() and (img[0, 50:] == b).all()
    assert (img[1, :25] == 1).all() and (img[1, 25:75] == b).all() and (img[1, 75:] == 1).all()       # white: not decoded


def test_few_offspring_are_named_and_many_are_not(tmp_path, full):
    d = make_family_run(tmp_path / "f", {"c1": 3_000_000}, 12, cross="f2")
    _name_parents(d, {"parent1": "Hil-2", "parent2": "Far-1"})
    pipeline.build([d], window=W)
    _, fig = _draw(d, figure_family.crossovers)
    shown = texts(fig)
    assert {f"s{i:02d}" for i in range(1, 13)} <= set(shown)
    assert {"Hil-2", "heterozygous", "Far-1", "12 F2 offspring"} <= set(shown)
    assert "(yellow: one copy from each parent)" in fig.caption
    _, fig = _draw(full, figure_family.crossovers)
    assert "s01" not in texts(fig)


def test_counts_against_chance_use_each_chromosomes_own_mean(full):
    run = pipeline.load_run(full)
    d = figure_family.collect(run)
    tab = figure_family.count_table(d)
    n = 39 * 2 * 2                                              # offspring x parents x chromosomes
    assert tab["observed"].sum() == n and abs(tab["expected"].sum() - n) < 0.5
    assert (tab["k"] * tab["observed"]).sum() == len(d["passed"])
    assert abs((tab["k"] * tab["expected"]).sum() - len(d["passed"])) < 3.0          # the tail beyond the last bar
    _, fig = _draw(full, figure_family.interference)
    assert "crossovers on a chromosome" in texts(fig) and "by chance" in texts(fig)


def test_map_has_a_panel_per_chromosome_and_a_line_per_parent(full):
    run, fig = _draw(full, figure_family.map_)
    axes = fig.canvas.fig.axes
    assert len(axes) == 2 and all(len(ax.lines) == run["map"]["track"].nunique() for ax in axes)
    gm = run["map"]
    top = max(float(line.get_ydata()[-1]) for ax in axes for line in ax.lines)
    assert abs(top - float(gm["cM"].max())) < 1e-6
    assert f"The whole map is {F.sig(gm.groupby('chrom')['cM'].max().sum(), 3)} cM." in fig.caption


def test_absent_blocks_leave_the_painted_figure_out(tmp_path):
    d = make_family_run(tmp_path / "f", {"c1": 3_000_000}, 30, files=("power",))
    pipeline.build([d], window=W)
    assert not os.path.exists(os.path.join(d, "crossovers.png"))
    assert os.path.exists(os.path.join(d, "map.png")) and os.path.exists(os.path.join(d, "resolution.png"))


@pytest.mark.parametrize("case", ["one", "none", "many", "drafts"])
def test_extreme_sizes_render(tmp_path, case):
    if case == "one":
        d = make_family_run(tmp_path / "f", {"c1": 2_000_000}, 6, one_crossover=True)
    elif case == "none":
        d = make_family_run(tmp_path / "f", {"c1": 2_000_000}, 6, crossovers_per_chrom=0.0)
    elif case == "many":
        d = make_family_run(tmp_path / "f", {f"c{i}": 3_000_000 for i in range(24)}, 400, cross="f2")
    else:
        rng = np.random.default_rng(1)
        d = make_family_run(tmp_path / "f", {f"s{i}": int(n) for i, n in
                                             enumerate(rng.integers(30_000, 3_000_000, size=150))}, 20)
    pipeline.build([d], window=W)
    assert os.path.exists(os.path.join(d, "crossovers.pdf"))
    if case == "none":
        assert not os.path.exists(os.path.join(d, "resolution.pdf"))
    if case == "many":
        _, fig = _draw(d, figure_family.crossovers)
        assert fig.canvas.h <= F.MAX_HEIGHT_MM and sum(s.startswith("c") and s[1:].isdigit() for s in texts(fig)) == 24


ODD_CHROMS = ["chr_1$a$", "ctg%{2}", "\u67d3\u8272\u4f533", "Chr04_" + "x" * 53]


def test_long_and_odd_names_are_drawn_as_text(tmp_path):
    d = make_family_run(tmp_path / "f", {c: 2_000_000 for c in ODD_CHROMS}, 8)
    _name_parents(d, {"A": "m$1$", "B": "Vater_\u00fc"})
    pipeline.build([d], window=W)
    _, fig = _draw(d, figure_family.crossovers)
    shown = texts(fig)
    assert "chr_1$a$" in shown and "\u67d3\u8272\u4f533" in shown
