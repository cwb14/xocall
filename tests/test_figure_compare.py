import os
import re
import socket

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgb

from xocall import __version__, model
from xocall.report import figure as F
from xocall.report import layout_compare as C
from xocall.report import pipeline

pytestmark = pytest.mark.filterwarnings("error")

W = 100_000            # landscape window of the synthetic runs (bp)
SIZES = {"c1": 3_000_000, "c2": 2_400_000, "c3": 1_800_000}
DESIGN = {"genomes": (None, None, "crossovers/Mb"), "family": ("f2", 2.0, "cM/Mb"), "pool": (None, 1.0, "cM/Mb")}


def _shape(kind, n):
    """Crossover rate along a chromosome as a multiple of its mean: high near both ends ("ends") or in the
    middle ("middle"); "flat" is even."""
    x = (np.arange(n) + 0.5) / n
    u = np.abs(2 * x - 1)
    m = np.ones(n) if kind == "flat" else 0.15 + 6 * (u ** 4 if kind == "ends" else (1 - u) ** 4)
    return m / m.mean()


def make_run(path, design, sizes=SIZES, *, shape="ends", per_mb=60.0, seed=0, n_units=40, inputs=None):
    """A finished run of one design written from scratch: PASS crossovers placed along each chromosome by the
    landscape `shape` (per_mb crossovers per Mb on average), intervals of a few hundred bp to a few kb, even
    exposure (genomes: one compared pair; family and pool: n_units x meioses per unit)."""
    rng = np.random.default_rng(seed)
    path = str(path)
    os.makedirs(os.path.join(path, "work"), exist_ok=True)
    cross, mpu, unit = DESIGN[design]
    rows = []
    for c, size in sizes.items():
        m = _shape(shape, 1000)
        n = rng.poisson(per_mb * size / 1e6)
        mid = ((rng.choice(1000, size=n, p=m / m.sum()) + rng.random(n)) * size / 1000).astype(int)
        for x in np.sort(mid):
            w = int(np.clip(rng.lognormal(np.log(800 if design != "pool" else 400), 1.0), 20, 50_000))
            s = int(np.clip(x - w // 2, 0, size - w))
            rows.append((c, s, s + w, s + w // 2, w, design, f"u{int(rng.integers(n_units)) + 1}", "t", "A", "B", 10,
                         10, 20.0, "PASS", f"xo{len(rows)}"))
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS) if rows else model.empty_crossovers()
    model.write_crossovers(xo, path)
    ex = model.Exposure(sizes)
    weight = 1.0 if mpu is None else n_units * mpu
    for c, size in sizes.items():
        ex.add(c, [0], [size], weight)
    ex.save(os.path.join(path, "work", "exposure.npz"))
    model.write_meta(model.RunMeta(design=design, cross=cross, n_units=n_units, meioses_per_unit=mpu, rate_unit=unit,
                                   chrom_sizes=dict(sizes), inputs=list(inputs or ["ref.fa", f"{path}/data"])),
                     path)
    return path


def _loaded(*dirs, window=W):
    """The runs' tables as `xocall report` writes them (without their own figures), loaded."""
    for d in dirs:
        pipeline.write_run(pipeline.compute_run(d, None, window))
    return [pipeline.load_run(d) for d in dirs]


def _draw(runs, d):
    with F.rc_context(F.style()):
        dr = C.build(runs)
        F.write(dr, os.path.join(d, "cmp"))
    return dr


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """A family and a genomes run with the same landscape, drawn through `xocall report outA outB`."""
    root = tmp_path_factory.mktemp("pair")
    a = make_run(root / "famA", "family", seed=1)
    b = make_run(root / "linesB", "genomes", seed=2, per_mb=25.0)
    pipeline.build([a, b], window=W)
    runs = [pipeline.load_run(a), pipeline.load_run(b)]
    return a, b, runs, _draw(runs, str(root))


def test_report_of_two_runs_writes_the_comparison_and_each_own_figure(pair):
    a, b, runs, dr = pair
    for f in ("xocall_compare.pdf", "xocall_compare.png", "xocall_compare_numbers.tsv"):
        assert os.path.getsize(os.path.join(a, f)) > 0, f
    assert not os.path.exists(os.path.join(b, "xocall_compare.pdf"))
    for d in (a, b):
        assert os.path.exists(os.path.join(d, "xocall_report.pdf")), d
    with open(os.path.join(a, "xocall_compare.pdf"), "rb") as fh:
        pdf = fh.read()
    assert len(re.findall(rb"/Type\s*/Page\b(?!s)", pdf)) == 2
    assert b"/FontFile2" in pdf and b"/Subtype /Type3" not in pdf
    assert dr.page.height <= F.MAX_HEIGHT_MM


def test_relative_rates_average_one_on_every_chromosome(pair):
    a, b, runs, dr = pair
    for run in runs:
        rel = C.relative_landscape(run, W)
        for c, g in rel[rel["evaluable"]].groupby("chrom"):
            assert np.average(g["rel"], weights=g["exposure"]) == pytest.approx(1.0), (run["label"], c)


def test_no_merged_rate_each_run_keeps_its_unit(pair):
    a, b, runs, dr = pair
    text = F.legend_text(dr)
    assert "cM/Mb" in text and "per Mb" in text                      # each mean in its own unit, in the legend
    figure_text = " ".join(t for t, _ in F.text_boxes(dr.page.fig))
    assert "cM/Mb" not in figure_text and "per Mb" not in figure_text  # no shared rate axis on the figure


def test_common_window_is_the_widest(tmp_path):
    a = make_run(tmp_path / "a", "family", seed=3)
    b = make_run(tmp_path / "b", "genomes", seed=4, per_mb=25.0)
    runs = _loaded(a, window=100_000) + _loaded(b, window=300_000)
    dr = _draw(runs, str(tmp_path))
    assert dr.numbers.get("window") == 300_000


def test_same_landscape_agrees_and_a_different_one_does_not(tmp_path):
    a = make_run(tmp_path / "a", "family", seed=5)
    b = make_run(tmp_path / "b", "pool", seed=6)
    c = make_run(tmp_path / "c", "family", seed=7, shape="middle")
    same = _draw(_loaded(a, b), str(tmp_path))
    diff = _draw(_loaded(a, c), str(tmp_path))
    assert same.numbers.get("rho_2") > same.numbers.get("null_hi_2")
    assert diff.numbers.get("rho_2") < diff.numbers.get("null_hi_2")


def test_rotations_keep_each_chromosome_in_order():
    rng = np.random.default_rng(0)
    lengths = [5, 1, 7]
    for _ in range(20):
        idx = C.rotations(lengths, rng)
        assert sorted(idx) == list(range(sum(lengths)))
        start = 0
        for n in lengths:
            block = idx[start:start + n] - start
            assert set(block) == set(range(n))
            assert np.all(np.diff(block) % n == 1 % n)                  # a rotation, order kept
            start += n


def _reverse_order(d):
    """Rewrite a run's run.json and exposure with its chromosomes listed in reverse order (a reference whose
    FASTA lists them otherwise)."""
    import dataclasses
    meta = model.read_meta(d)
    order = list(reversed(list(meta.chrom_sizes)))
    sizes = {c: meta.chrom_sizes[c] for c in order}
    model.write_meta(dataclasses.replace(meta, chrom_sizes=sizes), d)
    ex = model.Exposure(sizes)
    weight = 1.0 if meta.meioses_per_unit is None else meta.n_units * meta.meioses_per_unit
    for c, size in sizes.items():
        ex.add(c, [0], [size], weight)
    ex.save(os.path.join(d, "work", "exposure.npz"))


def test_chromosome_order_does_not_change_the_comparison(tmp_path):
    a = make_run(tmp_path / "a", "family", seed=1)
    b = make_run(tmp_path / "b", "genomes", seed=2, per_mb=25.0)
    before = _draw(_loaded(a, b), str(tmp_path)).numbers.frame().set_index("key")["value"]
    _reverse_order(b)
    after = _draw(_loaded(a, b), str(tmp_path)).numbers.frame().set_index("key")["value"]
    assert float(before["rho_2"]) > 0.5
    for k in ("n_windows", "rho_2", "rho_lo_2", "rho_hi_2", "null_lo_2", "null_hi_2", "p_2", "share_2", "x50"):
        assert float(after[k]) == pytest.approx(float(before[k])), k


def _unrelated(lengths, trials, seed):
    rng = np.random.default_rng(seed)
    n = sum(lengths)
    out = []
    for t in range(trials):
        a = C.agreement(rng.lognormal(size=n), rng.lognormal(size=n), lengths, np.random.default_rng(t))
        out.append(C.verdict(a)[0])
    return out


@pytest.mark.parametrize("lengths", [[10], [12, 12], [40] * 5])
def test_unrelated_runs_are_called_alike_at_most_one_time_in_forty(lengths):
    """The rotation p-value holds its level: over 1,000 pairs of unrelated runs, p_up <= ALPHA in at most 2.5%
    (plus two binomial standard errors, 0.99%); with fewer than MIN_ROTATIONS rotations, never a verdict."""
    rng = np.random.default_rng(1)
    n, trials = sum(lengths), 1000
    hits = 0
    for t in range(trials):
        r = C.rotation_test(rng.lognormal(size=n), rng.lognormal(size=n), lengths, np.random.default_rng(t))
        hits += r["p_up"] <= C.ALPHA
    assert hits <= trials * (C.ALPHA + 2 * np.sqrt(C.ALPHA * (1 - C.ALPHA) / trials)), hits
    if np.prod(lengths) < C.MIN_ROTATIONS:
        assert set(_unrelated(lengths, 20, 2)) == {"too_few"}


def test_too_few_rotations_or_a_wide_interval_cannot_tell():
    rng = np.random.default_rng(4)
    z = rng.normal(size=10)
    a = C.agreement(np.exp(z), np.exp(z + 0.1 * rng.normal(size=10)), [10], np.random.default_rng(0))
    assert a["rotations"] == 10 and C.verdict(a)[0] == "too_few"     # rho near 1, but 10 rotations only
    a = dict(rho=0.4, lo=-0.1, hi=0.75, p_up=0.2, p_down=0.8, rotations=10 ** 6)
    assert C.verdict(a)[0] == "too_few"                               # both no and strong agreement fit
    a = dict(rho=0.4, lo=0.1, hi=0.6, p_up=0.001, p_down=1.0, rotations=10 ** 6)
    assert C.verdict(a) == ("together", "moderate")


def test_words_follow_the_size_of_the_correlation():
    rng = np.random.default_rng(3)
    lengths = [200] * 10
    z = rng.normal(size=2000)
    x, y = np.exp(z), np.exp(0.1 * z + np.sqrt(1 - 0.01) * rng.normal(size=2000))
    a = C.agreement(x, y, lengths, np.random.default_rng(3))
    assert a["rho"] < C.WEAK
    assert C.verdict(a)[1] == "weak"
    assert C.strength(0.29) == "weak" and C.strength(0.45) == "moderate" and C.strength(-0.7) == "strong"


def test_rotation_p_value_counts_the_observed_once():
    x = np.arange(1.0, 13.0)
    a = C.agreement(x, x.copy(), [12, ], np.random.default_rng(0))
    assert a["rotations"] == 12 and a["p_up"] == pytest.approx(1 / 12)   # exact: every rotation, itself once


def test_flat_run_gives_no_correlation_and_no_nan(tmp_path):
    a = C.agreement(np.ones(50), np.random.default_rng(0).lognormal(size=50), [25, 25], np.random.default_rng(0))
    assert C.verdict(a)[0] == "flat"


def test_legend_numbers_are_in_the_table(pair):
    a, b, runs, dr = pair
    shown = set()
    for v in dr.numbers.frame()["shown"].astype(str):
        shown.update(F.numbers_in(v))
    missing = [n for n in F.numbers_in(F.legend_text(dr)) if n not in shown]
    assert not missing, missing
    xo = model.read_crossovers(a)
    assert dr.numbers.get("n_pass_1") == (xo["filter"] == "PASS").sum()


def test_no_text_overlaps(pair):
    a, b, runs, dr = pair
    assert F.overlapping_texts(dr.page.fig) == []
    assert F.overlapping_texts(F.legend_figure(dr)) == []


def test_no_path_or_host_name(pair):
    a, b, runs, dr = pair
    host = socket.gethostname().encode()
    for f in ("xocall_compare.pdf", "xocall_compare.png", "xocall_compare_numbers.tsv"):
        with open(os.path.join(a, f), "rb") as fh:
            blob = fh.read()
        assert host not in blob and os.path.dirname(os.path.abspath(a)).encode() not in blob, f
    last = F.legend_text(dr).splitlines()[-1]
    assert last.startswith(f"xocall {__version__} · famA, linesB · ")


def test_no_shared_chromosome_writes_no_comparison(tmp_path):
    a = make_run(tmp_path / "a", "family", seed=8)
    b = make_run(tmp_path / "b", "genomes", {"x1": 2_000_000, "x2": 1_000_000}, seed=9, per_mb=25.0)
    pipeline.build([a, b], window=W)
    assert not os.path.exists(os.path.join(a, "xocall_compare.pdf"))
    assert os.path.exists(os.path.join(a, "xocall_report.pdf")) and os.path.exists(os.path.join(b, "xocall_report.pdf"))
    with open(os.path.join(a, "xocall.log")) as fh:
        assert "no comparison figure" in fh.read()


def test_only_shared_chromosomes_are_drawn(tmp_path):
    a = make_run(tmp_path / "a", "family", seed=10)
    b = make_run(tmp_path / "b", "pool", {c: SIZES[c] for c in ("c1", "c2")}, seed=11)
    dr = _draw(_loaded(a, b), str(tmp_path))
    assert dr.numbers.get("n_chroms") == 2
    assert "c3" in F.legend_text(dr)
    assert F.overlapping_texts(dr.page.fig) == []


def test_more_than_six_runs_draws_six_and_names_the_rest(tmp_path):
    small = {"c1": 1_500_000}
    dirs = [make_run(tmp_path / f"r{i}", ("family", "pool", "genomes")[i % 3], small, seed=20 + i, per_mb=40.0)
            for i in range(8)]
    dr = _draw(_loaded(*dirs), str(tmp_path))
    assert dr.numbers.get("n_runs") == C.MAX_RUNS
    text = F.legend_text(dr)
    assert "r6" in text and "r7" in text and "not drawn" in text
    assert dr.page.height <= F.MAX_HEIGHT_MM and F.overlapping_texts(dr.page.fig) == []


def test_run_without_crossovers(tmp_path):
    a = make_run(tmp_path / "a", "family", seed=12)
    b = make_run(tmp_path / "b", "pool", seed=13, per_mb=0.0)
    dr = _draw(_loaded(a, b), str(tmp_path))
    assert "no crossovers" in F.legend_text(dr)
    assert "rho_2" not in dr.numbers
    assert F.overlapping_texts(dr.page.fig) == []


def test_same_samples_are_named_as_not_independent(tmp_path):
    shared = ["ref.fa", "/data/family.vcf.gz"]
    a = make_run(tmp_path / "a", "family", seed=14, inputs=shared)
    b = make_run(tmp_path / "b", "family", seed=14, inputs=shared)
    dr = _draw(_loaded(a, b), str(tmp_path))
    assert "same samples" in F.legend_text(dr)


def test_no_shared_chromosome_is_said_once(tmp_path, caplog):
    import logging
    a = make_run(tmp_path / "a", "family", seed=8)
    b = make_run(tmp_path / "b", "genomes", {"x1": 2_000_000, "x2": 1_000_000}, seed=9, per_mb=25.0)
    with caplog.at_level(logging.INFO, logger="xocall"):
        pipeline.build([a, b], window=W)
    said = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO and "chromosome" in r.getMessage()
            and "share no" in r.getMessage()]
    assert len(said) == 1 and "same reference" in said[0]


def test_long_and_odd_names_stay_on_the_page(tmp_path):
    sizes = {"chr_1$a$": 3_000_000, "染色体2": 2_000_000, "Chr03_" + "x" * 53: 1_500_000}
    a = make_run(tmp_path / ("famA_" + "z" * 50), "family", sizes, seed=21)
    b = make_run(tmp_path / "Linien%{B}", "genomes", sizes, seed=22, per_mb=25.0)
    dr = _draw(_loaded(a, b), str(tmp_path))
    fig = dr.page.fig
    assert F.texts_off_page(fig) == [] and F.overlapping_texts(fig) == []


def _scatter_points(dr, color):
    ax = dr.page.made["scatter"]
    pts = [np.column_stack(ln.get_data()) for ln in ax.lines
           if ln.get_marker() == "o" and np.allclose(to_rgb(ln.get_color()), to_rgb(color))]
    return np.concatenate(pts)


def test_scatter_points_pair_windows_by_place(tmp_path):
    """Read back from the figure: each point is one window's relative rate in both runs, paired by place,
    also when the second run lists its chromosomes in another order."""
    a = make_run(tmp_path / "a", "family", seed=1)
    b = make_run(tmp_path / "b", "genomes", seed=2, per_mb=25.0)
    _reverse_order(b)
    runs = _loaded(a, b)
    dr = _draw(runs, str(tmp_path))
    ra, rb = (C.relative_landscape(r, W) for r in runs)
    m = ra.merge(rb, on=["chrom", "start"], suffixes=("_a", "_b"))
    m = m[m["evaluable_a"] & m["evaluable_b"]]
    want = np.sort(m[["rel_a", "rel_b"]].to_numpy(), axis=0)
    got = _scatter_points(dr, C.RUN_COLORS[1])
    assert got.shape == want.shape
    assert np.allclose(np.sort(got, axis=0), want)
    def key(arr):
        return sorted(map(tuple, np.round(arr, 9)))
    assert key(got) == key(m[["rel_a", "rel_b"]].to_numpy())


@pytest.mark.parametrize("lengths", [[100, 2], [300, 300, 300, 5], [150] * 7 + [1], [60] * 5 + [3]])
def test_short_chromosomes_do_not_stop_the_bootstrap(lengths):
    """A chromosome with fewer windows than a block is one short block: every bootstrap row still holds every
    window count of the run (a draft's short scaffolds, a run covering part of a chromosome)."""
    rng = np.random.default_rng(3)
    n = sum(lengths)
    x, y = rng.lognormal(size=n), rng.lognormal(size=n)
    a = C.agreement(x, y, lengths, np.random.default_rng(4))
    assert np.isfinite(a["lo"]) and np.isfinite(a["hi"]) and a["lo"] <= a["rho"] <= a["hi"]


def _draft(n, top, low, seed):
    rng = np.random.default_rng(seed)
    s = np.sort(np.exp(rng.uniform(np.log(low), np.log(top), n)))[::-1]
    return {f"scaffold_{i + 1}": int(v) for i, v in enumerate(s)}


def test_two_drafts_of_300_scaffolds_are_compared(tmp_path, caplog):
    import logging
    sizes = _draft(300, 2_000_000, 100_000, 7)
    a = make_run(tmp_path / "famA", "family", sizes, seed=31)
    b = make_run(tmp_path / "linesB", "genomes", sizes, seed=32, per_mb=25.0)
    with caplog.at_level(logging.INFO, logger="xocall"):
        pipeline.build([a, b], window=200_000)
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "drawing failed" not in said
    assert os.path.getsize(os.path.join(a, "xocall_compare.pdf")) > 0


def test_chromosomes_of_one_to_three_windows_are_too_few_to_tell(tmp_path):
    sizes = {"c1": 300_000, "c2": 300_000, "c3": 200_000, "c4": 100_000, "c5": 100_000, "c6": 200_000}
    a = make_run(tmp_path / "a", "family", sizes, seed=33, per_mb=200.0)
    b = make_run(tmp_path / "b", "genomes", sizes, seed=34, per_mb=100.0)
    dr = _draw(_loaded(a, b), str(tmp_path))
    assert dr.numbers.get("rotations_2") < C.MIN_ROTATIONS
    assert "too few windows to tell" in dr.headline


def _ar1(lengths, phi, rng):
    out = []
    for n in lengths:
        z = np.empty(n)
        z[0] = rng.normal()
        for i in range(1, n):
            z[i] = phi * z[i - 1] + np.sqrt(1 - phi ** 2) * rng.normal()
        out.append(z)
    return np.exp(np.concatenate(out))


def test_block_length_follows_the_rates_own_correlation():
    """Blocks of n^(1/3) windows for rates uncorrelated along the chromosomes; longer ones, out to where the
    rates' own correlation dies out, for smooth landscapes (the bootstrap must keep correlated windows together)."""
    rng = np.random.default_rng(8)
    lengths = [200, 200, 200]
    n = sum(lengths)
    base = int(round(n ** (1 / 3)))
    assert C.block_length(rng.lognormal(size=n), rng.lognormal(size=n), lengths) == base
    smooth = _ar1(lengths, 0.9, rng)
    k = C.block_length(smooth, rng.lognormal(size=n), lengths)
    assert k > 2 * base
    assert C.agreement(smooth, smooth, lengths, np.random.default_rng(1))["block"] == k


def test_no_shared_pattern_says_what_could_have_been_seen(tmp_path):
    """'none' is a failure to find, not a proof of difference: the headline says no shared pattern was found
    and how strong a correlation these windows would have shown (the top of the turned windows' range)."""
    a = make_run(tmp_path / "a", "family", seed=40, per_mb=200.0)
    b = make_run(tmp_path / "b", "family", seed=41, shape="flat", per_mb=200.0)
    dr = _draw(_loaded(a, b), str(tmp_path))
    assert dr.numbers.get("p_2") > C.ALPHA
    h = dr.headline
    assert "No shared pattern was found" in h and "share no pattern" not in h
    assert f"a correlation above {dr.numbers.shown('null_hi_2')} would have been seen" in h


def test_run_names_are_not_cut_when_a_smaller_size_fits(tmp_path):
    a = make_run(tmp_path / "c_family_ends", "family", seed=1)
    b = make_run(tmp_path / "c_genomes_ends", "genomes", seed=2, per_mb=25.0)
    dr = _draw(_loaded(a, b), str(tmp_path))
    shown = {t for t, _ in F.text_boxes(dr.page.fig)}
    assert {"c_family_ends", "c_genomes_ends"} <= shown
    assert F.texts_off_page(dr.page.fig) == [] and F.overlapping_texts(dr.page.fig) == []


def test_few_windows_are_drawn_untested_and_the_row_is_used(tmp_path):
    """Fewer windows in common than a correlation needs: the windows are still drawn against each other (no
    correlation, no p-value, said why), and the bottom row's last panel reaches the right edge."""
    sizes = {"c1": 500_000, "c2": 400_000}                                  # 9 windows of 100 kb
    a = make_run(tmp_path / "lines", "genomes", sizes, seed=1, per_mb=200.0)
    b = make_run(tmp_path / "f2", "family", sizes, seed=2, per_mb=200.0)
    c = make_run(tmp_path / "pollen", "pool", sizes, seed=3, per_mb=200.0)
    dr = _draw(_loaded(a, b, c), str(tmp_path))
    assert dr.numbers.get("n_windows") == 9 and "too few" in dr.headline
    assert "scatter" in dr.page.made and "share" not in dr.page.made
    text = F.legend_text(dr)
    assert "too few for a rank correlation" in text and "rank correlation -" not in text
    x, _, w, _ = dr.page.boxes["widths"]
    assert x + w > dr.page.width - F.RIGHT_MM - 10
    assert re.search(r"pollen: [\d,]+ crossovers on single molecules of a gamete pool, on average [\d.,]+ cM/Mb per "
                     r"molecule\.", text)
    assert F.overlapping_texts(dr.page.fig) == [] and F.texts_off_page(dr.page.fig) == []


def test_tables_not_asked_for_are_not_reported_missing(tmp_path):
    """No --features: the run log says nothing about features.tsv at the default level (the user did not ask for
    it); a door table that is missing is still named."""
    a = make_run(tmp_path / "a", "family", seed=8)
    pipeline.build([a], window=W)
    with open(os.path.join(a, "xocall.log")) as fh:
        said = [ln for ln in fh if "not written" in ln]
    assert len(said) == 1 and "features.tsv" not in said[0] and "power.tsv" in said[0]
