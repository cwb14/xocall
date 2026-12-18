"""The helpers every layout shares: ticks, intervals, planted tables, pooled recall, text and fonts, packing."""
import math
import os
import time
import warnings

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from xocall.report import figure as F

pytestmark = pytest.mark.filterwarnings("error")


def test_inner_ticks_are_round_and_clear_of_the_ends():
    t = F.inner_ticks(0, 1_000_000)
    assert len(t) >= 3
    steps = np.diff(t)
    assert np.allclose(steps, steps[0])
    m = steps[0] / 10 ** math.floor(math.log10(steps[0]))
    assert round(m, 9) in (1, 2, 5)
    assert t[0] >= F.EDGE_TICK * 1e6 and t[-1] <= 1e6 * (1 - F.EDGE_TICK)
    assert list(F.inner_ticks(0, 10, edge=0.0))[0] == 0


def test_binomial_interval_is_exact():
    lo, hi = F.binom_ci(0, 10)
    assert lo == 0 and hi == pytest.approx(1 - 0.025 ** 0.1)
    lo, hi = F.binom_ci(10, 10)
    assert hi == 1 and lo == pytest.approx(0.025 ** 0.1)
    assert F.CONF == 0.95


def test_plural():
    assert F.plural(1) == "" and F.plural(0) == "s" and F.plural(2) == "s" and F.plural(1.0) == ""


def _planted_file(path, rows, cols):
    os.makedirs(os.path.join(path, "work"), exist_ok=True)
    with open(os.path.join(path, "work", "planted.tsv"), "w") as fh:
        fh.write("# intervals are 0-based, half-open\n")
        pd.DataFrame(rows, columns=cols).to_csv(fh, sep="\t", index=False, na_rep="NA")
    return {"work": os.path.join(path, "work"), "files": {}}


def test_planted_table_with_detectable_column(tmp_path):
    cols = ["pair", "chrom", "pos", "detectable", "found", "start", "end"]
    rows = [("A|B", "001", 100, True, True, 90, 120), ("A|B", "001", 500, True, False, None, None),
            ("A|B", "2.10", 900, False, False, None, None), ("A|B", "2.10", 950, True, True, None, None)]
    run = _planted_file(str(tmp_path), rows, cols)
    pt = F.planted_table(run, ["pair", "chrom", "pos", "found", "start", "end"],
                         required=["pair", "chrom", "found", "start", "end"])
    assert len(pt) == 3                                # the undetectable one is left out
    assert list(pt["chrom"]) == ["001", "001", "2.10"]  # names as written
    assert pt["found"].tolist() == [True, False, False]  # found without an interval is not found
    assert pt["weight"].tolist() == [1.0, 1.0, 1.0]


def test_planted_table_with_weights_and_widths(tmp_path):
    cols = ["chrom", "track", "unit_left", "unit_right", "pos", "weight", "found", "start", "end"]
    rows = [("c", "t", "u1", "u2", 100, 1.0, True, 90, 110), ("c", "t", "u1", "u2", 200, 0.5, True, 150, 250),
            ("c", "t", "u1", "u2", 300, 0.5, False, None, None), ("c", "t", "u1", "u2", 400, 0.0, False, None, None)]
    run = _planted_file(str(tmp_path), rows, cols)
    pt = F.planted_table(run, cols, required=cols)
    assert len(pt) == 3
    nums = F.Numbers()
    w, n_pl = F.planted_widths(pt, nums)
    assert sorted(w) == [20.0, 100.0]
    assert nums.get("planted_detectable") == 2.0 and nums.get("planted_found") == 1.5
    assert nums.get("planted_share") == pytest.approx(0.75)
    assert "planted_share_lo" not in nums           # no binomial interval for weighted counts
    assert n_pl == round(2 / 0.75)


def test_planted_widths_of_whole_counts_have_an_interval(tmp_path):
    cols = ["pair", "chrom", "pos", "detectable", "found", "start", "end"]
    rows = [("A|B", "c", 100 * i, True, i % 2 == 0, 100 * i - 5 if i % 2 == 0 else None,
             100 * i + 5 if i % 2 == 0 else None) for i in range(1, 11)]
    run = _planted_file(str(tmp_path), rows, cols)
    nums = F.Numbers()
    w, n_pl = F.planted_widths(F.planted_table(run, cols, required=cols), nums)
    assert n_pl == 10 and len(w) == 5
    assert nums.get("planted_share_lo") == pytest.approx(F.binom_ci(5, 10)[0])


def test_pooled_recall():
    pw = pd.DataFrame({"chrom": ["a", "b", "c"], "recall": [0.5, 1.0, np.nan], "n_detectable": [10, 10, 0],
                       "interval_coverage": [1.0, 0.5, np.nan], "median_width": [100.0, 300.0, np.nan]})
    r = F.pooled_recall(pw)
    assert r["recall"] == pytest.approx(0.75) and r["k"] == 15 and r["n"] == 20 and r["rows"] == 2
    assert (r["lo"], r["hi"]) == pytest.approx(F.binom_ci(15, 20))
    assert r["min"] == 0.5 and r["max"] == 1.0
    assert r["coverage"] == pytest.approx((1.0 * 5 + 0.5 * 10) / 15)
    assert r["median_width"] == pytest.approx(200.0)
    assert F.pooled_recall(pw.iloc[2:]) is None
    assert F.pooled_recall(None) is None


def test_expectation_scale_comes_from_the_landscape():
    land = pd.DataFrame({"count": [0.0, 4.0, 2.0], "exposure": [1e6, 2e6, 4e6]})
    land["rate"] = 100 * land["count"] / (land["exposure"] / 1e6)
    assert F.per_bp(land) == pytest.approx(1e8)
    assert math.isnan(F.per_bp(land.assign(count=0.0, rate=0.0)))


def test_math_signs_in_names_are_text():
    with F.rc_context(F.style()):
        fig = Figure(figsize=(3, 1))
        FigureCanvasAgg(fig)
        t = fig.text(0.1, 0.5, "chr$_$1")
        fig.canvas.draw()
        assert t._preprocess_math(t.get_text()) == ("chr$_$1", False)
    assert F.text_mm("a$_$b", 7) > F.text_mm("a_b", 7)


def test_names_in_other_scripts_use_a_fallback_face():
    if not any(n.startswith("Noto Sans CJK") for n in F.font_list()):
        pytest.skip("no CJK face installed")
    with F.rc_context(F.style()):
        fig = Figure(figsize=(3, 1))
        FigureCanvasAgg(fig)
        fig.text(0.1, 0.5, "染色体3", fontweight="bold")
        fig.text(0.1, 0.2, "染色体3")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fig.canvas.draw()                      # a missing glyph warns


def test_texts_off_page():
    fig = Figure(figsize=(2, 1))
    FigureCanvasAgg(fig)
    fig.text(0.1, 0.5, "inside")
    fig.text(0.9, 0.5, "a long name that runs past the edge")
    assert F.texts_off_page(fig) == ["a long name that runs past the edge"]


def _shelves_linear(sizes, max_shelves, gap_share=F.SHELF_GAP):
    """The shelf search as first written: grow the shelf 2% at a time."""
    total, longest = float(sum(sizes.values())), float(max(sizes.values()))
    n_gaps = gap_share * (len(sizes) - 1)
    limit = total * (1 + gap_share) + longest
    if n_gaps <= 0.5:
        limit = max(limit, 1.03 * total / (1.0 - n_gaps))
    shelf = longest
    while True:
        rows = F._pack(sizes, shelf, gap_share * shelf)
        if len(rows) <= max(1, max_shelves) or shelf >= limit:
            return shelf, len(rows)
        shelf *= 1.02


@pytest.mark.parametrize("seed", range(8))
def test_shelves_find_the_shortest_shelf_as_before(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 60))
    sizes = {f"s{i}": int(v) for i, v in enumerate(rng.lognormal(13, 1.2, n))}
    k = int(rng.integers(1, 6))
    shelf, gap, rows = F.shelves(sizes, k)
    ref, n_rows = _shelves_linear(sizes, k)
    assert shelf == pytest.approx(ref, rel=1e-9) and len(rows) == n_rows


def _gallery_linear(sizes, width_mm, pt=F.FONT_PT):
    """gallery_sequences as first written: add the next longest until a name no longer fits."""
    if len(sizes) <= F.GALLERY_ALL_MAX:
        return dict(sizes)
    names = list(sizes)
    longest = sorted(range(len(names)), key=lambda i: (-sizes[names[i]], i))
    keep = longest[:1]
    for k in range(2, len(names) + 1):
        pick = sorted(longest[:k])
        sub = {names[i]: sizes[names[i]] for i in pick}
        shelf, gap, rows = F.shelves(sub, F.GALLERY_DRAFT_SHELVES)
        room = F._name_room({c: (j, x) for j, r in enumerate(rows) for c, x in r}, shelf)
        if len(rows) > F.GALLERY_DRAFT_SHELVES or any(F.NAME_WIDE * F.text_mm(c, pt) + F.NAME_SPACE_MM
                                                      > room[c] * width_mm / shelf for c in sub):
            break
        keep = pick
    return {names[i]: sizes[names[i]] for i in sorted(keep)}


@pytest.mark.parametrize("seed", range(4))
def test_gallery_sequences_as_before(seed):
    rng = np.random.default_rng(seed)
    sizes = {f"scaffold_{i}": int(v) for i, v in enumerate(np.sort(rng.lognormal(14, 1.5, 120))[::-1])}
    assert list(F.gallery_sequences(sizes, 154.0)) == list(_gallery_linear(sizes, 154.0))


def test_gallery_sequences_of_many_scaffolds_is_fast():
    rng = np.random.default_rng(1)
    sizes = {f"scaffold_{i}": int(v) for i, v in enumerate(rng.lognormal(12, 1.5, 20_000))}
    t = time.perf_counter()
    kept = F.gallery_sequences(sizes, 154.0)
    assert time.perf_counter() - t < 3.0
    assert 1 <= len(kept) < 200


def test_pixel_cover_counts_overlapping_stretches_once():
    cov = F.pixel_cover(np.array([0.0, 4.0]), np.array([6.0, 10.0]), 10.0, 1)
    assert cov[0] == pytest.approx(1.0)
    cov = F.pixel_cover(np.array([0.0, 2.0]), np.array([5.0, 4.0]), 10.0, 1)
    assert cov[0] == pytest.approx(0.5)                     # one stretch inside another: half the pixel


def test_later_state_shows_where_two_cover_a_pixel_alike():
    """Blocks of two states may overlap (an identical block over a divergent middle): the later state in the
    track's colors shows (divergent over identical), so a divergent middle is never painted identical."""
    s = np.array([0, 400, 0])
    e = np.array([1000, 600, 300])
    c = np.array([0, 1, 0])
    pick = F.paint_codes((s, e, c), 2, 0.0, 100.0, 10)
    assert pick.tolist() == [0, 0, 0, 0, 1, 1, 0, 0, 0, 0]
    pick = F.paint_codes((np.array([0]), np.array([500]), np.array([1])), 2, 0.0, 100.0, 10)
    assert pick.tolist() == [1] * 5 + [2] * 5                  # 2: not callable


def test_numbers_in_skips_digits_of_names():
    text = "Crossovers of F2 and C11 plants on chr1 and Pa4B: 3,288 crossovers, 0.5% within 1.2 kb"
    assert F.numbers_in(text) == ["3,288", "0.5", "1.2"]
    assert F.numbers_in("lines 001 and 2.10 vs ref: 12 crossovers", names=["001", "2.10"]) == ["12"]
    assert F.numbers_in("染色体3 has 7") == ["7"]


def test_empty_text_has_no_width():
    assert F.text_mm("", F.FONT_PT) == 0.0 and F.text_mm("  ", F.FONT_PT) == 0.0


def test_sig_keeps_its_digits_when_rounding_reaches_the_next_power_of_ten():
    assert F.sig(0.000999001, 2) == "0.0010"
    assert F.sig(9.99, 2) == "10"
    assert F.sig(0.002, 2) == "0.0020" and F.sig(0.00449, 2) == "0.0045" and F.sig(2.198, 2) == "2.2"


def test_poisson_ci_is_the_exact_garwood_interval():
    lo, hi = F.poisson_ci(0)
    assert lo == 0.0 and hi == pytest.approx(3.689, abs=1e-3)
    lo, hi = F.poisson_ci(10)
    assert lo == pytest.approx(4.795, abs=1e-3) and hi == pytest.approx(18.390, abs=1e-3)


def test_inner_locator_places_the_inner_ticks():
    assert list(F.inner_locator(0, 10).tick_values(0, 10)) == list(F.inner_ticks(0, 10))
