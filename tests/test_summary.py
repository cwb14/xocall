import os
import re

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from xocall import model
from xocall.biology import _constants as K
from xocall.biology import hotspots, summary
from xocall.report import pipeline, tables

SIZES = {"c1": 3_000_000, "c2": 2_000_000}


def _make_run(path, design, cross=None, n=200, tracks=("parent1",), extra=None, tools=None, seed=0, n_flag=3,
              notes=None, track_files=False):
    """A finished door run on disk: crossovers.tsv, work/exposure.npz, run.json."""
    rng = np.random.default_rng(seed)
    rows = []
    for c, size in SIZES.items():
        for i in range(n):
            for t in tracks:
                k = 1 if design in ("genomes", "pool") else rng.poisson(size / 2_500_000)
                for p in rng.integers(0, size - 1000, size=k):
                    rows.append((c, p, p + 500, p + 250, 500, design, f"u{i}", t, "a", "b", 5, 5, 8.0, "PASS",
                                 f"x{len(rows)}"))
    xo = pd.DataFrame(rows, columns=model.CROSSOVER_COLUMNS)
    xo.loc[xo.index[:n_flag], "filter"] = "low_support"
    ex = model.Exposure(SIZES)
    for c, size in SIZES.items():
        weight = {"genomes": 1, "pool": 40}.get(design, n * len(tracks))
        ex.add(c, [0], [size], weight)
    os.makedirs(os.path.join(path, "work"), exist_ok=True)
    model.write_crossovers(xo, path)
    ex.save(os.path.join(path, "work", "exposure.npz"))
    if track_files:                                             # per-track exposure, as the family door saves it
        for t in tracks:
            one = model.Exposure(SIZES)
            for c, size in SIZES.items():
                one.add(c, [0], [size], n)
            one.save(os.path.join(path, "work", f"exposure.{t}.npz"))
    meta = model.RunMeta(design=design, cross=cross, n_units=n,
                         meioses_per_unit=None if design == "genomes" else 1.0,
                         rate_unit="crossovers/Mb" if design == "genomes" else "cM/Mb", chrom_sizes=SIZES,
                         tools=tools or {}, extra=extra or {}, notes=list(notes or []))
    model.write_meta(meta, path)
    return str(path)


def _summary(path):
    run = pipeline.compute_run(path)
    summary.write(path, run["meta"], run)
    with open(os.path.join(path, "summary.md")) as fh:
        text = fh.read()
    with open(os.path.join(path, "methods.md")) as fh:
        return text, fh.read(), run


def test_genomes_summary_mentions_next_data(tmp_path):
    d = _make_run(tmp_path / "g", "genomes", n=300)
    text, _, run = _summary(d)
    for part in ("What was found", "What this data could not show", "What more data would add"):
        assert f"## {part}" in text
    assert "map.tsv" in text and "interference" in text
    assert "family" in text and "pooled" in text and "--map" in text
    assert f"{int((run['crossovers']['filter'] == 'PASS').sum()):,}" in text


def test_methods_has_versions_and_counts(tmp_path):
    d = _make_run(tmp_path / "f", "family", cross="bc", tools={"minimap2": "2.31-r1270", "bcftools": "bcftools 1.25"})
    _, methods, run = _summary(d)
    n_pass = int((run["crossovers"]["filter"] == "PASS").sum())
    assert "xocall 0.2.0" in methods
    assert "minimap2 2.31-r1270" in methods and "bcftools 1.25" in methods
    assert f"{n_pass:,}" in methods
    body = methods.strip()
    assert "\n" not in body                                    # one paragraph
    assert ":" not in body and ";" not in body
    assert not re.search(r"\s[-–—]\s", body)          # no dashes used as asides


def test_unnamed_parents_say_what_is_needed(tmp_path):
    d = _make_run(tmp_path / "ab", "family", cross="f1", tracks=("A", "B"))
    text, _, run = _summary(d)
    assert set(run["map"]["track"]) == {"sex-averaged"}
    assert "parent-specific" in text and "relative" in text


@pytest.mark.parametrize("design", ["family", "genomes"])
def test_other_designs_keep_the_poisson_test(tmp_path, monkeypatch, design):
    """Window tests that allow for an uncertain exposure are for pools: a family or genomes run never uses them, has no
    column of them and says nothing of them, so its results are those of the exact Poisson test alone."""
    monkeypatch.setattr(hotspots, "spread_two_sided", lambda *a: pytest.fail("not for this design"))
    d = _make_run(tmp_path / "a", design, n=300)
    _, methods, run = _summary(d)
    land = run["landscape"]
    assert hotspots.RSD not in land.columns and "two-sided exact Poisson test" in methods and "binomial distribution" not in methods
    t = land["expected"].notna() & land["p"].notna()
    assert t.any() and np.allclose(land["p"][t], hotspots.poisson_two_sided(land["count"][t], land["expected"][t]), atol=1e-12)


def test_pool_without_control_says_chimeras(tmp_path):
    d = _make_run(tmp_path / "p", "pool", n=300)
    text, methods, _ = _summary(d)
    assert "chimera" in text and "control" in text
    assert "molecule" in text


def test_pool_with_control_reports_subtraction(tmp_path):
    d = _make_run(tmp_path / "pc", "pool", n=300, extra={"control_fp_per_Mb": 0.5})
    text, methods, run = _summary(d)
    assert "count_raw" in run["landscape"].columns
    assert "subtracted" in text and "subtracted" in methods


def test_map_is_the_direct_count_and_a_lower_bound(tmp_path):
    d = _make_run(tmp_path / "f", "family", cross="bc")
    text, methods, run = _summary(d)
    assert "Haldane" not in text + methods and "Kosambi" not in text + methods
    assert "lower bound" in text and "No mapping function" in methods
    assert list(run["map"].columns) == ["chrom", "start", "end", "track", "crossovers", "meioses",
                                        "observed_bp", "cM", "covered", "basis"]


def test_flagged_grammar_and_methods_words(tmp_path):
    one, _, _ = _summary(_make_run(tmp_path / "one", "family", cross="bc", n_flag=1))
    many, methods, _ = _summary(_make_run(tmp_path / "many", "family", cross="bc", n_flag=3))
    assert "1 more was flagged" in one and "3 more were flagged" in many
    assert "exposure" not in methods


def test_left_out_and_kept_samples_are_named(tmp_path):
    """Every offspring left out by the sample checks is named with its reason and is not among the offspring the
    rates rest on; one kept on request is named too and counts."""
    why = "12 crossovers where the family's rate gives 2.5 at its exposure"
    extra = {"left_out": [{"sample": "u7", "flags": "outlier_count", "reason": why},
                          {"sample": "u9", "flags": "mixed_sample", "reason": "reads off 1/2: a second genome"},
                          {"sample": "u3_dup", "flags": "duplicate", "reason": "the same individual as u3"}],
             "kept_samples": [{"sample": "u5", "flags": "outlier_count,kept", "reason": why},
                              {"sample": "u6", "flags": "none", "reason": ""}]}
    d = _make_run(tmp_path / "f", "family", cross="dh", extra=extra)           # 200 lines besides the duplicate
    text, methods, run = _summary(d)
    found = text.split("## What this data could not show")[0]
    n_pass = int((run["crossovers"]["filter"] == "PASS").sum())
    assert f"{n_pass} crossovers passed all filters in 198 doubled haploid lines" in found
    assert f"Crossovers per meiosis: {n_pass / 198:.3g}." in found
    for line in (f"- u7 was left out of every rate (outlier count): {why}.",
                 "- u9 was left out of every rate (mixed sample): reads off 1/2: a second genome.",
                 "- u3_dup was left out of every rate (duplicate): the same individual as u3.",
                 f"- u5 was counted as asked with --keep-sample, although flagged (outlier count): {why}.",
                 "- u6 was counted as asked with --keep-sample; no check flagged it."):
        assert line in found.splitlines(), line
    assert "in 198 doubled haploid lines" in methods
    # more than three: one line that counts them by reason and names them
    extra = {"left_out": [{"sample": f"u{i}", "flags": "outlier_count" if i else "mixed_sample", "reason": why}
                          for i in range(5)]}
    text, _, _ = _summary(_make_run(tmp_path / "many", "family", cross="gametes", extra=extra))
    assert "was left out of every rate" not in text
    assert ("- 5 offspring were left out of every rate (4 outlier count; 1 mixed sample): u0, u1, u2, u3, u4. "
            "samples.tsv gives the reason for each.") in text.splitlines()


def test_run_notes_of_one_kind_are_counted_after_the_first_two():
    notes = [f"The stretch chr{i}:1,000-2,{i}00 (0.0{i} Mb, {i}0 markers) is not inherited like its chromosome."
             for i in range(1, 6)] + ["Only one parent was given."]
    out = summary._alike(notes)
    assert out == [f"Note from the run: {notes[0]}", f"Note from the run: {notes[1]}",
                   "3 more notes of this kind are in run.json (notes).", "Note from the run: Only one parent was given."]


def test_reasons_read_intact_in_methods(tmp_path):
    d = _make_run(tmp_path / "p", "pool", n=300)
    _, methods, run = _summary(d)
    reason = run["interference"]["reason"].iloc[0]
    assert ":" not in reason and ";" not in reason
    assert reason in methods


def test_run_notes_printed_once(tmp_path):
    note = "no control sample: rates include library chimeras"
    text, _, _ = _summary(_make_run(tmp_path / "p", "pool", n=300, notes=[note]))
    limits = text.split("## What this data could not show")[1].split("## What more data would add")[0]
    assert limits.count("chimera") == 1 and note in limits


def test_a_caution_of_the_run_leads_the_summary(tmp_path):
    caution = "Caution: 9 stretches, 11 Mb together (9.5% of the chromosomes), are not inherited like the sequence"
    other = "the lines keep 3.0% of their decoded sequence heterozygous"
    text, _, _ = _summary(_make_run(tmp_path / "f", "family", cross="f2", notes=[other, caution]))
    found = text.split("## What was found")[1].split("## What this data could not show")[0]
    assert found.lstrip().startswith(f"- {caution}") and text.count(caution) == 1
    assert f"Note from the run: {other}" in text


def test_per_parent_exposure_used_or_equal_split_said(tmp_path):
    split, _, run = _summary(_make_run(tmp_path / "s", "family", cross="f1", tracks=("parent1", "parent2")))
    assert run["track_exposure"] == {} and "split equally" in split
    own, _, run = _summary(_make_run(tmp_path / "o", "family", cross="f1", tracks=("parent1", "parent2"),
                                     track_files=True))
    assert set(run["track_exposure"]) == {"parent1", "parent2"} and "split equally" not in own


def test_genomes_with_assumed_callable_sequence(tmp_path):
    text, _, _ = _summary(_make_run(tmp_path / "g", "genomes", n=300, extra={"callable": "assumed"}))
    assert "identical blocks" in text and "all-sites VCF" in text
    plain, _, _ = _summary(_make_run(tmp_path / "g2", "genomes", n=300))
    assert "identical blocks" not in plain


def test_pool_expected_false_calls_and_diluted_enrichment(tmp_path):
    d = _make_run(tmp_path / "pc", "pool", n=300, extra={"control_fp_per_Mb": 0.5})
    pd.DataFrame({"sample": ["pool1", "ctrl"], "role": ["pool", "control"], "crossover_reads": [600, 4],
                  "expected_false_calls": [12.5, 4.0]}).to_csv(os.path.join(d, "samples.tsv"), sep="\t", index=False)
    bed = os.path.join(d, "genes.bed")
    with open(bed, "w") as fh:
        fh.write("".join(f"c1\t{i * 100_000}\t{i * 100_000 + 10_000}\n" for i in range(30)))
    run = pipeline.compute_run(d, features=[bed])
    summary.write(d, run["meta"], run)
    with open(os.path.join(d, "summary.md")) as fh:
        text = fh.read()
    assert "about 12.5 false calls expected among them" in text
    assert "pulled toward 1" in text


def test_interference_set_beside_the_resolution_null(tmp_path):
    d = _make_run(tmp_path / "f", "family", cross="bc", n=300)
    text, methods, run = _summary(d)
    fit = run["interference"].iloc[0]
    assert fit["interference"] in ("yes", "not shown")
    assert "With no interference, crossovers seen at this run's resolution" in text
    assert "replicates of the run's own chains simulated without interference" in methods


def test_small_features_say_the_fold_is_diluted(tmp_path):
    d = _make_run(tmp_path / "f", "family", cross="bc")
    small, big = os.path.join(d, "tiny.bed"), os.path.join(d, "big.bed")
    with open(small, "w") as fh:
        fh.write("".join(f"c1\t{i * 50_000}\t{i * 50_000 + 100}\n" for i in range(50)))
    with open(big, "w") as fh:
        fh.write("".join(f"c1\t{i * 50_000}\t{i * 50_000 + 20_000}\n" for i in range(50)))
    run = pipeline.compute_run(d, features=[small, big])
    summary.write(d, run["meta"], run)
    with open(os.path.join(d, "summary.md")) as fh:
        text = fh.read()
    with open(os.path.join(d, "methods.md")) as fh:
        methods = fh.read()
    assert "Features of tiny (median 100 bp) are shorter than the crossover intervals" in text
    assert "big (median" not in text and "at least as strong" in text
    assert "Features of tiny (median 100 bp) were shorter than the median crossover interval" in methods
    assert ":" not in methods and ";" not in methods


def test_nocall_cited_only_when_written(tmp_path):
    d = _make_run(tmp_path / "f", "family", cross="bc")
    ex = model.Exposure(SIZES)
    ex.add("c1", [0], [2_000_000], 200)                             # part of each chromosome unseen
    ex.add("c2", [0], [SIZES["c2"]], 200)
    ex.save(os.path.join(d, "work", "exposure.npz"))
    without, _, _ = _summary(d)
    assert "could not show a crossover at all" in without and "nocall.bed" not in without
    model.write_nocall(ex, d, "no markers")
    with_file, _, _ = _summary(d)
    assert "nocall.bed" in with_file


def test_pool_overall_rate_is_the_posterior_sum(tmp_path):
    d = _make_run(tmp_path / "p", "pool", n=300)
    xo = tables.read_table(os.path.join(d, "crossovers.tsv"))
    model.write_crossovers(xo.assign(posterior=0.99), d)
    pd.DataFrame({"sample": ["pool1", "pool2", "ctrl"], "role": ["pool", "pool", "control"],
                  "informative_span_bp": [3e8, 1e8, 1e8], "crossovers_per_mb": [0.02, 0.06, 0.001]}).to_csv(
        os.path.join(d, "samples.tsv"), sep="\t", index=False)
    text, _, _ = _summary(d)
    assert "Recombination rate: 3 cM/Mb overall" in text                    # 100 x (0.02 x 3 + 0.06 x 1) / 4
    assert "the pool door's rate" in text and "confidently called" in text
    pipeline.build(d)
    with open(os.path.join(d, "landscape.tsv")) as fh:
        head = [fh.readline(), fh.readline()]
    assert head[0].startswith("# intervals are 0-based") and "confidently called" in head[1]
    assert pipeline.load_run(d)["landscape"].columns[0] == "chrom"


@pytest.mark.parametrize("control,clean", [(None, False), (0.0, True)])
def test_missing_and_clean_control_told_apart(tmp_path, control, clean):
    extra = {} if control is None else {"control_fp_per_Mb": control}
    text, methods, _ = _summary(_make_run(tmp_path / "p", "pool", n=300, extra=extra))
    assert ("showed no false crossover reads" in text) is clean
    assert ("showed no false crossover reads" in methods) is clean
    assert ("no control library was given" in text) is not clean
    assert ("A control library from somatic tissue" in text) is not clean


def _null_row(mid, lo, hi, call):
    return {"nu_no_interference": mid, "nu_no_interference_lo": lo, "nu_no_interference_hi": hi,
            "median_interval_cM": 4.0, "interference": call}


def test_null_sentence_explains_only_a_real_shift():
    near = summary._null_text(_null_row(1.02, 0.96, 1.09, "not shown"))
    assert "invisible" not in near and "does not show interference" in near
    far = summary._null_text(_null_row(1.62, 1.55, 1.70, "yes"))
    assert "two crossovers in one gap between markers are invisible" in far and "shows interference" in far
    for mid, lo, hi in ((1.22, 1.09, 1.33), (1.21, 1.11, 1.31)):         # 1 lies below both ranges: same wording
        assert "invisible" in summary._null_text(_null_row(mid, lo, hi, "not shown"))


def test_sparse_markers_make_no_interference_call():
    text = summary._null_text(_null_row(2.3, 2.2, 2.4, "not estimated"))
    assert "too sparse to separate interference from resolution" in text
    assert "shows interference" not in text and "does not show" not in text


def test_median_interval_printed_as_it_is_compared():
    # 10.06 cM is above the 10-cM limit at 0.1 cM, so the sentence must not read "10 cM ... up to 10 cM"
    row = dict(_null_row(1.63, 1.55, 1.70, "not estimated"), median_interval_cM=10.06)
    text = summary._null_text(row)
    assert "(median interval 10.1 cM)" in text and "up to a median interval of 10 cM" in text
    assert "(median interval 4.0 cM)" in summary._null_text(_null_row(1.2, 1.1, 1.3, "yes"))


def test_denser_markers_asked_for_once(tmp_path):
    d = _make_run(tmp_path / "f", "family", cross="f1", tracks=("parent1", "parent2"), n=300)
    run = pipeline.compute_run(d)
    inter = run["interference"]
    fit = inter["kind"] == "fit"
    assert list(inter.loc[fit, "track"]) == ["parent1", "parent2"] and set(inter.loc[fit, "method"]) == {"gamma"}
    inter.loc[fit, "interference"] = "not estimated"            # as when the markers of both parents are too sparse
    inter.loc[fit, "median_interval_cM"] = 12.34
    summary.write(d, run["meta"], run)
    with open(os.path.join(d, "summary.md")) as fh:
        text = fh.read()
    assert text.count("Denser markers") == 1
    assert "No interference call for parent1" in text and "No interference call for parent2" in text
    assert text.count("(12.3 cM) is wider than 10 cM") == 2


def test_skipped_genomes_pair_listed_once(tmp_path):
    d = _make_run(tmp_path / "g", "genomes", n=300, notes=["pair h1|h2 not called: window SNV rates not bimodal"])
    pd.DataFrame({"pair": ["h1|h2", "h1|h3"], "x": ["h1", "h1"], "y": ["h2", "h3"], "type": ["all", "all"],
                  "called": [False, True], "reason": ["window SNV rates not bimodal", ""]}).to_csv(
        os.path.join(d, "pairs.tsv"), sep="\t", index=False)
    text, _, _ = _summary(d)
    assert text.count("h1|h2") == 1 and "Pair h1|h2 was not called" in text


def test_planted_recall_weighted_by_detectable_joins(tmp_path):
    """The planted recall in the summary is the mean over chromosomes weighted by the detectable joins
    (n_detectable), not by all planted ones: a chromosome where few joins could be scored counts little."""
    d = _make_run(tmp_path / "pw", "family", cross="bc")
    pd.DataFrame({"chrom": ["c1", "c2"], "n_planted": [200, 200], "n_detectable": [10.0, 100.0],
                  "recall": [0.5, 1.0], "recall_lo": [0.2, 0.96], "recall_hi": [0.8, 1.0],
                  "median_width": [500.0, 500.0], "real_median_width": [500.0, 500.0],
                  "false_hit": [0.0, 0.0]}).to_csv(os.path.join(d, "power.tsv"), sep="\t", index=False)
    text, _, _ = _summary(d)
    assert "were found 95% of the time" in text            # (0.5 x 10 + 1.0 x 100) / 110; by n_planted 75%
    lo, hi = _exact(105, 110)                               # found over detectable, pooled
    assert f"(95% interval {100 * lo:.0f}% to {100 * hi:.0f}%; only 1 of 2 sequences had the" in text


def _exact(k, n):
    return (stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0,
            stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)


def _pool_power(d, rows, overall=None, new=True):
    """power.tsv as the pool door writes it: one row per sequence (chrom, n_planted, n_detectable, found); in the
    current format with recall_lo and recall_hi, and a last row 'all' over every sequence (overall: its recall,
    lo and hi, or None to compute them as the door does)."""
    out = []
    for chrom, planted, det, found in rows:
        lo, hi = _exact(found, det) if det else (np.nan, np.nan)
        out.append(dict(chrom=chrom, n_planted=planted, n_detectable=det, recall=found / det if det else np.nan,
                        recall_lo=lo, recall_hi=hi, median_width=1500.0, false_hit=0.0))
    if new:
        planted, det, found = (sum(r[i] for r in rows) for i in (1, 2, 3))
        rec, lo, hi = overall or (found / det, *_exact(found, det))
        out.append(dict(chrom="all", n_planted=planted, n_detectable=det, recall=rec, recall_lo=lo,
                        recall_hi=hi, median_width=1500.0, false_hit=0.0))
    df = pd.DataFrame(out)
    if not new:
        df = df.drop(columns=["recall_lo", "recall_hi"])
    df.to_csv(os.path.join(d, "power.tsv"), sep="\t", index=False, na_rep="NA", float_format="%.6g")


def _recall_sentence(text):
    return next(x for x in text.splitlines() if "Planted crossovers" in x)


def test_pool_recall_from_its_overall_row_and_by_chromosome_over_rows_with_enough_plantings(tmp_path):
    """Many small sequences with one detectable planting each give recalls of 0% or 100% by chance: the summary
    gives the recall of the door's last row 'all' with its interval, and a range only over sequences with at
    least K.RECALL_ROW_MIN detectable plantings."""
    d = _make_run(tmp_path / "p", "pool", n=300)
    small = [(f"s{i}", 2, 1, i % 2) for i in range(30)]
    _pool_power(d, [("c1", 200, 100, 80), ("c2", 200, 104, 70)] + small, overall=(0.7, 0.61, 0.79))
    text, _, run = _summary(d)
    line = _recall_sentence(text)
    assert ("found 70% of the time (95% interval 61% to 79%; by chromosome 67% to 80% over the 2 of 32 "
            f"sequences with at least {K.RECALL_ROW_MIN} detectable plantings)") in line
    assert "0% to" not in line and "to 100%" not in line
    assert run["power"]["chrom"].tolist() == ["c1", "c2"] + [s[0] for s in small]
    assert run["power_all"]["n_detectable"] == 234 and run["power_all"]["recall_lo"] == pytest.approx(0.61)


def test_pool_recall_when_no_sequence_has_enough_plantings(tmp_path):
    d = _make_run(tmp_path / "p", "pool", n=300)
    _pool_power(d, [(f"s{i}", 4, 2, 2 * (i % 3 > 0)) for i in range(300)])          # 400 of 600 found
    line = _recall_sentence(_summary(d)[0])
    lo, hi = _exact(400, 600)
    assert (f"found 67% of the time (95% interval {100 * lo:.0f}% to {100 * hi:.0f}%; no sequence had the "
            f"{K.RECALL_ROW_MIN} detectable plantings a recall of its own needs)") in line


def test_sequence_named_all_is_a_sequence(tmp_path):
    """A sequence may itself be called 'all': only the last row is the door's overall row, and only in the format
    that has it (recall_lo, recall_hi), even when the last sequence's counts happen to equal the others' sums."""
    d = _make_run(tmp_path / "new", "pool", n=300)
    _pool_power(d, [("c1", 200, 100, 80), ("all", 200, 100, 60), ("c3", 200, 100, 90)])
    text, _, run = _summary(d)
    assert "found 77% of the time" in text and "by chromosome 60% to 90%)" in text
    assert run["power"]["chrom"].tolist() == ["c1", "all", "c3"] and run["power_all"]["n_detectable"] == 300
    old = _make_run(tmp_path / "old", "pool", n=300)
    _pool_power(old, [("c1", 200, 100, 80), ("all", 200, 100, 60)], new=False)
    text, _, run = _summary(old)
    assert "found 70% of the time" in text and "by chromosome 60% to 80%)" in text
    assert run["power"]["chrom"].tolist() == ["c1", "all"] and run["power_all"] is None


def test_recall_of_one_sequence_has_no_range(tmp_path):
    """An older pool run (no overall row, no recall_lo) on one chromosome: the recall with its exact interval,
    and no range by chromosome (a range of one is no range)."""
    d = _make_run(tmp_path / "p", "pool", n=300)
    _pool_power(d, [("c4", 200, 105, 52)], new=False)
    line = _recall_sentence(_summary(d)[0])
    assert "found 50% of the time (95% interval 40% to 59%)." in line and "by chromosome" not in line


def test_missed_crossovers_named_where_each_door_can_see_them(tmp_path):
    """The planted recall speaks of the crossovers a run could show, which differ by door; no sentence turns it into
    the share missed of all real crossovers."""
    # pool: only inside the informative span, which the rates divide by
    d = _make_run(tmp_path / "p", "pool", n=300)
    model.write_crossovers(model.read_crossovers(d).assign(posterior=0.99), d)
    pd.DataFrame({"sample": ["a", "b", "ctrl"], "role": ["pool", "pool", "control"], "crossover_reads": [200, 139, 50],
                  "expected_crossovers": [240.0, 148.5, 50.0], "informative_span_bp": [3e8, 1e8, 1e8],
                  "crossovers_per_mb": [0.8, 1.485, 0.5]}).to_csv(os.path.join(d, "samples.tsv"), sep="\t", index=False)
    _pool_power(d, [("c1", 200, 100, 85)])
    text, methods, _ = _summary(d)
    line = _recall_sentence(text)
    assert "more than 2 kb inside a read's outermost markers" in line
    assert "so the rates need no correction for crossovers nearer the read ends" in line
    # one share for what was not called (the run's own, 339 of 388.5), not a second one from the planted recall
    assert "called hold 87% of the crossovers that the overall rate sums, and the others count in that rate" in line
    assert "15%" not in text and "likely missed" not in text
    assert "recombinant molecules)" not in text and "not all recombinant molecules of the sample" in text
    # the landscape and the map count called reads only: 339 of 388.5 expected
    rate, gmap = (next(x for x in text.splitlines() if x.startswith(w)) for w in ("- Recombination", "- Genetic map"))
    assert "(87% of the crossovers that the overall rate sums), so they run lower" in rate
    assert ("counts called reads only, 87% of the crossovers that the overall rate sums, so it is about 13% shorter "
            "than the overall rate gives.") in gmap
    for part in ("more than 2 kb inside its outermost markers", "85% were found (95% interval",
                 "The called reads hold 87% of"):
        assert part in methods
    assert ":" not in methods and ";" not in methods
    # family: where the offspring could show one, with the unseen sequence on top
    f = _make_run(tmp_path / "f", "family", cross="bc")
    pd.DataFrame({"chrom": ["c1"], "n_planted": [200], "n_detectable": [100.0], "recall": [0.9]}).to_csv(
        os.path.join(f, "power.tsv"), sep="\t", index=False)
    line = _recall_sentence(_summary(f)[0])
    assert "could show one, so about 10% (up to 18%) of the crossovers there are likely missed" in line
    assert re.search(r"only the [\d,]+ that passed all filters; the 3 flagged ones \(above\) are not in them", line)
    assert "come on top" not in line
    ex = model.Exposure(SIZES)
    ex.add("c1", [0], [2_000_000], 200)
    ex.save(os.path.join(f, "work", "exposure.npz"))
    assert "could not show one (above) come on top" in _recall_sentence(_summary(f)[0])
    # genomes: away from other crossovers, and anywhere
    g = _make_run(tmp_path / "g", "genomes", extra={"min_block": 10_000})
    pd.DataFrame({"pair": ["x|y"] * 2, "chrom": ["c1", "c2"], "n_planted": [200, 200], "n_detectable": [100, 100],
                  "recall": [0.9, 1.0], "n_detectable_any": [100, 300], "recall_any": [0.6, 0.8]}).to_csv(
        os.path.join(g, "power.tsv"), sep="\t", index=False)
    line = _recall_sentence(_summary(g)[0])
    assert "at least the minimum block (10 kb) on each side were found 95% of the time" in line
    assert "), and 75% (" in line and ") when planted anywhere in the callable sequence. So about 25% of the" in line
    assert "100% of the planted crossovers joined such stretches" in line                  # (100 + 300) of 2 x 200


def test_short_tracts_by_kind(tmp_path):
    """Stretches that could be two close crossovers are not called gene conversion: they are counted apart, with the
    length they would add to the map when run.json gives it (its count is used then)."""
    def texts(name, kinds, extra=None):
        d = _make_run(tmp_path / name, "family", cross="bc", extra=extra)
        tracts = pd.DataFrame({"chrom": ["c1"] * 5, "start": range(5), "kind": ["short"] * 3 + ["undecided"] * 2})
        if kinds == "undecided":
            tracts = tracts[tracts["kind"] == kinds]
        (tracts if kinds else tracts.drop(columns="kind")).to_csv(os.path.join(d, "short_tracts.tsv"), sep="\t",
                                                                  index=False)
        return _summary(d)[:2]

    stretches = "2 stretches backed by a single gene or tag were set aside: they may be two close crossovers"
    text, methods = texts("kind", True)
    assert "3 short tracts (gene conversion or error candidates) were set aside" in text
    assert stretches in text and "cM longer" not in text
    assert "or an artifact, were set aside." in methods and "counting every one" not in methods
    text, methods = texts("keys", True, {"undecided_stretches": 2, "undecided_map_cm": 10.5})
    assert stretches in text and "If all were crossovers, the map would be up to 10.5 cM longer." in text
    assert "would lengthen the map by up to 10.5 cM." in methods and ":" not in methods and ";" not in methods
    text, _ = texts("none", True, {"undecided_stretches": 0, "undecided_map_cm": 0.0})
    assert "single gene or tag" not in text
    text, methods = texts("one", True, {"undecided_stretches": 1, "undecided_map_cm": 3.2})
    assert "1 stretch backed by a single gene or tag was set aside: it may be" in text
    assert "If it were two crossovers, the map would be up to 3.2 cM longer." in text
    assert "counting it as two crossovers would lengthen the map by up to 3.2 cM." in methods
    text, methods = texts("zero", True, {"undecided_stretches": 3, "undecided_map_cm": 0.0})
    assert "3 stretches backed" in text and "cM longer" not in text and "counting every one" not in methods
    text, _ = texts("only", "undecided")
    assert "2 stretches backed" in text and "0 short tract" not in text and "(gene conversion or" not in text
    text, methods = texts("old", False)
    assert "5 short tracts (gene conversion or error candidates) were set aside" in text
    assert "single gene or tag" not in text + methods


def test_close_pairs_said_only_when_flagged(tmp_path):
    """Crossovers flagged close_pair are explained; pairs seen that the rule leaves alone are not mentioned."""
    numbers = {"crossovers": 18, "pairs": 9, "expected_crossovers": 0.612, "flagged": True}
    text = _summary(_make_run(tmp_path / "a", "family", cross="dh", extra={"close_pairs": numbers}))[0]
    assert ("18 crossovers lie less than 100 kb from another one in the same offspring, where about 0.61 are "
            "expected by chance. Such pairs are usually a gene whose reads all show the other parent, so they are "
            "flagged close_pair and not counted.") in " ".join(text.split())
    text = _summary(_make_run(tmp_path / "b", "family", cross="dh",
                              extra={"close_pairs": dict(numbers, crossovers=2, pairs=1, flagged=False)}))[0]
    assert "from another one in the same offspring" not in " ".join(text.split())


def test_assumed_callable_sequence_said_once(tmp_path):
    """A VCF of variants only: the genomes door sets extra['callable'] = 'assumed' and leaves a note saying so;
    summary.md warns once, in its own words, and does not repeat the door's note."""
    note = ("callable bases were assumed, not measured (a VCF of variant sites only): every base outside the mask "
            "counts as callable")
    text, _, _ = _summary(_make_run(tmp_path / "g", "genomes", n=300, extra={"callable": "assumed"}, notes=[note]))
    limits = text.split("## What this data could not show")[1].split("## What more data would add")[0]
    assert limits.count("assumed") == 1 and "all-sites VCF" in limits


@pytest.mark.parametrize("field", [True, False])
def test_assumed_callable_note_found_by_the_field_not_its_wording(tmp_path, field):
    """The door's note is told apart by run.json's field (extra['callable'] = 'assumed'), whatever its wording:
    with the field, a reworded note is not repeated; without it, the note is the only warning and stays. Other
    notes about callable sequence stay."""
    reworded = "Assumed callable: no all-sites VCF was given, so callable sequence is everything outside the mask"
    other = "callable sequence of pair a|b is 2.4 Mb"
    run = _make_run(tmp_path / "g", "genomes", n=300, extra={"callable": "assumed"} if field else {},
                    notes=[reworded, other])
    text, _, _ = _summary(run)
    assert text.count("Assumed callable: no all-sites") == (0 if field else 1)
    assert text.count("Callable sequence was assumed") == (1 if field else 0)
    assert f"Note from the run: {other}" in text


def _features_summary(tmp_path, rows):
    d = _make_run(tmp_path / "f", "family", cross="bc")
    run = pipeline.compute_run(d)
    run["features"] = pd.DataFrame(rows, columns=["class", "observed_share", "null_share", "fold", "lo", "hi", "p",
                                                  "n_crossovers", "median_feature_bp", "median_interval_bp",
                                                  "file"])
    summary.write(d, run["meta"], run)
    with open(os.path.join(d, "summary.md")) as fh:
        return fh.read()


CDS = ["CDS", 0.24, 0.2, 1.2, 0.9, 1.6, 0.2, 200, 150.0, 750.0, "g.gff3"]           # short, not significant
EXON = ["exon", 0.4, 0.2, 2.0, 1.5, 2.6, 1e-5, 200, 300.0, 750.0, "g.gff3"]        # short, significant
GENE = ["gene", 0.42, 0.4, 1.05, 0.9, 1.2, 0.5, 200, 3000.0, 750.0, "g.gff3"]     # long, not significant
NO_NULL = ["UTR", 0.0, 0.0, np.nan, np.nan, np.nan, np.nan, 200, 100.0, 750.0, "g.gff3"]


def test_not_significant_short_features_told_they_may_still_be_enriched(tmp_path):
    """Features shorter than the crossover intervals: the test has little power, so summary.md says, next to the
    feature lines and only for such classes whose interval holds 1, that not significant is not evidence of no
    enrichment."""
    text = _features_summary(tmp_path, [CDS, EXON, GENE, NO_NULL])
    warn = ("For CDS, not significant does not mean not enriched: these features are shorter than the crossover "
            "intervals (below). Read the fold and its interval.")
    assert text.count("not significant does not mean") == 1 and warn in text
    lines = text.splitlines()
    at = next(i for i, x in enumerate(lines) if "not significant does not mean" in x)
    assert lines[at - 1].startswith("- Features, gene:")                 # right after the feature lines


def test_no_warning_when_every_short_class_is_significant(tmp_path):
    assert "not significant does not mean" not in _features_summary(tmp_path, [EXON, GENE, NO_NULL])


def test_skipped_pair_in_the_doors_words_listed_once(tmp_path):
    """The genomes door notes 'pair X not called: <reason>' and writes the same reason to pairs.tsv, whose
    reason ends with the pair's callable size: the pair is listed once."""
    reason = ("no mosaic of identical and divergent stretches found: one class of SNV rate fits as well as two "
              "(LOD -3.2 for two, LOD 3 needed) (pair L1|L2: 2.40 Mb callable)")
    d = _make_run(tmp_path / "g", "genomes", n=300, notes=[f"pair L1|L2 not called: {reason}"])
    pd.DataFrame({"pair": ["L1|ref", "L1|L2"], "x": ["L1", "L1"], "y": ["ref", "L2"], "type": ["a", "b"],
                  "called": [True, False], "reason": ["", reason]}).to_csv(os.path.join(d, "pairs.tsv"), sep="\t",
                                                                              index=False)
    text, _, _ = _summary(d)
    assert text.count("not called") == 1 and "Pair L1|L2 was not called" in text


def test_p_value_beyond_double_precision_is_not_printed_as_zero(tmp_path):
    d = _make_run(tmp_path / "f", "family", cross="bc")
    run = pipeline.compute_run(d)
    run["features"] = pd.DataFrame({"class": ["genes"], "observed_share": [0.5], "null_share": [0.1], "fold": [5.0],
                                    "lo": [4.5], "hi": [5.5], "p": [0.0], "n_crossovers": [5000],
                                    "median_feature_bp": [3000.0], "median_interval_bp": [500.0], "file": ["g.bed"]})
    summary.write(d, run["meta"], run)
    with open(os.path.join(d, "summary.md")) as fh:
        text = fh.read()
    assert "p < 1e-300" in text and "p = 0)" not in text


def _genomes_power(d):
    """power.tsv as the genomes door writes it now: rows per pair and sequence (scope sequence), one per pair for
    its other sequences (chrom other), and the run's row last (pair and chrom all, scope run) whose recall and
    recall_any are weighted by span, with an interval."""
    rows = [("x|y", "c1", 400, 200, 0.90, 400, 220, 0.80, "sequence"),
            ("x|y", "c2", 300, 100, 0.70, 300, 130, 0.60, "sequence"),
            ("x|y", "other", 300, 150, 0.50, 300, 160, 0.30, "other sequences")]
    df = pd.DataFrame(rows, columns=["pair", "chrom", "n_planted", "n_detectable", "recall", "n_planted_any",
                                     "n_detectable_any", "recall_any", "scope"])
    df["recall_lo"], df["recall_hi"] = df["recall"] - 0.05, df["recall"] + 0.05
    df["recall_any_lo"], df["recall_any_hi"] = df["recall_any"] - 0.05, df["recall_any"] + 0.05
    run = dict(pair="all", chrom="all", n_planted=1000, n_detectable=450, recall=0.83, recall_lo=0.81,
               recall_hi=0.86, n_planted_any=1000, n_detectable_any=510, recall_any=0.71, recall_any_lo=0.68,
               recall_any_hi=0.74, scope="run")
    pd.concat([df, pd.DataFrame([run])]).to_csv(os.path.join(d, "power.tsv"), sep="\t", index=False)


def test_genomes_recall_from_the_run_row_and_joined_share_from_plantings_anywhere(tmp_path):
    """The genomes door's run row gives the recall and the recall anywhere (span-weighted, with their intervals);
    the range by chromosome leaves out the other sequences pooled; the share that joined two kinds of stretch is
    the detectable plantings anywhere over all plantings anywhere, rows of the run left out."""
    g = _make_run(tmp_path / "g", "genomes", extra={"min_block": 10_000})
    _genomes_power(g)
    text, _, run = _summary(g)
    line = _recall_sentence(text)
    assert "were found 83% of the time (95% interval 81% to 86%; by pair and chromosome 70% to 90%)" in line
    assert "), and 71% (68% to 74%) when planted anywhere in the callable sequence" in line
    assert "51% of the planted crossovers joined such stretches" in line                     # 510 of 1,000
    assert run["power"]["n_planted_any"].dtype.kind in "if"
    assert run["power_all"]["recall_any"] == pytest.approx(0.71)


def test_methods_give_how_the_switch_intervals_were_set(tmp_path):
    say = "Switch intervals were the support intervals of each switch at a LOD drop chosen on half of the plantings."
    g = _make_run(tmp_path / "g", "genomes", extra={"min_block": 10_000, "methods_intervals": say})
    _, methods, _ = _summary(g)
    assert say in methods


def test_rate_from_the_called_reads(tmp_path):
    """Runs whose samples.tsv gives the chance of a call (power): the rate and its interval are run.json's, the span is the
    informative span and not the exposure (span x power), and nothing is said to run below the overall rate."""
    d = _make_run(tmp_path / "p", "pool", n=300)
    model.write_crossovers(model.read_crossovers(d).assign(posterior=0.99), d)
    pd.DataFrame({"sample": ["a"], "role": ["pool"], "crossover_reads": [300], "expected_crossovers": [340.0],
                  "informative_span_bp": [5e8], "crossovers_per_mb": [0.8], "power": [0.75]}).to_csv(
        os.path.join(d, "samples.tsv"), sep="\t", index=False)
    meta = model.read_meta(d)
    meta.extra.update(cm_per_mb=80.0, cm_per_mb_lower=71.2, cm_per_mb_upper=89.6, informative_span_bp=500_000_000)
    model.write_meta(meta, d)
    _pool_power(d, [("c1", 200, 100, 75)])
    text, methods, _ = _summary(d)
    assert "over 500 Mb of informative read span" in text
    assert "- Recombination rate: 80 cM/Mb overall (95% interval 71.2 to 89.6), from the called reads" in text
    assert "corrected for the crossovers in that span that were not called" in _recall_sentence(text)
    assert "corrected for the crossovers in the informative span that were not called" in text
    for no in ("overall rate sums", "run lower", "shorter than the overall rate", "probability of carrying"):
        assert no not in text and no not in methods
    assert "and the chance that a crossover there is called" in methods


def test_window_rates_run_lower_only_when_reads_are_missing(tmp_path):
    """Window rates count the called reads only: they are said to run lower only when the called reads hold
    visibly less than the overall rate sums (not at 100%)."""
    d = _make_run(tmp_path / "p", "pool", n=300)
    model.write_crossovers(model.read_crossovers(d).assign(posterior=0.99), d)
    pd.DataFrame({"sample": ["a", "ctrl"], "role": ["pool", "control"], "crossover_reads": [99, 0],
                  "expected_crossovers": [99.02, 0.0], "informative_span_bp": [3e8, 1e8],
                  "crossovers_per_mb": [0.33, 0.0]}).to_csv(os.path.join(d, "samples.tsv"), sep="\t", index=False)
    text, _, _ = _summary(d)
    rate = next(x for x in text.splitlines() if x.startswith("- Recombination"))
    assert "(100% of the crossovers that the overall rate sums)" in rate and "run lower" not in rate


def test_example_round_wording(tmp_path):
    """What read badly in the example runs: a range of one value, the false-call count read as a share, the 100%
    share said three times, a map 'shorter' by nothing, and the complex reads of the control counted as the pool's."""
    d = _make_run(tmp_path / "p", "pool", n=300)
    model.write_crossovers(model.read_crossovers(d).assign(posterior=0.99), d)
    pd.DataFrame({"sample": ["a", "ctrl"], "role": ["pool", "control"], "crossover_reads": [99, 0],
                  "expected_crossovers": [99.02, 0.0], "expected_false_calls": [0.0116, 0.0],
                  "informative_span_bp": [3e8, 1e8],
                  "crossovers_per_mb": [0.33, 0.0]}).to_csv(os.path.join(d, "samples.tsv"), sep="\t", index=False)
    with open(os.path.join(d, "complex_reads.tsv"), "w") as fh:
        fh.write("sample\tread\tchrom\tstart\tend\treason\tn_loci\n")
        for i in range(11):
            fh.write(f"a\tr{i}\tc1\t10\t20\tsupplementary\t0\n")
        fh.write("ctrl\tq1\tc1\t10\t20\tsupplementary\t0\n")
    text, methods, _ = _summary(d)
    assert "about 0.0116 false calls expected among them" in text and "of them expected" not in text
    assert text.count("100% of the crossovers") == 1 and "shorter than the overall rate" not in text
    assert "lie below the overall rate" not in methods and "which hold 100% of the crossovers" in methods
    assert "Reads set aside (details/complex_reads.tsv): 11 aligned in two places (chimeric molecules), and 1 of the " \
           "control." in text
    assert summary._fold_range(pd.Series([1.91, 1.86])) == "at 1.9 times their chromosome's average"
    assert summary._fold_range(pd.Series([1.91])) == "at 1.9 times its chromosome's average"
    assert summary._fold_range(pd.Series([1.6, 2.2])) == "at 1.6 to 2.2 times their chromosome's average"


def test_genomes_recall_range_names_its_rows(tmp_path):
    """A genomes power.tsv has a row per pair and chromosome, and the range says so."""
    d = _make_run(tmp_path / "g", "genomes", n=300)
    pd.DataFrame({"pair": ["A|B", "A|B", "A|C"], "chrom": ["c1", "c2", "c1"], "n_planted": [400, 400, 400],
                  "n_detectable": [300, 300, 300], "recall": [0.6, 0.9, 0.8], "recall_lo": [0.5, 0.85, 0.75],
                  "recall_hi": [0.65, 0.93, 0.85]}).to_csv(os.path.join(d, "power.tsv"), sep="\t", index=False)
    text, _, _ = _summary(d)
    assert "by pair and chromosome 60% to 90%" in text


def test_genomes_relative_map_said_once(tmp_path):
    """No map.tsv for a genomes run: the reason, and the relative map in its place, said once."""
    d = _make_run(tmp_path / "g", "genomes", n=300)
    text, _, _ = _summary(d)
    assert text.count("historical_map.tsv") == 1 and "No map.tsv" in text
