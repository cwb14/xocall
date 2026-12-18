import numpy as np
import pandas as pd
import pytest
from scipy import stats

from xocall import model
from xocall.biology import hotspots, landscape

W = 100_000


def _meta():
    return model.RunMeta(design="family", cross="bc", n_units=100, meioses_per_unit=1.0, rate_unit="cM/Mb",
                         chrom_sizes={})


def _xo_from_counts(chrom, counts, rng):
    """Point-like crossovers (width 10), counts[i] of them uniformly inside window i."""
    starts = np.concatenate([rng.integers(i * W, (i + 1) * W - 10, size=k) for i, k in enumerate(counts)])
    n = starts.size
    return pd.DataFrame({"chrom": chrom, "start": starts, "end": starts + 10, "mid": starts + 5, "width": 10,
                         "design": "family", "unit": [f"u{i % 100}" for i in range(n)], "track": "parent1",
                         "left_state": "a", "right_state": "b", "support_left": 5, "support_right": 5,
                         "lod": 10.0, "filter": "PASS", "event_id": [f"x{i}" for i in range(n)]})


def _land(counts, exposure_weights=None, seed=3):
    rng = np.random.default_rng(seed)
    size = len(counts) * W
    ex = model.Exposure({"c": size})
    w = exposure_weights if exposure_weights is not None else [100] * len(counts)
    for i, wt in enumerate(w):
        ex.add("c", [i * W], [(i + 1) * W], wt)
    return landscape.compute(_xo_from_counts("c", counts, rng), ex, _meta(), window=W)


def test_planted_hot_and_cold_found():
    counts = np.full(50, 20)                    # uniform rate: 20 per window
    counts[10] = 100                            # 5x window
    counts[30] = 0                              # empty window at expected 20
    hot, cold, info = hotspots.call(_land(counts))
    assert list(hot.columns) == ["chrom", "start", "end", "observed", "expected", "fold", "p", "q", "n_windows"]
    assert len(hot) == 1 and hot["start"].iloc[0] == 10 * W and hot["end"].iloc[0] == 11 * W
    assert hot["fold"].iloc[0] > 3 and hot["q"].iloc[0] < 0.05
    assert len(cold) == 1 and cold["start"].iloc[0] == 30 * W
    assert cold["observed"].iloc[0] == 0 and cold["fold"].iloc[0] == 0
    assert info["n_tested"] == 50
    assert 1 < info["min_detectable_fold"] < 5
    assert info["cold_detectable"]


def test_planted_found_in_poisson_noise_and_calibrated():
    rng = np.random.default_rng(11)
    counts = rng.poisson(20, size=50)
    counts[10], counts[30] = rng.poisson(100), 0
    hot, cold, _ = hotspots.call(_land(counts))
    assert 10 * W in hot["start"].tolist() and 30 * W in cold["start"].tolist()
    # global null (uniform rate, Poisson noise): BH at 5% gives any call in at most ~5% of landscapes
    any_call = 0
    for seed in range(40):
        h, c, _ = hotspots.call(_land(np.random.default_rng(100 + seed).poisson(20, size=50), seed=seed))
        any_call += (len(h) + len(c)) > 0
    assert any_call <= 6                        # P(more than 6 of 40 | rate 0.05) = 0.003


def test_adjacent_windows_merged():
    counts = [20] * 40
    counts[5] = counts[6] = 90
    hot, cold, _ = hotspots.call(_land(counts))
    assert len(hot) == 1 and hot["n_windows"].iloc[0] == 2
    assert (hot["start"].iloc[0], hot["end"].iloc[0]) == (5 * W, 7 * W)
    assert hot["observed"].iloc[0] == pytest.approx(180)


def test_none_with_min_detectable_fold():
    counts = [2, 1, 0, 2, 1, 3, 1, 2, 0, 3]
    hot, cold, info = hotspots.call(_land(counts))
    assert len(hot) == 0 and len(cold) == 0
    assert np.isfinite(info["min_detectable_fold"]) and info["min_detectable_fold"] > 1
    assert not info["cold_detectable"]


def test_unobserved_region_is_not_cold():
    counts = [20] * 30 + [0] * 5
    hot, cold, info = hotspots.call(_land(counts, exposure_weights=[100] * 30 + [0] * 5))
    assert len(cold) == 0 and len(hot) == 0
    assert info["n_tested"] == 30


def test_gini_rises_with_concentration():
    flat = hotspots.call(_land([20] * 40))[2]
    peaked = hotspots.call(_land([5] * 30 + [65] * 10))[2]
    assert flat["gini"] == pytest.approx(0.0, abs=0.05)
    assert peaked["gini"] > 0.4 > flat["gini"]
    assert 0 < peaked["gini_uniform"] < 0.2               # counting noise alone at about 20 per window
    assert flat["half_share"] == pytest.approx(0.5)
    assert peaked["half_share"] == pytest.approx(0.25 * 400 / 650)   # the 10 hot windows hold 650 of 800


def test_window_tests_align_with_landscape():
    land = _land([20] * 10 + [0] + [20] * 9)
    t = hotspots.window_tests(land)
    assert len(t) == len(land)
    assert t["call"].iloc[10] == "cold" and set(t["call"].iloc[:10]) == {"none"}


def test_uncertain_exposure_widens_the_test():
    """With exposure_rsd the counts are tested as a gamma mixture of Poisson counts (negative binomial), checked against
    scipy; an rsd of 0 gives the plain Poisson result exactly, and so does its absence. The detectable fold grows."""
    n, mu, rsd = np.array([0, 4, 10, 35]), 10.0, 0.3
    size = rsd ** -2
    nb = stats.nbinom(size, size / (size + mu))
    want = np.minimum(1, 2 * np.minimum(nb.cdf(n), nb.sf(n - 1)))
    assert np.allclose(hotspots.spread_two_sided(n, mu, rsd), want)
    assert (hotspots.spread_two_sided(n, mu, 0.0) == hotspots.poisson_two_sided(n, mu)).all()
    counts = np.full(50, 20)
    counts[10] = 100
    land = _land(counts)
    plain, known, loose = (hotspots.call(x) for x in (land, land.assign(exposure_rsd=0.0), land.assign(exposure_rsd=0.3)))
    for a, b in zip(plain[:2], known[:2]):
        pd.testing.assert_frame_equal(a, b)
    assert plain[2] == known[2]
    assert len(loose[0]) == 1 and loose[0]["p"].iloc[0] > plain[0]["p"].iloc[0]
    assert loose[2]["min_detectable_fold"] > plain[2]["min_detectable_fold"]
    assert loose[2]["min_expected_for_cold"] > plain[2]["min_expected_for_cold"]
    assert loose[2]["gini_uniform"] > plain[2]["gini_uniform"]
    # the least expected count at which an empty window is cold
    x = loose[2]["min_expected_for_cold"]
    thr = 0.05 / 50
    assert hotspots.spread_two_sided(0, 1.01 * x, 0.3) < thr < hotspots.spread_two_sided(0, 0.99 * x, 0.3)
