import numpy as np
import pandas as pd
import pytest
from scipy import stats

from xocall import model
from xocall.biology import _constants as K
from xocall.biology import landscape


def _meta(design="family", cross="bc", n_units=100, mpu=1.0, sizes=None, extra=None):
    unit = "crossovers/Mb" if design == "genomes" else "cM/Mb"
    return model.RunMeta(design=design, cross=cross, n_units=n_units, meioses_per_unit=mpu, rate_unit=unit,
                         chrom_sizes=sizes or {}, extra=extra or {})


def _xo(chrom, starts, ends, filt="PASS", track="parent1", design="family"):
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    n = starts.size
    return pd.DataFrame({"chrom": [chrom] * n, "start": starts, "end": ends, "mid": (starts + ends) // 2,
                         "width": ends - starts, "design": design, "unit": [f"u{i}" for i in range(n)],
                         "track": track, "left_state": "a", "right_state": "b", "support_left": 5,
                         "support_right": 5, "lod": 10.0, "filter": filt, "event_id": [f"x{i}" for i in range(n)]})


def test_fractional_assignment():
    ex = model.Exposure({"c": 200})
    ex.add("c", [0], [200], 10)
    land = landscape.compute(_xo("c", [90], [110]), ex, _meta(), window=100)
    assert land[["start", "end"]].values.tolist() == [[0, 100], [100, 200]]
    assert land["count"].tolist() == [0.5, 0.5]


def test_cM_per_Mb():
    ex = model.Exposure({"c": 1_000_000})
    ex.add("c", [0], [1_000_000], 100)                      # 100 meioses observe the whole 1-Mb window
    land = landscape.compute(_xo("c", np.arange(10) * 1000, np.arange(10) * 1000 + 10), ex, _meta(),
                             window=1_000_000)
    assert land["rate"].iloc[0] == pytest.approx(10.0)
    # genomes: weight 1 on callable bases, rate in crossovers per callable Mb
    ex = model.Exposure({"c": 2_000_000})
    ex.add("c", [0], [2_000_000], 1)
    land = landscape.compute(_xo("c", np.arange(10) * 1000, np.arange(10) * 1000 + 10, design="genomes"), ex,
                             _meta(design="genomes", cross=None, mpu=None), window=2_000_000)
    assert land["rate"].iloc[0] == pytest.approx(5.0)


@pytest.mark.parametrize("design,unit,scale", [("family", "cM/Mb", 100.0), ("pool", "centiMorgan per Mb", 100.0),
                                               ("family", "", 100.0), ("genomes", "crossovers/Mb", 1.0),
                                               ("genomes", "cM/Mb", 1.0)])
def test_rate_scale_follows_the_design(design, unit, scale):
    meta = model.RunMeta(design=design, cross=None, n_units=1, meioses_per_unit=1.0, rate_unit=unit, chrom_sizes={})
    assert landscape.rate_scale(meta) == scale


def test_rate_interval_is_exact_poisson():
    ex = model.Exposure({"c": 1_000_000})
    ex.add("c", [0], [1_000_000], 100)
    land = landscape.compute(_xo("c", np.arange(10) * 1000, np.arange(10) * 1000 + 10), ex, _meta(),
                             window=1_000_000)
    assert land["rate_lo"].iloc[0] == pytest.approx(stats.chi2.ppf(0.025, 20) / 2)
    assert land["rate_hi"].iloc[0] == pytest.approx(stats.chi2.ppf(0.975, 22) / 2)


def test_only_pass_rows_count():
    ex = model.Exposure({"c": 1000})
    ex.add("c", [0], [1000], 5)
    xo = pd.concat([_xo("c", [10], [20]), _xo("c", [30], [40], filt="shared_breakpoint")], ignore_index=True)
    land = landscape.compute(xo, ex, _meta(), window=1000)
    assert land["count"].sum() == pytest.approx(1.0)


def test_unevaluable_windows_have_nan_rate():
    ex = model.Exposure({"c": 400})
    ex.add("c", [0], [200], 10)
    ex.add("c", [200], [300], 1)                              # a tenth of the chromosome's median
    land = landscape.compute(_xo("c", [10, 210], [20, 220]), ex, _meta(), window=100)
    assert land["evaluable"].tolist() == [True, True, False, False]
    assert land["rate"].iloc[:2].notna().all()
    assert land["rate"].iloc[2:].isna().all() and land["rate_lo"].iloc[2:].isna().all()
    assert land["count"].iloc[2] == 1.0                       # the count is still reported


def test_short_last_window_judged_by_exposure_per_bp():
    ex = model.Exposure({"c": 250})
    ex.add("c", [0], [250], 4)
    land = landscape.compute(_xo("c", [10], [20]), ex, _meta(), window=100)
    assert land["end"].tolist() == [100, 200, 250]
    assert land["evaluable"].all()


def test_choose_window():
    assert landscape.choose_window(1000, 100_000_000) == 1_000_000
    assert landscape.choose_window(100_000, 100_000_000) == 10_000
    assert landscape.choose_window(1001, 100_000_000) == 1_000_000
    assert landscape.choose_window(999, 100_000_000) == 2_000_000
    assert landscape.choose_window(3, 1_000_000) == 5_000_000
    assert landscape.choose_window(3, 100_000_000) == K.WINDOW_LADDER[-1]    # never enough: the widest size
    assert landscape.choose_window(0, 1_000_000) == K.WINDOW_LADDER[-1]


def test_default_window_uses_observed_bases():
    ex = model.Exposure({"c": 10_000_000})
    ex.add("c", [0], [1_000_000], 50)                           # only 1 Mb observed
    xo = _xo("c", np.arange(100) * 9000, np.arange(100) * 9000 + 100)
    land = landscape.compute(xo, ex, _meta(), window=None)
    assert int(land["end"].iloc[0] - land["start"].iloc[0]) == landscape.choose_window(100, 1_000_000)


def test_background_subtracted():
    ex = model.Exposure({"c": 2_000_000})
    ex.add("c", [0], [2_000_000], 5)                            # 5 reads deep: 10 Mb of read span
    xo = _xo("c", np.arange(30) * 30_000, np.arange(30) * 30_000 + 50, design="pool", track="pool")
    meta = _meta(design="pool", cross=None, n_units=1000, mpu=1.0)
    land = landscape.compute(xo, ex, meta, window=1_000_000, background=2.0)
    # window 1 holds 30 raw crossover reads over 5 Mb of read span; 2 per Mb are background
    assert land["count_raw"].tolist() == [30.0, 0.0]
    assert land["count"].tolist() == [20.0, 0.0]                # second window floored at 0
    assert land["rate"].iloc[0] == pytest.approx(100 * 20 / 5)
    assert land["rate_raw"].iloc[0] == pytest.approx(100 * 30 / 5)
    plain = landscape.compute(xo, ex, meta, window=1_000_000)
    assert "count_raw" not in plain.columns
