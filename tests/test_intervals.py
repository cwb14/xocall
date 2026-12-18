import numpy as np

from xocall import intervals as iv


def test_merge():
    s, e = iv.merge_iv([10, 5, 30, 12], [20, 8, 40, 25])
    assert s.tolist() == [5, 10, 30] and e.tolist() == [8, 25, 40]


def test_cov():
    s, e = iv.merge_iv([10, 30], [20, 40])
    c = iv.iv_cum(s, e)
    assert iv.cov_upto(np.array([0, 10, 15, 20, 25, 35, 100]), s, e, c).tolist() == [0, 0, 5, 10, 10, 15, 20]
    assert iv.cov_between(np.array([15]), np.array([35]), s, e, c).tolist() == [10]


def test_overlap():
    s, e = iv.merge_iv([10, 30], [20, 40])
    r = iv.overlaps_any(np.array([0, 5, 19, 20, 29, 40]), np.array([5, 11, 21, 30, 31, 50]), s, e)
    assert r.tolist() == [False, True, True, False, True, False]


def test_subtract_and_intersect():
    s, e, p = iv.subtract([0], [10], [3], [5])
    assert s.tolist() == [0, 5] and e.tolist() == [3, 10] and p.tolist() == [0, 0]
    s, e, p = iv.intersect([0], [10], [3], [5])
    assert s.tolist() == [3] and e.tolist() == [5] and p.tolist() == [0]


def test_subtract_intersect_match_bruteforce():
    rng = np.random.default_rng(1)
    n = 200
    for _ in range(50):
        a = rng.integers(0, n, 8)
        s, e = a, a + rng.integers(1, 40, 8)
        m = rng.integers(0, n, 5)
        ms, me = iv.merge_iv(m, m + rng.integers(1, 30, 5))
        mask = np.zeros(n + 50, bool)
        for x, y in zip(ms, me):
            mask[x:y] = True
        for fn, keep in ((iv.subtract, ~mask), (iv.intersect, mask)):
            os_, oe, op = fn(s, e, ms, me)
            assert np.all(oe > os_)
            for k in range(s.size):
                got = np.zeros(n + 50, bool)
                for x, y in zip(os_[op == k], oe[op == k]):
                    got[x:y] = True
                want = np.zeros(n + 50, bool)
                want[s[k]:e[k]] = True
                assert np.array_equal(got, want & keep)


def test_subtract_empty_mask_and_empty_input():
    s, e, p = iv.subtract([5, 0], [9, 3], [], [])
    assert s.tolist() == [5, 0] and e.tolist() == [9, 3] and p.tolist() == [0, 1]
    s, e, p = iv.intersect([], [], [1], [4])
    assert s.size == e.size == p.size == 0


def test_mask_multi():
    s, e = iv.mask_multi(np.array([0, 5, 8, 30]), np.array([10, 12, 20, 40]))
    assert s.tolist() == [5] and e.tolist() == [12]
    s, e = iv.mask_multi(np.array([0, 10]), np.array([10, 20]))  # touching, never doubly covered
    assert s.size == 0
