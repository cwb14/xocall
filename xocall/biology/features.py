"""Feature enrichment: the share of crossovers that falls in each feature class, against the share expected under
a null that keeps each crossover's chromosome and interval width and redraws its position in proportion to the
exposure. The 95% interval of the fold is the exact Poisson (Garwood) interval of the effective number of
crossovers behind the summed overlap (n_eff = S^2 / sum f^2 for overlap shares f, the plain count when every
share is 0 or 1), scaled back to S and divided by the number expected under the null, so it reflects how many
crossovers the share rests on, stays honest when few or none fall in a class, and is not inflated when
crossover intervals are much wider than the features. Its upper limit is never below the one that no overlap
at all would give. The p-value is the exact Poisson test whose inversion gives that interval (p < 0.05 exactly
when the interval leaves out 1). It does not use the spread of the null draws: an interval moved to a random
place does not keep how the gaps between markers lie against the features (when markers sit at the ends of
features, a real interval is a whole feature or a whole gap, a moved one a mix), so that spread can be far too
small; the null draws give the expected share only, which does not depend on where the gaps lie.

A class whose features are shorter than the crossover intervals cannot hold a whole interval, so its fold is
diluted toward 1 (an enrichment is at least as strong, a depletion at least as deep, as reported).
median_feature_bp and median_interval_bp say when that applies; nothing is deconvolved. The test then has little
power (each crossover adds only the share of its interval inside a feature), so for such a class not significant
is no evidence of no enrichment (missable).

A crossover counts in a class by the share of its interval that overlaps the class, so a wide interval never
counts fully. Feature files: GFF3/GTF (class = feature type, column 3; 1-based closed, converted to 0-based
half-open on reading) or BED (class = column 4 when it holds at most K.MAX_BED_CLASSES distinct values,
otherwise the file name; 0-based half-open).
"""
import gzip
import logging
import math
import os
from array import array

import numpy as np
import pandas as pd
from scipy import special

from .. import intervals, refs
from ..model import Exposure
from . import _constants as K
from . import landscape

COLUMNS = ["class", "observed_share", "null_share", "fold", "lo", "hi", "p", "n_crossovers", "median_feature_bp",
           "median_interval_bp", "file"]
_GFF_SUFFIXES = (".gff", ".gff3", ".gtf")
_DRAW_CELLS = 2_000_000          # null positions held at once (draws x crossovers): bounded memory


def _open(path: str):
    with open(path, "rb") as fh:
        gz = fh.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt") if gz else open(path)


def _stem(path: str) -> str:
    name = os.path.basename(path)
    for suf in (".gz", ".bgz"):
        if name.endswith(suf):
            name = name[: -len(suf)]
    return os.path.splitext(name)[0]


def _is_gff(path: str) -> bool:
    name = path[:-3] if path.endswith(".gz") else path
    if name.lower().endswith(_GFF_SUFFIXES):
        return True
    with _open(path) as fh:
        first = fh.readline()
    return first.startswith("##gff-version")


_POS_BITS = 36       # positions are below 2**36 (68.7 Gb, longer than any chromosome); a record's key goes above


class _Store:
    """Merged features per key (a class code and a chromosome code). Each chunk of records is merged in one pass,
    all keys at once (a record is coded key << _POS_BITS | position, so records of two keys never merge), and
    waits in one list shared by every key. Once more records wait than K.CHUNK_ROWS or K.WAIT_SHARE of the
    merged intervals, whichever is more, they are merged into their keys: the records waiting are bounded over
    all classes and sequences together, and each merged interval is copied a bounded number of times (every
    merge adds at least that share as many records as it copies). Merging is a union, so the result does not
    depend on how the records were split into chunks."""

    def __init__(self, chrom_sizes: dict):
        self.sizes = {str(c): int(n) for c, n in chrom_sizes.items()}
        if self.sizes and max(self.sizes.values()) >= 1 << _POS_BITS:
            raise SystemExit(f"xocall: a sequence of {max(self.sizes.values()):,} bp is longer than features "
                             f"can be read for ({(1 << _POS_BITS) - 1:,} bp)")
        self.chroms: dict[str, int] = {}                  # chromosome name -> code, in order of appearance
        self._known: list[bool] = []                       # per chromosome code: on the reference
        self._limit: list[int] = []                        # per chromosome code: its size (0 when unknown)
        self.keys: list[tuple[int, int]] = []              # key -> (class code, chromosome code)
        self._key: dict[tuple[int, int], int] = {}
        self.done: dict[int, tuple[np.ndarray, np.ndarray]] = {}   # key -> merged starts, ends
        self._wait: list[tuple[np.ndarray, np.ndarray]] = []      # coded starts, ends, merged within each chunk
        self.n_wait = self.n_done = 0                     # records waiting, merged intervals: over all keys

    def code(self, chrom: str) -> int:
        c = self.chroms[chrom] = len(self.chroms)
        self._known.append(chrom in self.sizes)
        self._limit.append(self.sizes.get(chrom, 0))
        return c

    def known(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array(self._known, dtype=bool), np.array(self._limit, dtype=np.int64)

    def key_of(self, cls: np.ndarray, chrom: np.ndarray) -> np.ndarray:
        """Key of each record from its class and chromosome codes."""
        pair, at = np.unique((cls << 32) | chrom, return_inverse=True)
        out = np.empty(pair.size, dtype=np.int64)
        for i, p in enumerate(pair.tolist()):
            k = self._key.get(divmod(p, 1 << 32))
            if k is None:
                k = self._key[divmod(p, 1 << 32)] = len(self.keys)
                self.keys.append(divmod(p, 1 << 32))
            out[i] = k
        if len(self.keys) >= 1 << (63 - _POS_BITS):
            raise SystemExit(f"xocall: more than {1 << (63 - _POS_BITS):,} feature classes x sequences")
        return out[at]

    def put(self, key: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> None:
        """Add records (keys; 0-based half-open, clipped to their chromosome)."""
        s, e = intervals.merge_iv((key << _POS_BITS) | starts, (key << _POS_BITS) | ends)
        self._wait.append((s, e))
        self.n_wait += s.size
        if self.n_wait > max(K.CHUNK_ROWS, K.WAIT_SHARE * self.n_done):
            self.flush()

    def flush(self) -> None:
        """Merge the waiting records into their keys."""
        if not self._wait:
            return
        s, e = intervals.merge_iv(np.concatenate([w[0] for w in self._wait]),
                                  np.concatenate([w[1] for w in self._wait]))
        self._wait, self.n_wait = [], 0
        key, mask = s >> _POS_BITS, (1 << _POS_BITS) - 1
        cut = np.flatnonzero(np.diff(key)) + 1
        for a, b in zip([0, *cut.tolist()], [*cut.tolist(), s.size]):
            k = int(key[a])
            ks, ke = s[a:b] & mask, e[a:b] & mask
            old = self.done.get(k)
            if old is not None:
                self.n_done -= old[0].size
                ks, ke = intervals.merge_iv(np.concatenate([old[0], ks]), np.concatenate([old[1], ke]))
            self.done[k] = (ks, ke)
            self.n_done += ks.size

    def merged(self) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
        """(class code, chromosome code) -> merged starts, ends, once every record has been added."""
        self.flush()
        return {self.keys[k]: v for k, v in self.done.items()}

    def one_class(self) -> None:
        """Join every class into class 0 (a BED whose name column names single features)."""
        old = self.merged()
        self.keys, self._key, self.done, self.n_done = [], {}, {}, 0
        for (_, chrom), (s, e) in old.items():
            self.put(self.key_of(np.zeros(1, np.int64), np.array([chrom], np.int64))[np.zeros(s.size, np.intp)],
                     s, e)


def _add_chunk(store: _Store, cls: np.ndarray, chrom: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> None:
    """Add one chunk of records (class and chromosome codes, 0-based half-open): records on sequences the
    reference lacks are dropped, the rest clipped to their chromosome and merged per class and chromosome."""
    known, limit = store.known()
    keep = known[chrom]
    cls, chrom, starts, ends = cls[keep], chrom[keep], starts[keep], ends[keep]
    if not cls.size:
        return
    size = limit[chrom]
    store.put(store.key_of(cls, chrom), np.minimum(starts, size), np.minimum(ends, size))


def read_features(path: str, chrom_sizes: dict) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """class -> chrom -> (starts, ends): merged 0-based half-open intervals on known chromosomes. The file is
    read in chunks of K.CHUNK_ROWS records, so memory holds the merged features, never every record."""
    if not os.path.exists(path):
        raise SystemExit(f"xocall: feature file not found: {path}")
    log = logging.getLogger("xocall")
    gff = _is_gff(path)
    store = _Store(chrom_sizes)
    chroms = store.chroms
    classes: dict = {}                     # class name (None: a BED line without a name) -> code
    counts: list[int] = []                 # well-formed records per class code (GFF types under 1% are dropped)
    one = False                            # BED: the whole file is one class named after the file
    buf = [array("q") for _ in range(4)]   # class code, chromosome code, start, end of the records not yet added
    add_k, add_c, add_s, add_e = (b.append for b in buf)
    bad = 0

    def flush():
        if len(buf[0]):
            _add_chunk(store, *(np.frombuffer(b, dtype=np.int64).copy() for b in buf))
            for b in buf:
                del b[:]

    with _open(path) as fh:
        for line in fh:
            if gff and line.startswith("##FASTA"):
                break
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            f = line.rstrip("\n").split("\t")
            try:
                if gff:
                    s, e, c = int(f[3]) - 1, int(f[4]), f[2]          # 1-based closed -> 0-based half-open
                else:
                    s, e, c = int(f[1]), int(f[2]), (f[3] if len(f) > 3 else None)
            except (IndexError, ValueError):
                bad += 1
                continue
            if e <= s or s < 0:
                bad += 1
                continue
            k = 0
            if not one:
                k = classes.get(c, -1)
                if k < 0:
                    k = classes[c] = len(classes)
                    counts.append(0)
                    if not gff and (c is None or len(classes) > K.MAX_BED_CLASSES):
                        flush()                                    # the names are of single features: one class
                        store.one_class()
                        one, k = True, 0
                counts[k] += 1
            ci = chroms.get(f[0])
            add_k(k)
            add_c(store.code(f[0]) if ci is None else ci)
            add_s(s)
            add_e(e)
            if len(buf[0]) >= K.CHUNK_ROWS:
                flush()
    flush()
    if bad:
        log.warning(f"{path}: {bad} malformed line(s) skipped")
    if not chroms:
        raise SystemExit(f"xocall: no features read from {path}. Give a GFF3 or BED file.")
    refs.check_names(set(store.sizes), set(chroms), path)
    names = {k: c for c, k in classes.items()}
    keep = set(names)
    if gff:
        total = sum(counts)
        keep = {k for k in names if counts[k] / total >= K.MIN_CLASS_SHARE}
        dropped = sorted(names[k] for k in set(names) - keep)
        if dropped:
            log.info(f"{path}: feature types under {K.MIN_CLASS_SHARE:.0%} of the records not tested "
                     f"({', '.join(dropped[:5])}{', ...' if len(dropped) > 5 else ''})")
    elif one:
        names, keep = {0: _stem(path)}, {0}
    chrom_name = {k: c for c, k in chroms.items()}
    merged = store.merged()
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for k in sorted(keep, key=lambda k: str(names[k])):
        for key in sorted((key for key in merged if key[0] == k), key=lambda key: chrom_name[key[1]]):
            out.setdefault(str(names[k]), {})[chrom_name[key[1]]] = merged[key]
    return out


def _share(a: np.ndarray, b: np.ndarray, iv) -> np.ndarray:
    """Share of each interval [a, b) covered by the class intervals iv = (starts, ends) (0 when iv is None)."""
    if iv is None:
        return np.zeros(np.shape(a))
    s, e = iv
    return intervals.cov_between(a, b, s, e, intervals.iv_cum(s, e)) / (b - a)


def _interval(f: np.ndarray) -> tuple[float, float]:
    """95% interval for the summed overlap S = sum(f) of crossovers that each count by the share f of their
    interval in the class: the exact Poisson (Garwood) interval for the effective count n_eff = S^2 / sum(f^2),
    scaled back to S. It equals the plain Garwood interval of S when every f is 0 or 1, and is narrower when
    crossover intervals are wider than the features (many small shares). With no overlap, the plain Garwood
    interval of 0, whose upper limit is also the least upper limit of any S."""
    s, q = float(f.sum()), float(np.sum(f * f))
    none = float(landscape.garwood(np.array([0.0]))[1][0])
    if s <= 0 or q <= 0:
        return 0.0, none
    n_eff = s * s / q
    lo, hi = landscape.garwood(np.array([n_eff]))
    # a little overlap cannot be stronger evidence of depletion than none, so the limit for no overlap is a floor
    return float(lo[0]) * s / n_eff, max(float(hi[0]) * s / n_eff, none)


def _p_value(f: np.ndarray, expected: float) -> float:
    """Two-sided p-value of the summed overlap S = sum(f) against the crossovers expected in the class under the
    null: the exact Poisson test of the effective count n_eff = S^2 / sum(f^2) against the expected number on the
    same scale (S / n_eff crossovers per count; fractional counts through the gamma function), with the chance of
    no overlap at all as a floor on the depletion side. It is the test whose inversion gives _interval, so
    p < 1 - K.CONFIDENCE exactly when that interval leaves out the expected number. NaN when nothing is expected."""
    if not expected > 0:
        return float("nan")
    s, q = float(f.sum()), float(np.sum(f * f))
    none = math.exp(-expected)                  # Poisson chance of no crossover in the class: no overlap
    if s <= 0 or q <= 0:
        up, down = 1.0, none
    else:
        per = q / s                             # crossovers per effective count
        k, mu = s / per, expected / per
        up = float(special.gammainc(k, mu))     # P(count >= k)
        # a little overlap cannot be stronger evidence of depletion than none, as for the interval's upper limit
        down = max(float(special.gammaincc(k + 1, mu)), none)
    return min(1.0, 2 * min(up, down))


def missable(f: pd.DataFrame | None) -> list[str]:
    """Classes whose median feature is shorter than the median crossover interval and whose fold interval holds 1
    (not significant): the test can miss a real enrichment there, so not significant does not mean not enriched."""
    cols = ("fold", "lo", "hi", "median_feature_bp", "median_interval_bp")
    if f is None or not len(f) or not {"class", *cols} <= set(f.columns):
        return []
    num = {c: pd.to_numeric(f[c], errors="coerce") for c in cols}
    keep = (num["fold"].notna() & (num["median_feature_bp"] < num["median_interval_bp"])
            & (num["lo"] <= 1) & (num["hi"] >= 1))
    return f.loc[keep, "class"].astype(str).tolist()


def missable_header(f: pd.DataFrame | None) -> str | None:
    """The one header line of features.tsv saying so, None when no class is missable."""
    names = missable(f)
    if not names:
        return None
    return (f"# {', '.join(names)}: not significant does not mean not enriched; these features are shorter than the "
            "crossover intervals, so the test can miss a real enrichment: read fold, lo and hi")


def enrichment(xo: pd.DataFrame, exposure: Exposure, feature_files: list[str], n_null: int = K.N_NULL,
               seed: int = K.SEED) -> pd.DataFrame:
    """class, observed_share, null_share, fold, lo, hi, p, n_crossovers, median_feature_bp, median_interval_bp,
    file. PASS crossovers only. fold = observed share / null share. lo, hi: 95% interval of the summed overlap
    (crossovers counted by the share of their interval in the class), exact Poisson on the effective count
    with the upper limit at least that of no overlap (see _interval), divided by n x the null share. p: the
    two-sided exact test whose inversion gives lo, hi (see _p_value); NaN, like fold, when the null share is 0.
    median_feature_bp: median length of the class's (merged) features; median_interval_bp: median width of the
    crossover intervals."""
    p = landscape.pass_rows(xo, exposure)
    starts = p["start"].to_numpy(np.int64)
    ends = np.maximum(p["end"].to_numpy(np.int64), starts + 1)
    chrom = p["chrom"].astype(str).to_numpy()
    n = len(p)
    classes = []
    for f in feature_files:
        for name, iv in read_features(f, exposure.chrom_sizes).items():
            classes.append((name, f, iv))
    each = np.zeros((len(classes), n))                       # share of each crossover inside each class
    null = np.zeros((len(classes), n_null))
    per_chrom = {}
    for c in exposure.chrom_sizes:
        k = np.flatnonzero(chrom == c)
        if k.size == 0:
            continue
        s, e, w = exposure.segments(c)
        mass = w * (e - s)
        per_chrom[c] = (k, s, e, np.cumsum(mass), mass.sum())
        for j, (_, _, iv) in enumerate(classes):
            each[j, k] = _share(starts[k], ends[k], iv.get(c))
    width = ends - starts
    step = max(1, _DRAW_CELLS // max(n, 1))
    for d0 in range(0, n_null, step):
        rng = np.random.default_rng([seed, d0])
        nd = min(step, n_null - d0)
        for c, (k, s, e, cum, total) in per_chrom.items():
            if total <= 0:
                continue
            size = exposure.chrom_sizes[c]
            seg = np.searchsorted(cum, rng.uniform(0, total, size=(nd, k.size)), side="right")
            seg = np.minimum(seg, s.size - 1)
            pos = s[seg] + np.floor(rng.uniform(size=seg.shape) * (e - s)[seg]).astype(np.int64)
            wd = np.broadcast_to(width[k], pos.shape)
            a = np.clip(pos - wd // 2, 0, np.maximum(size - wd, 0))
            b = np.minimum(a + wd, size)
            for j, (_, _, iv) in enumerate(classes):
                null[j, d0:d0 + nd] += _share(a.ravel(), b.ravel(), iv.get(c)).reshape(nd, k.size).sum(axis=1)
    med_iv = float(np.median(width)) if n else np.nan
    rows = []
    for j, (name, f, iv) in enumerate(classes):
        lengths = np.concatenate([e - s for s, e in iv.values()]) if iv else np.zeros(0)
        med_f = float(np.median(lengths)) if lengths.size else np.nan
        if n == 0:
            rows.append((name, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 0, med_f, med_iv, f))
            continue
        o, mean = each[j].sum() / n, (null[j] / n).mean()
        if mean > 0:
            fold = o / mean
            lo, hi = (v / (n * mean) for v in _interval(each[j]))
        else:
            fold = lo = hi = np.nan
        rows.append((name, o, mean, fold, lo, hi, _p_value(each[j], n * mean), n, med_f, med_iv, f))
    return pd.DataFrame(rows, columns=COLUMNS)
