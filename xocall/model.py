"""Shared outputs of every command: the crossover table, the exposure track and the run metadata.

All intervals are 0-based, half-open [start, end), in files and in memory.
"""
import dataclasses
import json
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import __version__, layout

CROSSOVER_COLUMNS = ["chrom", "start", "end", "mid", "width", "design", "unit", "track", "left_state",
                     "right_state", "support_left", "support_right", "lod", "filter", "event_id"]
_INT = ("start", "end", "mid", "width", "support_left", "support_right")
_FLOAT = ("lod",)
TSV_HEADER = "# intervals are 0-based, half-open"
_COMPACT_CALLS = 1024   # Exposure.add calls buffered per chromosome before they are joined into one array
_REL_TOL = 1e-9         # neighboring exposure steps whose weights differ by less than this share of the
                        # largest weight are one step (float rounding of summed weights)


def empty_crossovers() -> pd.DataFrame:
    """Crossover table with no rows and the standard columns and types."""
    return pd.DataFrame({c: pd.Series(dtype=np.int64 if c in _INT else np.float64 if c in _FLOAT else str)
                         for c in CROSSOVER_COLUMNS})


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    """Rows by chromosome (in order of first appearance), start, end."""
    order = {c: i for i, c in enumerate(pd.unique(df["chrom"]))}
    key = df["chrom"].map(order)
    return df.assign(_k=key.to_numpy()).sort_values(["_k", "start", "end"], kind="stable").drop(columns="_k")


def _whole(col: pd.Series, name: str) -> np.ndarray:
    """Column as int64; fails on missing or non-whole values."""
    if pd.api.types.is_integer_dtype(col.dtype) and not col.isna().any():
        return col.to_numpy(dtype=np.int64)
    v = pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    bad = ~np.isfinite(v) | (v != np.round(v))
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"crossover table: column {name} needs whole numbers, row {i} has {col.iloc[i]!r}")
    return v.astype(np.int64)


def write_crossovers(df: pd.DataFrame, outdir: str) -> None:
    """Write crossovers.tsv (standard columns first, extra columns after) and crossovers.bed of the calls that
    passed every filter (chrom, start, end, name = event_id, score = min(1000, int(10 * lod)), 0 when lod is
    missing); a genome browser shows every BED row as a call, so the flagged ones stay in crossovers.tsv only.
    start, end, mid, width, support_left and support_right must hold whole numbers; they are written
    as integers. Float columns are written with 10 significant digits."""
    missing = [c for c in CROSSOVER_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"crossover table lacks columns: {', '.join(missing)}")
    df = df[CROSSOVER_COLUMNS + [c for c in df.columns if c not in CROSSOVER_COLUMNS]].copy()
    for c in _INT:
        df[c] = _whole(df[c], c)
    df = _sorted(df)
    os.makedirs(outdir, exist_ok=True)
    tsv = os.path.join(outdir, "crossovers.tsv")
    with open(tsv + ".tmp", "w") as fh:
        fh.write(TSV_HEADER + "\n")
        df.to_csv(fh, sep="\t", index=False, na_rep="NA", float_format="%.10g", lineterminator="\n")
    os.replace(tsv + ".tmp", tsv)
    df = df[(df["filter"].astype(str) == "PASS").to_numpy()]
    lod = pd.to_numeric(df["lod"], errors="coerce").to_numpy(dtype=np.float64)
    score = np.clip(np.nan_to_num(10 * lod, nan=0.0, posinf=1000, neginf=0), 0, 1000).astype(np.int64)
    bed = pd.DataFrame({"chrom": df["chrom"].to_numpy(), "start": df["start"].to_numpy(np.int64),
                        "end": df["end"].to_numpy(np.int64), "name": df["event_id"].to_numpy(), "score": score})
    bed_path = os.path.join(outdir, "crossovers.bed")
    bed.to_csv(bed_path + ".tmp", sep="\t", index=False, header=False, lineterminator="\n")
    os.replace(bed_path + ".tmp", bed_path)


def read_crossovers(outdir: str) -> pd.DataFrame:
    """Read crossovers.tsv written by write_crossovers. Names in any column (chromosome, unit, lineage, pairs:
    a chromosome named NA, a line named 001 or 2.10) stay text as written, and an empty or NA text field is '';
    only the columns xocall writes as numbers or flags are read as such (report.tables)."""
    from .report import tables                     # the report's reading rules (it imports this module)
    path = os.path.join(outdir, "crossovers.tsv")
    df = tables.read_table(path)
    if df.empty and not len(df.columns):
        return empty_crossovers()
    for c in _INT:
        df[c] = df[c].astype(np.int64)
    for c in _FLOAT:
        df[c] = df[c].astype(np.float64)
    for c in df.columns:
        if c in tables.NUMBERS or c in tables.FLAGS or pd.api.types.is_numeric_dtype(df[c]):
            continue
        given = df[c].dropna().astype(str)
        given = given[given != "NA"]
        if not _is_name(c) and len(given) and given.map(_plain_number).all():
            df[c] = pd.to_numeric(df[c].replace({"NA": np.nan}))        # an extra column of numbers
        else:
            df[c] = df[c].fillna("")                                    # text stays text: an empty field is ''
    return df


_NAME_COLUMNS = frozenset("chrom unit sample samples pair pairs lineage lineage_candidates track design filter "
                          "left_state right_state read name haplotype parent".split())
# columns that hold names or labels, kept as text whatever they look like (a line named 001 or 2.10)


def _is_name(c: str) -> bool:
    return c in _NAME_COLUMNS or c == "id" or c.endswith(("_id", "_event"))


def _plain_number(v: str) -> bool:
    """Whether a field is a number written plainly, so that reading it as one loses nothing: it is written
    back the same way (as an integer, or as write_crossovers or Python writes a float). 001 and 2.10 are
    not."""
    if re.fullmatch(r"-?[0-9]+", v):
        return str(int(v)) == v
    try:
        x = float(v)
    except ValueError:
        return False
    return math.isfinite(x) and v in (repr(x), f"{x:.10g}")


class Exposure:
    """Where a crossover could have been seen: a step function per chromosome whose weight is the number
    of observing units (or meioses). add() any number of intervals, overlaps sum; finalize() builds the
    sorted, disjoint steps; queries finalize on their own when needed."""

    def __init__(self, chrom_sizes: dict[str, int]):
        self.chrom_sizes = {str(c): int(n) for c, n in chrom_sizes.items()}
        self._chunks: dict[str, list] = {c: [] for c in self.chrom_sizes}   # compacted (s, e, w) arrays
        self._buf: dict[str, list] = {c: [] for c in self.chrom_sizes}      # recent add() calls
        # steps per chromosome: bounds (m+1), weights (m), covered (m; False where no interval was added)
        self._steps: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
            c: (np.array([0, n], dtype=np.int64), np.zeros(1), np.zeros(1, dtype=bool))
            for c, n in self.chrom_sizes.items()}

    def add(self, chrom: str, starts, ends, weight: float = 1.0) -> None:
        """Add weight over [starts, ends) (clipped to the chromosome; empty intervals ignored).
        weight may also be an array with one value per interval."""
        if chrom not in self.chrom_sizes:
            raise KeyError(f"exposure: unknown chromosome {chrom}")
        s = np.array(starts, dtype=np.int64, ndmin=1).ravel()      # copies: later changes by the caller
        e = np.array(ends, dtype=np.int64, ndmin=1).ravel()        # do not reach the buffer
        if s.size != e.size:
            raise ValueError(f"exposure: {s.size} starts but {e.size} ends")
        if np.ndim(weight) == 0:
            w = float(weight)
        else:
            w = np.array(weight, dtype=np.float64).ravel()
            if w.size not in (1, s.size):
                raise ValueError(f"exposure: {w.size} weights for {s.size} intervals")
        buf = self._buf[chrom]
        buf.append((s, e, w))
        if len(buf) >= _COMPACT_CALLS:
            self._compact(chrom)

    def _compact(self, chrom: str) -> None:
        """Join the buffered add() calls into one set of arrays (clipped to the chromosome, empty
        intervals dropped); each interval is copied once."""
        buf = self._buf[chrom]
        if not buf:
            return
        size = self.chrom_sizes[chrom]
        s = np.clip(np.concatenate([b[0] for b in buf]), 0, size)
        e = np.clip(np.concatenate([b[1] for b in buf]), 0, size)
        if all(isinstance(b[2], float) for b in buf):
            w = np.repeat(np.array([b[2] for b in buf]), [b[0].size for b in buf])
        else:
            w = np.concatenate([np.broadcast_to(np.asarray(b[2], dtype=np.float64), b[0].shape) for b in buf])
        k = e > s
        if k.any():
            self._chunks[chrom].append((s[k], e[k], w[k]))
        self._buf[chrom] = []

    def finalize(self) -> None:
        """Sum all added intervals into one sorted, disjoint step function per chromosome."""
        for chrom in self.chrom_sizes:
            self._compact(chrom)
            parts = self._chunks[chrom]
            if not parts:
                continue
            b, w, cov = self._steps[chrom]
            parts = parts + [(b[:-1][cov], b[1:][cov], w[cov])]
            s = np.concatenate([p[0] for p in parts])
            e = np.concatenate([p[1] for p in parts])
            wt = np.concatenate([p[2] for p in parts]).astype(np.float64)
            size = self.chrom_sizes[chrom]
            pos = np.concatenate([s, e, [0, size]])
            dw = np.concatenate([wt, -wt, [0.0, 0.0]])
            dn = np.concatenate([np.ones(s.size, np.int64), -np.ones(e.size, np.int64), [0, 0]])
            o = np.argsort(pos, kind="stable")
            pos, dw, dn = pos[o], dw[o], dn[o]
            upos, first = np.unique(pos, return_index=True)
            level = np.cumsum(np.add.reduceat(dw, first))[:-1]          # weight on [upos[i], upos[i+1])
            covered = np.cumsum(np.add.reduceat(dn, first))[:-1] > 0    # some interval covers the step
            level[~covered] = 0.0                                       # exact 0 where nothing was added
            tol = _REL_TOL * (np.abs(level).max() if level.size else 0.0)
            keep = np.r_[True, (np.abs(level[1:] - level[:-1]) > tol) | (covered[1:] != covered[:-1])]
            self._steps[chrom] = (np.r_[upos[:-1][keep], size].astype(np.int64), level[keep], covered[keep])
            self._chunks[chrom] = []

    def segments(self, chrom: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(starts, ends, weights) of the steps covering the whole chromosome, weight-0 steps included."""
        self.finalize()
        b, w, _ = self._steps[chrom]
        return b[:-1], b[1:], w

    def in_windows(self, chrom: str, edges: np.ndarray) -> np.ndarray:
        """sum(weight * bp) in each window [edges[i], edges[i+1])."""
        self.finalize()
        b, w, _ = self._steps[chrom]
        cum = np.r_[0.0, np.cumsum(w * np.diff(b))]
        x = np.clip(np.asarray(edges, dtype=np.int64), 0, self.chrom_sizes[chrom])
        i = np.clip(np.searchsorted(b, x, side="right") - 1, 0, w.size - 1)
        at = cum[i] + w[i] * (x - b[i])
        return np.diff(at)

    def nocall(self) -> pd.DataFrame:
        """chrom, start, end of every stretch that no added interval covers, chromosomes in their given order."""
        self.finalize()
        rows = []
        for chrom in self.chrom_sizes:
            b, _, cov = self._steps[chrom]
            rows.append(pd.DataFrame({"chrom": chrom, "start": b[:-1][~cov], "end": b[1:][~cov]}))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
            {"chrom": pd.Series(dtype=str), "start": pd.Series(dtype=np.int64), "end": pd.Series(dtype=np.int64)})

    def save(self, path: str) -> None:
        """Save to .npz (chromosome names and sizes, then bounds, weights and coverage per chromosome)."""
        self.finalize()
        arrays = {"chroms": np.array(list(self.chrom_sizes), dtype=str),
                  "sizes": np.array(list(self.chrom_sizes.values()), dtype=np.int64)}
        for i, c in enumerate(self.chrom_sizes):
            arrays[f"b{i}"], arrays[f"w{i}"], arrays[f"c{i}"] = self._steps[c]
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)

    @staticmethod
    def load(path: str) -> "Exposure":
        with np.load(path, allow_pickle=False) as z:
            chroms = [str(c) for c in z["chroms"]]
            ex = Exposure(dict(zip(chroms, z["sizes"].tolist())))
            for i, c in enumerate(chroms):
                w = z[f"w{i}"].astype(np.float64)
                cov = z[f"c{i}"].astype(bool) if f"c{i}" in z.files else w != 0
                ex._steps[c] = (z[f"b{i}"].astype(np.int64), w, cov)
        return ex


def write_nocall(exposure: Exposure, outdir: str, reason: str) -> None:
    """nocall.bed: regions where no crossover could have been seen, with the reason as the BED name."""
    nc = exposure.nocall()
    nc["reason"] = "_".join(str(reason).split())
    os.makedirs(outdir, exist_ok=True)
    path = layout.place(outdir, "nocall.bed")
    nc.to_csv(path + ".tmp", sep="\t", index=False, header=False, lineterminator="\n")
    os.replace(path + ".tmp", path)


@dataclass
class RunMeta:
    """Run metadata saved as run.json. extra holds door-specific numbers (e.g. a false-positive rate)."""
    design: str
    cross: str | None
    n_units: int
    meioses_per_unit: float | None
    rate_unit: str
    chrom_sizes: dict
    version: str = __version__
    inputs: list = field(default_factory=list)
    tools: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def _plain(o):
    """numpy values to plain Python for JSON; anything else as text."""
    if isinstance(o, (np.generic, np.ndarray)):
        return o.tolist()
    return str(o)


def write_meta(meta: RunMeta, outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)
    path = layout.place(outdir, "run.json")
    with open(path + ".tmp", "w") as fh:
        json.dump(dataclasses.asdict(meta), fh, indent=1, default=_plain)
        fh.write("\n")
    os.replace(path + ".tmp", path)


def read_meta(outdir: str) -> RunMeta:
    with open(layout.find(outdir, "run.json")) as fh:
        d = json.load(fh)
    names = {f.name for f in dataclasses.fields(RunMeta)}
    extra = d.pop("extra", {}) or {}
    extra.update({k: v for k, v in d.items() if k not in names})
    return RunMeta(**{k: v for k, v in d.items() if k in names}, extra=extra)
