"""Reading the tables of a finished run. Small tables are read whole (read_table); large ones (per-read
evidence, blocks, switches, no-call stretches, markers) are read in chunks of at most K.CHUNK_ROWS rows
(iter_table, iter_bed), so memory does not grow with the size of the run.

Reading rules, the same for every TSV: leading '#' lines are skipped (the header row follows them), gzip is
read when the name ends in .gz. Names are text as written: only the columns xocall writes as numbers (NUMBERS)
become numbers and only those it writes as True/False (FLAGS) become booleans; every other column is text, so a
sample, chromosome or haplotype named 001, 2.10, 1e5 or NA reads back as written. Missing values: 'NA', 'nan'
and empty fields in number and flag columns; 'NA' and empty fields in xocall's own notes (NOTES); only empty
fields in any other text column. pandas guesses a number column's type from the rows it reads, so chunks read
alone could disagree with each other (integers in one chunk, decimals in the next): iter_table and iter_bed give
every chunk the type of the whole column, found in a first pass over the file unless the caller gives the types
(dtype). A column of NUMBERS that holds text in some table (pairs.tsv callable) stays text there.
"""
import gzip
from collections.abc import Iterator

import pandas as pd

from ..biology import _constants as K

_NA = ["NA", "nan", ""]
BED_NAMES = ["chrom", "start", "end", "name", "score", "strand"]
_NUMBERS = {"int64", "uint64", "float64"}

NUMBERS = frozenset("""
age_mut age_mut_gen age_rec_gen age_rec_hi age_rec_lo aligned allele blocks br_end br_start breakpoints
breakpoints_per_snv breakpoints_per_snv_hi breakpoints_per_snv_lo cM callable callable_bp called_per_mb
called_share chain clock_breakpoints clock_snvs coincidence coincidence_hi coincidence_lo complex_reads contig_len
core_callable core_end core_snv core_start count count_p count_raw coverage coverage_core crossover_reads
crossovers crossovers_flagged crossovers_per_mb crossovers_per_mb_upper cut_tracts d_rate depth distance_cM drop
drop_divergent drop_identical em_iterations end end_switch_rate error_sd events exp_cv exp_ks_p expected
expected_crossovers expected_false_calls expected_max exposure extent false_hit fitted_error fold fold_hi fold_lo
half het_p hi i_rate informative_loci informative_reads informative_span_bp interior_tracts interval_coverage
interval_coverage_hi interval_coverage_lo joint_support k lam_d lam_i left_lod length lo lod markers matches
mean_tract_extent mean_tract_length median_feature_bp median_interval_bp median_interval_cM median_tract_extent
median_tract_length median_width meioses mid mixed_p mosaic_lod n n_a n_aln n_at_site n_b n_chains n_crossovers
n_detectable n_detectable_any n_eff n_het n_loci n_pairs n_pairs_switching n_pairs_uninformative n_planted
n_planted_any n_snv
n_windows need need_divergent need_identical nu nu_hi nu_lo nu_no_interference nu_no_interference_hi
nu_no_interference_lo null_share observed observed_bp observed_share outer_end outer_start p pos posterior ps q
qend qstart rate rate_d rate_hi rate_i rate_lo rate_raw reads real_median_width recall recall_any recall_any_hi
recall_any_lo recall_hi recall_lo recurrent_switch_reads rend rho right_lod rstart score share share_a short_tracts
site_reads site_share source start stretches support_left support_right switch_ends switches tract_snvs tracts
valley weight width wrong_share z_count z_mixed
""".split())
# the columns xocall's tables hold as numbers (positions, counts, rates, scores, intervals, p-values), from the
# headers of every table the doors and the report write; any other column is text (names stay as written)
FLAGS = frozenset("called covered detectable evaluable flagged found interior two_sided uncertain".split())
# the columns xocall writes as True/False
NOTES = frozenset("calibration flag_note lineage_candidates left_event note reason right_event "
                  "unresolved_reason".split())
# xocall's own free-text columns (never a name a user gave), where the tables write NA for a missing value


def _opener(path: str):
    return gzip.open if path.endswith(".gz") else open


def _leading(path: str, prefixes: tuple[str, ...]) -> tuple[int, str | None, str | None]:
    """Number of leading lines starting with one of prefixes, the last such line and the line after them (None
    when there is none)."""
    skip, last = 0, None
    with _opener(path)(path, "rt") as fh:
        for line in fh:
            if not line.startswith(prefixes):
                return skip, last, line
            skip, last = skip + 1, line
    return skip, last, None


def _whole_type(kinds: set[str], missing: bool) -> str:
    """The type pandas gives a whole column, from the types it gave the chunks that hold a value (kinds) and
    whether any value is missing: a number type, 'bool', 'bool_na' (True and False with missing values, which
    pandas keeps as objects) or 'str'."""
    if not kinds:
        return "float64"                                   # only missing values
    if kinds <= _NUMBERS:
        if "float64" in kinds or missing:
            return "float64"
        return "uint64" if "uint64" in kinds else "int64"
    if kinds == {"bool"}:
        return "bool_na" if missing else "bool"
    return "str"


def _bools(v: pd.Series) -> pd.Series:
    out = v.str.lower().eq("true").astype(object)
    out[v.isna()] = float("nan")
    return out


def _flags(v: pd.Series) -> pd.Series:
    """A flag column read as text: booleans, kept as objects (True, False, NaN) when a value is missing."""
    if v.isna().any():
        return _bools(v)
    return v.astype(str).str.lower().eq("true")


def _rules(columns: list[str], fixed: dict) -> tuple[dict, dict, list[str], list[str]]:
    """For the columns of a table: (types of the text and flag columns, missing values of every column, the
    number columns whose type is still to be found, the flag columns)."""
    dtype, na, free, flags = {}, {}, [], []
    for c in columns:
        if c in fixed:
            na[c] = _NA if c in NUMBERS or c in FLAGS or c in NOTES or fixed[c] is not str else [""]
        elif c in NUMBERS:
            na[c] = _NA
            free.append(c)
        elif c in FLAGS:
            dtype[c], na[c] = str, _NA
            flags.append(c)
        else:
            dtype[c], na[c] = str, (["NA", ""] if c in NOTES else [""])
    return dtype, na, free, flags


def _chunks(path: str, kw: dict, keep: list[str], fixed: dict, chunksize: int | None) -> Iterator[pd.DataFrame]:
    """Chunks of read_csv(path, **kw) holding the columns keep, each column with the type of the whole column:
    fixed types as given, text by the rules above, the type of number columns and whether flag columns miss a
    value found in a first pass (not needed when the file fits in one chunk)."""
    text, na, nums, flags = _rules(keep, fixed)
    base = dict(sep="\t", keep_default_na=False, na_values=na, chunksize=chunksize or K.CHUNK_ROWS, **kw)
    dtype = {**fixed, **text}
    bools: list[str] = []
    flag_na = dict.fromkeys(flags, False)
    if nums or flags:
        kinds: dict[str, set[str]] = {c: set() for c in nums}
        missing = dict.fromkeys(nums + flags, False)
        first, n = None, 0
        with pd.read_csv(path, dtype=dtype, **base) as reader:
            for chunk in reader:
                n += 1
                first = chunk if n == 1 else None
                for c in nums + flags:
                    nas = chunk[c].isna()
                    missing[c] = missing[c] or bool(nas.any())
                    if c in kinds and not nas.all():
                        kind = str(chunk[c].dtype)
                        if kind == "object" and pd.api.types.infer_dtype(chunk[c], skipna=True) == "boolean":
                            kind = "bool"                  # True and False with missing values
                        kinds[c].add(kind)
        if n == 1:                                         # the whole file: its types are the whole column's
            for c in flags:
                first[c] = _flags(first[c])
            yield first
            return
        types = {c: _whole_type(kinds[c], missing[c]) for c in nums}
        bools = [c for c, t in types.items() if t == "bool_na"]
        dtype.update({c: (str if t in ("str", "bool_na") else t) for c, t in types.items()})
        flag_na = {c: missing[c] for c in flags}
    with pd.read_csv(path, dtype=dtype, **base) as reader:
        for chunk in reader:
            for c in bools:
                chunk[c] = _bools(chunk[c])
            for c in flags:
                chunk[c] = _bools(chunk[c]) if flag_na[c] else chunk[c].astype(str).str.lower().eq("true")
            yield chunk


def read_table(path: str) -> pd.DataFrame:
    """A whole TSV (for small tables), with the reading rules above."""
    skip, _, header = _leading(path, ("#",))
    if header is None:
        return pd.DataFrame()
    cols = header.rstrip("\n").split("\t")
    text, na, free, flags = _rules(cols, {})
    df = pd.read_csv(path, sep="\t", skiprows=skip, keep_default_na=False, na_values=na, dtype=text)
    for c in flags:
        df[c] = _flags(df[c])
    return df


def iter_table(path: str, columns: list[str] | None = None, chunksize: int | None = None,
               dtype: dict | None = None) -> Iterator[pd.DataFrame]:
    """Chunks of at most chunksize rows (default K.CHUNK_ROWS) of a TSV, with the reading rules and the column
    types of read_table; columns: the columns to keep (default all); dtype: types of some columns (when every
    kept column has one, the file is read once). A table with a header and no rows gives one empty chunk with
    its columns."""
    skip, _, header = _leading(path, ("#",))
    if header is None:
        raise ValueError(f"{path}: no header line")
    keep = list(columns) if columns is not None else header.rstrip("\n").split("\t")
    fixed = {c: t for c, t in (dtype or {}).items() if c in keep}
    yield from _chunks(path, dict(skiprows=skip, usecols=columns), keep, fixed, chunksize)


def iter_bed(path: str, chunksize: int | None = None, names: list[str] | None = None) -> Iterator[pd.DataFrame]:
    """Chunks of at most chunksize rows (default K.CHUNK_ROWS) of a BED file (gzip allowed; 0-based half-open)
    with columns chrom (text), start and end (integers). Further columns are kept only when named: by `names`
    (all columns, in order) or by a leading '#chrom ...' header line; each keeps one type in every chunk.
    Leading '#', 'track' and 'browser' lines are skipped; an empty file gives no chunk."""
    skip, last, first = _leading(path, ("#", "track", "browser"))
    if first is None:
        return
    if names is None and last is not None and last.startswith("#chrom"):
        names = last[1:].rstrip("\n").split("\t")
    if names is None:
        names, usecols = BED_NAMES[:3], [0, 1, 2]
    else:
        usecols = list(range(len(names)))
    fixed = {names[0]: str, names[1]: "int64", names[2]: "int64"}
    yield from _chunks(path, dict(header=None, skiprows=skip, names=names, usecols=usecols), names, fixed,
                       chunksize)


def count_rows(path: str) -> int:
    """Rows of a TSV (read_table's rules), counted chunk by chunk in one pass."""
    skip, _, header = _leading(path, ("#",))
    if header is None:
        return 0
    col = header.rstrip("\n").split("\t")[0]
    return sum(len(c) for c in _chunks(path, dict(skiprows=skip, usecols=[col]), [col], {col: str}, None))
