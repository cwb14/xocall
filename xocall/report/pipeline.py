"""xocall report OUT [OUT ...]: recompute every biology table of finished runs from crossovers.tsv,
work/exposure.npz and run.json, write summary.md and methods.md, then draw the figures.

Several run directories each keep their own tables and figures; their landscapes are also drawn side by side
(compare.pdf in the first directory).
"""
import contextlib
import importlib
import json
import logging
import os
import traceback

import numpy as np
import pandas as pd

from .. import layout, model, refs
from ..biology import _constants as K
from ..biology import features as feat
from ..biology import geneticmap, hotspots, interference, landscape, summary
from ..log import Format, get_logger
from ..pool import windows
from . import tables

# small tables written by the doors (one row per chromosome, sample, pair or tract), read whole for the summary and
# the figure (never recomputed here)
DOOR_TABLES = {"power": "power.tsv", "samples": "samples.tsv", "tracts": "tracts.tsv", "clock": "clock.tsv",
               "pairs": "pairs.tsv", "short_tracts": "short_tracts.tsv"}
# large tables (one row per block, switch, no-call stretch, read or marker): never read whole; load_run gives their
# paths in run["files"], and what the summary needs from them is counted in one chunked pass
LARGE_FILES = {"blocks": "blocks.tsv.gz", "switches": "switches.tsv.gz", "nocall": "nocall.bed",
               "reads_evidence": "reads_evidence.tsv.gz", "complex_reads": "complex_reads.tsv",
               "markers": "markers.bed.gz"}
EXPECTED = {"genomes": ("pairs", "tracts", "clock", "power"), "family": ("samples", "short_tracts", "power"),
            "pool": ("complex_reads", "power")}
POOL_OVERALL = "all"        # name of the last row of the pool door's power.tsv, over every sequence
REPORT_JSON = "report.json"
_LOG = logging.getLogger("xocall")


# ---------------------------------------------------------------- reading

BY_CALLS = ("# window rates are the called crossover reads over the exposure, which is the informative read span times the "
            "chance that a crossover in it is called (power in samples.tsv), as in the overall rate (samples.tsv "
            "crossovers_per_mb)")
# with the chance taken window by window from the crossovers planted there (pool/windows.py):
BY_WINDOW = ("# window rates are the called crossover reads over the exposure, which is the informative read span times the "
             "chance that a crossover read is called there. A switch is easier to see where markers are dense, so this "
             "chance is taken for each window: chance (95% interval chance_lo to chance_hi), from the n_planted "
             "crossovers planted into the reads of the window that can show one, and, where these are few, from the whole "
             "run in proportion\n"
             "# exposure_rsd: standard deviation of the exposure over its value, from the uncertainty of that chance. "
             "rate_lo and rate_hi cover it, and the test for hot and cold windows allows for it")
# and in pool runs made before the rate was taken from the called reads (no power in samples.tsv):
CALLED_ONLY = ("# window rates count confidently called crossover reads only, so they sum to less than the "
               "overall rate (the sum of every informative read's crossover probability, samples.tsv "
               "crossovers_per_mb)")


def _read_regions(path: str) -> pd.DataFrame:
    """hotspots.bed / coldspots.bed back to chrom,start,end,observed,expected,fold,p,q,n_windows."""
    names = ["chrom", "start", "end", "name", "score", "strand", "fold", "observed", "expected", "p", "q",
             "n_windows"]
    if os.path.getsize(path) == 0:
        df = pd.DataFrame({c: pd.Series(dtype=float) for c in names})
        df["chrom"] = df["chrom"].astype(str)
    else:
        df = pd.read_csv(path, sep="\t", header=None, names=names, dtype={"chrom": str, "name": str, "strand": str},
                         keep_default_na=False, na_values={c: ["NA", "nan", ""] for c in names[4:] if c != "strand"})
    df = df.astype({"start": np.int64, "end": np.int64, "n_windows": np.int64})
    return df[hotspots.REGION_COLUMNS]


def _inputs(outdir: str) -> tuple[str, model.RunMeta, pd.DataFrame, model.Exposure]:
    d = os.path.abspath(outdir)
    for f in ("run.json", "crossovers.tsv", os.path.join("work", "exposure.npz")):
        if not os.path.exists(layout.find(d, f)):
            raise SystemExit(f"xocall report: {layout.find(d, f)} is missing. Point to the output folder of a "
                             "finished 'xocall genomes', 'family' or 'pool' run (or rerun that command).")
    meta = model.read_meta(d)
    if meta.design not in ("genomes", "family", "pool"):
        raise SystemExit(f"xocall report: {layout.find(d, 'run.json')} has an unknown design '{meta.design}'")
    return d, meta, read_crossovers(d), model.Exposure.load(os.path.join(d, "work", "exposure.npz"))


def read_crossovers(d: str) -> pd.DataFrame:
    """crossovers.tsv as model.read_crossovers gives it (its columns, whole positions and counts), read with the
    report's rules: names in any column (unit, sample, lineage, chrom) stay text as written."""
    df = tables.read_table(os.path.join(d, "crossovers.tsv"))
    if df.empty and not len(df.columns):
        return model.empty_crossovers()
    missing = [c for c in model.CROSSOVER_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"xocall report: {os.path.join(d, 'crossovers.tsv')} lacks the columns {', '.join(missing)}")
    for c in model._INT:
        df[c] = df[c].astype(np.int64)
    for c in model._FLOAT:
        df[c] = df[c].astype(np.float64)
    return df


def _track_exposure(d: str, meta: model.RunMeta) -> dict[str, model.Exposure]:
    """Per-track exposure the family door saves as work/exposure.<track>.npz (track names from run.json
    extra['tracks'] when given, otherwise every such file)."""
    work = os.path.join(d, "work")
    names = [str(t) for t in meta.extra.get("tracks") or []]
    if not names and os.path.isdir(work):
        names = [f[len("exposure."):-len(".npz")] for f in sorted(os.listdir(work))
                 if f.startswith("exposure.") and f.endswith(".npz") and ".npz." not in f
                 and f != "exposure.npz"]                       # not the summed file nor a half-written one
    out = {}
    for t in names:
        path = os.path.join(work, f"exposure.{t}.npz")
        if os.path.exists(path):
            out[t] = model.Exposure.load(path)
    return out


def _door_tables(d: str) -> dict:
    out = {}
    for key, name in DOOR_TABLES.items():
        path = layout.find(d, name)
        out[key] = tables.read_table(path) if os.path.exists(path) else None
    return out


def _power(power: pd.DataFrame | None, design: str) -> tuple[pd.DataFrame | None, dict | None]:
    """power.tsv as rows of sequences (or of pairs and sequences), and the pool door's row over all of them as a
    dict (None when the run has none). With a scope column the overall row is the one with scope 'run'. Without
    it (older tables) a sequence may itself be called 'all', so the row counts as the overall one only as the
    last row of a pool table in the format that writes it (with recall_lo and recall_hi), with n_planted and
    n_detectable equal to the sums of the rows above it."""
    if power is not None and len(power) and "scope" in power.columns:
        is_run = power["scope"].astype(str).str.strip().eq("run").to_numpy()
        if not is_run.any():
            return power, None
        last = power[is_run].iloc[-1]
        return (power[~is_run].reset_index(drop=True),
                {k: (v.item() if hasattr(v, "item") else v) for k, v in last.items()})
    if (power is None or design != "pool" or not len(power)
            or not {"chrom", "n_planted", "n_detectable", "recall_lo", "recall_hi"} <= set(power.columns)):
        return power, None
    last, rest = power.iloc[-1], power.iloc[:-1]
    if str(last["chrom"]) != POOL_OVERALL or not all(
            np.isclose(pd.to_numeric(rest[c], errors="coerce").fillna(0).sum(), pd.to_numeric(last[c]))
            for c in ("n_planted", "n_detectable")):
        return power, None
    return rest.reset_index(drop=True), {k: (v.item() if hasattr(v, "item") else v) for k, v in last.items()}


def _files(d: str) -> dict[str, str | None]:
    """Absolute path of each large table, None when the run has none (or an empty file)."""
    out = {}
    for key, name in LARGE_FILES.items():
        path = layout.find(d, name)
        out[key] = path if os.path.exists(path) and os.path.getsize(path) > 0 else None
    return out


def _counts(files: dict) -> dict:
    """What the summary needs from the large tables, counted chunk by chunk: complex_reads rows, in all and by
    (sample, reason)."""
    p = files.get("complex_reads")
    if not p:
        return {"complex_reads": None}
    by: dict[tuple[str, str], int] = {}
    try:
        for ch in tables.iter_table(p, columns=["sample", "reason"]):
            for k, v in ch.groupby([ch["sample"].astype(str), ch["reason"].astype(str)]).size().items():
                by[k] = by.get(k, 0) + int(v)
    except (KeyError, ValueError):          # an older table without these columns: the total only
        return {"complex_reads": tables.count_rows(p)}
    return {"complex_reads": sum(by.values()), "complex_by": by}


def _absent(meta: model.RunMeta, run: dict) -> dict:
    """Output file -> plain reason, for every output this run lacks."""
    a = {}
    if meta.design == "genomes":
        a["map.tsv"] = ("Historical crossovers between lines built up over an unknown number of generations, so "
                        "they give no genetic distance per generation (cM).")
        if run.get("historical_map") is not None:
            a["map.tsv"] += (" historical_map.tsv gives their relative density instead: the cumulative share of "
                             "historical crossovers along each chromosome, drawn like a Marey map.")
    if run.get("features") is None:
        a["features.tsv"] = ("No feature file was given. Add one with "
                             "'xocall report OUT --features genes.gff3' (GFF3 or BED).")
    for key in EXPECTED.get(meta.design, ()):
        if (run["files"].get(key) if key in LARGE_FILES else run.get(key)) is None:
            a[DOOR_TABLES.get(key) or LARGE_FILES[key]] = (
                "No planted-crossover test was found, so how many real crossovers this data misses is unknown."
                if key == "power" else f"The {meta.design} run did not write it.")
    return a


def load_run(outdir: str) -> dict:
    """Everything known about one finished run, as written on disk by the door and by build():
    meta, outdir, label, work, crossovers, exposure, window, landscape, hot, cold, info, map, historical_map,
    interference, features, track_exposure, power, power_all, samples, tracts, clock, pairs, short_tracts, files,
    absent. Tables that do not exist are None; track_exposure is a dict (empty when the door saved no per-track
    exposure). power holds one row per sequence (genomes: per pair and sequence); power_all is the pool door's
    last row over all sequences (recall with its exact interval) as a dict, None for other runs. Large tables are
    not read: files maps blocks, switches, nocall, reads_evidence, complex_reads and markers to the absolute path
    of blocks.tsv.gz, switches.tsv.gz, nocall.bed, reads_evidence.tsv.gz, complex_reads.tsv and markers.bed.gz
    (None when absent or empty); read them in chunks with report.tables.iter_table / iter_bed."""
    d, meta, xo, ex = _inputs(outdir)
    rep = {}
    if os.path.exists(os.path.join(d, "work", REPORT_JSON)):
        with open(os.path.join(d, "work", REPORT_JSON)) as fh:
            rep = json.load(fh)

    def tsv(name):
        p = layout.find(d, name)
        return tables.read_table(p) if os.path.exists(p) else None

    def regions(name):
        p = os.path.join(d, name)
        return _read_regions(p) if os.path.exists(p) else None

    land = tsv("landscape.tsv")
    if land is not None:
        land["evaluable"] = land["evaluable"].astype(str).str.lower().eq("true")
        land["call"] = land["call"].fillna("")
    run = {"meta": meta, "outdir": d, "label": os.path.basename(d), "work": os.path.join(d, "work"),
           "crossovers": xo, "exposure": ex, "window": rep.get("window"), "landscape": land,
           "hot": regions("hotspots.bed"), "cold": regions("coldspots.bed"), "info": rep.get("info", {}),
           "map": tsv("map.tsv"), "historical_map": tsv("historical_map.tsv"),
           "interference": tsv("interference.tsv"), "features": tsv("features.tsv"),
           "track_exposure": _track_exposure(d, meta), "names": rep.get("names") or {}}
    run.update(_door_tables(d))
    run["power"], run["power_all"] = _power(run["power"], meta.design)
    run["files"] = _files(d)
    run["absent"] = _absent(meta, run)
    return run


# ---------------------------------------------------------------- computing

def compute_run(outdir: str, features: list[str] | None = None, window: int | None = None) -> dict:
    """Compute every biology table of one run in memory; the keys of load_run() plus feature_files and counts
    (what the summary needs from the large tables, counted in one chunked pass)."""
    d, meta, xo, ex = _inputs(outdir)
    bg = float(meta.extra.get("control_fp_per_Mb") or 0.0) if meta.design == "pool" else 0.0
    w = landscape.resolve_window(xo, ex, window)
    doors, seen = _door_tables(d), ex                  # seen: the exposure, in a pool by the chance of a call in each window
    if meta.design == "pool":
        land, seen = windows.compute({"crossovers": xo, "exposure": ex, "meta": meta, "work": os.path.join(d, "work"),
                                     "samples": doors.get("samples")}, w, bg)
    else:
        land = landscape.compute(xo, ex, meta, w, background=bg)
    hot, cold, info = hotspots.call(land)
    land = pd.concat([land, hotspots.window_tests(land)], axis=1)
    info.update(window=w, background=bg)
    _LOG.debug(f"landscape: {len(land)} windows of {w:,} bp, {info['n_tested']} evaluable; "
               f"{info['n_hot']} hot and {info['n_cold']} cold regions")
    tex = _track_exposure(d, meta)
    if meta.design == "genomes":
        gmap, hmap = None, geneticmap.historical(land)
    else:
        gmap, hmap = geneticmap.build(xo, seen, meta, window=w, track_exposure=tex), None
    inter = interference.fit(xo, meta, ex.chrom_sizes, exposure=ex, track_exposure=tex, window=w)
    ftab = feat.enrichment(xo, seen, features, K.N_NULL, K.SEED) if features else None
    run = {"meta": meta, "outdir": d, "label": os.path.basename(d), "work": os.path.join(d, "work"),
           "crossovers": xo, "exposure": ex, "window": w, "landscape": land, "hot": hot, "cold": cold,
           "info": info, "map": gmap, "historical_map": hmap, "interference": inter, "features": ftab,
           "track_exposure": tex, "feature_files": list(features or [])}
    run.update(doors)
    run["power"], run["power_all"] = _power(run["power"], meta.design)
    run["files"] = _files(d)
    run["counts"] = _counts(run["files"])
    run["absent"] = _absent(meta, run)
    return run


# ---------------------------------------------------------------- writing

def _atomic_tsv(df: pd.DataFrame, path: str, header_line: str | None = None) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        if header_line:
            fh.write(header_line + "\n")
        df.to_csv(fh, sep="\t", index=False, na_rep="NA", float_format="%.6g", lineterminator="\n")
    os.replace(tmp, path)


def _bed_regions(df: pd.DataFrame, kind: str, path: str) -> None:
    """BED6 plus fold, observed, expected, p, q, n_windows; score = -10 log10(q) capped at 1000 (as peak
    callers do); a header-less empty file when there are none."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        for i, r in enumerate(df.itertuples(index=False), 1):
            score = int(min(1000, round(-10 * np.log10(max(r.q, 1e-100)))))
            fh.write(f"{r.chrom}\t{r.start}\t{r.end}\t{kind}{i}\t{score}\t.\t{r.fold:.6g}\t{r.observed:.6g}\t"
                     f"{r.expected:.6g}\t{r.p:.6g}\t{r.q:.6g}\t{r.n_windows}\n")
    os.replace(tmp, path)


def write_run(run: dict) -> None:
    """Write the tables of a computed run into its directory (removing stale ones it no longer has)."""
    d = run["outdir"]
    land = run["landscape"]
    header = model.TSV_HEADER
    if run["meta"].design == "pool" and "posterior" in run["crossovers"].columns:
        s = run.get("samples")
        header += "\n" + (BY_WINDOW if windows.RSD in land.columns else
                          BY_CALLS if s is not None and "power" in s.columns else CALLED_ONLY)
    _atomic_tsv(land, os.path.join(d, "landscape.tsv"), header)
    ev = land[land["evaluable"]]
    tmp = os.path.join(d, "landscape.bedgraph.tmp")
    ev[["chrom", "start", "end", "rate"]].to_csv(tmp, sep="\t", header=False, index=False, float_format="%.6g",
                                                lineterminator="\n")
    os.replace(tmp, os.path.join(d, "landscape.bedgraph"))
    _bed_regions(run["hot"], "hot", os.path.join(d, "hotspots.bed"))
    _bed_regions(run["cold"], "cold", os.path.join(d, "coldspots.bed"))
    for key, name in (("map", "map.tsv"), ("historical_map", "historical_map.tsv"),
                      ("interference", "interference.tsv"), ("features", "features.tsv")):
        path = layout.place(d, name)
        if run[key] is not None:
            _atomic_tsv(run[key], path, feat.missable_header(run[key]) if key == "features" else None)
        elif os.path.exists(path):
            os.remove(path)
    rep = {"window": run["window"], "info": run["info"], "features": run.get("feature_files", []),
           "absent": run["absent"], "names": run.get("names") or {}}
    tmp = os.path.join(d, "work", REPORT_JSON + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(rep, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
        fh.write("\n")
    os.replace(tmp, os.path.join(d, "work", REPORT_JSON))
    summary.write(d, run["meta"], run)


@contextlib.contextmanager
def _dir_log(outdir: str):
    """Send log lines to <outdir>/xocall.log while working on that run (unless already attached)."""
    path = os.path.abspath(os.path.join(outdir, "xocall.log"))
    if any(getattr(h, "baseFilename", None) == path for h in _LOG.handlers):
        yield
        return
    if not _LOG.handlers:
        get_logger(False)
    h = logging.FileHandler(path, mode="a")
    h.setLevel(logging.DEBUG)
    h.setFormatter(Format("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    _LOG.addHandler(h)
    try:
        yield
    finally:
        _LOG.removeHandler(h)
        h.close()


def read_names(path: str) -> dict:
    """The names to show in figures, from a table of two tab-separated columns: a name as xocall writes it (a
    chromosome, a sample, a parent, or 'parent 1' / 'parent 2' for a parent that was not named) and the name to
    show. Lines starting with '#' and empty lines are skipped."""
    out = {}
    try:
        with open(path) as fh:
            for i, line in enumerate(fh, 1):
                line = line.rstrip("\n")
                if not line.strip() or line.startswith("#"):
                    continue
                f = line.split("\t")
                if len(f) != 2 or not f[0] or not f[1].strip():
                    raise SystemExit(f"xocall report: --names {path}, line {i}: expected two tab-separated columns "
                                     f"(the name in the run, the name to show), found {len(f)}")
                out[f[0]] = f[1].strip()
    except OSError as e:
        raise SystemExit(f"xocall report: cannot read --names {path}: {e.strerror}") from None
    return out


def _previous(d: str, key: str):
    p = os.path.join(d, "work", REPORT_JSON)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh).get(key)


def _short_names(meta: model.RunMeta) -> dict:
    """Chr1, Chr2, ... for chromosomes named by accession, from the headers of the run's reference if it is still there."""
    ref = str(meta.inputs[0]) if meta.inputs else ""
    try:
        return refs.short_names(ref, list(meta.chrom_sizes)) if os.path.exists(ref) else {}
    except (OSError, ValueError) as e:
        _LOG.debug(f"no short chromosome names from {ref}: {e}")
        return {}


def _known_names(run: dict) -> set:
    """Every name of a run that a figure can show: chromosomes, samples, lines, parents."""
    meta = run["meta"]
    known = {str(c) for c in meta.chrom_sizes} | {"parent 1", "parent 2"}
    known |= {str(v) for v in ((meta.extra or {}).get("parent_names") or {}).values()}
    known |= {str(v) for v in (meta.extra or {}).get("haplotypes") or []}
    for key in ("samples", "pairs"):
        t = run.get(key)
        for col in ("sample", "x", "y"):
            if t is not None and col in t:
                known |= set(t[col].astype(str))
    return known | set(run["crossovers"]["unit"].astype(str))


def _previous_features(d: str) -> list[str]:
    """Feature files used by the last report of this run, if they still exist."""
    p = os.path.join(d, "work", REPORT_JSON)
    if not os.path.exists(p):
        return []
    with open(p) as fh:
        old = json.load(fh).get("features") or []
    gone = [f for f in old if not os.path.exists(f)]
    if gone:
        _LOG.warning(f"feature file(s) of the last report no longer exist and are skipped: {', '.join(gone)}")
    return [f for f in old if os.path.exists(f)]


def build(outdirs: list[str] | str, features: list[str] | None = None, window: int | None = None,
          names: str | None = None) -> None:
    """Compute and write every table, summary.md and methods.md for each run directory, then draw each run's
    figures into its directory (and the comparison of several runs into the first) when the figure module is
    available."""
    outdirs = [outdirs] if isinstance(outdirs, str) else list(outdirs)
    if not outdirs:
        raise SystemExit("xocall report: give at least one output folder")
    shown = read_names(names) if names else None
    for d in outdirs:
        with _dir_log(d):
            fs = [os.path.abspath(f) for f in features] if features else _previous_features(os.path.abspath(d))
            _LOG.info(f"report: {os.path.abspath(d)}")
            layout.tidy(os.path.abspath(d))
            run = compute_run(d, fs, window)
            given = shown if shown is not None else _previous(os.path.abspath(d), "names") or {}
            run["names"] = {**_short_names(run["meta"]), **given}
            unknown = sorted(set(run["names"]) - _known_names(run))
            if shown is not None and unknown:
                _LOG.warning(f"--names: {len(unknown)} name(s) are not in {run['label']} and change nothing there: "
                             + ", ".join(unknown[:5]) + (" ..." if len(unknown) > 5 else ""))
            write_run(run)
            # tables the door should have written; features.tsv (none asked for) and a genomes map (none can be
            # made) are explained in summary.md only
            missing = [n for n in run["absent"] if n not in ("features.tsv", "map.tsv")]
            if missing:
                _LOG.info(f"not written: {', '.join(missing)} (reasons in summary.md and xocall.log)")
            for name, why in run["absent"].items():
                _LOG.debug(f"no {name}: {why}")
            n_pass = int((run["crossovers"]["filter"].astype(str) == "PASS").sum())
            _LOG.info(f"report: {n_pass:,} crossovers, {run['window']:,}-bp windows, {len(run['hot'])} hot and "
                      f"{len(run['cold'])} cold regions; summary in {os.path.join(run['outdir'], 'summary.md')}")
    runs = [load_run(d) for d in outdirs]
    with _dir_log(outdirs[0]):
        if len(runs) > 1 and not set.intersection(*[set(r["exposure"].chrom_sizes) for r in runs]):
            _LOG.warning("the runs share no chromosome names, so no comparison figure is drawn; each run keeps its "
                         "own tables, summary and figures. Check that they were run on the same reference with the "
                         "same chromosome names")
        try:
            figure = importlib.import_module("xocall.report.figure")
        except ModuleNotFoundError as e:
            if e.name != "xocall.report.figure":
                raise
            _LOG.info("figures: not available in this version of xocall; tables and summary were written")
            return
        try:
            done = figure.draw(runs)
        except figure.NotDrawnYet as e:                             # no figures for this kind of run yet
            _LOG.info(f"figures: {e}")
            return
        except Exception as e:                                      # a fault in the drawing, not in the run
            _LOG.warning(f"figures: drawing failed ({figure.first_line(e)}); the tables and summary are complete "
                         "(the error is in xocall.log)")
            _LOG.debug("figures: the error while drawing\n" + traceback.format_exc().rstrip())
            return
        for d, figs in done.items():
            summary.add_figures(d, figs)
            if figs:
                _LOG.info(f"figures in {d}: " + ", ".join(f"{name}.pdf" for name, _ in figs) + " (each also as .png)")


# ---------------------------------------------------------------- command line

def add_arguments(p) -> None:
    p.add_argument("outdirs", nargs="+", metavar="OUT",
                   help="output folder of a finished genomes, family or pool run; several folders (e.g. one "
                        "species studied two ways) keep their own tables and figures, and their landscapes are "
                        "drawn side by side into compare.pdf in the first")
    p.add_argument("--features", action="append", metavar="F",
                   help="GFF3 or BED file of features (genes, repeats, ...) for crossover enrichment; repeat the "
                        "option for several files (default: the files of the last report of that run, if any)")
    p.add_argument("--window", type=int, metavar="N",
                   help="landscape window in bp (default: the smallest round size holding "
                        f"{K.MIN_MEAN_COUNT} crossovers per window on average)")
    p.add_argument("--names", metavar="TSV",
                   help="names to show in the figures: two tab-separated columns, a name as the run has it (a "
                        "chromosome, sample, line or parent; 'parent 1' for a parent that was not named) and the "
                        "name to show, e.g. NC_003070.9 and Chr1 (default: the names of the last report of that run; "
                        "chromosomes named by accession are shown as Chr1, Chr2, ... when the reference's headers say "
                        "which they are)")


def main(args) -> int:
    get_logger(getattr(args, "verbose", False))
    build(args.outdirs, args.features, args.window, args.names)
    return 0
