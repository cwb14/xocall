"""Where the files of an output folder go: what most readers open stays on top, the rest goes into details/."""
import os
import re

FOLDER = "details"
# evidence, quality-control and bookkeeping tables; every other file (summary, figures, crossovers, map, rate) is on top
DETAILS = ("blocks.tsv.gz", "clock.tsv", "complex_reads.tsv", "control_crossovers.tsv", "historical_map.tsv",
           "markers.bed.gz", "markers.tsv.gz", "markers_dropped.bed.gz", "nocall.bed", "pairs.tsv", "power.tsv",
           "read_twice.tsv", "reads_evidence.tsv.gz", "run.json", "segregation.tsv", "shared_sites.tsv",
           "short_tracts.tsv", "switches.tsv.gz", "tracts.tsv")
_NAMED = re.compile(r"(?<![\w/.-])(" + "|".join(re.escape(x) for x in DETAILS) + r")(?![\w])")


def place(outdir: str, name: str) -> str:
    """The path to write file `name` of a run to. Its folder is made, and a copy that an earlier version of xocall left
    on top of the output folder is removed, so that no stale table stays behind."""
    if name not in DETAILS:
        return os.path.join(outdir, name)
    os.makedirs(os.path.join(outdir, FOLDER), exist_ok=True)
    for old in (os.path.join(outdir, name), os.path.join(outdir, name + ".tbi")):
        if os.path.exists(old):
            os.remove(old)
    return os.path.join(outdir, FOLDER, name)


def find(outdir: str, name: str) -> str:
    """The path to read file `name` of a run from: where place() puts it, or on top in a folder of an earlier version."""
    path = os.path.join(outdir, FOLDER, name)
    return path if name in DETAILS and (os.path.exists(path) or not os.path.exists(os.path.join(outdir, name))) \
        else os.path.join(outdir, name)


def tidy(outdir: str) -> None:
    """Move the secondary files of a run by an earlier version, all on top then, into details/."""
    if not os.path.exists(os.path.join(outdir, "run.json")):
        return
    for name in DETAILS:
        for f in (name, name + ".tbi"):
            old = os.path.join(outdir, f)
            if os.path.exists(old):
                os.makedirs(os.path.join(outdir, FOLDER), exist_ok=True)
                os.replace(old, os.path.join(outdir, FOLDER, f))


def point(text: str) -> str:
    """Text for the reader with the files of details/ named with their folder."""
    return _NAMED.sub(rf"{FOLDER}/\1", text)
