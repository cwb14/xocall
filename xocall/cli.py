"""xocall command line: one command per data design. Each command lives in xocall.<command>.pipeline,
which provides add_arguments(parser) and main(args) -> int, and is imported only when that command runs."""
import argparse
import importlib
import os
import sys

from . import __version__

DOORS = {
    "genomes": "historical crossovers from genomes of lines or phased haplotypes (assemblies, reads or VCF)",
    "family": "crossovers per meiosis from offspring of a cross or single gametes",
    "pool": "crossovers on single molecules from long reads of pooled gametes",
    "report": "redraw the figures and tables of finished runs; add genes, short names, or runs side by side",
}


BLAS_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS")


def _cap_blas_threads() -> None:
    """One thread for numerical libraries in this process, unless the user set the variable: the commands run
    their parallel work in worker processes bounded by --threads, and a library pool sized to the machine
    would add threads beyond it. Must run before numpy is imported."""
    for k in BLAS_THREADS:
        os.environ.setdefault(k, "1")


def _door_module(door: str):
    """xocall.<door>.pipeline, or None if that command is not built yet."""
    name = f"xocall.{door}.pipeline"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name in (name, f"xocall.{door}"):
            return None
        raise


def _parser(door: str | None, mod) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="xocall",
        description="Annotate meiotic crossovers from families, pooled gametes or genomes. "
                    "Run 'xocall <command> -h' for the options of a command.")
    ap.add_argument("--version", action="version", version=f"xocall {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="command", title="commands")
    for d, text in DOORS.items():
        p = sub.add_parser(d, help=text, description=text, conflict_handler="resolve")
        p.add_argument("-v", "--verbose", action="store_true", help="per-step progress and sanity checks")
        if d == door and mod is not None:
            mod.add_arguments(p)
    return ap


def main(argv=None) -> int:
    _cap_blas_threads()
    argv = sys.argv[1:] if argv is None else list(argv)
    door = next((a for a in argv if not a.startswith("-")), None)
    mod = _door_module(door) if door in DOORS else None
    ap = _parser(door, mod)
    if door in DOORS and mod is None:
        ap.parse_known_args(argv)               # still honors -h
        raise SystemExit(f"xocall {door}: not built yet in xocall {__version__}")
    args = ap.parse_args(argv)
    if args.command is None:
        ap.print_help()
        return 1
    return int(mod.main(args) or 0)
