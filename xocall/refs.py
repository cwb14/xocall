"""Reference sequences: .fai sizes, which chromosomes to analyze, and name checks against other files."""
import logging
import os
import subprocess

import numpy as np

from . import constants
from .run import find_exe

_EXAMPLES = 3       # names shown in a message: enough to see the naming pattern, short enough to read
_ROUNDING = 1e-12   # relative slack on share x total, so float rounding never drops a set that holds exactly the share


def read_fai(fasta: str) -> dict[str, int]:
    """Sequence name -> length, in reference order. Builds (or refreshes a stale) .fai with samtools."""
    if not os.path.exists(fasta):
        raise SystemExit(f"xocall: reference not found: {fasta}")
    fai = fasta + ".fai"
    if not os.path.exists(fai) or os.path.getmtime(fai) < os.path.getmtime(fasta):
        res = subprocess.run([find_exe("samtools"), "faidx", fasta], capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(f"xocall: could not index {fasta} with samtools faidx:\n{res.stderr.strip()}\n"
                             "A gzipped reference must be compressed with bgzip, and its folder must be writable.")
    sizes = {}
    with open(fai) as fh:
        for line in fh:
            f = line.split("\t")
            sizes[f[0]] = int(f[1])
    if not sizes:
        raise SystemExit(f"xocall: no sequences in {fasta}")
    return sizes


def select_chroms(sizes: dict[str, int], names: list[str] | None) -> list[str]:
    """Chromosomes to analyze. names given: those, in that order (all must exist). Otherwise the longest
    sequences that together hold constants.CHROM_LENGTH_SHARE of the total length, in reference order."""
    if names:
        missing = [n for n in names if n not in sizes]
        if missing:
            raise SystemExit(f"xocall: chromosome(s) not in the reference: {', '.join(missing[:_EXAMPLES])}. "
                             f"The reference has e.g. {', '.join(list(sizes)[:_EXAMPLES])}.")
        return list(dict.fromkeys(names))
    if not sizes:
        raise SystemExit("xocall: the reference has no sequences")
    order = sorted(sizes, key=lambda c: -sizes[c])          # stable: ties keep reference order
    cum = np.cumsum([sizes[c] for c in order], dtype=np.float64)
    need = constants.CHROM_LENGTH_SHARE * cum[-1]
    k = int(np.searchsorted(cum, need * (1 - _ROUNDING), side="left")) + 1
    keep = set(order[:k])
    return [c for c in sizes if c in keep]


def _norm(name: str) -> str:
    n = name.lower()
    return n[3:] if n.startswith("chr") else n


def check_names(ref_names: set[str], other_names: set[str], what: str) -> None:
    """Exit if no sequence name is shared between the reference and `what` (a file), showing three names
    from each side. Names in `what` that the reference lacks are a warning."""
    ref_names, other_names = set(ref_names), set(other_names)
    shared = ref_names & other_names
    if not shared:
        hint = ""
        if {_norm(n) for n in ref_names} & {_norm(n) for n in other_names}:
            hint = " They seem to differ only by a 'chr' prefix or letter case."
        raise SystemExit(
            f"xocall: no sequence names shared between the reference and {what}.{hint}\n"
            f"  reference: {', '.join(sorted(ref_names)[:_EXAMPLES])}\n"
            f"  {what}: {', '.join(sorted(other_names)[:_EXAMPLES])}\n"
            "Rename the sequences on one side so they match (e.g. bcftools annotate --rename-chrs for a VCF).")
    only = sorted(other_names - ref_names)
    if only:
        logging.getLogger("xocall").warning(
            f"{len(only)} sequence(s) in {what} are not in the reference and are ignored "
            f"(e.g. {', '.join(only[:_EXAMPLES])})")


def check_vcf_names(ref_names: set[str], path: str) -> None:
    """check_names for a VCF or BCF: the sequences of its ##contig header lines, or, when the header lists none (as
    some callers and hand-made files write it), those of its index or else of its records, read until one is shared
    with the reference (the whole file only when none is)."""
    import pysam
    ref_names = set(ref_names)
    with pysam.VariantFile(path) as vf:
        names = set(vf.header.contigs)
        if not names and vf.index is not None:
            names = set(vf.index.keys())
        if not names:
            for rec in vf.fetch() if vf.index is not None else vf:
                names.add(rec.chrom)
                if rec.chrom in ref_names:
                    return
    if not names:
        raise SystemExit(f"xocall: {path} lists no sequence: no ##contig header lines and no records")
    check_names(ref_names, names, path)
