"""Reference sequences: .fai sizes, which chromosomes to analyze, and name checks against other files."""
import logging
import os
import re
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


_ACCESSION = re.compile(r"[A-Z]{1,6}_?[0-9]{5,}(\.[0-9]+)?")          # NC_003070.9, CM000663.2, OX123456.1
_NUMBER = re.compile(r"\bchromosome:? +([0-9]{1,3}[A-Za-z]{0,2}|[IVX]{1,5}|[XYZWU]|[A-Z][0-9]{1,2})(?=[,;:\s]|$)")
_PIECE = re.compile(r"scaffold|contig|unlocali[sz]ed|unplaced|alternate|\bpatch\b", re.I)      # part of a chromosome, or a variant of it
_HEADER = 4096      # bytes read before a sequence to see its header line; longer headers get no short name


def short_names(fasta: str, chroms: list[str]) -> dict[str, str]:
    """{accession: 'Chr1'} for sequences of an indexed FASTA that are named by accession and whose header line says
    which chromosome they are ('>NC_029256.1 Oryza sativa ... chromosome 1, IRGSP-1.0', as NCBI writes them). Pieces
    of a chromosome (unlocalized scaffolds) keep their accession. Empty when two sequences would get the same name."""
    wanted = {c for c in chroms if _ACCESSION.fullmatch(c)}
    if not wanted:
        return {}
    at = {}
    with open(fasta + ".fai") as fh:
        for line in fh:
            f = line.split("\t")
            if f[0] in wanted:
                at[f[0]] = int(f[2])
    with open(fasta, "rb") as fh:
        gz = fh.read(2) == b"\x1f\x8b"
    if gz:
        import pysam
        fh = pysam.BGZFile(fasta, "rb")
        # .gzi: number of blocks, then (compressed, uncompressed) start of each but the first, little-endian uint64.
        # (pysam given the index would write it again on closing.)
        block = np.r_[np.zeros((1, 2), dtype=np.int64),
                      np.fromfile(fasta + ".gzi", dtype="<u8")[1:].reshape(-1, 2).astype(np.int64)]
    else:
        fh = open(fasta, "rb")
    out = {}
    with fh:
        for c, offset in at.items():
            start = max(offset - _HEADER, 0)
            if gz:
                i = int(np.searchsorted(block[:, 1], start, side="right")) - 1
                fh.seek(int(block[i, 0]) << 16 | start - int(block[i, 1]))
            else:
                fh.seek(start)
            header = fh.read(offset - start).rstrip(b"\r\n").rsplit(b"\n", 1)[-1].decode(errors="replace")
            m = _NUMBER.search(header) if header.split(None, 1)[:1] == [">" + c] else None
            if m and not _PIECE.search(header, m.end()):
                out[c] = "Chr" + m.group(1)
    return out if len(set(out.values())) == len(out) else {}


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
