"""Samples from a sample sheet (samples.tsv) and/or shortcut flags; file types read from the files themselves.

Sheet: tab-separated, header line with columns sample, role, file and optionally file2 (second FASTQ of a
read pair) and tech. Lines starting with '#' are comments; empty cells or '.' mean "not given". Relative
paths are read from the current folder, else from the sheet's folder. For a VCF/BCF, `sample` names its
column, so one multi-sample VCF can serve several rows.

Shortcuts: {role: [spec, ...]}, built by each command from its input flags. A spec is "path",
"name=path" or "path1,path2" (a read pair). For a VCF, "name=path" takes column `name` and a bare path
takes every column not named elsewhere, each as its own sample with that role.
"""
import gzip
import os
import re
from dataclasses import dataclass

import pysam

ROLES = {
    "genomes": ("line",),
    "family": ("parent1", "parent2", "offspring", "gametes", "relative1", "relative2"),
    "pool": ("parent1", "parent2", "pool", "control"),
}
NEEDED = {"genomes": ("line",), "family": ("offspring", "gametes"), "pool": ("pool",)}
SINGLE = ("parent1", "parent2")
TECHS = ("short", "hifi", "ont", "rna", "rna-long")
_COLUMNS = ("sample", "role", "file", "file2", "tech")
_EXAMPLES = 3       # names shown in a message: enough to see the naming pattern, short enough to read
_LINE = 1 << 16     # bytes read per line piece while sniffing a file type (header lines are far shorter)


@dataclass
class Sample:
    name: str
    role: str
    files: list[str]
    kind: str                     # 'vcf' (VCF/BCF), 'bam' (BAM/CRAM/SAM), 'fastq' or 'fasta'
    tech: str | None = None       # short, hifi, ont, rna, rna-long; None = decide from the reads
    column: str | None = None     # VCF sample column


def _skip_line(fh) -> None:
    """Read past the next newline in pieces, so a very long line never sits in memory whole."""
    while True:
        part = fh.readline(_LINE)
        if not part or part.endswith(b"\n"):
            return


def sniff(path: str) -> str:
    """File type from content (plain, gzip or bgzip): 'vcf', 'bam', 'fastq' or 'fasta'."""
    if not os.path.isfile(path):
        raise SystemExit(f"xocall: file not found: {path}")
    if os.path.getsize(path) == 0:
        raise SystemExit(f"xocall: file is empty: {path}")
    with open(path, "rb") as fh:
        head = fh.read(4)
    if head.startswith(b"CRAM"):
        return "bam"
    try:
        with (gzip.open if head[:2] == b"\x1f\x8b" else open)(path, "rb") as fh:
            first = fh.readline(_LINE)
            if first.startswith(b"BAM\x01"):
                return "bam"
            if first.startswith(b"BCF\x02") or first.startswith(b"##fileformat=VCF"):
                return "vcf"
            if re.match(rb"@(HD|SQ|RG|PG|CO)\t", first):
                return "bam"
            if first.startswith(b">"):
                return "fasta"
            if first.startswith(b"@"):
                if not first.endswith(b"\n"):
                    _skip_line(fh)
                _skip_line(fh)                          # the sequence line, however long
                if fh.readline(_LINE).startswith(b"+"):
                    return "fastq"
    except (OSError, EOFError) as e:
        raise SystemExit(f"xocall: cannot read {path}: {e}")
    raise SystemExit(f"xocall: cannot tell the type of {path}: expected VCF/BCF, BAM/CRAM/SAM, FASTQ or "
                     "FASTA (plain or gzipped)")


def _resolve(path: str, base: str | None, where: str) -> str:
    if os.path.exists(path):
        return os.path.abspath(path)
    if base and not os.path.isabs(path) and os.path.exists(os.path.join(base, path)):
        return os.path.join(base, path)
    raise SystemExit(f"xocall: file not found: {path} ({where})")


def _stem(path: str, pair: bool) -> str:
    b = os.path.basename(path)
    b = re.sub(r"\.b?gz$", "", b)
    root, ext = os.path.splitext(b)
    b = root if ext else b
    return re.sub(r"[._]R?1$", "", b) if pair else b


def _read_sheet(sheet: str) -> list[dict]:
    if not os.path.isfile(sheet):
        raise SystemExit(f"xocall: sample sheet not found: {sheet}")
    base = os.path.dirname(os.path.abspath(sheet))
    header, specs = None, []
    with open(sheet) as fh:
        for ln, line in enumerate(fh, 1):
            line = line.rstrip("\r\n")
            if not line.strip() or line.startswith("#"):
                continue
            f = [x.strip() for x in line.split("\t")]
            if header is None:
                header = [x.lower() for x in f]
                missing = [c for c in _COLUMNS[:3] if c not in header]
                unknown = [c for c in header if c not in _COLUMNS]
                if missing or unknown:
                    raise SystemExit(f"xocall: {sheet}: the header needs tab-separated columns sample, role, file "
                                     f"(optional: file2, tech); missing: {', '.join(missing) or '-'}; "
                                     f"unknown: {', '.join(unknown) or '-'}")
                continue
            if len(f) > len(header):
                raise SystemExit(f"xocall: {sheet} line {ln}: more fields than header columns")
            row = {k: (v if v not in ("", ".") else None) for k, v in zip(header, f + [""] * len(header))}
            where = f"{sheet} line {ln}"
            if not (row["sample"] and row["role"] and row["file"]):
                raise SystemExit(f"xocall: {where}: sample, role and file are required")
            files = [_resolve(row["file"], base, where)]
            if row.get("file2"):
                files.append(_resolve(row["file2"], base, where))
            specs.append(dict(name=row["sample"], role=row["role"], files=files,
                              tech=row.get("tech"), where=where))
    if header is None:
        raise SystemExit(f"xocall: sample sheet is empty: {sheet}")
    return specs


def _shortcut_specs(shortcuts: dict) -> list[dict]:
    specs = []
    for role, items in shortcuts.items():
        for item in items or []:
            item = str(item)
            name = None
            if not os.path.exists(item) and "=" in item:
                name, item = item.split("=", 1)
            parts = [item] if os.path.exists(item) else item.split(",")
            where = f"input for role {role}"
            files = [_resolve(p, None, where) for p in parts]
            specs.append(dict(name=name, role=role, files=files, tech=None, where=where))
    return specs


def load(sheet: str | None, shortcuts: dict, door: str | None = None, repeats: bool = False) -> list[Sample]:
    """Samples from the sheet and the shortcuts. Checks that files exist, file types, VCF columns, tech
    values, and roles: those of `door` ('genomes', 'family' or 'pool'; None accepts any door's roles),
    at least one sample in the door's main role, and at most one parent1 and one parent2.
    repeats: a name may appear on several rows with the same role (several libraries of one individual,
    returned as separate Samples with that name); the same VCF column of the same file twice stays an error."""
    allowed = ROLES[door] if door else tuple(dict.fromkeys(r for rs in ROLES.values() for r in rs))
    specs = (_read_sheet(sheet) if sheet else []) + _shortcut_specs(shortcuts or {})
    for s in specs:
        if s["role"] not in allowed:
            raise SystemExit(f"xocall: unknown role '{s['role']}' ({s['where']}); "
                             f"{('xocall ' + door) if door else 'xocall'} takes: {', '.join(allowed)}")
        if s["tech"] is not None:
            s["tech"] = s["tech"].lower()
            if s["tech"] not in TECHS:
                raise SystemExit(f"xocall: unknown tech '{s['tech']}' ({s['where']}); use one of "
                                 f"{', '.join(TECHS)} or leave it empty")
        s["kind"] = sniff(s["files"][0])
        if len(s["files"]) > 1 and (s["kind"] != "fastq" or len(s["files"]) > 2
                                    or sniff(s["files"][1]) != "fastq"):
            raise SystemExit(f"xocall: a second file is only for the second FASTQ of a read pair ({s['where']})")
    named = {(s["files"][0], s["name"]) for s in specs if s["kind"] == "vcf" and s["name"]}
    out = []
    for s in specs:
        base = dict(role=s["role"], files=s["files"], kind=s["kind"], tech=s["tech"])
        if s["kind"] != "vcf":
            out.append(Sample(name=s["name"] or _stem(s["files"][0], len(s["files"]) > 1), **base))
            continue
        with pysam.VariantFile(s["files"][0]) as vf:
            cols = list(vf.header.samples)
        if s["name"]:
            if s["name"] not in cols:
                raise SystemExit(f"xocall: sample '{s['name']}' is not a column of {s['files'][0]} ({s['where']}); "
                                 f"its columns are e.g. {', '.join(cols[:_EXAMPLES]) or 'none'}")
            out.append(Sample(name=s["name"], column=s["name"], **base))
        else:
            rest = [c for c in cols if (s["files"][0], c) not in named]
            if not rest:
                raise SystemExit(f"xocall: {s['files'][0]} has no sample columns left for role {s['role']}")
            out += [Sample(name=c, column=c, **base) for c in rest]
    if not out:
        raise SystemExit("xocall: no samples given: use -s samples.tsv or the input flags")
    seen = {}
    for s in out:
        if s.name in seen:
            first = seen[s.name]
            if not repeats:
                raise SystemExit(f"xocall: sample name '{s.name}' is given twice; give each sample one name "
                                 "(name=path for input flags)")
            if first.role != s.role:
                raise SystemExit(f"xocall: sample '{s.name}' is given with two roles ({first.role}, {s.role}); "
                                 "rows of one individual must share its role")
            if s.kind == "vcf" and first.kind == "vcf" and s.files[0] == first.files[0] and s.column == first.column:
                raise SystemExit(f"xocall: sample '{s.name}' names the same VCF column of {s.files[0]} twice")
        else:
            seen[s.name] = s
    if door:
        roles = [s.role for s in {s.name: s for s in out}.values()]
        if not any(r in roles for r in NEEDED[door]):
            raise SystemExit(f"xocall {door}: needs at least one sample with role {' or '.join(NEEDED[door])}")
        for r in SINGLE:
            if roles.count(r) > 1:
                raise SystemExit(f"xocall {door}: only one sample can have role {r}")
    return out
