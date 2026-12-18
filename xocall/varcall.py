"""Variant sites and per-sample allele counts from alignments: bcftools mpileup piped into bcftools call.

Regions are 1-based closed 'chrom:start-end' strings, as bcftools reads them.
"""
import hashlib
import json
import os
import resource
import shlex
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pysam

from . import refs
from .constants import MIN_MAPQ
from .family import _constants as fc
from .run import find_exe

_TAIL = 20            # stderr lines shown when a command fails
_OTHER_FILES = 16     # files a process holds besides the alignments: standard streams, reference, libraries
_PER_REGION = 6       # files this process holds per region in work: two pipes ends, output, two error files


def _check_open_files(n_bams: int, threads: int) -> None:
    """Exit when the limit on open files (ulimit -n) is too low. The limit is per process: every mpileup
    process opens each alignment file and its index, whatever the number of regions run at a time, so
    fewer threads do not help; fewer samples per call or a higher limit do. The soft limit is first
    raised to the hard limit, which needs no rights."""
    need = max(2 * n_bams + _OTHER_FILES, _PER_REGION * threads + _OTHER_FILES)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < need:
        top = need if hard == resource.RLIM_INFINITY else min(need, hard)
        if top > soft:
            try:
                resource.setrlimit(resource.RLIMIT_NOFILE, (top, hard))
                soft = top
            except (ValueError, OSError):
                pass
    if soft != resource.RLIM_INFINITY and soft < need:
        raise SystemExit(
            f"xocall: variant calling opens {2 * n_bams} files per process ({n_bams} alignment files and their "
            f"indexes), but this shell allows {soft} open files per process. Raise the limit before running "
            f"(ulimit -n {need}; the hard limit here is "
            f"{'unlimited' if hard == resource.RLIM_INFINITY else hard}), or call fewer samples at a time. "
            "Fewer threads do not help: the limit is per process.")


def _indexed_reference(run, ref_fa: str) -> tuple[str, dict]:
    """The reference to read and its sequence lengths. A fresh index beside the user's FASTA is used as it is;
    otherwise the FASTA is linked into the work folder and indexed there, so that nothing is written beside
    the user's file (its folder may be read-only)."""
    for idx in (ref_fa + ".fai",):
        need = [idx] + ([ref_fa + ".gzi"] if ref_fa.endswith((".gz", ".bgz")) else [])
        if all(os.path.exists(x) and os.path.getmtime(x) >= os.path.getmtime(ref_fa) for x in need):
            return ref_fa, refs.read_fai(ref_fa)
    link_dir = os.path.join(run.work, "varcall_ref")
    os.makedirs(link_dir, exist_ok=True)
    link = os.path.join(link_dir, os.path.basename(ref_fa))
    if not (os.path.islink(link) and os.path.realpath(link) == os.path.realpath(ref_fa)):
        for x in (link, link + ".fai", link + ".gzi"):
            if os.path.lexists(x):
                os.remove(x)
        os.symlink(os.path.abspath(ref_fa), link)
        run.log.info(f"indexing {ref_fa} (index kept in {link_dir})")
    return link, refs.read_fai(link)


def regions(sizes: dict, chroms: list, chunk_bp: int) -> list[str]:
    """Split the chromosomes `chroms` (lengths in `sizes`) into regions of at most chunk_bp, in order.
    Each base is in exactly one region. Returns bcftools region strings (1-based, closed)."""
    out = []
    for c in chroms:
        for start in range(0, int(sizes[c]), int(chunk_bp)):                 # start is 0-based
            out.append(f"{c}:{start + 1}-{min(start + int(chunk_bp), int(sizes[c]))}")
    return out


def _mpileup_cmd(ref_fa: str, bam_list: str, region: str) -> list[str]:
    cmd = [find_exe("bcftools"), "mpileup", "-Ou", "-f", ref_fa, "-b", bam_list, "-r", region,
           "-a", "AD,DP", "-q", str(MIN_MAPQ), "-Q", str(fc.MIN_BASEQ), "-d", str(fc.MPILEUP_MAX_DEPTH),
           "--ignore-RG"]                                # one alignment file is one sample
    if fc.MPILEUP_COUNT_ORPHANS:
        cmd.append("-A")
    if fc.MPILEUP_SKIP_INDELS:
        cmd.append("-I")
    return cmd + list(fc.MPILEUP_BAQ)


def _pipe(run, first: list[str], second: list[str], out: str) -> None:
    """Run `first | second`, the result written to `out` (whole or not at all)."""
    line = f"{shlex.join(first)} | {shlex.join(second)}"
    run.log.debug(f"run: {line} > {shlex.quote(out)}")
    tmp = out + ".tmp"
    with open(out + ".err1", "w+") as e1, open(out + ".err2", "w+") as e2, open(tmp, "wb") as fh:
        p1 = subprocess.Popen(first, stdout=subprocess.PIPE, stderr=e1)
        p2 = subprocess.Popen(second, stdin=p1.stdout, stdout=fh, stderr=e2)
        p1.stdout.close()
        rc2, rc1 = p2.wait(), p1.wait()
        if rc1 != 0 or rc2 != 0:
            e1.seek(0)
            e2.seek(0)
            tail = "\n".join((e1.read() + e2.read()).rstrip().splitlines()[-_TAIL:]) or "(no error output)"
            raise SystemExit(f"xocall: command failed (exit {rc1} | {rc2}): {line}\n{tail}")
    os.replace(tmp, out)
    os.remove(out + ".err1")
    os.remove(out + ".err2")


def call(run, ref_fa: str, bams: dict[str, str], chroms: list, threads: int, out_bcf: str) -> str:
    """Call single-nucleotide variants jointly in all samples and write an indexed BCF with GT, AD and DP.

    run      the Run (log, work folder)
    ref_fa   reference FASTA the reads were aligned to
    bams     sample name -> coordinate-sorted BAM or CRAM; the sample columns get these names, in this
             order, whatever the read groups say
    chroms   chromosomes to call
    threads  regions called at the same time (each is one mpileup and one call process)
    out_bcf  output path; its index is written next to it (.csi)
    Regions that finished in an interrupted run with the same inputs are not repeated. Returns out_bcf.
    Open files: each mpileup process holds 2 per sample (alignment and index), so 1000 samples need
    ulimit -n above 2000 whatever the threads; all processes together hold threads x 2 x samples, which
    counts only against the system-wide limit. The limit is checked before anything is run.
    An alignment file without an index is not touched: it is linked into the work folder and indexed there.
    """
    if not bams:
        raise SystemExit("xocall: variant calling needs at least one alignment file")
    for name, path in bams.items():
        if not name or any(ch.isspace() for ch in name):
            raise SystemExit(f"xocall: sample name '{name}' is empty or contains white space")
        if not os.path.exists(path):
            raise SystemExit(f"xocall: alignment file of sample '{name}' not found: {path}")
    if not os.path.exists(ref_fa):
        raise SystemExit(f"xocall: reference not found: {ref_fa}")
    ref_user = ref_fa
    ref_fa, sizes = _indexed_reference(run, ref_user)
    unknown = [c for c in chroms if c not in sizes]
    if unknown:
        raise SystemExit(f"xocall: chromosome '{unknown[0]}' is not in the reference {ref_fa}")
    _check_open_files(len(bams), max(1, int(threads)))
    link_dir = os.path.join(run.work, "varcall_bams")
    use = {}
    for i, (name, path) in enumerate(bams.items()):
        with pysam.AlignmentFile(path, reference_filename=ref_fa) as fh:
            indexed = fh.has_index()
        use[name] = os.path.abspath(path)
        if not indexed:                                  # index a link in the work folder, not the user's folder
            os.makedirs(link_dir, exist_ok=True)
            link = os.path.join(link_dir, f"{i:05d}_{os.path.basename(path)}")
            fresh = [x for x in (link + ".bai", link + ".csi", link + ".crai") if os.path.exists(x)
                     and os.stat(x).st_mtime_ns >= os.stat(path).st_mtime_ns]
            if not (os.path.islink(link) and os.path.realpath(link) == os.path.realpath(path) and fresh):
                for x in (link, link + ".bai", link + ".csi", link + ".crai"):
                    if os.path.lexists(x):
                        os.remove(x)
                os.symlink(os.path.abspath(path), link)
                run.log.info(f"indexing {path} (index kept in {link_dir})")
                run.sh(["samtools", "index", link])
            use[name] = link

    parts_dir = os.path.join(run.work, "varcall_parts")
    regs = regions(sizes, chroms, fc.VARCALL_CHUNK_BP)
    stamp = [[n, os.path.abspath(p), os.stat(p).st_size, os.stat(p).st_mtime_ns] for n, p in bams.items()]
    probe = _mpileup_cmd(os.path.abspath(ref_user), "", "")
    key = hashlib.sha1(json.dumps([os.path.abspath(ref_user), stamp, regs, probe]).encode()).hexdigest()
    key_file = os.path.join(parts_dir, "key")
    if os.path.isdir(parts_dir):
        old = open(key_file).read().strip() if os.path.exists(key_file) else ""
        if old != key:
            shutil.rmtree(parts_dir)
    os.makedirs(parts_dir, exist_ok=True)
    with open(key_file, "w") as fh:
        fh.write(key + "\n")
    bam_list, names = os.path.join(parts_dir, "bams.txt"), os.path.join(parts_dir, "samples.txt")
    with open(bam_list, "w") as fh:
        fh.write("".join(use[n] + "\n" for n in bams))
    with open(names, "w") as fh:
        fh.write("".join(n + "\n" for n in bams))

    run.log.info(f"calling variants: {len(bams)} samples, {len(regs)} regions, {threads} at a time")
    parts = [os.path.join(parts_dir, f"part{i:06d}.bcf") for i in range(len(regs))]
    caller = [find_exe("bcftools"), "call", "-m", "-v", "-Ob"]

    def one(i: int) -> None:
        if not os.path.exists(parts[i]):
            _pipe(run, _mpileup_cmd(ref_fa, bam_list, regs[i]), caller, parts[i])

    with ThreadPoolExecutor(max_workers=max(1, int(threads))) as pool:
        for fut in [pool.submit(one, i) for i in range(len(regs))]:
            fut.result()

    os.makedirs(os.path.dirname(os.path.abspath(out_bcf)), exist_ok=True)
    joined = os.path.join(parts_dir, "joined.bcf")
    part_list = os.path.join(parts_dir, "parts.txt")
    with open(part_list, "w") as fh:
        fh.write("".join(p + "\n" for p in parts))
    run.sh(["bcftools", "concat", "--naive", "-f", part_list, "-o", joined])
    run.sh(["bcftools", "reheader", "-s", names, "-o", out_bcf + ".tmp", joined])
    os.replace(out_bcf + ".tmp", out_bcf)
    run.sh(["bcftools", "index", "-f", out_bcf])
    shutil.rmtree(parts_dir)
    return out_bcf
