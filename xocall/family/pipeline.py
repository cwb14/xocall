"""xocall family: crossovers per meiosis from the offspring of a cross (f1, f2, bc, ril, dh) or from single
gametes.

Inputs are VCF/BCF columns, reads (FASTQ or BAM: mapped, then called jointly), parental assemblies or reads
standing in for a parental VCF column, and barcoded single-cell BAMs of gametes. Per chromosome: allele
counts at the variant sites (work/obs.<chrom>.npz), markers by class (markers.classify), phased tracks
(phase.phase_chrom), parent names per phased segment from relatives (phase.assign_parents_segments), then
the crossovers of each offspring along each track (call.call_chrom), the planted-crossover power test
(power.planted). Over the whole run: duplicate samples, sample flags and shared sites (qc), exposure per
track, segregation ratios, outputs and the report step. Several rows of one sample name in the sheet are
libraries of one individual: their reads are summed per site.
"""
import concurrent.futures as cf
import importlib
import json
import math
import multiprocessing as mp
import os
import pickle

import numpy as np
import pandas as pd
import pysam

from .. import constants, layout, model, refs, samplesheet
from ..biology import landscape
from ..run import Run
from . import _constants as fc
from . import call, markers, observe, phase, power, qc

SAMPLE_COLUMNS = ["sample", "role", "crossovers", "crossovers_flagged", "short_tracts", "informative_loci",
                  "informative_reads", "observed_bp", "wrong_share", "mixed_p", "het_p", "count_p", "flags",
                  "flag_note", "duplicate_of"]
MARKER_COLUMNS = ["chrom", "pos", "class", "track", "phase", "status"]
CROSS_CHOICES = ("auto",) + tuple(markers.CROSSES)
MEIOSES_PER_UNIT = {"f1": 2, "f2": 2, "ril": 2, "bc": 1, "dh": 1, "gametes": 1}   # summed over its tracks
SHORT_NOTE = (
    "# kind: short = the loci flanking the stretch are less than 10 kb apart: a conversion tract or an error;\n"
    "# undecided = they leave room for two crossovers, but the loci that support the stretch lie within 10 kb (one\n"
    "# gene or tag), so it may as well be a tract or an artifact. Neither kind is counted as crossovers; run.json\n"
    "# gives the map length the undecided ones could add (undecided_map_cm)\n")
_COUNTS_VERSION = 9               # raised whenever the cached step 'counts' or 'calls' would come out different:
_CALLS_VERSION = 12                # folders written by earlier code are recomputed from that step on, never reused
_SEED = 1                         # fixed seed: the planted crossovers are the same in every run
_READ_LEN_SAMPLE = 1000           # reads looked at for the read length of a BAM


def add_arguments(p) -> None:
    p.add_argument("-r", "--ref", required=True, metavar="FASTA", help="reference genome (FASTA with .fai)")
    p.add_argument("-s", "--samples", metavar="TSV",
                   help="sample sheet: columns sample, role (parent1, parent2, offspring, gametes, relative1, "
                        "relative2), file (VCF/BCF, FASTQ, BAM, or a parent's assembly), optional file2, tech")
    p.add_argument("--vcf", action="append", metavar="FILE",
                   help="VCF/BCF of the family; columns not named by --parents or --relative1/2 are offspring; "
                        "repeatable")
    p.add_argument("--parents", metavar="A,B",
                   help="parent 1 and parent 2: VCF column names (or files); '.' for one not given. With one parent of "
                        "an inbred cross the other is assumed to carry the other allele at every site, which lets "
                        "false markers in; give both where you can. If the reference genome is one of the parents, "
                        "its FASTA can be given as that parent")
    p.add_argument("--relative1", metavar="X", help="a relative of parent 1 (VCF column or file), to name the "
                                                    "parents when they are not given")
    p.add_argument("--relative2", metavar="Y", help="a relative of parent 2, as --relative1")
    p.add_argument("--gametes", action="append", metavar="BAM",
                   help="barcoded single-cell BAM (CB tag) of gametes of one F1; repeatable")
    p.add_argument("-o", "--outdir", required=True, metavar="DIR", help="output folder")
    p.add_argument("--cross", default="auto", choices=CROSS_CHOICES,
                   help="design: f1 (two heterozygous parents), f2, bc (backcross), ril, dh, gametes. Needed for reads "
                        "of offspring without both parents; else auto infers it and stops when the data cannot tell "
                        "[auto]")
    p.add_argument("--keep-sample", action="append", metavar="NAME[,NAME...]",
                   help="count these offspring whatever the sample checks say (too_little_data, mixed_sample, "
                        "outlier_count, not_inbred, duplicate); their flags stay in samples.tsv, marked kept; "
                        "repeatable. Names of cells in a barcoded BAM are checked once the cells are counted")
    p.add_argument("-t", "--threads", type=int, default=4, metavar="N", help="threads [4]")
    p.add_argument("--chroms", metavar="A,B",
                   help="chromosomes to analyze [the sequences holding 95%% of the reference]")
    p.add_argument("--features", action="append", metavar="FILE",
                   help="GFF3 or BED of features (genes, repeats) for the report; repeatable")
    p.add_argument("--window", type=int, metavar="BP", help="landscape window in bp [chosen from the data]")


# ---------------------------------------------------------------------------------------------------
# samples and sources

def _spec(value: str, vcfs: list[str]) -> list[str]:
    """A column name of the VCFs becomes name=vcf for every VCF that holds it (a VCF split by chromosome names the
    sample in each part; its rows are summed as one individual); a path or name=path stays as it is."""
    if "=" in value or os.path.exists(value):
        return [value]
    found = []
    for v in vcfs:
        with pysam.VariantFile(v) as vf:
            if value in vf.header.samples:
                found.append(f"{value}={v}")
    if not found:
        raise SystemExit(f"xocall family: '{value}' is neither a file nor a column of the VCF given with --vcf")
    return found


def _samples(args) -> list:
    vcfs = list(args.vcf or [])
    parents = [x.strip() for x in args.parents.split(",")] if args.parents else []
    if parents and len(parents) != 2:
        raise SystemExit("xocall family: --parents takes two names, A,B ('.' for one not given)")
    shortcuts = {"offspring": vcfs, "gametes": list(args.gametes or [])}
    for role, value in (("parent1", parents[0] if parents else None), ("parent2", parents[1] if parents else None),
                        ("relative1", args.relative1), ("relative2", args.relative2)):
        if value and value != ".":
            shortcuts[role] = _spec(value, vcfs)
    samples = samplesheet.load(args.samples, shortcuts, door="family", repeats=True)
    kinds = {}
    for s in samples:
        kinds.setdefault(s.name, []).append(_KIND.get(s.kind, s.kind) if s.role != "gametes" else "barcoded gametes")
    for name, k in kinds.items():
        if len(set(k)) > 1:
            raise SystemExit(f"xocall family: {name} is given as {' and as '.join(dict.fromkeys(k))}; rows of one name "
                             "are libraries of one individual and are summed, so they must all be reads or all VCF "
                             f"columns. Keep one kind for {name}, or give the other under its own name")
    return samples


def _kept_names(args, offspring: list[str]) -> list[str]:
    """Offspring named with --keep-sample, each once; a name that is no offspring of the run is an error."""
    names = list(dict.fromkeys(x.strip() for v in (args.keep_sample or []) for x in v.split(",") if x.strip()))
    bad = [x for x in names if x not in set(offspring)]
    if bad:
        more = f" and {len(offspring) - 20:,} more" if len(offspring) > 20 else ""
        raise SystemExit(f"xocall family: --keep-sample: {', '.join(bad)} is not an offspring of this run; the "
                         f"offspring are {', '.join(offspring[:20])}{more}")
    return names


def _check_size(samples: list, cross: str) -> str | None:
    """Refuse a family too small for its design before anything is mapped (phase.phase_chrom would refuse it after).
    Returns a warning when that depends on the design still to be inferred. The cells of a barcoded BAM are not known
    yet."""
    if any(s.role == "gametes" and s.kind == "bam" for s in samples):
        return None
    n = len({s.name for s in samples if s.role in ("offspring", "gametes")})
    parents = {s.role for s in samples} & {"parent1", "parent2"}
    need = phase.min_family_size(fc.ERROR_PRIOR)
    if n < fc.MIN_PHASE_OFFSPRING and (cross == "f1" or (not parents and cross != "bc")):
        raise SystemExit(f"xocall family: {n} offspring cannot show which alleles travel together; give at least "
                         f"{fc.MIN_PHASE_OFFSPRING} offspring" + ("" if parents else ", or data of the parents of an "
                                                                  "inbred cross"))
    if parents or n >= need or cross not in ("f1", "auto"):
        return None
    few = (f"{n} offspring are too few to tell two outbred parents (cross f1) apart without data of a parent: at least "
           f"{need} are needed. Add a parent (role parent1 or parent2) or more offspring")
    if cross == "f1":
        raise SystemExit(f"xocall family: {few}")
    return few + "; this run goes on only if the cross turns out to be another one"


def _need_cross(samples: list, cross: str) -> None:
    """Ask for the cross type before anything is mapped. Reads of a family without both parents seldom show it, and mapping
    them first takes hours. Called variants (VCF) are quick to read, so there the data are asked."""
    if (cross != "auto" or {s.role for s in samples} >= {"parent1", "parent2"}
            or not any(s.role == "offspring" and s.kind in ("fastq", "bam") for s in samples)):
        return
    raise SystemExit("xocall family: which cross is this? Reads of the offspring without both parents seldom show it. "
                     "Add one of these to the command:\n"
                     "  --cross f2    offspring of a selfed (or intercrossed) F1\n"
                     "  --cross bc    backcross: F1 x one of its parents\n"
                     "  --cross ril   recombinant inbred lines\n"
                     "  --cross dh    doubled haploids\n"
                     "  --cross f1    outcross: offspring of two heterozygous parents")


def _parents_note(samples: list, cross: str) -> str | None:
    """What a run of an inbred cross with one parent takes for granted, for the log and run.json."""
    given = {s.role: s.name for s in samples if s.role in ("parent1", "parent2")}
    if len(given) != 1 or cross in ("f1", "auto"):
        return None
    (role, name), = given.items()
    other = "parent2" if role == "parent1" else "parent1"
    return (f"only {name} ({role}) is given: wherever {name} shows an allele, {other} is assumed to carry the other "
            "one. Sites where that is wrong, mostly repeats that the offspring's reads place together, can make false "
            f"crossovers. Data of {other} show which sites differ; if the reference genome is {other}, its FASTA can "
            f"be given as {other}")


_KIND = {"vcf": "a VCF column", "fasta": "an assembly", "fastq": "reads", "bam": "reads"}


def _read_len(bams: list[str], ref: str) -> int:
    lens = []
    for b in bams:
        with pysam.AlignmentFile(b, reference_filename=ref) as fh:       # ref: to decode a CRAM
            for i, r in enumerate(fh.fetch(until_eof=True)):
                if i >= _READ_LEN_SAMPLE:
                    break
                if r.query_length:
                    lens.append(r.query_length)
    return int(np.median(lens)) if lens else fc.READ_LEN_DEFAULT


def _track_npz(run, ref, s, chroms, threads) -> str:
    """Callable bases and SNVs of a parent or relative given as an assembly or as reads."""
    from ..align import asm_to_paf, reads_to_bam
    from ..genomes import paf_tracks, read_tracks
    out = os.path.join(run.work, f"track.{s.name}.npz")
    step = f"track_{s.name}"
    if run.stage(step, [ref] + s.files, dict(chroms=chroms, kind=s.kind)) and os.path.exists(out):
        return out
    if s.kind == "fasta":
        paf = asm_to_paf(run, ref, s.files[0], os.path.join(run.work, f"{s.name}.paf.gz"), threads)
        paf_tracks.paf_to_track(paf, chroms, out)
    else:
        bam = s.files[0] if s.kind == "bam" else reads_to_bam(
            run, ref, s.files, s.tech, os.path.join(run.work, f"{s.name}.bam"), threads)
        read_tracks.bam_to_track(bam, ref, chroms, out, threads)
    run.done(step)
    return out


def _sources(run, ref, samples, chroms, threads) -> dict:
    """Where every sample's counts come from: {'vcf': {path: [(column, name)]}, 'tracks': {name: npz},
    'gametes': [(name, bam)], 'read_len': bp}."""
    from ..align import reads_to_bam
    from .. import varcall
    vcf, tracks, gametes, bams, names = {}, {}, [], {}, {}
    reads = [s for s in samples if s.kind in ("bam", "fastq") and s.role != "gametes"]
    offspring_reads = any(s.role == "offspring" for s in reads)
    has_vcf = any(s.kind == "vcf" for s in samples)
    for s in samples:
        lib = names[s.name] = names.get(s.name, -1) + 1        # several rows of one name: libraries of one individual
        key = s.name if lib == 0 else f"{s.name}.lib{lib}"
        parent_track = s.kind != "vcf" and has_vcf and not offspring_reads
        if lib and (s.role == "gametes" or s.kind == "fasta" or parent_track):
            raise SystemExit(f"xocall family: {s.name} is given twice; repeated rows are read libraries or VCF columns "
                             "of one individual, not assemblies, barcoded gamete files or parent read tracks")
        if s.kind == "vcf":
            vcf.setdefault(os.path.abspath(s.files[0]), []).append((s.column, s.name))
        elif s.role == "gametes":
            if s.kind != "bam":
                raise SystemExit(f"xocall family: gametes sample {s.name} must be a barcoded BAM (cell tag CB), "
                                 f"got {s.kind}: {s.files[0]}")
            gametes.append((s.name, s.files[0]))
        elif s.kind == "fasta":
            if s.role not in ("parent1", "parent2", "relative1", "relative2"):
                raise SystemExit(f"xocall family: an assembly can stand in for a parent or relative only, not for "
                                 f"{s.role} {s.name}")
            tracks[s.name] = _track_npz(run, ref, s, chroms, threads)
        elif offspring_reads or not has_vcf:
            bams[key] = (s.name, s.files[0] if s.kind == "bam" else reads_to_bam(
                run, ref, s.files, s.tech, os.path.join(run.work, f"{key}.bam"), threads))
        else:
            tracks[s.name] = _track_npz(run, ref, s, chroms, threads)
    read_len = (_read_len([b for _, b in bams.values()] + [b for _, b in gametes], ref) if (bams or gametes)
                else fc.READ_LEN_DEFAULT)
    if bams:
        bcf = os.path.join(run.work, "variants.bcf")
        run.log.info(f"calling variants in {len(bams)} read samples")
        varcall.call(run, ref, {k: b for k, (_, b) in bams.items()}, chroms, threads, bcf)
        vcf.setdefault(bcf, []).extend((k, n) for k, (n, _) in bams.items())
    if not vcf and not tracks:
        raise SystemExit("xocall family: no variant sites: give a VCF, reads or parental assemblies")
    return dict(vcf=vcf, tracks=tracks, gametes=gametes, read_len=read_len)


# ---------------------------------------------------------------------------------------------------
# allele counts of one chromosome

def _dense(x) -> np.ndarray:
    return x.toarray() if hasattr(x, "toarray") else np.asarray(x)


def _merge(obs_list: list, chrom: str):
    """Counts of several sources side by side, on the union of their sites. A source without a site, or with
    other alleles there, gives no reads. Genotype-only sources get a `called` mask."""
    if len(obs_list) == 1:
        return obs_list[0]
    samples = [s for o in obs_list for s in o.samples]
    full = [o for o in obs_list if o.pos.size]
    pos = np.unique(np.concatenate([o.pos for o in full])) if full else np.zeros(0, np.int64)
    ref = np.full(pos.size, "N", dtype="U1")
    alt = np.full(pos.size, "N", dtype="U1")
    for o in reversed(full):
        i = np.searchsorted(pos, o.pos)
        ref[i], alt[i] = o.ref, o.alt
    ar = np.zeros((pos.size, len(samples)), np.int32)
    aa = np.zeros_like(ar)
    called = np.zeros(ar.shape, dtype=bool)
    col, skipped, ploidy = 0, {}, []
    for o in obs_list:
        k = len(o.samples)
        if o.pos.size:
            i = np.searchsorted(pos, o.pos)
            same = (ref[i] == o.ref) & (alt[i] == o.alt)
            ar[i[same], col:col + k] = _dense(o.ad_ref)[same]
            aa[i[same], col:col + k] = _dense(o.ad_alt)[same]
            own = getattr(o, "called", None)
            if own is not None:
                called[i[same], col:col + k] = np.asarray(own)[same]
            elif o.gt_only:
                called[i[same], col:col + k] = True
        for key, v in o.skipped.items():
            skipped[key] = skipped.get(key, 0) + v
        ploidy.append(np.asarray(o.ploidy))
        col += k
    gt_only = all(o.gt_only for o in full) if full else False
    out = observe.Obs(chrom, pos.astype(np.int64), ref, alt, ar, aa, samples, skipped, np.concatenate(ploidy), gt_only)
    out.called = called if (called.any() and not gt_only) else None
    return out


def _collapse(o):
    """Several libraries of one individual (one name on several columns) become one column: read counts summed
    per site, called where any library is called."""
    names = list(o.samples)
    if len(set(names)) == len(names):
        return o
    uniq = list(dict.fromkeys(names))
    col = np.array([uniq.index(n) for n in names])
    ar, aa = _dense(o.ad_ref), _dense(o.ad_alt)
    r = np.zeros((ar.shape[0], len(uniq)), np.int32)
    a = np.zeros_like(r)
    np.add.at(r.T, col, ar.T)
    np.add.at(a.T, col, aa.T)
    ploidy = np.asarray(o.ploidy)
    first = [names.index(n) for n in uniq]
    out = observe.Obs(o.chrom, o.pos, o.ref, o.alt, r, a, uniq, dict(o.skipped),
                      ploidy[first] if ploidy.size == len(names) else ploidy, o.gt_only)
    called = getattr(o, "called", None)
    if called is not None:
        c = np.zeros(r.shape, dtype=bool)
        np.logical_or.at(c.T, col, np.asarray(called).T)
        out.called = c
    else:
        out.called = None
    return out


_B2I = {"A": 0, "C": 1, "G": 2, "T": 3}


def _track_obs(npz: str, name: str, chrom: str, pos: np.ndarray, alt: np.ndarray):
    """Genotype of a parent given as an assembly or reads at the sites: alternative where it carries that SNV,
    reference where its bases are callable without an SNV, heterozygous at its heterozygous sites (reads),
    nothing elsewhere. Counts stand for genotype calls (constants.GT_PSEUDO_DEPTH reads)."""
    d = constants.GT_PSEUDO_DEPTH
    r = np.zeros((pos.size, 1), np.int32)
    a = np.zeros_like(r)
    with np.load(npz, allow_pickle=False) as z:
        if f"{chrom}|bs" in z.files and pos.size:
            bs, be = z[f"{chrom}|bs"], z[f"{chrom}|be"]
            sp, sa = z[f"{chrom}|snv_pos"], z[f"{chrom}|snv_alt"]
            hp = z[f"{chrom}|het_pos"] if f"{chrom}|het_pos" in z.files else np.zeros(0, np.int64)
            j = np.searchsorted(bs, pos, side="right") - 1
            ok = (j >= 0) & (pos < be[np.maximum(j, 0)])
            k = np.searchsorted(sp, pos)
            snv = (k < sp.size) & (sp[np.minimum(k, sp.size - 1)] == pos) if sp.size else np.zeros(pos.size, bool)
            code = np.array([_B2I.get(str(x).upper(), 9) for x in alt])
            match = snv & (sa[np.minimum(k, max(sp.size - 1, 0))] == code) if sp.size else snv
            het = np.isin(pos, hp)
            r[ok & ~snv & ~het, 0] = d
            a[ok & match, 0] = d
            r[ok & het, 0] = d // 2
            a[ok & het, 0] = d - d // 2
    o = observe.Obs(chrom, pos, np.zeros(pos.size, "U1"), alt, r, a, [name], {}, None, True)
    return o


def _sites_from_tracks(tracks: dict, chrom: str, ref: str):
    """Sites (pos, ref, alt) where a parent given as an assembly or reads carries an SNV."""
    pos, alt = [], []
    for npz in tracks.values():
        with np.load(npz, allow_pickle=False) as z:
            if f"{chrom}|snv_pos" in z.files:
                pos.append(z[f"{chrom}|snv_pos"])
                alt.append(z[f"{chrom}|snv_alt"])
    if not pos:
        return np.zeros(0, np.int64), np.zeros(0, "U1"), np.zeros(0, "U1")
    p, a = np.concatenate(pos).astype(np.int64), np.concatenate(alt)
    p, first = np.unique(p, return_index=True)
    a = np.array(["ACGTN"[min(int(x), 4)] for x in a[first]], dtype="U1")
    with pysam.FastaFile(ref) as fa:
        seq = fa.fetch(chrom).upper()
    rb = np.array([seq[i] for i in p], dtype="U1")
    keep = (a != "N") & (rb != a)
    return p[keep], rb[keep], a[keep]


def _obs_job(job: dict) -> dict:
    """Allele counts of one chromosome from every source, saved to job['out']; returns a thinned copy for
    inferring the technology and the cross."""
    chrom = job["chrom"]
    parts, usable = [], {}
    for path, cols in job["vcf"].items():
        o = observe.read_vcf_chrom(path, chrom, [c for c, _ in cols])
        o.samples = [n for _, n in cols]
        usable[path] = [int(o.pos.size), o.skipped["multiallelic"], o.skipped["not_snv"]]
        parts.append(o)
    merged = _merge(parts, chrom) if parts else None
    if merged is None:
        p, rb, ab = _sites_from_tracks(job["tracks"], chrom, job["ref"])
        merged = observe.Obs(chrom, p, rb, ab, np.zeros((p.size, 0), np.int32), np.zeros((p.size, 0), np.int32), [],
                             {}, np.zeros(0, np.int8), True)
    pieces = [merged]
    for name, npz in job["tracks"].items():
        t = _track_obs(npz, name, chrom, merged.pos, merged.alt)
        t.ref = merged.ref
        pieces.append(t)
    if job["gametes"]:
        sites = pd.DataFrame({"chrom": chrom, "pos": merged.pos, "ref": merged.ref, "alt": merged.alt})
        for sample, bam in job["gametes"]:
            g = observe.barcoded_counts(bam, chrom, sites, ref_fa=job["ref"])
            if len(job["gametes"]) > 1:
                g.samples = [f"{sample}_{c}" for c in g.samples]
            ar, aa = np.zeros((merged.pos.size, len(g.samples)), np.int32), np.zeros((merged.pos.size, len(g.samples)), np.int32)
            i = np.searchsorted(merged.pos, g.pos)
            ar[i], aa[i] = _dense(g.ad_ref), _dense(g.ad_alt)
            pieces.append(observe.Obs(chrom, merged.pos, merged.ref, merged.alt, ar, aa, list(g.samples),
                                      dict(g.skipped), np.asarray(g.ploidy), False))
    obs = _collapse(_merge(pieces, chrom) if len(pieces) > 1 else merged)
    called = getattr(obs, "called", None)
    arrays = dict(pos=obs.pos, ref=obs.ref, alt=obs.alt, ad_ref=_dense(obs.ad_ref), ad_alt=_dense(obs.ad_alt),
                  samples=np.array(obs.samples, dtype=str), ploidy=np.asarray(obs.ploidy, dtype=np.int8),
                  gt_only=np.array(obs.gt_only), skipped=np.array(json.dumps(obs.skipped)),
                  usable=np.array(json.dumps(usable)))
    if called is not None:
        arrays["called"] = called
    tmp = job["out"] + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, job["out"])
    return dict(chrom=chrom, thin=_thinned(obs, job["thin"]))


def _thinned(obs, n: int):
    """Every k-th site, at most about n sites: enough to infer the technology and the cross."""
    every = max(1, obs.pos.size // max(n, 1))
    thin = observe.Obs(obs.chrom, obs.pos[::every], obs.ref[::every], obs.alt[::every], _dense(obs.ad_ref)[::every],
                       _dense(obs.ad_alt)[::every], list(obs.samples), dict(obs.skipped), obs.ploidy, obs.gt_only)
    called = getattr(obs, "called", None)
    thin.called = called[::every] if called is not None else None
    return thin


def _load_obs(path: str, chrom: str):
    with np.load(path, allow_pickle=False) as z:
        o = observe.Obs(chrom, z["pos"], z["ref"], z["alt"], z["ad_ref"], z["ad_alt"], [str(s) for s in z["samples"]],
                        json.loads(str(z["skipped"])), z["ploidy"], bool(z["gt_only"]))
        o.called = z["called"] if "called" in z.files else None
    return o


def _unusable_files(obs_paths: list, vcfs: dict) -> list[str]:
    """One sentence for every VCF without a single usable site on the analyzed chromosomes."""
    total = {p: np.zeros(3, np.int64) for p in vcfs}
    for path in obs_paths:
        with np.load(path, allow_pickle=False) as z:
            for p, n in json.loads(str(z["usable"])).items():
                total[p] += n
    out = []
    for p, (kept, multi, other) in total.items():
        if kept == 0:
            names = [n for _, n in vcfs[p]]
            who = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
            out.append(f"{p} has no usable site on the analyzed chromosomes ({multi:,} with more than two alleles, "
                       f"{other:,} that are not SNVs), so it says nothing about {who}. Only SNVs with two alleles "
                       "are used")
    return out


def _segregating(o) -> bool:
    """Whether any two samples show different alleles at a site (reads of only one allele each)."""
    if not o.pos.size or len(o.samples) < 2:
        return False
    r, a = _dense(o.ad_ref), _dense(o.ad_alt)
    return bool(((r > 0).any(axis=1) & (a > 0).any(axis=1)).any())


# ---------------------------------------------------------------------------------------------------
# calling one chromosome

def _segment_names(ab: list, m, got: dict) -> dict:
    """{(track, segment): parent} for the segments of 'A' / 'B' that a relative named. Where a segment of one
    track and an overlapping segment of the other got the same parent, neither is named (one of them must be
    wrong)."""
    spans = {}
    for t in ab:
        p, seg = m.pos[np.asarray(t.idx)], call.marker_segments(t)
        for sid in np.unique(seg):
            q = p[seg == sid]
            spans[(t.name, int(sid))] = (int(q.min()), int(q.max()) + 1)
    named = {k: v for k, v in got.items() if v in ("parent1", "parent2") and k in spans}
    clash = {k for k in named for j in named if k[0] != j[0] and named[k] == named[j]
             and spans[k][0] < spans[j][1] and spans[j][0] < spans[k][1]}
    return {k: v for k, v in named.items() if k not in clash}


def _phased(m, tracks, names: dict, cross: str) -> dict:
    """Locus-level evidence of every track for work/phased.<chrom>.npz (see evidence contract)."""
    pos, trk, calls = [], [], []
    n = len(m.samples)
    for t in tracks:
        if not len(t.idx):
            continue
        idx = np.asarray(t.idx)
        loc = m.locus[idx]
        start = np.r_[0, np.flatnonzero(np.diff(loc)) + 1]
        xs = m.x[idx].astype(np.float64) * (1.0 - 2.0 * np.asarray(t.phase, np.float64))[:, None]
        v = np.add.reduceat(xs, start, axis=0)
        c = np.sign(v).astype(np.int8)
        if cross in call.COMBINED:
            both = ((m.k[idx] > 0) & (m.n[idx] - m.k[idx] > 0)).astype(np.int64)
            c = np.where(np.add.reduceat(both, start, axis=0) > 0, 2, c).astype(np.int8)
        pos.append(m.pos[idx][start])
        seg = call.marker_segments(t)[start]
        trk += [call.segment_label(cross, t.name, sid, names) for sid in seg]
        calls.append(c)
    if not pos:
        return dict(pos=np.zeros(0, np.int64), track=np.zeros(0, dtype=str), units=np.array(m.samples, dtype=str),
                    call=np.zeros((0, n), np.int8))
    p = np.concatenate(pos).astype(np.int64)
    o = np.argsort(p, kind="stable")
    return dict(pos=p[o], track=np.array(trk, dtype=str)[o], units=np.array(m.samples, dtype=str),
                call=np.concatenate(calls)[o])


def _marker_rows(m, tracks, names: dict, cross: str) -> pd.DataFrame:
    track = np.full(m.pos.size, ".", dtype=object)
    ph = np.full(m.pos.size, ".", dtype=object)
    for t in tracks:
        track[np.asarray(t.idx)] = [call.segment_label(cross, t.name, sid, names) for sid in call.marker_segments(t)]
        ph[np.asarray(t.idx)] = np.asarray(t.phase).astype(str)
    reason = m.reason if m.reason is not None else np.full(m.pos.size, "", dtype=object)
    status = np.where((reason == "") & (track != "."), "kept", np.where(reason == "", "untracked", reason))
    kept = pd.DataFrame({"chrom": m.chrom, "pos": m.pos.astype(np.int64), "class": m.cls, "track": track,
                         "phase": ph, "status": status})
    if m.drop_pos is not None and len(m.drop_pos):
        gone = pd.DataFrame({"chrom": m.chrom, "pos": np.asarray(m.drop_pos, np.int64), "class": ".", "track": ".",
                             "phase": ".", "status": np.asarray(m.drop_reason, dtype=object)})
        kept = pd.concat([kept, gone], ignore_index=True).sort_values("pos", kind="stable")
    return kept[MARKER_COLUMNS]


def _call_job(job: dict) -> dict:
    """Markers, phase, crossovers and planted power of one chromosome; the result is also pickled."""
    chrom, cross = job["chrom"], job["cross"]
    obs = _load_obs(job["obs"], chrom)
    roles = job["roles"]
    m = markers.classify(obs, roles, cross, job["read_len"], job["technology"])
    res = dict(chrom=chrom, n_markers=int(m.pos.size), dropped=dict(m.dropped), units=list(m.samples),
               tracks=[], tc=None, power=None, names={}, fit=dict(m.fit))
    if m.pos.size == 0:
        res["markers"] = _marker_rows(m, [], {}, cross)
        return _save(job, res)
    tracks = phase.phase_chrom(m, cross, copies=job["copies"], once=job["once"])
    if not tracks:
        res["phase_note"] = m.fit.get("phase_note", "no marker could be phased")
        res["markers"] = _marker_rows(m, [], {}, cross)
        return _save(job, res)
    for what in ("misplaced", "left_out", "set_apart"):
        res[what] = [dict(chrom=chrom, **f) for f in m.fit.get(what, [])]
    res["counted_once"], res["same_crossovers"] = m.fit.get("counted_once", {}), m.fit.get("same_crossovers", [])
    names = {}
    if cross == "f1" and any(t.name in ("A", "B") for t in tracks):
        rel = [s for s in obs.samples if roles.get(s) in ("relative1", "relative2")]
        ab = [t for t in tracks if t.name in ("A", "B")]
        got = phase.assign_parents_segments({chrom: ab}, {chrom: m}, {chrom: obs} if rel else {}, roles)
        names = _segment_names(ab, m, {(g, sid): who for (c, g, sid), who in got.items() if c == chrom})
        res["assignment"] = {f"{g}:{sid}": who for (c, g, sid), who in got.items() if c == chrom}
    em = call.fit_emissions(m, tracks, cross)
    span = float(m.pos[-1] - m.pos[0]) if m.pos.size > 1 else 1.0
    tc = call.call_chrom(m, tracks, cross, em, fc.MORGANS_PER_CHROM / max(span, 1.0), names)
    joins = []
    pw = power.planted(m, tracks, tc, cross, em, fc.PLANTED_PER_CHROM, seed=_SEED, joins=joins)
    ph = _phased(m, tracks, names, cross)
    tmp = job["phased"] + ".tmp.npz"
    np.savez_compressed(tmp, **ph)
    os.replace(tmp, job["phased"])
    places = qc.grid({chrom: ph["pos"]})
    res.update(tracks=sorted({call.segment_label(cross, t.name, sid, names) for t in tracks
                              for sid in np.unique(call.marker_segments(t))}), tc=tc, power=pw,
               planted=joins, morgans=call.genetic_length(tc, m.pos),
               names=names, em=em, markers=_marker_rows(m, tracks, names, cross), places=places,
               n_loci=int(ph["pos"].size), segments=int(max([int(np.max(t.segment)) + 1 if len(t.idx) else 0
                                                              for t in tracks] or [0])))
    return _save(job, res)


def _save(job, res):
    tmp = job["pkl"] + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(res, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, job["pkl"])
    return res


def _minus(s: int, e: int, cuts) -> list:
    """[s, e) without the intervals in cuts."""
    out, a = [], s
    for c0, c1 in sorted(cuts):
        if c1 <= a or c0 >= e:
            continue
        if c0 > a:
            out.append((a, c0))
        a = max(a, c1)
    if a < e:
        out.append((a, e))
    return out


_BLAS_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS")


def _parallel(fn, jobs: list, threads: int) -> list:
    """fn over jobs in up to `threads` worker processes, each held to one BLAS thread (the variables are set
    while the workers start, which read them when numpy loads), so --threads bounds the whole run."""
    if threads <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    saved = {k: os.environ.get(k) for k in _BLAS_VARS}
    os.environ.update({k: "1" for k in _BLAS_VARS})
    try:
        with cf.ProcessPoolExecutor(max_workers=min(threads, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
            return list(ex.map(fn, jobs))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------------------------------
# outputs

def _report(run, outdir: str, features, window) -> None:
    try:
        rp = importlib.import_module("xocall.report.pipeline")
    except ModuleNotFoundError as e:
        if e.name in ("xocall.report", "xocall.report.pipeline"):
            run.log.info("the report step is not part of this installation: landscape, summary and figure not made")
            return
        raise
    rp.build(outdir, features or None, **({"window": window} if window else {}))


def _tsv(df: pd.DataFrame, path: str, compression=None) -> None:
    tmp = path + ".tmp"
    df.to_csv(tmp, sep="\t", index=False, na_rep="NA", float_format="%.6g", lineterminator="\n",
              compression=compression)
    os.replace(tmp, path)


def _home(f: dict, size: int) -> str:
    """Where a misplaced stretch can belong, in words: a range in Mb, or only the chromosome when the range is half of
    it or more."""
    a, b = f["place_start"], f["place_end"]
    if 2 * (b - a) >= size:
        return f"a place elsewhere on {f['chrom']} (the offspring do not say which)"
    a, b = a / 1e6, b / 1e6
    digits = next((d for d in (1, 2, 3) if round(a, d) != round(b, d)), 3)
    first = "the chromosome start" if round(a, digits) == 0 else f"{a:.{digits}f}"
    if round(a, digits) == round(b, digits):
        return first if round(a, digits) == 0 else first + " Mb"
    return f"{first} to {b:.{digits}f} Mb" if round(a, digits) == 0 else f"{first}-{b:.{digits}f} Mb"


def _copies(results, n: int) -> dict[str, str]:
    """{sample: the one it is a copy of} for the pairs of the n offspring that differ on no chromosome and are more alike
    over all of them together than sibs (phase.copy_lod); never from one chromosome alone."""
    lod = {}
    for r in results:
        for a, b, x in r.get("same_crossovers", []):
            lod[a, b] = lod.get((a, b), 0.0) + (-math.inf if x is None else x)
    return {a: b for (a, b), x in lod.items() if x >= phase.copy_lod(n)}


def _unplaced(misplaced: list, left_out: list) -> list:
    """(chrom, start, end) of the sequence that is not inherited like the sequence around it: the misplaced stretches and
    what the unlinked ones add to them."""
    out = [(f["chrom"], f["start"], f["end"]) for f in misplaced]
    for f in left_out:
        if f["kind"] == "unlinked":
            inside = [(g["start"], g["end"]) for g in misplaced if g["chrom"] == f["chrom"]]
            out += [(f["chrom"], a, b) for a, b in _minus(f["start"], f["end"], inside)]
    return out


def _many_unplaced(sizes: dict, misplaced: list, left_out: list) -> bool:
    """Whether more of the chromosomes than a reference has in the wrong place (UNPLACED_SHARE_MAX) is not inherited
    like the sequence around it."""
    return sum(b - a for _, a, b in _unplaced(misplaced, left_out)) > fc.UNPLACED_SHARE_MAX * sum(sizes.values())


def _plain(x: float) -> str:
    """A number for the reader: two significant digits below 100 (0.0049, 1.1, 15), a whole number with thousands
    separators from there on (150, 3,350), never in scientific notation."""
    if abs(x) < 99.5:
        return np.format_float_positional(x, precision=2, unique=False, fractional=False, trim="-")
    return f"{round(x):,}"


def _small_family(sizes: dict, misplaced: list, left_out: list, unphased: list, n: int, parents: bool) -> str | None:
    """The caution of a run whose offspring are too few for their reads, by what they left without calls (see
    UNPLACED_SHARE_MAX): None for a sound run. sizes: the analyzed chromosomes. unphased: chromosomes with markers but
    without haplotypes. n: offspring. parents: whether data of a parent were given."""
    total = sum(sizes.values())

    def pct(bp):
        return f"{_plain(100 * bp / total)}%"
    said = []
    if _many_unplaced(sizes, misplaced, left_out):
        k = len(misplaced) + sum(f["kind"] == "unlinked" for f in left_out)
        bp = sum(b - a for _, a, b in _unplaced(misplaced, left_out))
        what, why = ((f"1 stretch of {_plain(bp / 1e6)} Mb ({pct(bp)} of the chromosomes) is not inherited like the "
                      "sequence around it", "it is probably not an error") if k == 1 else
                     (f"{k:,} stretches, {_plain(bp / 1e6)} Mb together ({pct(bp)} of the chromosomes), are not "
                      "inherited like the sequence around them", "most of them are probably not errors"))
        said.append(f"{what}. A sound reference has less sequence than that in the wrong place, so {why} of the "
                    f"reference: {n:,} offspring with these reads are too few to tell repeated sequence from sequence "
                    "that is there once, and some crossovers of this run are likely false.")
    dim = [f for f in left_out if f["kind"] != "unlinked" and f["chrom"] not in unphased]
    bp = sum(f["end"] - f["start"] for f in dim)
    if bp + sum(sizes[c] for c in unphased) > fc.UNPHASED_SHARE_MAX * total:
        whole = (", ".join(unphased) if len(unphased) <= 3 else f"{len(unphased)} chromosomes") + " as a whole"
        part = f"{_plain(bp / 1e6)} Mb in {len(dim):,} stretch{'' if len(dim) == 1 else 'es'}"
        where = " and ".join(x for x, there in ((whole, unphased), (part, dim)) if there)
        said.append(f"on {pct(bp + sum(sizes[c] for c in unphased))} of the chromosomes ({where}) the {n:,} offspring do "
                    "not show which alleles travel together: no crossover is called there, and a family this small for "
                    "its reads also makes more false calls elsewhere.")
    if not said:
        return None
    said[1:] = [x[0].upper() + x[1:] for x in said[1:]]
    return ("Caution: " + " ".join(said) + (" More" if parents else " Data of a parent, more")
            + " offspring or deeper reads help.")


def _stretch_notes(misplaced: list, left_out: list, set_apart: list, sizes: dict, doubt: bool = False) -> list[str]:
    """A plain sentence for each stretch that does not go with the chromosome around it (phase._settle, phase._gone),
    the longest of each kind first; after MISPLACED_LIST_MAX of a kind the rest are only counted. Positions in the text
    are 1-based. doubt: the stretches are too many to blame the reference for them (_many_unplaced)."""
    def name(f):
        mb = _plain((f["end"] - f["start"]) / 1e6)
        return (f"The stretch {f['chrom']}:{f['start'] + 1:,}-{f['end']:,} ({mb} Mb, "
                f"{f['markers']:,} markers)")

    def agree(f):
        n, of = f["offspring_agree"], f["offspring"]
        return f"{'all ' + str(n) if n == of else f'{n} of {of}'} offspring with data"
    out = []
    for found, more, text in (
            (misplaced, "inherited like another place of their chromosome: no crossovers are called in them (run.json "
                        "misplaced)",
             lambda f: f"{name(f)} is inherited like {_home(f, sizes[f['chrom']])} in {agree(f)}, not like its "
                       "neighbors" + ("; " if doubt else ". The reference may have it in the wrong place; ")
                       + "no crossovers are called in it."),
            ([f for f in left_out if f["kind"] == "unlinked"],
             "not inherited like the chromosome around them, their markers left out: no crossovers are called in them "
             "(run.json left_out_stretches)",
             lambda f: f"{name(f)} is not inherited like the chromosome around it, nor clearly like another place of "
                       "it. Its markers were left out; no crossovers are called in it."),
            (set_apart, "phased on their own: crossovers inside them are called, switches at their ends are not (run.json "
                        "set_apart)",
             lambda f: f"{name(f)} " + ("fits its place only the other way around" + (
                                            "." if doubt else ": the reference may have it inverted.")
                                        if f["kind"] == "turned" else
                                        "is linked to no other part of its chromosome" + (
                                            "." if doubt else ": the reference may have it in the wrong place."))
                       + " Crossovers inside it are called, switches at its ends are not.")):
        found = sorted(found, key=lambda f: f["start"] - f["end"])
        out += [text(f) for f in found[:fc.MISPLACED_LIST_MAX]]
        rest = found[fc.MISPLACED_LIST_MAX:]
        if rest:
            mb = _plain(sum(f["end"] - f["start"] for f in rest) / 1e6)
            out.append(f"{len(rest):,} shorter stretch(es), {mb} Mb and "
                       f"{sum(f['markers'] for f in rest):,} markers together, are also {more}.")
    unclear = [f for f in left_out if f["kind"] != "unlinked"]
    if unclear:
        out.append(f"{len(unclear):,} stretch(es), {_plain(sum(f['end'] - f['start'] for f in unclear) / 1e6)} Mb and "
                   f"{sum(f['markers'] for f in unclear):,} markers together, have only markers whose phase or parent the "
                   "offspring do not tell; they were left out, and a crossover there is placed by the markers beside the "
                   "stretch (run.json left_out_stretches, kind phase_ambiguous).")
    return out


def _why_unseen(chrom: str, start: int, end: int, sites: dict) -> str:
    """Reason of one stretch of nocall.bed from the variant sites in it. sites: {chrom: (positions of the kept markers,
    positions of the others, their status, kept markers per bp of the chromosome's observed part)}. A stretch with fewer
    than half the kept markers per bp of the rest of the chromosome lacks markers: no_sites when no variant site was
    found there either, else markers_left_out:REASON, REASON the most frequent status of its sites (markers.tsv.gz).
    Otherwise its markers are there, and no offspring shows enough of them (no_observed_offspring), as at chromosome
    ends."""
    kept, gone, why, usual = sites.get(chrom, (np.zeros(0), np.zeros(0), np.zeros(0, dtype=object), 0.0))
    n = np.searchsorted(kept, end) - np.searchsorted(kept, start)
    if n > 0 and n >= usual * (end - start) / 2:
        return "no_observed_offspring"
    here = why[np.searchsorted(gone, start):np.searchsorted(gone, end)]
    if not here.size:
        return "no_observed_offspring" if n else "no_sites"
    name, k = np.unique(here.astype(str), return_counts=True)
    return f"markers_left_out:{name[k.argmax()]}"


def _sites_by_chrom(markers_df: pd.DataFrame, exposure: model.Exposure) -> dict:
    """The sites argument of _why_unseen from the marker table."""
    out, unseen = {}, exposure.nocall()
    for c, g in markers_df.groupby("chrom", sort=False):
        ok = (g["status"] == "kept").to_numpy()
        pos = g["pos"].to_numpy(np.int64)
        kept = np.sort(pos[ok])
        o = np.argsort(pos[~ok], kind="stable")
        nc = unseen[unseen["chrom"] == c]
        seen_bp = exposure.chrom_sizes.get(c, 0) - int((nc["end"] - nc["start"]).sum())
        inside = kept.size - int(sum(np.searchsorted(kept, e) - np.searchsorted(kept, s)
                                     for s, e in zip(nc["start"], nc["end"])))
        out[str(c)] = (kept, pos[~ok][o], g["status"].to_numpy(dtype=object)[~ok][o], inside / max(seen_bp, 1))
    return out


_NOCALL_HEAD = (
    "# Stretches where no crossover can be seen or placed, with the reason. Coordinates are 0-based, half-open.\n"
    "# These stretches are left out of the length in which crossovers are counted, except phase_ambiguous ones:\n"
    "# phase_ambiguous: no marker inside has a clear phase or parent, but the markers on both sides still show that an\n"
    "# offspring has a crossover there. The stretch counts as observed, and a crossover in crossovers.tsv can span it.\n"
    "# Only two crossovers of one offspring inside the same stretch stay unseen.\n")


def _nocall(exposure: model.Exposure, gaps: dict, ambiguous: dict, away: list, outdir: str, sites: dict | None = None,
            shared: dict | None = None) -> dict:
    """nocall.bed with a reason per stretch: the reason of the stretches in away (misplaced: inherited like another
    place of the chromosome; unlinked: not inherited like the chromosome around it, nor clearly like another place;
    phase_ambiguous: no marker whose phase or parent the offspring tell; the markers beside it still show that an
    offspring has a crossover there, so it counts as observed, but two crossovers in it are not seen), segment_boundary
    (between separately phased segments), parents_alike (the two unknown parents are inherited alike),
    shared_breakpoint (shared: {chrom: [(start, end)]}, places with more crossovers than recombination can explain),
    else what its variant sites say (_why_unseen; sites as there). Comment lines at the top say so
    (_NOCALL_HEAD). Returns {reason: bp that no offspring was observed in}."""
    nc, rows = exposure.nocall(), []
    for c, s, e in zip(nc["chrom"], nc["start"], nc["end"]):
        here = [f for f in away if f["chrom"] == c and f["start"] < e and f["end"] > s]
        rows += [(c, a, b, "") for a, b in _minus(s, e, [(f["start"], f["end"]) for f in here])]
        rows += [(c, max(s, f["start"]), min(e, f["end"]), f["reason"]) for f in here]
    for f in away:
        if f["reason"] == "phase_ambiguous":
            seen = _minus(f["start"], f["end"], [(s, e) for c, s, e in zip(nc["chrom"], nc["start"], nc["end"])
                                                 if c == f["chrom"]])
            rows += [(f["chrom"], a, b, f["reason"]) for a, b in seen]
    order = {c: i for i, c in enumerate(exposure.chrom_sizes)}
    nc = pd.DataFrame(sorted(rows, key=lambda x: (order[x[0]], x[1])), columns=["chrom", "start", "end", "reason"])
    reason = []
    for c, s, e, why in zip(nc["chrom"], nc["start"], nc["end"], nc["reason"]):
        if why:
            reason.append(why)
        elif any(a < e and b > s for a, b in gaps.get(c, [])):
            reason.append("segment_boundary")
        elif any(a < e and b > s for a, b in ambiguous.get(c, [])):
            reason.append("parents_alike")
        elif any(a <= s and b >= e for a, b in (shared or {}).get(c, [])):
            reason.append("shared_breakpoint")
        else:
            reason.append(_why_unseen(str(c), int(s), int(e), sites) if sites is not None else "no_observed_offspring")
    nc["reason"] = reason
    path = layout.place(outdir, "nocall.bed")
    with open(path + ".tmp", "w") as fh:
        fh.write(_NOCALL_HEAD)
        nc.to_csv(fh, sep="\t", index=False, header=False, lineterminator="\n")
    os.replace(path + ".tmp", path)
    out: dict = {}
    for c, s, e, why in zip(nc["chrom"], nc["start"], nc["end"], nc["reason"]):
        x, y, w = exposure.segments(c)
        seen = float((np.clip(np.minimum(y, e) - np.maximum(x, s), 0, None) * (w > 0)).sum()) if len(x) else 0.0
        out[why] = out.get(why, 0) + int(e - s - seen)
    return {k: v for k, v in sorted(out.items(), key=lambda x: -x[1]) if v > 0}


def _undecided_bound(short: pd.DataFrame, left_out: set, n_units: int, cross: str, tracks) -> dict:
    """run.json numbers on the undecided stretches of short_tracts.tsv in the offspring that count: how many, and
    how many cM longer the map would be if every one were two crossovers (or four, for an f2 dosage that changes by
    two): 100 x crossovers / meioses, over both parents in undecided_map_cm (sex-averaged for f1), and for each of
    tracks in undecided_map_cm_by_track."""
    s = short[(short["kind"] == "undecided") & ~short["unit"].isin(left_out)]
    copies = (s["state"].astype(int) - s["flank_state"].astype(int)).abs() if cross == "f2" and len(s) \
        else pd.Series(1, index=s.index)
    meioses = max(n_units, 1) * MEIOSES_PER_UNIT[cross]
    per_track = max(n_units, 1) * call.MEIOSES[cross]
    return dict(undecided_stretches=len(s), undecided_map_cm=200.0 * float(copies.sum()) / meioses,
                undecided_map_cm_by_track={t: 200.0 * float(copies[s["track"].astype(str) == t].sum()) / per_track
                                           for t in tracks})


def _crowded_note(d: dict, samples: list, cross: str) -> str:
    """The sentence on a run with more crossovers close together than recombination makes (qc.crowded)."""
    given = {s.role for s in samples} & {"parent1", "parent2"}
    who = "the parents" if not given else "the other parent" if len(given) == 1 and cross != "f1" else None
    return (f"The map of this run is too long to believe: {d['pairs']:,} pairs of crossovers lie within "
            f"{d['distance_bp'] / 1000:,.0f} kb of each other in one offspring, where independent crossovers would "
            f"give {d['expected']:.3g} and real ones avoid each other. Most likely markers in repeats or other "
            "multi-copy sequence switch back and forth. Remedy: "
            + (f"give data of {who} (an assembly, reads or a VCF column), or " if who else "")
            + "leave out repeats (a VCF without the sites inside a repeat mask)")


def _write_tables(run, xo, short, blocks, markers_df, samples_df, power_df, seg, exposure, by_track, gaps, amb, meta,
                  sites=None, away=(), shared=None):
    out = run.outdir
    model.write_crossovers(xo, out)
    path = layout.place(out, "short_tracts.tsv")
    with open(path + ".tmp", "w") as fh:
        fh.write(model.TSV_HEADER + "\n" + SHORT_NOTE)
        short.to_csv(fh, sep="\t", index=False, float_format="%.6g", lineterminator="\n")
    os.replace(path + ".tmp", path)
    _tsv(samples_df, os.path.join(out, "samples.tsv"))
    _tsv(markers_df, layout.place(out, "markers.tsv.gz"), compression="gzip")
    _tsv(blocks, layout.place(out, "blocks.tsv.gz"), compression="gzip")
    _tsv(power_df, layout.place(out, "power.tsv"))
    _tsv(seg, layout.place(out, "segregation.tsv"))
    _tsv(sites if sites is not None else pd.DataFrame(columns=qc.SITE_COLUMNS), layout.place(out, "shared_sites.tsv"))
    meta.extra["nocall_bp"] = _nocall(exposure, gaps, amb, away, out, _sites_by_chrom(markers_df, exposure), shared)
    exposure.save(os.path.join(run.work, "exposure.npz"))
    for t, ex in by_track.items():
        ex.save(os.path.join(run.work, f"exposure.{t}.npz"))
    model.write_meta(meta, out)


def _write_planted(results: dict, path: str) -> None:
    """work/planted.tsv: every planted crossover behind power.tsv, its columns described in the header."""
    rows = [row for r in results.values() for row in r.get("planted", [])]
    df = pd.DataFrame(rows, columns=power.PLANTED_COLUMNS).astype({"start": "Int64", "end": "Int64"})
    with open(path + ".tmp", "w") as fh:
        fh.write("\n".join(power.PLANTED_HEADER) + "\n")
        df.to_csv(fh, sep="\t", index=False, na_rep="NA", lineterminator="\n")
    os.replace(path + ".tmp", path)


def _duplicate_summary(rows: list, screened: int, compared: int) -> dict:
    """run.json 'duplicates': compared pairs, those that passed the screen, the merged ones, and of the pairs left as
    'possible' those that are more alike than any pair of sibs among the compared ones should be (chance x compared
    below DUPLICATE_LIST_P), at most DUPLICATE_LIST_MAX, best first."""
    merged = [r for r in rows if r["merged"]]
    possible = sorted((r for r in rows if r["verdict"] == "possible"), key=lambda r: -r["lod"])
    rare = [r for r in possible if r["chance"] * compared < fc.DUPLICATE_LIST_P]
    return dict(compared=int(compared), screened=int(screened), merged=len(merged), possible=len(possible),
                possible_rare=len(rare), listed=merged + rare[:fc.DUPLICATE_LIST_MAX])


def _duplicate_note(d: dict) -> str | None:
    """One note on the sample pairs that are alike beyond chance but short of the evidence a merge needs. Sibs that
    merely agree along a few chromosomes are no finding, and are only counted in run.json."""
    named = [r for r in d["listed"] if r["verdict"] == "possible"]
    if not named:
        return None
    return (f"{d['possible_rare']:,} sample pair(s) may be one individual sequenced twice, but the evidence against "
            f"two sibs is below LOD {fc.LOD_MIN:g}, so both samples of each pair were kept: "
            + ", ".join(f"{r['samples'][0]} and {r['samples'][1]} (LOD {r['lod']:.1f})" for r in named)
            + (f" and {d['possible_rare'] - len(named):,} more" if d["possible_rare"] > len(named) else "")
            + " (run.json duplicates)")


def main(args) -> int:
    samples = _samples(args)
    roles = {s.name: s.role for s in samples}
    if not any(s.role == "gametes" for s in samples):     # the cells of a barcoded BAM are known only after counting
        _kept_names(args, [s for s, r in roles.items() if r == "offspring"])
    _need_cross(samples, args.cross)
    small, assumed = _check_size(samples, args.cross), _parents_note(samples, args.cross)
    run = Run(args.outdir, "family", args.verbose)
    log = run.log
    for msg in (small, assumed):
        if msg:
            log.warning(msg)
    threads = max(1, int(args.threads))
    ref = os.path.abspath(args.ref)
    sizes = refs.read_fai(ref)
    chroms = refs.select_chroms(sizes, [c for c in args.chroms.split(",") if c] if args.chroms else None)
    chrom_sizes = {c: sizes[c] for c in chroms}
    src = _sources(run, ref, samples, chroms, threads)
    for path in src["vcf"]:
        refs.check_vcf_names(set(sizes), path)
    inputs = [ref] + [f for s in samples for f in s.files]
    tools = {}
    notes, extra = [], {}
    # the parents' names as given, for the report to call them by
    extra["parent_names"] = {s.role: s.name for s in samples if s.role in ("parent1", "parent2")}

    # allele counts per chromosome
    obs_paths = {c: os.path.join(run.work, f"obs.{c}.npz") for c in chroms}
    params = dict(chroms=chroms, version=_COUNTS_VERSION, vcf={k: v for k, v in src["vcf"].items()},
                  tracks=src["tracks"], gametes=src["gametes"])
    thin_n = max(1000, 50_000 // max(len(chroms), 1))
    jobs = [dict(chrom=c, ref=ref, vcf=src["vcf"], tracks=src["tracks"], gametes=src["gametes"], out=obs_paths[c],
                 thin=thin_n) for c in chroms]
    count_inputs = list(src["vcf"]) + list(src["tracks"].values()) + [b for _, b in src["gametes"]]
    if run.stage("counts", count_inputs, params) and all(os.path.exists(p) for p in obs_paths.values()):
        thin = [dict(chrom=c, thin=_thinned(_load_obs(obs_paths[c], c), thin_n)) for c in chroms]
    else:
        log.info(f"reading allele counts on {len(chroms)} chromosome(s)")
        thin = _parallel(_obs_job, jobs, threads)
        run.done("counts")
    for msg in _unusable_files(list(obs_paths.values()), src["vcf"]):
        log.warning(msg)
        notes.append(msg)
    for r in thin:
        for s in r["thin"].samples:
            if s not in roles:                        # cells of a barcoded BAM
                roles[s] = "gametes"
    keep = _kept_names(args, list(dict.fromkeys(s for r in thin for s in r["thin"].samples
                                                if roles.get(s) in ("offspring", "gametes"))))
    obs_thin = [r["thin"] for r in thin]
    n_units_given = sum(1 for s, r in roles.items() if r in ("offspring", "gametes"))
    exposure = model.Exposure(chrom_sizes)

    def finish_empty(reason: str, cross: str | None) -> int:
        log.warning(reason)
        notes.append(reason)
        units = sorted(s for s, r in roles.items() if r in ("offspring", "gametes"))
        sdf = pd.DataFrame({"sample": units, "role": [roles[u] for u in units], "crossovers": 0,
                            "crossovers_flagged": 0, "short_tracts": 0, "informative_loci": 0, "informative_reads": 0,
                            "observed_bp": 0, "wrong_share": np.nan, "mixed_p": np.nan, "het_p": np.nan,
                            "count_p": np.nan,
                            "flags": "none", "flag_note": "", "duplicate_of": ""}, columns=SAMPLE_COLUMNS)
        pw = pd.DataFrame([power.empty_row(c) for c in chroms], columns=power.COLUMNS)
        meta = model.RunMeta(design="family", cross=cross, n_units=0, meioses_per_unit=MEIOSES_PER_UNIT.get(cross, 1),
                             rate_unit="cM/Mb", chrom_sizes=chrom_sizes, inputs=inputs, tools=tools, notes=notes,
                             extra=dict(extra, tracks=[]))
        _write_tables(run, model.empty_crossovers(), pd.DataFrame(columns=call.SHORT_COLUMNS),
                      pd.DataFrame(columns=call.BLOCK_COLUMNS), pd.DataFrame(columns=MARKER_COLUMNS), sdf, pw,
                      pd.DataFrame(columns=qc.SEGREGATION_COLUMNS), exposure, {}, {}, {}, meta)
        _report(run, run.outdir, args.features, args.window)
        log.info("done: no crossovers could be called")
        return 0

    if not any(_segregating(o) for o in obs_thin):
        return finish_empty("no site segregates: every sample shows the same alleles at every site of the analyzed "
                            "chromosomes, so nothing could be called", None if args.cross == "auto" else args.cross)

    # technology and cross
    techs = {s.tech for s in samples if s.role in ("offspring", "gametes") and s.tech}
    if techs:
        technology = "rna" if techs & {"rna", "rna-long"} else "dna"
        tech_reason = "from the sample sheet"
    else:
        technology, tech_reason = markers.infer_technology(obs_thin, roles)
    log.info(f"technology: {technology} ({tech_reason})")
    if args.cross == "auto":
        cross, why = markers.infer_cross(obs_thin, roles, technology)
        log.info(f"cross: {cross} ({why})")
    else:
        cross, why = args.cross, "given with --cross"
    if args.cross == "auto":
        assumed = _parents_note(samples, cross)
        if assumed:
            log.warning(assumed)
    if assumed:
        notes.append(assumed)
    extra.update(cross_reason=why, technology=technology, technology_reason=tech_reason, read_len=src["read_len"])

    # samples of one individual count once in the linkage (who is left out of the rates is decided from the calls)
    copies = markers.copies(obs_thin, roles, cross == "gametes")

    # calls per chromosome; samples that are one individual over the whole genome count once, and then every
    # chromosome is called again without the second sample in the linkage
    work_params = dict(cross=cross, technology=technology, read_len=src["read_len"], version=_CALLS_VERSION,
                       roles=roles, planted=fc.PLANTED_PER_CHROM, copies=copies, once={})

    def calls(tag, params, again):
        out, todo = {}, []
        for c in chroms:
            pkl = os.path.join(run.work, f"{tag}.{c}.pkl")
            if run.stage(f"{tag}_{c}", [obs_paths[c]], params) and not again and os.path.exists(pkl) \
                    and os.path.exists(os.path.join(run.work, f"phased.{c}.npz")):
                with open(pkl, "rb") as fh:
                    out[c] = pickle.load(fh)
            else:
                todo.append(dict(chrom=c, cross=cross, obs=obs_paths[c], roles=roles, read_len=src["read_len"],
                                 technology=technology, copies=params["copies"], once=params["once"], pkl=pkl,
                                 phased=os.path.join(run.work, f"phased.{c}.npz")))
        if todo:
            log.info(f"calling crossovers on {len(todo)} chromosome(s)")
        for r in _parallel(_call_job, todo, threads):
            out[r["chrom"]] = r
            run.stage(f"{tag}_{r['chrom']}", [obs_paths[r["chrom"]]], params)
            run.done(f"{tag}_{r['chrom']}")
        return {c: out[c] for c in chroms}, bool(todo)
    results, redone = calls("calls", work_params, False)
    copy_of = _copies(results.values(), len(results[chroms[0]]["units"]))
    if copy_of:
        log.info("the same genotypes and crossovers as another sample over the whole genome, so the two count as one "
                 "offspring in linkage: " + ", ".join(f"{u} ({v})" for u, v in sorted(copy_of.items())))
        results, _ = calls("calls_once", {**work_params, "copies": [], "once": copy_of}, redone)
    n_markers = sum(r["n_markers"] for r in results.values())
    extra["markers_classified"] = int(n_markers)
    extra["markers_dropped"] = {}
    for r in results.values():
        for k, v in r["dropped"].items():
            extra["markers_dropped"][k] = extra["markers_dropped"].get(k, 0) + int(v)
    if n_markers == 0:
        return finish_empty("no markers kept: no site passed the marker filters (see markers.tsv.gz for the reasons)",
                            cross)
    extra["counted_once_in_linkage"] = dict(copy_of)
    have_tracks = [r for r in results.values() if r["tc"] is not None and r["tracks"]]
    for c, r in results.items():
        if r["tc"] is None and r["n_markers"]:
            msg = f"{c} could not be phased, so no crossover is called on it: {r.get('phase_note', 'no marker linked')}"
            log.warning(msg)
            notes.append(msg)
    if not have_tracks:
        return finish_empty("markers were found but no chromosome could be phased (see the notes)", cross)

    # tables of every chromosome
    tcs = [r["tc"] for r in have_tracks]
    xo = pd.concat([tc.crossovers for tc in tcs], ignore_index=True)
    short = pd.concat([tc.short_tracts for tc in tcs], ignore_index=True)
    blocks = pd.concat([tc.blocks for tc in tcs], ignore_index=True)
    observable = [(c, o) for r in have_tracks for c, o in ((r["chrom"], o) for o in r["tc"].observable)]
    units = sorted({u for r in results.values() for u in r["units"]})
    track_names = sorted({t for r in have_tracks for t in r["tracks"]})

    # how much of the genome a crossover of each offspring would be seen in
    per = "rate_per_bp_line" if cross == "ril" else "rate_per_bp"
    rates = {(r["chrom"], t): r["tc"].params[t][per] * (2 if cross == "f2" else 1) for r in have_tracks
             for t in r["tracks"] if t in r["tc"].params}
    detect_share = qc.detectable(blocks, rates, units)
    little = {u for u, v in zip(units, qc.too_little(detect_share)) if v}

    # duplicates: one individual sequenced twice; a nearly empty library is like any other, so it is not judged
    reads = {u: 0 for u in units}
    for r in have_tracks:
        for u, v in r["tc"].params.get("reads", {}).items():
            reads[u] = reads.get(u, 0) + int(v)
    loci = blocks.groupby("unit")["n_loci"].sum().to_dict() if len(blocks) else {}
    dropped_units, dup_rows, dup_of, dup_why, kept_dup = set(), [], {}, {}, {}
    error = [v["error"] for tc in tcs for v in tc.params.values() if isinstance(v, dict) and "error" in v]
    error = float(np.median(error)) if error else None
    wrong = np.zeros((len(units), 2))               # loci with the allele each should lack, loci with reads there
    for tc in tcs:
        wrong += [tc.params["allele_balance"].get(u, (0, 0, 0.0, 0))[2:] for u in units]
    second = {u for u, v in zip(units, qc.mixed(wrong[:, 0], wrong[:, 1], error)[2]) if v} if units else set()
    if len(units) > fc.DUPLICATE_SCAN_MAX_UNITS:
        msg = (f"duplicate check skipped: {len(units):,} samples (more than {fc.DUPLICATE_SCAN_MAX_UNITS:,}); "
               "every pair would be compared")
        log.info(msg)
        notes.append(msg)
        pairs = []
    else:
        places = {}
        for r in have_tracks:
            places.update(r["places"])
        pairs = qc.duplicates(qc.states_on_grid(blocks, places, [u for u in units if u not in little]))
    for a, b, ident in pairs:
        if a in dropped_units or b in dropped_units:
            continue
        v = qc.same_individual(blocks, a, b, cross)
        row = dict(samples=[a, b], identity=ident, merged=False, **v)
        # the cleaner library stays, then the one with more reads
        keep_u, drop_u = sorted((a, b), key=lambda u: (u in second, -reads.get(u, 0)))
        why = (f"the same inheritance as {keep_u}, and reads of a second genome: a mixture that is mostly {keep_u}, or "
               f"the same individual sequenced twice with one library contaminated" if drop_u in second else
               f"the same individual as {keep_u}, sequenced twice")
        if v["verdict"] == "duplicate" and drop_u in keep:
            kept_dup[drop_u] = f"{why} (LOD {v['lod']:.1f} against two sibs)"
            row.update(samples=[keep_u, drop_u])
        elif v["verdict"] == "duplicate":
            dropped_units.add(drop_u)
            dup_of[drop_u], dup_why[drop_u] = keep_u, f"{why} (LOD {v['lod']:.1f} against two sibs)"
            row.update(samples=[keep_u, drop_u], merged=True)
            log.info(f"duplicates: {drop_u} left out, {why} (no contradicting blocks, LOD {v['lod']:.1f} against two "
                     "sibs)")
        elif v["verdict"] == "possible" and args.verbose:
            log.debug(f"{a} and {b} agree wherever both are decoded, as sibs may on so few independent stretches "
                      f"({v['segments']}; LOD {v['lod']:.1f}, {fc.LOD_MIN:g} needed); both kept")
        dup_rows.append(row)
    judged = 0 if len(units) > fc.DUPLICATE_SCAN_MAX_UNITS else len(units) - len(little)
    extra["duplicates"] = _duplicate_summary(dup_rows, len(pairs), judged * (judged - 1) // 2)
    msg = _duplicate_note(extra["duplicates"])
    if msg:
        log.warning(msg)
        notes.append(msg)
    all_units = units
    dropped_xo = xo[xo["unit"].isin(dropped_units)]
    if dropped_units:
        xo = xo[~xo["unit"].isin(dropped_units)].reset_index(drop=True)
        short = short[~short["unit"].isin(dropped_units)].reset_index(drop=True)
        blocks = blocks[~blocks["unit"].isin(dropped_units)].reset_index(drop=True)
        observable = [(c, o) for c, o in observable if o[0] not in dropped_units]
        units = [u for u in units if u not in dropped_units]
        if len(short):
            short["n_at_site"] = call.at_site(short)

    # flags
    def exposures(skip=(), cuts=None):
        by = {t: model.Exposure(chrom_sizes) for t in track_names}
        for c, (u, t, s, e, w) in observable:
            if u in skip:
                continue
            for a, b in _minus(s, e, (cuts or {}).get((c, t), ())):
                by.setdefault(t, model.Exposure(chrom_sizes)).add(c, a, b, w)
        return by

    joints = [(r["chrom"],) + tuple(j) for r in have_tracks for j in r["tc"].params.get("joints", [])]
    xo = xo.reset_index(drop=True)
    # a stretch that does not go with the chromosome around it is not observed in any offspring
    misplaced, left_out, set_apart = ([f for r in have_tracks for f in r.get(what, [])]
                                      for what in ("misplaced", "left_out", "set_apart"))
    away = [dict(f, reason="misplaced") for f in misplaced]
    for f in left_out:
        inside = [(g["start"], g["end"]) for g in misplaced if g["chrom"] == f["chrom"]]
        away += [dict(f, start=a, end=b, reason=f["kind"]) for a, b in _minus(f["start"], f["end"], inside)]

    def cut(why):
        return {(c, t): [(f["start"], f["end"]) for f in away if f["chrom"] == c and f["reason"] in why]
                for c in chroms for t in track_names}
    analyzed = {c: chrom_sizes[c] for c in chroms}
    unphased = [c for c, r in results.items() if r["tc"] is None and r["n_markers"]]
    caution = _small_family(analyzed, misplaced, left_out, unphased, len(all_units),
                            bool({s.role for s in samples} & {"parent1", "parent2"}))
    for msg in ([caution] if caution else []) + _stretch_notes(misplaced, left_out, set_apart, chrom_sizes,
                                                               doubt=_many_unplaced(analyzed, misplaced, left_out)):
        log.warning(msg)
        notes.append(msg)
    extra.update(misplaced=misplaced, left_out_stretches=left_out, set_apart=set_apart, unphased_chromosomes=unphased,
                 small_family=caution is not None)
    # crossovers that pile up where markers of no known home were left out are still a finding of their own
    # (an individual sequenced twice shows its own crossovers twice, which is none)
    twice = {u for u, v in copy_of.items() if v in units}
    single = ~xo["unit"].isin(twice).to_numpy()
    got, sites = qc.shared_sites(xo[single], exposures(skip=twice, cuts=cut(("misplaced",))), joints)
    is_shared = np.zeros(len(xo), dtype=bool)
    is_shared[single] = got
    for c, t, a, b in zip(*(sites.loc[sites["flagged"].astype(bool), x] for x in ("chrom", "track", "start", "end"))):
        there = (xo["chrom"] == c) & (xo["track"] == t) & (xo["start"] < b) & (xo["end"] > a)
        is_shared |= ~single & there.to_numpy()
    cuts = cut(("misplaced", "unlinked"))
    hit = sites[sites["flagged"]] if len(sites) else sites
    for c, t, a, b in zip(hit["chrom"], hit["track"], hit["start"], hit["end"]):
        cuts.setdefault((c, t), []).append((int(a), int(b)))
    if len(hit):
        log.warning(f"{len(hit)} site(s) with more crossovers than recombination can explain (shared_sites.tsv): "
                    f"{int(is_shared.sum())} crossover(s) flagged shared_breakpoint, the sites left out of the "
                    "exposure")
    bal = {u: [0, 0, 0.0, 0] for u in units}
    for tc in tcs:
        for u, v in tc.params["allele_balance"].items():
            if u in bal:
                for i, x in enumerate(v):
                    bal[u][i] += x
    het = {u: [0.0] * len(call.HET_EVIDENCE) for u in units}
    for tc in tcs:
        for u, v in tc.params.get("het_evidence", {}).items():
            if u in het:
                for i, x in enumerate(v):
                    het[u][i] += x
    seen = {u: 0.0 for u in units}                  # meioses x bp each offspring could show a crossover in
    for c, (u, t, s, e, w) in observable:
        if u in seen:
            seen[u] += w * sum(b - a for a, b in _minus(s, e, cuts.get((c, t), ())))
    share_of = dict(zip(all_units, detect_share))
    per_unit = pd.DataFrame({"unit": units, "wrong_reads": [bal[u][0] for u in units],
                             "hom_reads": [bal[u][1] for u in units], "wrong_loci": [bal[u][2] for u in units],
                             "hom_loci": [bal[u][3] for u in units], "exposure": [seen[u] for u in units],
                             "detect_share": [share_of[u] for u in units]})
    for i, col in enumerate(call.HET_EVIDENCE):
        per_unit[col] = [het[u][i] for u in units]
    if cross in call.COMBINED:
        hl = qc.het_lengths(blocks, xo, {r["chrom"]: r["morgans"] for r in have_tracks})
        per_unit["het_morgans"], per_unit["seen_morgans"] = ([hl.get(u, (0.0, 0.0))[i] for u in units] for i in (0, 1))
    xo, pu = qc.flag(xo, per_unit, None, cross, shared=is_shared,
                     error=error,
                     morgans=[r["morgans"] for r in have_tracks] if cross in call.COMBINED else None, keep=keep)
    for u, why in kept_dup.items():                  # named by the user: counted, the finding stays visible
        i = pu.index[pu["unit"] == u][0]
        more = [f for f in pu.loc[i, "flags"].split(",") if f not in ("none", "kept")]
        pu.loc[i, "flags"] = ",".join(["duplicate", *more, "kept"])
        pu.loc[i, "flag_note"] = "; ".join(x for x in (why, pu.loc[i, "flag_note"]) if x)
    reasons = {u: dict(sample=u, flags=f, reason=n) for u, f, n in zip(pu["unit"], pu["flags"], pu["flag_note"])}
    flagged = set(pu.loc[pu["left_out"], "unit"])
    empty = [u for u, v in zip(pu["unit"], pu["too_little_data"] & pu["left_out"]) if v]
    extra["too_little_data"] = empty
    if empty:
        more = len(empty) - fc.DUPLICATE_LIST_MAX
        notes.append(f"{len(empty):,} of {len(units):,} offspring have too little data to show most of their "
                     "crossovers (too_little_data); they are in no map, rate or mean per offspring: "
                     + ", ".join(empty[:fc.DUPLICATE_LIST_MAX])
                     + (f" and {more:,} more" if more > 0 else ""))
    if flagged:
        why = [f"{u} ({reasons[u]['flags']}: {reasons[u]['reason']})" for u in pu["unit"] if u in flagged]
        log.warning(f"{len(flagged)} sample(s) flagged and left out of the rates (--keep-sample NAME counts one "
                    "anyway): " + ", ".join(why))
    for u in keep:
        if u in reasons:
            f = reasons[u]["flags"]
            log.info(f"{u} is counted as asked with --keep-sample" + (f" although flagged ({f}: {reasons[u]['reason']})"
                                                                      if f != "none" else "; no check flagged it"))
    by_track = exposures(skip=flagged, cuts=cuts)
    once_by = exposures(skip=flagged | twice, cuts=cuts) if twice else by_track
    seen_by = {t: sum(float(((e - b) * w).sum()) for b, e, w in (ex.segments(c) for c in chroms)) / call.MEIOSES[cross]
               for t, ex in once_by.items()}         # bp x offspring
    close, extra["close_pairs"] = qc.close_pairs(
        xo, seen_by, len(units) - len(flagged | (twice & set(units))), ~single)
    extra["crowded_calls"] = qc.crowded(xo, seen_by, len(units) - len(flagged | (twice & set(units))), cross, ~single)
    if extra["crowded_calls"]["flagged"]:
        msg = _crowded_note(extra["crowded_calls"], samples, cross)
        log.warning(msg)
        notes.append(msg)
    if close.any():
        xo.loc[close, "filter"] = "close_pair"
        qc.per_offspring(xo, pu)
        n = extra["close_pairs"]
        log.warning(f"{n['crossovers']:,} crossovers lie less than {fc.CLOSE_PAIR_BP // 1000} kb from another one in "
                    f"the same offspring, where about {_plain(n['expected_crossovers'])} are expected by chance: "
                    "flagged close_pair and not counted")
    for ex in by_track.values():
        for c in chroms:
            b, e, w = ex.segments(c)
            cov = w > 0
            if cov.any():
                exposure.add(c, b[cov], e[cov], w[cov])

    # per-sample table
    obs_bp = {u: 0 for u in units}
    for c, (u, t, s, e, w) in observable:
        if u in obs_bp:
            obs_bp[u] += e - s
    n_short = short.groupby("unit").size().to_dict() if len(short) else {}
    sdf = pd.DataFrame({"sample": pu["unit"], "role": [roles.get(u, "gametes") for u in pu["unit"]],
                        "crossovers": pu["crossovers"], "crossovers_flagged": pu["crossovers_flagged"],
                        "short_tracts": [int(n_short.get(u, 0)) for u in pu["unit"]],
                        "informative_loci": [int(loci.get(u, 0)) for u in pu["unit"]],
                        "informative_reads": [int(reads.get(u, 0)) for u in pu["unit"]],
                        "observed_bp": [int(obs_bp.get(u, 0)) for u in pu["unit"]], "wrong_share": pu["wrong_share"],
                        "mixed_p": pu["mixed_p"], "het_p": pu["het_p"], "count_p": pu["count_p"], "flags": pu["flags"],
                        "flag_note": pu["flag_note"], "duplicate_of": ""},
                       columns=SAMPLE_COLUMNS)
    if dup_of:
        gone = sorted(dup_of)
        n_gone = dropped_xo.groupby("unit").size().to_dict() if len(dropped_xo) else {}
        sdf = pd.concat([sdf, pd.DataFrame({
            "sample": gone, "role": [roles.get(u, "gametes") for u in gone], "crossovers": 0,
            "crossovers_flagged": [int(n_gone.get(u, 0)) for u in gone], "short_tracts": 0,
            "informative_loci": [int(loci.get(u, 0)) for u in gone],
            "informative_reads": [int(reads.get(u, 0)) for u in gone], "observed_bp": 0, "wrong_share": np.nan,
            "mixed_p": np.nan, "het_p": np.nan, "count_p": np.nan, "flags": "duplicate",
            "flag_note": [dup_why[u] for u in gone],
            "duplicate_of": [dup_of[u] for u in gone]},
            columns=SAMPLE_COLUMNS)], ignore_index=True)

    # segregation ratios
    window = landscape.resolve_window(xo, exposure, args.window)
    win = pd.concat([pd.DataFrame({"chrom": c, "start": landscape.edges(chrom_sizes[c], window)[:-1],
                                   "end": landscape.edges(chrom_sizes[c], window)[1:]}) for c in chroms],
                    ignore_index=True)
    seg = qc.segregation(blocks, win, cross, [u for u in units if u not in flagged])

    # power, markers, nocall reasons
    power_df = pd.concat([r["power"] if r["power"] is not None else
                          pd.DataFrame([power.empty_row(r["chrom"])], columns=power.COLUMNS)
                          for r in results.values()], ignore_index=True)
    final = xo[xo["filter"] == "PASS"].groupby("chrom")["width"].median()     # after the flags of qc
    power_df["real_median_width"] = power_df["chrom"].map(final).astype(np.float64)
    markers_df = pd.concat([r["markers"] for r in results.values()], ignore_index=True)
    kept = markers_df[markers_df["status"] == "kept"]
    extra["markers_kept"] = int(len(kept))
    extra["markers_kept_by_track"] = kept.groupby("track").size().astype(int).to_dict()
    gaps = {r["chrom"]: r["tc"].params["segment_gaps"] for r in have_tracks}
    amb = {r["chrom"]: r["tc"].params["ambiguous"] for r in have_tracks}

    # run.json
    names_left = sorted({t for t in track_names if t in ("A", "B")})
    if names_left:
        told = any(r in ("relative1", "relative2") for r in roles.values())
        notes.append("parent identity unresolved: tracks A and B are the two parents, which one is which is not "
                     "known " + ("(the relatives given do not tell everywhere)" if told else
                                 "(give a parent or a relative to name them)"))
    if cross == "ril":
        b = blocks[blocks["lod"] >= fc.LOD_MIN]
        width = (b["end"] - b["start"]).astype(np.float64)
        rh = float(width[b["state"] == "het"].sum() / width.sum()) if width.sum() > 0 else 0.0
        extra["residual_het"] = rh
        if rh >= fc.RESIDUAL_HET_NOTE:
            notes.append(f"the lines keep {rh:.1%} of their decoded sequence heterozygous: the borders of these "
                         "stretches add breakpoints, so the map of these lines reads long by up to about 10%")
    extra.update(tracks=track_names, window=window, n_units_given=n_units_given,
                 flags=xo["filter"].value_counts().to_dict(),
                 flagged_samples=sorted(flagged), dropped_duplicates=sorted(dropped_units),
                 left_out=[reasons[u] for u in sorted(flagged)]
                 + [dict(sample=u, flags="duplicate", reason=dup_why[u]) for u in sorted(dup_of)],
                 kept_samples=[reasons[u] for u in keep if u in reasons],
                 parent_assignment={r["chrom"]: r.get("assignment", {}) for r in have_tracks},
                 fitted={r["chrom"]: {k: v for k, v in r["tc"].params.items()
                                      if isinstance(v, dict) and "rate_per_bp" in v} for r in have_tracks},
                 segments={r["chrom"]: r["segments"] for r in have_tracks},
                 segment_gaps={c: len(g) for c, g in gaps.items()},
                 ambiguous_bp={c: int(sum(e - s for s, e in a)) for c, a in amb.items()},
                 **_undecided_bound(short, flagged, len(units) - len(flagged), cross, track_names),
                 planted_recall=float(np.nanmean(power_df["recall"])) if power_df["recall"].notna().any() else None)
    for exe in ("bcftools", "minimap2", "samtools"):
        try:
            tools[exe] = run.tool_version(exe)
        except SystemExit:
            pass
    meta = model.RunMeta(design="family", cross=cross, n_units=len(units), meioses_per_unit=MEIOSES_PER_UNIT[cross],
                         rate_unit="cM/Mb", chrom_sizes=chrom_sizes, inputs=inputs, tools=tools, notes=notes,
                         extra=extra)
    for c in ("start", "end", "n_loci"):
        blocks[c] = blocks[c].astype(np.int64)
    _write_planted(results, os.path.join(run.work, "planted.tsv"))
    at_shared: dict = {}
    for c, a, b in zip(hit["chrom"], hit["start"], hit["end"]):
        at_shared.setdefault(c, []).append((int(a), int(b)))
    _write_tables(run, xo, short, blocks, markers_df, sdf, power_df, seg, exposure, by_track, gaps, amb, meta, sites,
                  away, at_shared)
    n_pass = int((xo["filter"] == "PASS").sum())
    log.info(f"{n_pass:,} crossovers pass in {len(units)} offspring ({len(xo) - n_pass:,} flagged); "
             f"{len(kept):,} markers kept in tracks ({n_markers:,} passed the marker filters)")
    _report(run, run.outdir, args.features, args.window)
    log.info(f"done: {n_pass:,} crossovers in {os.path.join(args.outdir, 'crossovers.tsv')}")
    return 0
