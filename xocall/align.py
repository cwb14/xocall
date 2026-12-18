"""minimap2 front doors: an assembly to a PAF against the reference (preset from its measured divergence),
reads to a sorted, indexed BAM, and short vs long reads from read lengths."""
import json
import math
import os
import re
import shlex

import numpy as np
import pysam

from .genomes import _constants as K
from .refs import read_fai
from .run import find_exe
from .simulate.genome import write_fasta

_CS_RE = re.compile(r":([0-9]+)|\*[a-z][a-z]")


def preset_for_divergence(divergence: float) -> str:
    """minimap2 assembly preset for an SNV divergence (substitutions per aligned base)."""
    for cut, preset in K.ASM_PRESET_BY_DIVERGENCE:
        if divergence < cut:
            return preset
    return K.ASM_PRESET_MAX


def _snv_divergence(paf: str) -> tuple[int, int]:
    """(SNVs, aligned match/mismatch bases) over the primary alignments of a PAF with cs tags."""
    snv = bases = 0
    with open(paf) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if "tp:A:P" not in f[12:]:
                continue
            cs = next((t[5:] for t in f[12:] if t.startswith("cs:Z:")), "")
            for m in _CS_RE.finditer(cs):
                if m.group(1):
                    bases += int(m.group(1))
                else:
                    snv += 1
                    bases += 1
    return snv, bases


def measure_divergence(run, ref_fa: str, asm_fa: str, threads: int, stem: str) -> dict:
    """SNV divergence between the assembly and the reference: DIVERGENCE_PIECES pieces of
    DIVERGENCE_PIECE_BP spread evenly along the longest reference chromosome (the whole chromosome if
    shorter) aligned as queries to the assembly with FIRST_PASS_PRESET, primary alignments only."""
    sizes = read_fai(ref_fa)
    longest = max(sizes, key=lambda c: sizes[c])
    L = sizes[longest]
    n, w = K.DIVERGENCE_PIECES, K.DIVERGENCE_PIECE_BP
    if L <= n * w:
        pieces = [(0, L)]
    else:
        pieces = [(int(s), int(s) + w) for s in (np.arange(n) + 0.5) * L / n - w / 2]
    with pysam.FastaFile(ref_fa) as fa:
        seqs = {f"{longest}:{s}-{e}": fa.fetch(longest, s, e) for s, e in pieces}
    pieces_fa = os.path.join(run.work, f"{stem}.divergence_pieces.fa")
    first = os.path.join(run.work, f"{stem}.divergence.paf")
    write_fasta(seqs, pieces_fa)
    run.sh(["minimap2", "-c", "--cs", "--secondary=no", "-x", K.FIRST_PASS_PRESET, "-t", max(1, threads), asm_fa,
            pieces_fa], stdout=first)
    os.remove(pieces_fa)                  # a copy of reference pieces, needed only by this alignment
    snv, bases = _snv_divergence(first)
    return dict(chrom=longest, piece_bp=sum(e - s for s, e in pieces), aligned_bp=bases, snvs=snv,
                divergence=snv / bases if bases else float("nan"))


def asm_to_paf(run, ref_fa: str, asm_fa: str, out_paf: str, threads: int) -> str:
    """Align an assembly to the reference: minimap2 -c --cs --secondary=no -x <preset>, the preset chosen
    from the measured SNV divergence (measure_divergence, preset_for_divergence). Writes out_paf and
    out_paf + '.json' (preset, divergence, minimap2 version); skipped when both exist and the step's
    checkpoint matches the inputs. Returns out_paf."""
    name = "asm_to_paf." + os.path.basename(out_paf)
    params = dict(rule=K.ASM_PRESET_BY_DIVERGENCE, first=K.FIRST_PASS_PRESET,
                  pieces=(K.DIVERGENCE_PIECES, K.DIVERGENCE_PIECE_BP))
    side = out_paf + ".json"
    if run.stage(name, [ref_fa, asm_fa], params) and os.path.exists(out_paf) and os.path.exists(side):
        return out_paf
    stem = re.sub(r"\.paf(\.gz)?$", "", os.path.basename(out_paf))
    info = measure_divergence(run, ref_fa, asm_fa, threads, stem)
    if info["aligned_bp"]:
        preset = preset_for_divergence(info["divergence"])
        run.log.info(f"{os.path.basename(asm_fa)}: SNV divergence {info['divergence']:.3%} over "
                     f"{info['aligned_bp'] / 1e6:.2f} Mb of {info['chrom']} -> minimap2 -x {preset}")
    else:
        preset = K.ASM_PRESET_MAX
        run.log.warning(f"{asm_fa}: no part of the longest reference chromosome {info['chrom']} aligns to it; "
                        f"using the most tolerant preset, {preset}")
    run.sh(["minimap2", "-c", "--cs", "--secondary=no", "-x", preset, "-t", max(1, threads), ref_fa, asm_fa],
           stdout=out_paf)
    info.update(preset=preset, minimap2=run.tool_version("minimap2"))
    if math.isnan(info["divergence"]):
        info["divergence"] = None
    with open(side + ".tmp", "w") as fh:
        json.dump(info, fh, indent=1)
    os.replace(side + ".tmp", side)
    run.done(name)
    return out_paf


def reads_to_bam(run, ref_fa: str, files: list[str], tech: str | None, out_bam: str, threads: int) -> str:
    """Map reads with minimap2 -a -x <preset> piped to samtools sort; index the BAM (CSI when a reference
    sequence is longer than BAI can address, else BAI). tech: short, hifi, ont, rna, rna-long, or None to
    decide short vs long from the read lengths (detect_tech). Short-read files (short, rna) are mapped as
    pairs in the order given (R1, R2, R1, R2, ...; an odd number of files above one is refused); files of
    long reads are mapped one by one; several parts are merged. Duplicates are not marked. The read group
    ID and SM are the BAM file name without .bam. Skipped when the BAM and an index exist and the step's
    checkpoint matches the inputs. Returns out_bam."""
    if not files:
        raise ValueError("reads_to_bam: no read files")
    tech = tech or detect_tech(files[0])
    if tech not in K.READ_PRESETS:
        raise SystemExit(f"xocall: unknown read technology '{tech}'; use one of short, hifi, ont, rna, rna-long.")
    preset = K.READ_PRESETS[tech]
    name = "reads_to_bam." + os.path.basename(out_bam)
    paired = preset in K.PAIRED_PRESETS
    if paired and len(files) > 1 and len(files) % 2:
        raise SystemExit(f"xocall: {len(files)} short-read files for {os.path.basename(out_bam)}: an odd number. Give "
                         "the two files of each pair in order (R1, R2, R1, R2, ...), or a single file.")
    if run.stage(name, [ref_fa, *files], dict(preset=preset)) and os.path.exists(out_bam) \
            and (os.path.exists(out_bam + ".bai") or os.path.exists(out_bam + ".csi")):
        return out_bam
    sm = re.sub(r"\.bam$", "", os.path.basename(out_bam))
    run.log.info(f"{sm}: mapping {len(files)} read file(s) ({tech}) with minimap2 -x {preset}")
    mm_threads = max(1, threads - 1)     # one thread for sorting
    groups = [files[i:i + 2] for i in range(0, len(files), 2)] if paired else [[f] for f in files]
    parts = []
    for k, g in enumerate(groups):
        part = out_bam if len(groups) == 1 else f"{out_bam}.part{k}.bam"
        tmp = part + ".tmp.bam"
        mm = [find_exe("minimap2"), "-a", "-x", preset, "-t", str(mm_threads), "-R", f"@RG\\tID:{sm}\\tSM:{sm}",
              ref_fa, *g]
        srt = [find_exe("samtools"), "sort", "-@", "1", "-T", os.path.join(run.work, f"{sm}.sort{k}"), "-o", tmp, "-"]
        run.sh(["bash", "-o", "pipefail", "-c", shlex.join(mm) + " | " + shlex.join(srt)])
        os.replace(tmp, part)
        parts.append(part)
    if len(parts) > 1:
        run.sh(["samtools", "merge", "-f", "-c", "-p", "-@", max(1, threads - 1), "-o", out_bam + ".tmp.bam", *parts])
        os.replace(out_bam + ".tmp.bam", out_bam)
        for p in parts:
            os.remove(p)
    _index_bam(run, out_bam)
    run.tool_version("minimap2")
    run.tool_version("samtools")
    run.done(name)
    return out_bam


def _index_bam(run, bam: str) -> str:
    """samtools index: CSI (-c) when a sequence in the header is longer than BAI_MAX_BP, else BAI. Returns
    the index path."""
    with pysam.AlignmentFile(bam, check_sq=False) as fh:
        longest = max(fh.header.lengths, default=0)
    csi = longest > K.BAI_MAX_BP
    for ext in (".bai", ".csi"):
        if os.path.exists(bam + ext):
            os.remove(bam + ext)
    run.sh(["samtools", "index", *(["-c"] if csi else []), bam])
    return bam + (".csi" if csi else ".bai")


def detect_tech(fastq: str) -> str:
    """'short' or 'long': median length of the first TECH_SAMPLE_READS reads above SHORT_READ_MAX_BP is long."""
    lens = []
    try:
        with pysam.FastxFile(fastq) as fh:
            for rec in fh:
                lens.append(len(rec.sequence))
                if len(lens) >= K.TECH_SAMPLE_READS:
                    break
    except (OSError, ValueError) as e:
        raise SystemExit(f"xocall: cannot read {fastq}: {e}")
    if not lens:
        raise SystemExit(f"xocall: no reads in {fastq}")
    return "long" if float(np.median(lens)) > K.SHORT_READ_MAX_BP else "short"
