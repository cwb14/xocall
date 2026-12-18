#!/usr/bin/env python3
"""Write the example data of the xocall tutorial into one folder.

One imaginary plant species studied three ways. Its reference genome, of two chromosomes, comes from the
inbred line Hil-2.
  ref.fa.gz                 the reference genome (Hil-2)
  lines.vcf.gz              variants of three more inbred lines against the reference (for xocall genomes)
  genes.gff3                the gene annotation of the reference
  f2.vcf.gz                 96 F2 plants of the cross Hil-2 x Far-1 and both parents, with read counts
                            (for xocall family)
  pollen.fq.gz, leaf.fq.gz  long reads of pollen and of leaf of one Hil-2 x Far-1 F1 plant (for xocall pool)
  Far-1.vcf.gz              variants of Far-1, a line from a distant population, against the reference
  truth/                    the simulated crossovers, to hold the calls against

Along every chromosome crossovers are frequent near both ends and rare in the center, and chr2 has one
hot region. Everything is simulated from fixed seeds, so every run writes the same files.
"""
import argparse
import gzip
import os
import sys

import numpy as np
import pandas as pd
import pysam

from xocall.simulate.family import simulate_family
from xocall.simulate.genome import random_genome, write_fasta
from xocall.simulate.genomes import mosaic_assemblies

SIZES = {"chr1": 2_500_000, "chr2": 1_700_000}
END_SHARE, END_RATE = 0.15, 4.0          # outer 15% of each chromosome: four times the base rate
CENTER, CENTER_RATE = (0.35, 0.65), 0.1  # the center: a tenth of the base rate
HOT = ("chr2", 400_000, 500_000, 8.0)    # the hot region: eight times the base rate
LINES = ["Mor-5", "Ste-1", "Vel-4"]
CROSS = ("Hil-2", "Far-1")               # parents of the F2 family and of the F1 whose pollen is sequenced;
                                         # Hil-2 is the reference line
SEED = 20261217

# genomes: lines drawn from a population founded by two haplotypes, one of them the reference line's;
# Far-1 carries a third haplotype throughout
POPULATION = 200           # haplotypes per generation
GENERATIONS = 75
DIVERGENCE = 0.015         # SNVs per bp between a founder haplotype and the reference
PRIVATE = 1e-4             # SNVs per bp of each line alone (new mutations, errors)
GENE_SPACING, GENE_MEDIAN = 8_000, 2_500

# family: F2 plants sequenced at low depth
F2_PLANTS = 96
MARKERS_PER_BP = 1 / 4_000
F2_DEPTH = 4.0
F2_ERROR = 0.005

# pool: long reads of one F1 plant. To keep the files small there are a few hundred reads instead of
# millions, and the F1 has 60 times the F2's crossovers per meiosis, so that enough reads carry one
POOL_MORGANS = 60.0
POOL_READS, LEAF_READS = 640, 60
READ_LENGTH = 12_000       # median read length
READ_ERROR = 0.02          # substitutions and 1-bp indels per base
CHIMERA = 0.01             # reads that join two unrelated molecules (library artifacts)


def pieces(chrom: str) -> list[tuple[int, int, float]]:
    """Recombination rate along a chromosome as (start, end, rate relative to the base rate); later pieces win."""
    n = SIZES[chrom]
    out = [(0, int(END_SHARE * n), END_RATE), (int((1 - END_SHARE) * n), n, END_RATE),
           (int(CENTER[0] * n), int(CENTER[1] * n), CENTER_RATE)]
    if chrom == HOT[0]:
        out.append(HOT[1:])
    return out


def cumulative(chrom: str) -> tuple[np.ndarray, np.ndarray]:
    """Positions and the share of the chromosome's genetic length reached at each."""
    n = SIZES[chrom]
    p = pieces(chrom)
    x = np.array(sorted({0, n} | {v for a, b, _ in p for v in (a, b)}), dtype=np.float64)
    mid = (x[:-1] + x[1:]) / 2
    rate = np.ones(mid.size)
    for a, b, f in p:
        rate[(mid >= a) & (mid < b)] = f
    cum = np.r_[0.0, np.cumsum(rate * np.diff(x))]
    return x, cum / cum[-1]


def place(rng, chrom: str, n: int) -> np.ndarray:
    """n crossover positions on chrom, drawn along its landscape (sorted, 0-based)."""
    x, c = cumulative(chrom)
    return np.sort(np.interp(rng.random(n), c, x).astype(np.int64))


# ---------------------------------------------------------------- genomes

def _founder_at(hap, pos):
    starts, founders = hap
    return founders[np.searchsorted(starts, pos, side="right") - 1]


def _recombine(rng, a, b, chrom):
    """A gamete of parent haplotypes a and b (one meiosis, 1 Morgan, no interference)."""
    xs = place(rng, chrom, rng.poisson(1.0))
    first = rng.random() < 0.5
    cuts = np.unique(np.r_[0, a[0], b[0], xs])
    side = (np.searchsorted(xs, cuts, side="right") % 2 == 0) == first        # True: take a
    f = np.where(side, _founder_at(a, cuts), _founder_at(b, cuts))
    keep = np.r_[True, f[1:] != f[:-1]]
    return cuts[keep], f[keep]


def lines_blocks(rng) -> dict:
    """{line: {chrom: [(start, founder), ...]}}: lines sampled from a population descended from the
    founders, so that some of their crossovers are shared by descent."""
    blocks = {line: {} for line in LINES}
    for chrom in SIZES:
        pop = [(np.array([0]), np.array([i % 2])) for i in range(POPULATION)]
        for _ in range(GENERATIONS):
            pop = [_recombine(rng, pop[i], pop[j], chrom)
                   for i, j in (rng.choice(POPULATION, 2, replace=False) for _ in range(POPULATION))]
        for line, k in zip(LINES, rng.choice(POPULATION, len(LINES), replace=False)):
            s, f = pop[k]
            blocks[line][chrom] = [(int(a), int(b)) for a, b in zip(s, f)]
    return blocks


def write_lines_vcf(path: str, ref: dict, seqs: dict) -> None:
    """Variants-only VCF (GT) of the lines, as a variant caller writes it: one row wherever a line differs
    from the reference, POS 1-based."""
    names = list(seqs)
    head = ["##fileformat=VCFv4.2"] + [f"##contig=<ID={c},length={len(s)}>" for c, s in ref.items()]
    head += ['##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
             "\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"] + names)]
    with pysam.BGZFile(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode())
        for c, s in ref.items():
            r = np.frombuffer(s.encode(), dtype="S1")
            q = np.array([np.frombuffer(seqs[n][c].encode(), dtype="S1") for n in names])
            rows = []
            for p in np.flatnonzero((q != r).any(axis=0)):
                alts, gts = [], []
                for b in q[:, p]:
                    if b == r[p]:
                        gts.append("0/0")
                        continue
                    if b not in alts:
                        alts.append(b)
                    k = alts.index(b) + 1
                    gts.append(f"{k}/{k}")
                rows.append(f"{c}\t{p + 1}\t.\t{r[p].decode()}\t{','.join(a.decode() for a in alts)}\t.\tPASS\t.\tGT\t"
                            + "\t".join(gts))
            fh.write(("\n".join(rows) + "\n").encode())
    pysam.tabix_index(path, preset="vcf", force=True)


def write_genes(path: str, rng) -> None:
    """Gene annotation (GFF3, 1-based closed): a gene every 10 kb on average, a few kb long."""
    with open(path, "w") as fh:
        fh.write("##gff-version 3\n")
        k = 0
        for c, n in SIZES.items():
            pos = 0
            while True:
                pos += int(rng.exponential(GENE_SPACING))
                length = int(np.clip(rng.lognormal(np.log(GENE_MEDIAN), 0.45), 500, 20_000))
                if pos + length >= n:
                    break
                k += 1
                strand = "+-"[int(rng.integers(0, 2))]
                fh.write(f"{c}\texample\tgene\t{pos + 1}\t{pos + length}\t.\t{strand}\t.\tID=gene{k:04d}\n")
                pos += length


# ---------------------------------------------------------------- family

def write_family(out: str, ref_path: str) -> pd.DataFrame:
    """F2 VCF from xocall's family simulator (inbred parents, both in the VCF), with the samples renamed and REF
    taken from the reference."""
    tmp = os.path.join(out, "f2.sim.vcf.gz")
    _, truth = simulate_family("f2", F2_PLANTS, SIZES, MARKERS_PER_BP, F2_DEPTH, F2_ERROR, seed=SEED + 2,
                               landscape={c: pieces(c) for c in SIZES}, morgans=1.0, out=tmp)
    names = {"P1": CROSS[0], "P2": CROSS[1]}
    names.update({f"o{i:02d}": f"F2-{i:03d}" for i in range(1, F2_PLANTS + 1)})
    truth["unit"] = truth["unit"].map(names)
    path = os.path.join(out, "f2.vcf.gz")
    with pysam.FastaFile(ref_path) as fa, gzip.open(tmp, "rt") as src, pysam.BGZFile(path, "wb") as dst:
        seq = {}
        for line in src:
            if line.startswith("##source"):
                continue
            if line.startswith("#CHROM"):
                f = line.rstrip("\n").split("\t")
                line = "\t".join(f[:9] + [names[x] for x in f[9:]]) + "\n"
            elif not line.startswith("#"):
                f = line.split("\t", 5)
                c, p = f[0], int(f[1]) - 1
                if c not in seq:
                    seq = {c: fa.fetch(c)}
                r = seq[c][p]
                alt = "ACGT"[("ACGT".index(r) + 1 + p % 3) % 4]
                line = "\t".join(f[:3] + [r, alt] + f[5:])
            dst.write(line.encode())
    for f in (tmp, tmp + ".tbi", tmp + ".csi"):
        if os.path.exists(f):
            os.remove(f)
    pysam.tabix_index(path, preset="vcf", force=True)
    return truth


# ---------------------------------------------------------------- pool

_BASES = np.frombuffer(b"ACGT", dtype=np.uint8)
_COMP = bytes.maketrans(b"ACGT", b"TGCA")


def _errors(rng, read: bytes) -> bytes:
    a = np.frombuffer(read, dtype=np.uint8).copy()
    u = rng.random(a.size)
    sub = u < READ_ERROR / 2
    a[sub] = _BASES[rng.integers(0, 4, int(sub.sum()))]
    reps = np.ones(a.size, dtype=np.int64)
    reps[(u >= READ_ERROR / 2) & (u < 0.75 * READ_ERROR)] = 2             # 1-bp insertion (a copy)
    reps[(u >= 0.75 * READ_ERROR) & (u < READ_ERROR)] = 0                  # 1-bp deletion
    return np.repeat(a, reps).tobytes()


def write_reads(path: str, haps: list[dict], n_reads: int, morgans: float, rng, prefix: str) -> list[dict]:
    """Long reads of single molecules of the F1's two haplotypes. With morgans > 0 a molecule carries a
    crossover with chance 1 - exp(-genetic length it spans), placed along the landscape."""
    chroms = list(SIZES)
    weight = np.array([SIZES[c] for c in chroms], dtype=np.float64)
    truth = []
    with gzip.open(path, "wb", compresslevel=6) as fh:
        for i in range(n_reads):
            n = int(min(rng.lognormal(np.log(READ_LENGTH), 0.4), 0.9 * min(SIZES.values())))
            c = chroms[rng.choice(len(chroms), p=weight / weight.sum())]
            s = int(rng.integers(0, SIZES[c] - n))
            h = int(rng.integers(0, 2))
            name = f"{prefix}_{i}"
            if rng.random() < CHIMERA:
                c2 = chroms[rng.choice(len(chroms))]
                s2 = int(rng.integers(0, SIZES[c2] - n))
                k = n // 2
                seq = haps[h][c][s:s + k] + haps[1 - h][c2][s2 + k:s2 + n]
                truth.append(dict(read=name, chrom=c, pos=s + k, kind="chimera"))
            else:
                seq = haps[h][c][s:s + n]
                if morgans > 0:
                    x, cum = cumulative(c)
                    lo, hi = np.interp(s, x, cum), np.interp(s + n, x, cum)
                    if rng.random() < 1 - np.exp(-morgans * (hi - lo)):
                        p = int(np.interp(lo + rng.random() * (hi - lo), cum, x))
                        p = min(max(p, s + 1), s + n - 1)
                        seq = haps[h][c][s:p] + haps[1 - h][c][p:s + n]
                        truth.append(dict(read=name, chrom=c, pos=p, kind="crossover"))
            if rng.random() < 0.5:
                seq = seq.translate(_COMP)[::-1]
            seq = _errors(rng, seq)
            fh.write(b"@" + name.encode() + b"\n" + seq + b"\n+\n" + b"5" * len(seq) + b"\n")
    return truth


def write_pool(out: str, ref: dict, seqs: dict, rng) -> pd.DataFrame:
    haps = [{c: s.encode() for c, s in ref.items()}, {c: s.encode() for c, s in seqs[CROSS[1]].items()}]
    t = write_reads(os.path.join(out, "pollen.fq.gz"), haps, POOL_READS, POOL_MORGANS, rng, "pollen")
    t += write_reads(os.path.join(out, "leaf.fq.gz"), haps, LEAF_READS, 0.0, rng, "leaf")
    return pd.DataFrame(t, columns=["read", "chrom", "pos", "kind"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Write the example data of the xocall tutorial (about 5 MB).")
    ap.add_argument("-o", "--outdir", default="xocall_example", help="folder to write into [xocall_example]")
    args = ap.parse_args(argv)
    out = args.outdir
    os.makedirs(os.path.join(out, "truth"), exist_ok=True)
    rng = np.random.default_rng(SEED)
    ref = random_genome(SIZES, seed=SEED)
    ref_path = os.path.join(out, "ref.fa.gz")
    write_fasta(ref, ref_path)
    pysam.faidx(ref_path)
    blocks = lines_blocks(rng)
    blocks[CROSS[1]] = {c: [(0, 2)] for c in SIZES}
    seqs, g = mosaic_assemblies(ref, blocks, DIVERGENCE, seed=SEED + 1, private=PRIVATE)
    write_lines_vcf(os.path.join(out, "lines.vcf.gz"), ref, {x: seqs[x] for x in LINES})
    write_lines_vcf(os.path.join(out, f"{CROSS[1]}.vcf.gz"), ref, {CROSS[1]: seqs[CROSS[1]]})
    write_genes(os.path.join(out, "genes.gff3"), rng)
    g.rename(columns={"line": "unit"}).to_csv(os.path.join(out, "truth", "genomes.tsv"), sep="\t", index=False)
    f = write_family(out, ref_path)
    f[["chrom", "pos", "unit"]].to_csv(os.path.join(out, "truth", "family.tsv"), sep="\t", index=False)
    p = write_pool(out, ref, seqs, np.random.default_rng(SEED + 3))
    p.to_csv(os.path.join(out, "truth", "pool.tsv"), sep="\t", index=False)
    print(f"example data written to {out}/", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
