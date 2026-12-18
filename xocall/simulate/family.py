"""Simulated families with known crossovers, written as a multi-sample VCF.

Crossovers follow the gamma model of interference: chiasmata on the four-strand bundle are a renewal
process with gamma-distributed spacing (shape nu, mean 0.5 Morgan; nu = 1 is no interference), and a
gamete receives each chiasma with probability 1/2. No crossover is obligatory.
"""
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd
import pysam

from ..run import find_exe

CROSSES = ("f1", "f2", "bc", "ril", "dh", "gametes")
DECOYS = ("paralog", "conversion", "shared_break", "shared_break_frac", "duplicate_sample", "intercross")
RELATIVES = {"relative1": "R1", "relative2": "R2", "unrelated": "U1"}
_READ_ERROR = 0.001        # chance that a read shows the wrong allele (base quality 30)
_GT_ERROR = 0.01           # error rate assumed when the simulated genotype call is made from the reads
_CONVERSION_BP = 2000      # a conversion tract covers 1-3 markers of one track within this distance
_BURN_IN = 10              # chiasma spacings simulated before the chromosome start (stationary process)
_BACKGROUND_CHUNKS = 100   # mean number of stretches per chromosome with their own background carriage
_BACKGROUND_SPREAD = 4.0   # beta concentration of the background carriage between stretches
_BASES = np.array(list("ACGT"))


def _genetic_map(size, pieces):
    """Physical positions and the share of the genetic length reached at each, for a recombination rate
    that is `rate` times the base rate inside each (start, end, rate) piece and the base rate elsewhere."""
    edges = sorted({0, int(size)} | {int(min(max(v, 0), size)) for a, b, _ in pieces for v in (a, b)})
    x = np.array(edges, dtype=np.float64)
    mid = (x[:-1] + x[1:]) / 2
    rate = np.ones(mid.size)
    for a, b, f in pieces:
        rate[(mid >= a) & (mid < b)] = float(f)
    cum = np.r_[0.0, np.cumsum(rate * np.diff(x))]
    return x, cum / cum[-1]


def _crossovers(rng, n, size, morgans, nu, gmap=None):
    """Crossover positions in n gametes of one chromosome: (gamete index, position). A position p means
    the switch lies between bases p - 1 and p (0-based), 1 <= p <= size - 1. gmap: (_genetic_map) places
    them along a recombination landscape instead of uniformly."""
    if size < 2 or morgans <= 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    mean = 0.5
    k = int(2 * (morgans / mean + _BURN_IN) + 20)
    gaps = rng.gamma(nu, mean / nu, size=(n, k))
    t = np.cumsum(gaps, axis=1) - _BURN_IN * mean
    while (t[:, -1] < morgans).any():
        more = rng.gamma(nu, mean / nu, size=(n, k))
        t = np.concatenate([t, t[:, -1:] + np.cumsum(more, axis=1)], axis=1)
    keep = (t > 0) & (t < morgans) & (rng.random(t.shape) < 0.5)
    gi, _ = np.nonzero(keep)
    where = t[keep] / morgans * size if gmap is None else np.interp(t[keep] / morgans, gmap[1], gmap[0])
    pos = np.clip(where.astype(np.int64), 1, size - 1)
    return gi.astype(np.int64), pos


def _states(rng, gi, xpos, n, mpos):
    """(n, m) int8 haplotype (0/1) carried by each gamete at the markers; the first is drawn at random."""
    m = mpos.size
    tog = np.zeros((n, m + 1), dtype=np.int8)
    np.add.at(tog, (gi, np.searchsorted(mpos, xpos, side="left")), 1)
    start = rng.integers(0, 2, n).astype(np.int8)
    return ((start[:, None] + np.cumsum(tog[:, :m], axis=1, dtype=np.int64)) & 1).astype(np.int8)


def _ril(rng, n, size, morgans, nu, mpos, selfings, gmap=None):
    """Lines selfed `selfings` times from the F1 by single-seed descent. Returns the two haplotypes
    (n, m) of each line (0 = parent 1, 1 = parent 2) and, per line and marker interval, the position
    of a crossover that fell into it."""
    m = mpos.size
    h1 = np.zeros((n, m), dtype=np.int8)
    h2 = np.ones((n, m), dtype=np.int8)
    where = np.zeros((n, m + 1), dtype=np.int64)
    for _ in range(selfings):
        new = []
        for _hap in range(2):
            gi, xp = _crossovers(rng, n, size, morgans, nu, gmap)
            where[gi, np.searchsorted(mpos, xp, side="left")] = xp
            new.append(np.where(_states(rng, gi, xp, n, mpos) == 0, h1, h2))
        h1, h2 = new
    return h1, h2, where


def _background(rng, size, mpos, f):
    """Chance that a population haplotype carries the private allele at each marker: constant within
    stretches (linkage disequilibrium), beta-distributed between them with mean f."""
    n_chunk = max(1, rng.poisson(_BACKGROUND_CHUNKS))
    edges = np.sort(rng.integers(0, max(size, 1), n_chunk - 1))
    level = rng.beta(f * _BACKGROUND_SPREAD, (1 - f) * _BACKGROUND_SPREAD, n_chunk)
    return level[np.searchsorted(edges, mpos, side="right")]


def _fields(ref_n, alt_n, haploid):
    """VCF sample fields 'GT:AD' from read counts, (m, n) object array; the genotype is the most likely
    one given the counts."""
    width = int(alt_n.max()) + 1 if alt_n.size else 1
    code = ref_n.astype(np.int64) * width + alt_n
    uniq, inv = np.unique(code, return_inverse=True)
    r, a = uniq // width, uniq % width
    n = r + a
    le, l1 = np.log(_GT_ERROR), np.log1p(-_GT_ERROR)
    if haploid:
        gt = np.where(n == 0, ".", np.where(a > r, "1", np.where(r > a, "0", ".")))
    else:
        ll = np.stack([a * le + r * l1, n * np.log(0.5), r * le + a * l1])
        gt = np.where(n == 0, "./.", np.array(["0/0", "0/1", "1/1"])[ll.argmax(axis=0)])
    table = np.array([f"{g}:{x},{y}" for g, x, y in zip(gt, r, a)], dtype=object)
    return table[inv.reshape(code.shape)]


def simulate_family(cross: str, n_offspring: int, chrom_sizes: dict, marker_density: float, depth: float | None,
                    error: float, seed: int, parents_in_vcf: bool = True, ase_dispersion: float = 0.0,
                    interference_nu: float = 1.0, decoys: dict | None = None, ref_is_parent1: bool = True, *,
                    out: str | None = None, morgans: float = 1.0, missing: float = 0.0, depth_cv: float = 0.3,
                    relatives: dict | None = None, ril_selfings: int = 5,
                    parent_depth: float | None = None, deserts: dict | None = None,
                    landscape: dict | None = None, distortion: dict | None = None,
                    locus_depth_cv: float = 0.0, expression: dict | None = None,
                    runs: dict | None = None) -> tuple[str, pd.DataFrame]:
    """Simulate one family and write it as a bgzip-compressed, indexed multi-sample VCF.

    cross           'f1'      two heterozygous parents; every marker is heterozygous in one parent and
                              homozygous in the other (tracks 'parent1' and 'parent2', one meiosis each)
                    'f2'      selfed F1 of two inbred parents (two meioses per plant, track 'cross')
                    'bc'      F1 x parent 1 (one meiosis)
                    'ril'     the F1 selfed `ril_selfings` times by single-seed descent
                    'dh'      doubled haploids of the F1 (one meiosis)
                    'gametes' haploid gametes of the F1 (one meiosis; haploid genotypes)
    n_offspring     number of offspring (lines, gametes)
    chrom_sizes     {name: length in bp}
    marker_density  markers per bp, placed uniformly at random
    depth           mean read depth per sample; None writes genotypes only (FORMAT GT instead of GT:AD)
    error           genotype error: share of sample x marker genotypes replaced by a wrong genotype (the
                    other haplotype's genotype; in an F2 a random other dosage). Reads of that sample
                    then show the wrong genotype. Each read also shows the wrong allele 1 time in 1000.
    seed            random seed; the same arguments give the same file
    parents_in_vcf  write the parents as samples P1 and P2 (for f2, bc, ril, dh and gametes these are
                    the two inbred founders, not the F1)
    ase_dispersion  overdispersion rho of the allele balance of heterozygotes (beta-binomial, as from
                    allele-specific expression in RNA-seq); 0 = binomial
    interference_nu shape of the gamma model; 1 = no interference
    decoys          {'paralog': n          n markers heterozygous in every sample, at twice the depth
                     'intercross': n       f1 only: n markers heterozygous in both parents
                     'conversion': n       n tracts in which one offspring shows the other haplotype of
                                           one track at 1-3 consecutive markers of that track (< 2 kb)
                     'shared_break': n     n points from which, to the chromosome end, the haplotypes
                                           of the offspring are swapped in the data but not in the truth.
                                           With inbred parents in the VCF every offspring then seems to
                                           switch there. Where phase comes from the offspring alone (f1,
                                           or no parents) a swap in all offspring cannot be seen at all.
                     'shared_break_frac': f   share of the offspring swapped at each such point
                                           (default 1.0); 0.5 is what a misjoined contig looks like
                     'duplicate_sample': True  one offspring sequenced twice, the second time under the
                                           name '<name>_dup' (same genotypes, new reads)}
    ref_is_parent1  True: the reference allele is the allele of parent 1 (f1: of the homozygous
                    parent) at every marker. False: at a random half of the markers it is the other
                    one, so neither parent matches the reference.
    out             path of the VCF (.vcf.gz); default: a file in a new temporary folder
    morgans         genetic length of every chromosome per meiosis
    missing         share of sample x marker cells with no data, on top of zero depth by chance
    depth_cv        spread (log-normal sigma) of the mean depth between samples
    relatives       f1 only: {'relative1': f} adds sample R1, which carries one whole haplotype of
                    parent 1 plus an unrelated haplotype that holds each private allele of the family
                    with chance about f (varying along the chromosome); 'relative2' adds R2 likewise
                    for parent 2; 'unrelated' adds U1, two unrelated haplotypes
    ril_selfings    generations of selfing after the F1 for 'ril' (5 = F6)
    parent_depth    mean read depth of P1 and P2 when it differs from `depth`
    deserts         {chrom: [(start, end), ...]} stretches (0-based, half-open) without any marker
    landscape       {chrom: [(start, end, rate), ...]} recombination rate inside each stretch as a multiple
                    of the rate elsewhere; the genetic length of the chromosome stays `morgans`
    distortion      {'chrom': c, 'pos': p, 'ratio': f, 'track': name} selection on gametes: a share f of
                    the gametes of that meiosis (default: the first track; f2: one of the two meioses)
                    carries haplotype 0 at the marker nearest to p, with linked markers following by
                    recombination. Not for 'ril'.
    locus_depth_cv  spread (gamma, coefficient of variation) of the depth between sites, the same factor
                    for every sample at a site, on top of Poisson sampling. 'paralog' decoys are the
                    collapsed duplicates: twice the depth, every sample heterozygous.
    expression      RNA-like data: {'gene_bp': length of a gene, 'level_sd': spread (sigma of the natural
                    log) of expression between genes, 'skew': overdispersion rho of a per-gene allelic
                    bias, 'balance': instead of a random bias, the share b of the reads that come from
                    haplotype 0 of the heterozygous parent in every gene (the segregating allele then has b
                    or 1 - b, by marker)}. All sites of a gene share its depth factor, and in every
                    heterozygous sample the same haplotype's allele is the more expressed one.
    runs            {chrom: [(start, end, kind), ...]} stretches (0-based, half-open) whose markers do not
                    segregate. 'fixed': the parents are homozygous for different alleles there, so every
                    offspring is heterozygous (kind 'fixed' in truth). 'duplicate': a collapsed duplicate,
                    every sample heterozygous at twice the depth (kind 'paralog'). Not for 'gametes'.

    Returns (vcf_path, truth).
    truth: one row per true crossover: chrom, pos, unit, track.
      pos    0-based; the haplotype changes between bases pos - 1 and pos, so markers at positions
             < pos are on the left haplotype and markers at positions >= pos on the right one.
      unit   the offspring. track: 'parent1' or 'parent2' (f1), 'cross' otherwise.
      For 'ril' the rows are the junctions between ancestry blocks of the finished line (changes of
      its parent-2 dosage along the markers). For the other crosses every crossover of the meiosis is
      listed, including those outside the markers and pairs within one marker interval.
      A duplicated sample has no rows of its own.
    truth.attrs:
      'roles'         {sample: role} in VCF column order (parent1, parent2, relative1, relative2,
                      unrelated, offspring or gametes)
      'markers'       table chrom, pos (0-based), kind ('p1' / 'p2' = heterozygous in that parent,
                      'ab' = inbred parents differ, 'intercross', 'paralog', 'fixed'), hap (the haplotype, 0 or 1,
                      of the heterozygous parent that carries the segregating allele; 0 for 'ab'),
                      hap2 (intercross: the same for parent 2), alt_is_seg (True: the segregating allele,
                      for 'ab' the allele of parent 2, is ALT)
      'conversions'   table chrom, start, end (0-based, half-open, first to last marker), unit, track,
                      n_markers
      'shared_breaks' table chrom, pos, n_units
      'duplicates'    list of (copy name, original name)
    An offspring carries the segregating allele of a 'p1' marker when its parent-1 haplotype equals `hap`.
    """
    if cross not in CROSSES:
        raise ValueError(f"simulate_family: cross must be one of {', '.join(CROSSES)}")
    decoys = dict(decoys or {})
    relatives = dict(relatives or {})
    for name, known in ((decoys, DECOYS), (relatives, RELATIVES)):
        bad = [k for k in name if k not in known]
        if bad:
            raise ValueError(f"simulate_family: unknown decoy or relative key {bad[0]!r}; known: {', '.join(known)}")
    if cross != "f1" and (decoys.get("intercross") or relatives):
        raise ValueError("simulate_family: 'intercross' decoys and relatives are for cross 'f1' only")
    if distortion and cross == "ril":
        raise ValueError("simulate_family: distortion is not available for cross 'ril'")
    if runs and cross == "gametes":
        raise ValueError("simulate_family: runs of heterozygous sites are not available for cross 'gametes'")
    for c, spans in (runs or {}).items():
        for span in spans:
            if len(span) != 3 or span[2] not in ("fixed", "duplicate"):
                raise ValueError(f"simulate_family: a run is (start, end, 'fixed' | 'duplicate'), got {span!r}")
    rng = np.random.default_rng(seed)
    n = int(n_offspring)
    haploid = cross == "gametes"
    tracks = ["parent1", "parent2"] if cross == "f1" else ["cross"]

    # markers of all chromosomes
    chroms = list(chrom_sizes)
    mpos = {}
    for c in chroms:
        size = int(chrom_sizes[c])
        m = min(size, max(1, int(round(size * marker_density))))
        mpos[c] = np.sort(rng.choice(size, m, replace=False)).astype(np.int64)
        for a, b in (deserts or {}).get(c, ()):
            mpos[c] = mpos[c][(mpos[c] < a) | (mpos[c] >= b)]
    m_tot = sum(p.size for p in mpos.values())
    mchrom = np.repeat(np.arange(len(chroms)), [mpos[c].size for c in chroms])
    kind = np.where(rng.random(m_tot) < 0.5, "p1", "p2").astype(object) if cross == "f1" \
        else np.full(m_tot, "ab", dtype=object)
    n_par, n_ic = int(decoys.get("paralog", 0)), int(decoys.get("intercross", 0))
    pick = rng.choice(m_tot, min(m_tot, n_par + n_ic), replace=False)
    kind[pick[:n_par]] = "paralog"
    kind[pick[n_par:]] = "intercross"
    for ci, c in enumerate(chroms):
        at = np.nonzero(mchrom == ci)[0]
        for a, b, what in (runs or {}).get(c, ()):
            inside = at[(mpos[c] >= a) & (mpos[c] < b)]
            kind[inside] = "fixed" if what == "fixed" else "paralog"
    hap = rng.integers(0, 2, m_tot).astype(np.int8) if cross == "f1" else np.zeros(m_tot, dtype=np.int8)
    hap2 = rng.integers(0, 2, m_tot).astype(np.int8)
    hap2[kind != "intercross"] = 0
    alt_is_seg = np.ones(m_tot, dtype=bool) if ref_is_parent1 else rng.random(m_tot) < 0.5
    alt_is_seg[(kind == "paralog") | (kind == "intercross") | (kind == "fixed")] = True
    ref_base = rng.integers(0, 4, m_tot)
    alt_base = (ref_base + rng.integers(1, 4, m_tot)) % 4

    width = len(str(n))
    units = [f"{'g' if haploid else 'o'}{i + 1:0{width}d}" for i in range(n)]
    dup = int(rng.integers(0, n)) if decoys.get("duplicate_sample") and n else None
    roles = {}
    if parents_in_vcf:
        roles.update({"P1": "parent1", "P2": "parent2"})
    roles.update({RELATIVES[k]: k for k in RELATIVES if k in relatives})
    roles.update({u: "gametes" if haploid else "offspring" for u in units})
    if dup is not None:
        roles[units[dup] + "_dup"] = "gametes" if haploid else "offspring"
    n_fixed = len(roles) - n - (dup is not None)            # parents and relatives come first

    # where the decoys go
    n_brk, frac = int(decoys.get("shared_break", 0)), float(decoys.get("shared_break_frac", 1.0))
    brk_chrom = rng.integers(0, len(chroms), n_brk)
    n_conv = int(decoys.get("conversion", 0))
    conv_chrom = rng.integers(0, len(chroms), n_conv)

    truth, conversions, breaks, alt_dosage, site_fx = [], [], [], [], []
    for ci, c in enumerate(chroms):
        size, pos = int(chrom_sizes[c]), mpos[c]
        m = pos.size
        gmap = _genetic_map(size, landscape[c]) if landscape and landscape.get(c) else None
        sel = mchrom == ci
        k_c, hap_c, hap2_c, seg_c = kind[sel], hap[sel], hap2[sel], alt_is_seg[sel]
        # true haplotypes of every meiosis at the markers
        if cross == "ril":
            h1, h2, where = _ril(rng, n, size, morgans, interference_nu, pos, int(ril_selfings), gmap)
            state = [h1, h2]
            ui, cell = np.nonzero(np.diff((h1 + h2).astype(np.int16), axis=1))
            truth.append(pd.DataFrame({"chrom": c, "pos": where[ui, cell + 1], "unit": np.array(units, dtype=object)[ui],
                                       "track": "cross"}))
        else:
            state = []
            for ti, t in enumerate(tracks if cross != "f2" else ["cross", "cross"]):
                gi, xp = _crossovers(rng, n, size, morgans, interference_nu, gmap)
                st = _states(rng, gi, xp, n, pos)
                if distortion and distortion.get("chrom") == c and m and \
                        ti == (tracks.index(distortion["track"]) if distortion.get("track") in tracks else 0):
                    # selection at a locus: a gamete with haplotype 1 there is replaced by its complement
                    at = int(np.abs(pos - int(distortion["pos"])).argmin())
                    turn = (st[:, at] == 1) & (rng.random(n) < 2 * float(distortion["ratio"]) - 1)
                    st[turn] ^= 1
                state.append(st)
                truth.append(pd.DataFrame({"chrom": c, "pos": xp, "unit": np.array(units, dtype=object)[gi],
                                           "track": t}))
        data = [s.copy() for s in state]
        # shared breaks: haplotypes swapped from a point onward in a share of the offspring
        for _ in range(int((brk_chrom == ci).sum())):
            p = int(rng.integers(1, max(size, 2)))
            who = rng.random(n) < frac if frac < 1 else np.ones(n, dtype=bool)
            for d in data:
                d[np.ix_(who, pos >= p)] ^= 1
            breaks.append((c, p, int(who.sum())))
        # conversion tracts
        for _ in range(int((conv_chrom == ci).sum())):
            t = int(rng.integers(0, len(data)))
            own = np.nonzero(k_c == ("p1", "p2")[t])[0] if cross == "f1" else np.arange(m)
            if own.size == 0:
                continue
            j = int(rng.integers(0, own.size))
            span = own[j:j + int(rng.integers(1, 4))]
            span = span[pos[span] - pos[span[0]] < _CONVERSION_BP]
            u = int(rng.integers(0, n))
            data[t][u, span] ^= 1
            conversions.append((c, int(pos[span[0]]), int(pos[span[-1]]) + 1, units[u], tracks[min(t, len(tracks) - 1)],
                                int(span.size)))
        # dosage of the segregating allele (for 'ab' markers: the allele of parent 2)
        wrong = rng.random((n, m)) < error
        if cross == "f1":
            carry1, carry2 = data[0] == hap_c, data[1] == hap_c
            d = np.where(k_c == "p1", carry1, carry2).astype(np.int8) ^ wrong
            ic = k_c == "intercross"
            both = carry1[:, ic].astype(np.int8) + (data[1][:, ic] == hap2_c[ic])
            d[:, ic] = np.where(wrong[:, ic], (both + rng.integers(1, 3, both.shape)) % 3, both)
        elif cross == "f2":
            d = data[0] + data[1]
            d = np.where(wrong, (d + rng.integers(1, 3, (n, m))) % 3, d).astype(np.int8)
        elif cross == "ril":
            d = data[0] + data[1]
            d = np.where(wrong, 2 - d, d).astype(np.int8)
        elif cross == "dh":
            d = (2 * (data[0] ^ wrong)).astype(np.int8)
        else:                                               # bc (diploid, 0/1) and gametes (haploid, 0/1)
            d = (data[0] ^ wrong).astype(np.int8)
        par = k_c == "paralog"
        fix = k_c == "fixed"                                # parents homozygous and different: never segregates
        d[:, par | fix] = 1
        top = 1 if haploid else 2
        rows = []
        # parents, then relatives, in the order of `roles`
        if parents_in_vcf:
            if cross == "f1":
                p1 = np.where((k_c == "p1") | (k_c == "intercross") | par, 1, 0)
                p2 = np.where((k_c == "p2") | (k_c == "intercross") | par, 1, np.where(fix, 2, 0))
            else:
                p1, p2 = np.where(par, 1, 0), np.where(par, 1, 2)
            rows += [p1, p2]
        for key in RELATIVES:
            if key not in relatives:
                continue
            f = _background(rng, size, pos, float(relatives[key]))
            pop = (rng.random(m) < f).astype(np.int8)
            if key == "unrelated":
                r = pop + (rng.random(m) < f)
            else:                                           # one whole haplotype (number 0) of that parent
                own = k_c == ("p1" if key == "relative1" else "p2")
                ibd = (own & (hap_c == 0)) | ((k_c == "intercross") & ((hap_c if key == "relative1" else hap2_c) == 0))
                r = pop + ibd
            rows.append(np.where(par, 1, r))
        fixed = np.array(rows, dtype=np.int8).reshape(len(rows), m)
        seg = np.concatenate([fixed, d] + ([d[dup:dup + 1]] if dup is not None else []), axis=0)
        ploidy = np.r_[np.full(n_fixed, 2), np.full(seg.shape[0] - n_fixed, top)][:, None]
        alt = np.where(seg_c[None, :], seg, ploidy - seg).astype(np.int8)
        alt_dosage.append((alt, ploidy, par))
        factor, p_het = np.ones(m), None
        if locus_depth_cv > 0:
            factor = factor * rng.gamma(1 / locus_depth_cv ** 2, locus_depth_cv ** 2, m)
        if expression:
            gene = pos // int(expression.get("gene_bp", 5000))
            _, gi_ = np.unique(gene, return_inverse=True)
            sd = float(expression.get("level_sd", 1.5))
            factor = factor * rng.lognormal(-0.5 * sd ** 2, sd, gi_.max() + 1 if m else 0)[gi_]
            if expression.get("balance") is not None or expression.get("skew", 0) > 0:
                if expression.get("balance") is not None:
                    bias = np.full(m, float(expression["balance"]))
                else:
                    a_ = (1 / float(expression["skew"]) - 1) / 2
                    bias = rng.beta(a_, a_, gi_.max() + 1 if m else 0)[gi_]     # share of reads from haplotype 0
                seg_share = np.where(hap_c == 0, bias, 1 - bias)             # of the segregating allele
                p_het = np.where(seg_c, seg_share, 1 - seg_share)            # of ALT
        site_fx.append((factor, p_het))

    truth = pd.concat(truth, ignore_index=True) if truth else pd.DataFrame(
        {"chrom": [], "pos": [], "unit": [], "track": []})
    truth["pos"] = truth["pos"].astype(np.int64)
    order = {c: i for i, c in enumerate(chroms)}
    truth = truth.assign(_c=truth["chrom"].map(order)).sort_values(["_c", "pos", "unit", "track"], kind="stable") \
        .drop(columns="_c").reset_index(drop=True)
    truth.attrs["roles"] = roles
    truth.attrs["markers"] = pd.DataFrame({
        "chrom": np.array(chroms, dtype=object)[mchrom], "pos": np.concatenate([mpos[c] for c in chroms]),
        "kind": kind, "hap": hap, "hap2": hap2, "alt_is_seg": alt_is_seg})
    truth.attrs["conversions"] = pd.DataFrame(conversions, columns=["chrom", "start", "end", "unit", "track",
                                                                    "n_markers"])
    truth.attrs["shared_breaks"] = pd.DataFrame(breaks, columns=["chrom", "pos", "n_units"])
    truth.attrs["duplicates"] = [(units[dup] + "_dup", units[dup])] if dup is not None else []
    truth.attrs["distortion"] = dict(distortion) if distortion else None

    if out is None:
        out = os.path.join(tempfile.mkdtemp(prefix="xocall_sim_"), "family.vcf.gz")
    boost = np.ones(len(roles))
    if parents_in_vcf and parent_depth is not None and depth:
        boost[:2] = parent_depth / depth
    _write_vcf(out, rng, chroms, chrom_sizes, mpos, ref_base, alt_base, mchrom, alt_dosage, list(roles), n_fixed,
               haploid, depth, depth_cv, missing, ase_dispersion, boost, site_fx)
    return out, truth


def _write_vcf(path, rng, chroms, sizes, mpos, ref_base, alt_base, mchrom, alt_dosage, names, n_fixed, haploid,
               depth, depth_cv, missing, rho, boost, site_fx):
    n_s = len(names)
    scale = rng.lognormal(-0.5 * depth_cv ** 2, depth_cv, n_s) * boost if depth is not None else None
    head = ["##fileformat=VCFv4.2", "##source=xocall.simulate.family"]
    head += [f"##contig=<ID={c},length={int(sizes[c])}>" for c in chroms]
    head += ['##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">']
    if depth is not None:
        head += ['##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">']
    head += ["\t".join(["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"] + names)]
    fmt = "GT:AD" if depth is not None else "GT"
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        proc = subprocess.Popen([find_exe("bgzip"), "-c", "-@", "2"], stdin=subprocess.PIPE, stdout=fh)
        proc.stdin.write(("\n".join(head) + "\n").encode())
        for ci, c in enumerate(chroms):
            alt, ploidy, par = alt_dosage[ci]                # (n_s, m), (n_s, 1), (m,)
            pos = mpos[c]
            m = pos.size
            gone = rng.random((n_s, m)) < missing
            hap_col = (ploidy[:, 0] == 1)
            if depth is None:
                dip = np.array(["0/0", "0/1", "1/1"], dtype=object)[np.clip(alt, 0, 2)]
                fields = np.where(hap_col[:, None], np.array(["0", "1", "1"], dtype=object)[np.clip(alt, 0, 2)], dip)
                fields = np.where(gone, np.where(hap_col[:, None], ".", "./."), fields)
            else:
                factor, p_site = site_fx[ci]
                lam = depth * scale[:, None] * (np.where(par, 2.0, 1.0) * factor)[None, :]
                tot = rng.poisson(lam, (n_s, m))
                tot[gone] = 0
                het = ((alt > 0) & (alt < ploidy)) | par[None, :]
                p = np.where(alt == 0, _READ_ERROR, 1 - _READ_ERROR)
                if p_site is not None:
                    p = np.where(het, p_site[None, :], p)
                elif rho > 0:
                    a = (1 / rho - 1) / 2
                    p = np.where(het, rng.beta(a, a, (n_s, m)), p)
                else:
                    p = np.where(het, 0.5, p)
                a_n = rng.binomial(tot, p)
                r_n = tot - a_n
                fields = np.empty((n_s, m), dtype=object)
                if (~hap_col).any():
                    fields[~hap_col] = _fields(r_n[~hap_col], a_n[~hap_col], False)
                if hap_col.any():
                    fields[hap_col] = _fields(r_n[hap_col], a_n[hap_col], True)
            sel = np.nonzero(mchrom == ci)[0]
            rb, ab = _BASES[ref_base[sel]], _BASES[alt_base[sel]]
            cols = fields.T
            text = "".join(f"{c}\t{pos[j] + 1}\t.\t{rb[j]}\t{ab[j]}\t.\tPASS\t.\t{fmt}\t" + "\t".join(cols[j]) + "\n"
                           for j in range(m))
            proc.stdin.write(text.encode())
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"bgzip failed while writing {path}")
    os.replace(tmp, path)
    pysam.tabix_index(path, preset="vcf", force=True, csi=max(int(s) for s in sizes.values()) >= 1 << 29)
