"""Fixed constants of the family caller. Each one is followed by the reason for its value."""
import math

ERROR_PRIOR = 0.01
# Chance that one read shows the wrong allele, and the starting value for the share of wrong genotype
# observations before it is fitted from the data. 1% is the error bound of the base and mapping quality
# cutoffs used throughout (Phred 20), so it is the worst error a read that passed the filters should have.

LOD_MIN = 3.0
# Evidence needed to accept a linkage statement (this marker belongs to this haplotype in this phase and
# not the other): odds of 1000:1, the classical threshold for declaring linkage (Morton 1955).

MISMATCH_QUANTILE = 0.999
# A marker is dropped when it disagrees with the decoded haplotypes of more offspring than the 99.9%
# point of a binomial at the fitted error rate: one good marker in a thousand is lost, while markers
# of another locus (paralogs, misplaced contigs) disagree with about half of the offspring.

VECTOR_COLLISION_P = 0.01
# Without parental genotypes the two parents are told apart only by their inheritance patterns among
# the offspring. The family must be large enough that two unrelated patterns agree (or mirror each
# other) within the mismatch allowance with a chance below 1%, the same order as the genotype error the
# caller already works with, so chance look-alikes add no more wrong assignments than genotyping does.
# This is a bound per point of the genome: along a chromosome the two patterns drift with every crossover and
# come close somewhere more often; stretches where the two tracks decode alike are marked downstream.

NEIGHBOR_MARKERS = 20
# A marker's class ratio is compared with the median ratio of the 20 nearest markers of its class on each
# side. Markers this close share nearly every meiosis, so real segregation distortion is common to them and
# an artifact stands alone; the median of 41 values is not moved by fewer than 20 artifacts and has a
# sampling error far below that of the marker tested. Class 'u' (no parent decides) mixes the two parents'
# markers, which may be distorted differently: there the median is taken over the 21 of the 41 nearest to
# the marker in ratio, which still stands against up to 10 artifacts.

LOCAL_RATIO_P = 1e-3
# ... and the marker is dropped at p < 0.001 (likelihood-ratio chi-square against the neighbors' ratio): one
# good marker in a thousand is lost, the same loss as the mismatch bound of phasing allows.

HET_SHARE_MAX = 0.25
# A site counts as "two homozygous classes" (inbred lines) up to a quarter of heterozygotes, halfway to
# the half that an F2 has.

HET_FIT_MAX_DEPTH = 500
# Observations deeper than 500 reads are left out of the fit of the allele balance: the balance shows at any
# depth, and such depths are collapsed repeats or the most highly expressed genes.

DEPTH_DEFICIT_SHARE = 0.05
# Data are treated as expression data (no excess-depth rule) when more than 5% of the covered sites, beyond
# what Poisson sampling gives, have less than a third of the median depth. Copy number cannot lower DNA
# depth threefold (a hemizygous site has half), so in DNA only sampling does; expression that spans one
# order of magnitude between the 16th and 84th percentile puts 17% of sites there. 5% lies between and
# leaves room for deletions and capture dropout in DNA. A heuristic cutoff between two well-separated cases.

EXCESS_DEPTH = 3.0
# Depth above 3x a sample's median marks collapsed repeats and duplicated genes (three or more copies
# mapped to one); a site is dropped when at least half of the samples show it, so that one deep sample
# cannot remove a marker.

PRESENT_MIN_READS = 2
# An allele counts as present in a sample from two reads on: a single read can be a sequencing error or
# a read that hopped between samples.

PRESENT_MIN_FRACTION = 0.05
# ... and from 5% of the reads on: at high depth errors and contamination grow with depth (1% error at
# 200 reads gives two wrong reads), while a heterozygote with strongly skewed expression of the two
# alleles still passes.

ABSENT_POWER = 0.95
# An allele counts as absent (zero reads) only at a depth where a heterozygote would have shown it with
# probability >= 0.95 under the allele balance fitted from the data: 5 reads when the two alleles are
# read equally often, more when the balance is overdispersed (RNA-seq).

OUTSIDE_SHARE = 0.05
# The genotypes against which a marker's reads are checked are read from markers so far away on both sides that 5% of
# the offspring are expected to have a crossover in between (1.25 cM on each side in an F2), and only in offspring whose
# haplotype there is known with a chance of 95%; that share may be wrong. The farther, the longer a stretch of bad sites
# can be without vouching for itself; 5% costs next to nothing of the reads.

HET_DISPERSION_MAX = 1.0 / 3.0
# Largest overdispersion fitted to the allele balance of heterozygotes. At 1/3 the balance is spread evenly
# between 0 and 1; beyond it most heterozygotes would show one allele only, which no data can tell from
# a mixture of the two homozygotes, so "everyone is heterozygous" would explain any site.

MIN_BASEQ = 20
# Bases below quality 20 have a > 1% chance of being wrong; the same cutoff as in variant calling.

MIN_PHASE_OFFSPRING = math.ceil(LOD_MIN / math.log10(((1 - ERROR_PRIOR) ** 2 + ERROR_PRIOR ** 2)
                                                  / (2 * ERROR_PRIOR * (1 - ERROR_PRIOR))))
# Fewest offspring with which two linked markers can be put in phase: each offspring seen clearly at both
# adds log10 of (chance both observations are right or both wrong) / (chance one is wrong) = 1.7 at the
# prior error, so 2 are needed to reach LOD_MIN. (Showing that two markers are linked at all, needed only
# when the parent of a marker is unknown, takes log10(2) per offspring: the 15 of min_family_size cover it.)

MIN_CELL_SITES = 2 * math.ceil(LOD_MIN / math.log10((1 - ERROR_PRIOR) / ERROR_PRIOR))
# A crossover needs LOD_MIN of support on each side, and one haploid read supports its haplotype with
# log10((1 - error) / error) = 2.0 at the prior error rate: a cell with fewer than 2 informative sites
# per side (4 in all) on a chromosome cannot support a single call there. This also removes empty droplets.

DENSE_COUNTS_BYTES = 4 * 2 ** 30
# Count matrices of barcoded cells are stored densely up to 4 GiB (sites x cells x two int32 matrices),
# which with the working copies of the caller stays within the memory of a workstation; larger ones are
# kept sparse.

LINK_SHOWN_P = VECTOR_COLLISION_P
# A marker of unknown parent counts as linked to a haplotype state from its plain offspring alone (without LOD_MIN
# against no linkage) when an unrelated marker would agree that well with the state, in one phase or the other,
# with chance below 1%: 2 * BinomCDF(contradictions; plain offspring, 1/2) < 0.01, the level at which two
# inheritance patterns are taken to differ (VECTOR_COLLISION_P). Admitting from 8 plain offspring whatever the
# contradictions within the error bound (chance 0.07-0.73) let misplaced markers vouch for each other where
# markers are sparse. Over 130 simulated F1 families without parents (16-40 sibs, 0.5x-20x, DNA and RNA-like)
# the 1% chance made 58 false crossovers against 99 and found 10 fewer of 10,993 true ones; in the 36 of them
# with 2% of markers moved in from another chromosome, 11 of 4,320 such markers stayed in tracks against 69.
# The price is paid at low depth, where few offspring are plain at a marker: of the true crossovers of simulated
# families, 16 sibs at 2x lost 9% (DNA; 249 found against 273) and 5% (RNA-like; 310 against 326), 20 sibs at 2x
# DNA 3% (411 against 423).

REGION_SHARE_P = VECTOR_COLLISION_P
# Before the pieces of the linkage search are chained, a piece is cut back to the stretches it serves best
# (phase._by_region) only when, over some stretch one linkage reach wide, it holds fewer markers than the weaker
# parent's haplotype there by more than an even split gives with chance 1% (BinomCDF(its markers; its and that
# haplotype's, 1/2)), the level at which two patterns are taken to differ (VECTOR_COLLISION_P). It then keeps only
# the stretches where it holds more markers, by the same margin, than any haplotype that is shown to be neither its
# own nor the other parent's. Pieces shown linked to each other in a stretch are one haplotype there and count
# together, and of two that lie over each other one with fewer markers by that margin gives way. Short pieces are
# rarely cut, as one marker in a stretch needs 10 or more against it: at low depth the pieces are short and many,
# and which one holds a marker more is chance. The level holds per stretch, not over all stretches that a long piece
# crosses. In the chaining (phase._chain), a piece that overlaps the pieces kept before it is cut back to its part
# beyond them by the same test: when they hold clearly fewer of its markers than lie beyond them (two pieces of one
# parent that meet with a short overlap).

SPARSE_P = VECTOR_COLLISION_P
# A stretch that is linked to no place of its chromosome is a piece of sequence of its own (a segment in which
# crossovers are called) when it has as many loci over its span as the chromosome's rate leaves with chance 1% or more
# (Poisson, the level of VECTOR_COLLISION_P), else it is scattered misplaced markers that vouch for each other where
# other markers are missing, and leaves.

SPARSE_DENSITY = 0.5
# However many loci there are, a stretch with at least half the loci per bp of its chromosome is not sparse. The density
# of sound sequence varies far more than Poisson: with thousands of loci a stretch 5% below the average is already
# "significantly" below it, and in real families (rice and Arabidopsis F2 at about 1x) a third of all windows as wide as
# the reach of linkage fail SPARSE_P alone, against 6 to 9% that hold less than half the average. Half is a convention,
# the one by which nocall.bed says that a stretch lacks markers (pipeline._why_unseen).

MISPLACED_LIST_MAX = 10
# At most ten stretches that the reference has in the wrong place get a sentence in the notes (the longest first),
# so that a draft assembly with many does not fill the summary; run.json lists all of them.

UNPLACED_SHARE_MAX = 0.01
UNPHASED_SHARE_MAX = 0.05
# A family too small for its reads shows in what it leaves without calls, and the run then says so in one caution.
# More than 1% of the analyzed sequence in stretches that are not inherited like the sequence around them (misplaced or
# linked to nothing): a chromosome-scale reference has less than that in the wrong place, and markers in repeated
# sequence that too few offspring could not expose look the same. More than 5% of it without a phase (whole chromosomes,
# or stretches whose markers the offspring cannot put in phase). Both levels are conventions, not fitted. Measured on
# Arabidopsis F2 families of 8 to 96 plants at about 1x (42 runs): the 21 runs so cautioned had 28 to 97% of their calls
# confirmed by the reads, or no call; the 21 others 88 to 99%; of 360 simulated families none was cautioned.

MISPLACED_SHORT_LOCI = 10
# Which stretches are tested for a place elsewhere follows from what the offspring save that switch at both ends of a
# stretch. That misses short ones whose few markers are cheaper to explain as errors than as two crossovers (at 1%
# wrong genotypes a marker costs 2 (log10), two crossovers about 8; a read against a heterozygous offspring costs 0.3),
# so stretches of up to 10 loci are all tested. With one in four genotypes wrong longer ones can be missed.

MISPLACED_JUNCTIONS = 30
# The gaps at which the offspring that switch save most, over what it costs to pick the gap, are paired with each other
# and with the ends of the chromosome whatever else they show: the ends of 15 stretches. What is found leaves and the
# rest is looked at again, so more than 15 on a chromosome take more rounds. The number keeps the time in bounds in
# large families, where crossovers alone make thousands of gaps look like this.

MISPLACED_SAVED_MIN = 0.05
# An offspring that saves less than this (log10) at an end of a stretch does not switch there as far as the choice of
# the stretches to test goes: 60 such offspring together do not reach LOD_MIN. The test itself counts all offspring.

GENOTYPE_ERROR_MAX = 0.25
# Largest share of wrong genotypes accepted when the classes of a site are fitted. A wrong genotype may be any
# class, so at a share of 1/4 or more the error alone puts as many cells in a class as the rarest Mendelian
# class has (homozygotes of an F2), and no class could be shown to be present.

DESIGN_SHARE = 0.9
# A cross design is named automatically only when at least 90% of the informative sites agree on it:
# genotype error and residual heterozygosity of inbred parents explain a few percent of odd sites, a
# larger share means another design or mixed-up samples, and the user is asked to state the cross.

JACKKNIFE_BLOCKS = 20
# Carriage of private alleles by a relative is compared between the two parent groups with a block
# jackknife, because neighboring markers are inherited together and are not independent. 20 blocks give
# a standard error known to about 16% (1 / sqrt(2 * 19)) while each block stays far longer than
# linkage disequilibrium.

ASSIGN_P = 1e-3
# A parent group is named from a relative only at p < 0.001 per chromosome: a wrong name would put a
# whole chromosome's crossovers under the wrong parent, and at this level no chromosome of any genome
# is expected to be misnamed by chance.

SEED_WINDOW = 200
# Markers examined together when looking for a starting point of a haplotype: enough that both parents
# and a few odd markers are represented, few enough that all pairs are compared at once (200 x 200).

MORGANS_PER_CHROM = 1.0
# Starting value of the crossover rate before any is fitted: one crossover per chromosome and meiosis,
# the usual order across eukaryotes (at least one chiasma per bivalent, seldom more than three).

# Variant calling from alignments (xocall/varcall.py): bcftools mpileup piped into bcftools call.

MPILEUP_COUNT_ORPHANS = True
# mpileup -A. By default mpileup leaves out every paired read whose pair is not "properly paired", without
# saying so. In a cross, reads over structural differences between the parents, at contig ends and in
# divergent regions lose that flag, and only for the non-reference haplotype, which biases the allele
# counts toward the reference. Mapping quality (MIN_MAPQ) already removes misplaced reads.

MPILEUP_SKIP_INDELS = True
# mpileup -I. Markers are single-nucleotide variants only: allele counts at indels depend on how each
# read was aligned and are biased toward the reference, and indel calling takes most of mpileup's time.

MPILEUP_MAX_DEPTH = 250
# mpileup -d, reads used per sample at a position (the bcftools default). Allele counts beyond 250 add
# nothing to a genotype; the cap bounds time and memory in collapsed repeats and highly expressed genes,
# which are dropped later as excess depth anyway.

MPILEUP_BAQ = ()
# Extra mpileup options for base alignment quality: none, the bcftools default, which recomputes base
# qualities only in reads with an indel or soft clip nearby. -B (off) lets misaligned read ends create
# false variants next to indels; -D (everywhere) costs time and lowers the counts of true alleles in
# divergent regions.

VARCALL_CHUNK_BP = 5_000_000
# Calling runs on regions of 5 Mb in parallel: short enough that every thread has work on genomes with
# few large chromosomes and that a failed or interrupted run repeats little, long enough that opening
# all alignment files once per region costs far less than reading the region.

# Calling crossovers from the phased markers (xocall/family/call.py, qc.py, power.py, pipeline.py).

SHORT_TRACT_BP = 10_000
# A block that leaves one haplotype and returns to it is two crossovers only when the loci that support it, first to
# last, span 10 kb; below that it is a short tract (gene-conversion candidate, artifact of one gene, or undecided).
# 10 kb is about 5x the longest conversion tracts reported and longer than most genes and any sequenced tag, whose
# loci share their errors, and far below the distances over which interference keeps two crossovers of one
# meiosis apart (without interference, at 1 cM/Mb, a given 10-kb stretch has two in 5 of 10^9 meioses). The price:
# two crossovers on either side of a single gene or tag are not called however far apart they are, which matters
# where markers are sparse; run.json bounds it (undecided_map_cm). The block at
# the end of a chromosome needs the same extent. Disagreements between two libraries of one plant shorter than
# this are the same breakpoint placed by different reads.

SHARED_BREAK_P = 0.05
# Family-wise level of the shared-breakpoint test: a cluster of crossovers sharing one core is flagged
# when it holds more switches than background plus the strongest hotspot (HOTSPOT_MAX_CM) allow at
# p < 0.05 divided by the number of clusters tested (Bonferroni). Half of each cluster's share goes to the
# upper confidence limit of its flank rate (Berger and Boos 1994), half to the count itself.

FLANK_CROSSOVERS = 20
# The background of a cluster includes the rate of its own flanks, widened on both sides until they hold 20
# crossovers outside the cluster. A rate counted from 20 events has a standard error of 22% (1 / sqrt(20)),
# and its upper confidence limit at the Bonferroni level of the test stays within about twice the estimate
# (1.8-2.0x for 10-100 clusters tested); from fewer events the limit grows fast (10 events: 2.3-2.6x), so the
# genetic length of a wide marker gap would be guessed rather than measured. Wider flanks mix in regions of
# another rate (a high-rate arm with the rest of the chromosome).

CLOSE_PAIR_BP = 100_000
# Two crossovers of one offspring and track closer than 100 kb (middle to middle of their intervals) are a close pair.
# A gene whose loci all show the other parent in one offspring (expression of one allele, reads of a paralog)
# leaves two false crossovers, one on each side, and nothing in the reads tells them from true ones once the gene is
# longer than SHORT_TRACT_BP; too many close pairs do. A heuristic: longer than nearly every gene or cluster of tags
# with the marker gaps beside it, so that one gene's error fits inside, and short enough that true double crossovers
# of one meiosis are rare. Simulated with genes as on a grass chromosome (one per 34 kb, a tenth longer than 10 kb),
# 200 kb leaves the same calls within a few percent, and 50 kb is too short (it misses a quarter to a third of
# the false ones).

CLOSE_PAIR_P = 0.01
# Close pairs are flagged only when there are more of them than the 99th percentile of what chance gives without
# interference, and more than twice as many as expected, so that a flagged one is more likely false than true.

CROWDED_M = 0.05
# Crossovers of one offspring closer than 5 cM of the run's own map are counted to tell a run whose map is inflated by
# false calls (qc.crowded): so close that interference nearly excludes two of one meiosis, and wide enough to hold a
# stretch of a few hundred kb that switches back and forth in genomes of about 1 to 20 cM/Mb.

CROWDED_P = 0.001
CROWDED_FOLD = 1.5
# The run is called implausible when such pairs exceed the 99.9th percentile of what independent crossovers give and
# 1.5 times their number. Offspring that differ in rate raise the number by 1 + CV^2, so real families stay below 1.5
# times unless the rates of sibs differ by 70% of their mean.

RIL_CROWDING = 1.5
# Breakpoints of lines selfed to homozygosity are 1.5 times as frequent near another one as independent ones: two loci r
# apart differ in R(r) = 2r / (1 + 2r) of the lines (Haldane and Waddington 1931, doi:10.1093/genetics/16.4.357), so
# over two neighboring short gaps of r each both recombine in (2R(r) - R(2r(1 - r))) / 2, which tends to 6 r^2 where
# independence gives (2r)^2.

OUTLIER_P = 0.05
# Family-wise level of the outlier test: an offspring is flagged when its crossover count is above or below what
# the rate of the rest of the family at its own exposure allows (Poisson, or the spread of the other offspring
# when larger; two-sided) at p < 0.05 divided by the number of offspring tested (Bonferroni), so a clean family has
# a flagged offspring at most about 1 time in 20.

DETECT_MIN = 0.5
# An offspring in which a crossover is less than half as likely to be seen as in its well-covered sibs has too little
# data: a crossover they would show is more likely missed in it than seen, so its low count speaks of its reads.

SPREAD_TRIM = 0.1
# Share of the other offspring, those furthest from the family's rate, left out when the spread between
# offspring is estimated (crossover counts, genotype errors). A heuristic: it tolerates one bad sample in ten,
# which would otherwise widen the spread and hide each other. Their counts are not ignored but enter as "at least
# as high as the highest one kept", so leaving them out does not make the rest look more alike than they are.

ERROR_FOLD_MAX = 10.0
# Up to 10 times its sibs' rate of wrong alleles, an offspring may be a poor library rather than a mixture, and
# its note says both. Ten times is 10 Phred units, the distance between the worst bases let in (MIN_BASEQ, Phred
# 20) and those of a good library (Phred 30): no library of reads that passed the filters is worse than its sibs
# by more.

DUPLICATE_IDENTITY = 0.95
# Screen for the duplicate test: only pairs whose decoded inheritance agrees at >= 95% of the places both
# show are tested further (one plant sequenced twice differs only next to its crossovers). The decision is
# qc.same_individual: no contradicting LOD-3 blocks, and a chance below 10^-LOD_MIN that sibs agree as well.

RIL_HET_START = 1.0 / 32.0
# Starting value of the heterozygous share of a recombinant inbred line before it is fitted from the
# data: the residual heterozygosity expected after five generations of selfing (F6), the usual RIL
# generation.

RESIDUAL_HET_NOTE = 0.01
# Recombinant inbred lines with more than 1% heterozygous sequence left (earlier than about F8) get a
# note: the borders of these stretches add breakpoints, about 12% more map length at F6, roughly 4% at 1%.

EM_TOL = 1e-3
# The crossover rate is refitted until it changes by less than 0.1% between rounds, far below its
# sampling error (with 1,000 crossovers on a chromosome the rate is known to about 3%).

EM_MAX_ITER = 200
# Upper bound on the rounds of that fit; the fit of one rate converges in tens of rounds.

PLANTED_PER_CHROM = 200
# Planted crossovers per chromosome for power.tsv: with about half of them detectable the recall is
# known to within about 3% (binomial standard error at 0.9 with 100 trials).

READ_LEN_DEFAULT = 150
# Markers closer than one read length share reads and are collapsed into one locus. When the input
# gives no read length (a VCF), 150 bp, the read length of current short-read instruments.

INTERVAL_MASS = 0.95
# A crossover interval is the shortest run of marker gaps around the most likely one that holds 95% of the
# posterior chance of the switch (one switch between the two flanking blocks, gap priors from the fitted
# rate): the conventional level. A weak or wrong marker next to the switch then widens the interval
# instead of moving it past the true breakpoint.

HOTSPOT_MAX_CM = 2.0
# The strongest single hotspots measured by sperm typing reach about 1-2 cM; more genetic length than that
# in one marker gap, beyond the background, is not explained by a hotspot (shared_breakpoint).

MIXED_P = 0.05
# Family-wise level of the mixed-sample test: an offspring is flagged when the allele it should lack shows at
# more loci of its long homozygous blocks than genotype error or the other offspring explain, or (recombinant
# inbred lines) its heterozygous blocks are off the sibs' balance or more than selfing leaves, at p < 0.05
# divided by the number of offspring tested and by the number of signals of the offspring (Bonferroni), so a
# clean family has a flagged offspring at most 1 time in 20.

MIXED_MIN_SHARE = 0.02
# A second genome in less than 2% of the reads is not flagged: in a large family a slightly higher genotype error is
# significant without being a mixture, and so small a share does no harm. Simulated at 10x and 30x (doubled haploid
# lines, gametes, inbred lines after 6 selfings; a third of the family mixed), 2% of reads from a sib hid at most 2
# of 479 crossovers and added no false one; 5% added many false ones in inbred lines. Two sibs differ at half of the
# loci, so 2% adds 1% of wrong loci to homozygous blocks. The verifyBamID manual, too, names 2% as a level
# above which a sample deserves a closer look.

DUPLICATE_SCAN_MAX_UNITS = 2000
# Above 2,000 samples the duplicate screen is skipped with a note: it compares every pair, which grows with
# the square of the samples (2,000 samples at 20,000 places: 3 s and 0.5 GB on one thread; 20,000 would take
# 100x that); data sets of that size are single gametes, not libraries that could be repeated.

DUPLICATE_LIST_P = 0.05
# A pair short of the evidence for a merge is named in the notes and in run.json only when, among all pairs compared,
# less than 0.05 are expected to be as alike by chance (the conventional level, Bonferroni). In a family seen over a
# few chromosomes many sibs agree wherever both are decoded; that is no finding, and they are only counted.

DUPLICATE_LIST_MAX = 20
# At most 20 such pairs are named (the least likely for sibs first) with the total stated, so that a run on
# one chromosome of a large family does not fill the log, run.json and the summary with sib pairs; the
# rest are logged with -v.
