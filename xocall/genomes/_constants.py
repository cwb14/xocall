"""Fixed constants of the genomes command and its minimap2 front doors. Each one is followed by the
reason for its value."""
import math
from statistics import NormalDist

# ---- two-state caller and pairs ---------------------------------------------------------------------

WINDOW_BP = 20_000
# Callable-base window of the SNV-rate mixture: its two components are fitted on window counts, the bimodality
# decision is made on windows (at their effective number, caller.valley), and within a state the decoding's
# rate class is redrawn once per window on average. The valley v of the window mixture no longer separates the
# states in decoding (the rate classes do); it keeps the classes of each state on their side
# (caller.emission_model), it is reported, and a pair whose decoded identical and divergent blocks do not
# bracket it is refused. The contrast of the two classes is measured on windows of this size inside the
# blocks. At the identical-state rate measured between inbred lines (about 2e-4 per bp: assembly error plus
# recent coalescence) a 20-kb window expects 4 SNVs, so few windows are empty, while blocks are mostly over
# 100 kb long, so most windows lie inside one state.

MIN_UNIT_BP = WINDOW_BP
# Units (collinear chains, or chromosomes) with fewer callable bases are left out: a unit shorter than one
# rate window adds no window to the valley fit.

MIN_ASHMAN_D = 2.0
# Two rate components count as separated when Ashman's D = sqrt(2) |mu1 - mu2| / sqrt(s1^2 + s2^2) >= 2,
# the conventional level for two cleanly separated normal modes; closer components describe one skewed or
# wide distribution of rates, not two states.

MOSAIC_MIN_LOD = 3.0
# Evidence that a pair is a mosaic of identical and divergent stretches: two window-rate components must beat
# one by LOD 3, the level asked of every switch, since the pair as a whole should not rest on weaker evidence
# than any one block of it. The LOD is the BIC margin over 2 ln 10 (half a BIC difference approximates the
# natural log of the Bayes factor), counted on the effective number of independent windows, where the
# dependence that counts is what is left once each window is compared with its own state (caller.valley).
# Measured on simulated genomes: it calls 1 of 2,880 divergent everywhere (20-400 Mb, the rate varying between
# 100-kb to 1-Mb blocks or smoothly, whole or in 100- or 250-kb units) and every mosaic with few blocks at
# 60-fold contrast or more (one switch, one segment of 1-20 Mb in 100 Mb). What it refuses is a small genome
# at low contrast whose divergent rate varies a lot within its blocks: with identical rate 1e-4 and divergent
# rate 1.5e-3 varying 0.2 log10 between and 0.3 within blocks, 36 of 120 mosaics of 20 Mb, 1 of 40 of 50 Mb
# and none of 20 of 100 Mb. What this test does not ask is whether the lower class is identical: a genome
# divergent everywhere at two levels of divergence has two classes of rate and passes it (MIN_FOLD). What SNV
# counts cannot decide: a genome with one class of divergence whose rate is constant over very long stretches
# and steps at least MIN_FOLD between them looks like a mosaic with few blocks (MIN_STRETCHES). A reference in
# short contigs hides the dependence between contigs (MIN_SEQ_TAU).

MIN_FOLD = 10.0
# Contrast from which the low-rate class of a pair is taken as identical by recent shared ancestry, measured
# as the ratio of the class medians of 20-kb window rates (caller.class_contrast). A heuristic: the next order
# of magnitude above the differences in SNV density measured between extended regions of one genome that
# share no recent ancestry. In the same measure: chromosome arms against centers in C. briggsae, medians of
# 20-kb windows, 4.0-fold (doi 10.1101/gr.187237.114). As regional means, which agree with window medians
# when both classes are equally spread: centromere or pericentromere against arms 2-fold in wild rice
# (10.1093/molbev/msr225), 4- to 6-fold in sorghum genes (10.1371/journal.pone.0079192); chromosome centers
# against arms in C. elegans 2-fold (10.1038/s41559-021-01435-x); and, as one example in D. melanogaster, a
# region under strong linked selection 4-fold below the median (10.1371/journal.pgen.1004434), whose map of
# linked selection allows deeper troughs. It does not exclude everything: haplotypes kept by balancing
# selection lie 10-fold (C. elegans, the same paper) to 20-fold (parts of the human MHC,
# 10.1111/j.1744-313X.2008.00765.x) above their surroundings; an introgression from another species can lie
# as far above a background that is itself divergent; and a 600-kb sorghum region lies about 100-fold below
# the euchromatin around it with no cause assigned (the sorghum paper above).

WITHIN_MIN_IN_BLOCKS = 0.5
# Share of a sample's heterozygous sequence (the divergent stretches of its within-sample pair, of any length) that
# must lie in heterozygous blocks: most of it. A plant's two haplotypes are two lines of the population, so where they
# differ they do so over long stretches, like two lines do. Reads from copies of a duplicated sequence that pile up on
# one copy in the reference give heterozygous sites too, in clusters of the size of the duplication. Measured on one
# deeply read selfing line: 36% of the sequence in blocks, half of its stretches under 2.3 kb; the same line and
# another against the reference: 98-99%.

LOW_RUN_BP = 100_000
# Length from which a run of windows with few SNVs is reported (pairs.low_runs), whether or not the pair is called:
# five windows of WINDOW_BP. Where the median window holds ten SNVs, one window ten-fold below it has a chance of
# 5e-4, so five in a row are not chance; whether they are recent shared ancestry is for the reader. Reported only.

NOT_SHARED = "no long identical stretches"
FEW_SNVS = "too few SNVs"
SHORT_STRETCHES = "stretches too short"
LOW_CONTRAST = "rates too close"
SHORT_REFERENCE = "reference in short pieces"
ONE_STATE = "one state only"
CLUSTERS = "clusters of heterozygous sites"
INTERMEDIATE = "intermediate_rate"
# Why a pair is not called, in a few words (params["cause"], run.json); the reason gives the numbers. summary.md
# chooses its sentence by them.

CONTRAST_CONFIDENCE = 0.95
# Interval of that contrast (two-sided, the usual confidence level). Its low end must reach MIN_FOLD.

MIN_STRETCHES = 5
# A called pair explained by fewer stretches of one state than this carries a note (pairs._stretches): one
# class of divergence whose rate changed at a few places along the genome gives the same SNV counts. With the
# rate drawn anew (SD 0.5 log10) for each of k stretches of equal length, 11% of such genomes are called at
# k = 2, 4% at 3, 2% at 4, 0.6% at 5 (160 runs each); with stretches of random length 3 of 80 at 5. The level
# is on the careful side, because a note withholds nothing.

MIN_SEQ_TAU = 5
# The dependence between windows counts as fully seen when the reference sequences are, on average, at least
# five autocorrelation times long, a usual rule in Monte Carlo error analysis for how many lags to sum. For a
# dependence that decays exponentially over l windows tau is about 2 l, so that at ten l less than 0.01% is
# left beyond. Where the rate stays alike through a whole sequence, tau comes out as that sequence's length,
# a ratio of 1; four real pairs on 14 chromosomes have 13 or more.
# The test assumes such an exponential decay. A dependence that decays slowly passes it and stays partly
# unseen: the four real pairs, cut into reference pieces of 1 to 5 Mb, pass with LOD 300 to 1,500 where whole
# chromosomes give 15 to 124. On a reference in pieces the LOD is therefore an upper bound. Of simulated
# genomes divergent everywhere on such pieces, none of 360 with variation at scales up to 10 Mb is called; of
# 40 with a 7-fold trough of divergence around each centromere on 2-Mb pieces, 33 pass this LOD, and it is
# MIN_FOLD that keeps them from being called.
# What a pair on shorter sequences must then pass is LOD 3 under the strongest dependence they allow
# (caller.worst_autocorr_time). Measured on simulated genomes of 20 and 100 Mb on reference contigs of 100,
# 250 and 500 kb: none of 1,440 that are divergent everywhere with 1- to 10-Mb rate blocks is called (393
# pass LOD 3 on the dependence seen). Mosaics with one rate per state are called in 1,400 of 1,400 runs, and
# in 217 of 240 where 95% of 20 Mb is identical and the contigs are 100 kb. Of mosaics whose divergent rate
# varies only 39 of 720 are called: they need longer sequences.

MIN_RATE_WINDOWS = 50
# A two-component mixture has 5 free parameters; ten observations (windows) per free parameter is the usual
# minimum for a stable maximum-likelihood fit, so a pair with fewer windows (1 Mb of callable sequence) is
# not fitted.

MIXTURE_MIN_SD = 0.01
# Lower bound on a component's SD of the natural-log rate. A state with one rate has its likelihood maximum
# at SD 0, which EM approaches only as 1/sqrt(iterations); 0.01 (a 1% rate spread) is far below what a
# window resolves (the relative Poisson error of a window's rate is 1/sqrt(n) >= 7% for n <= 200 SNVs).
# The valley is taken from the window-scale predictive distributions, in which a spread this far below the
# Poisson scatter of a window does not show, so this bound does not decide where v falls.

QUADRATURE_NODES = 20
# Gauss-Hermite nodes per window and component, centered and scaled on each window's posterior log rate
# (adaptive quadrature). Measured on four real pairs (63,000-73,000 windows each) and two simulated
# mosaics: 20 and 60 nodes give the same two-component log-likelihood (within 1e-4) and valley (7
# digits), and one-component log-likelihoods within 0.07; 5 nodes move the valley by up to 0.3%.

MIXTURE_EM_TOL = 1e-6
# EM steps run while the mean log-likelihood per window gains at least this much per step: they bring the
# fit into the basin of the two-means start, after which EM creeps and a quasi-Newton finish takes over.

MIXTURE_TOL = 1e-10
# The fit runs to convergence: the quasi-Newton finish stops when the mean log-likelihood per window
# changes by less than this (relative), which leaves the valley within 3e-6 (relative) of a fit run to
# 1e-14 on simulated mosaics whose identical component sits at its SD bound.

MIXTURE_MAX_ITER = 1_000
# Cap on EM steps and on quasi-Newton iterations; reaching it on a called pair logs a warning, because a
# fit still moving after 1,000 iterations lies on a flat likelihood ridge and its valley is not well
# defined.

EMISSION_CLASSES = (3, 5, 7, 9)
# Rate classes per state in the decoding model, tried in this order: each fitted log-normal rate component is
# discretized at that many Gauss-Hermite nodes. Three are the fewest that keep its mean and spread exactly, but a
# divergent rate that varies several-fold then has gaps between its classes, and a step from one class to the next
# can pass for a step between the states. A pair takes the smallest number from which two more change fewer than
# CLASSES_MAX_CHANGE of its passing switches (pairs._decode); the last when none does, with a warning. Time grows in
# proportion to the number. Within a state the class is redrawn once per WINDOW_BP callable bases on average, the
# scale at which the mixture describes rates (it was fitted with the rate constant within a window).

CLASSES_MAX_CHANGE = 0.05
# Share of the passing switches that may change (gone or new, whichever is more) between one number of classes and the
# next for the calls to count as settled: 5%, below the share of doubtful switches a pair may hold without a warning
# (MIN_PRECISION). Three pairs of inbred lines: 10-11% from 3 to 5 classes, 3-4% from 5 to 7, 3% from 7 to 9, so that
# more classes than the rule takes would bring no more agreement.

MIN_PRECISION = 0.9
# A pair whose passing switches are real steps between recent shared ancestry and none in less than this share at
# the low end of their range, or whose switches are flagged INTERMEDIATE in more than the rest (10%), gets a warning:
# its divergence has
# more than two levels. A judgment: one doubtful switch in ten is about what a reader of a table of events would accept
# unsaid.

RANGE_LOD = 3.0
# The range given for the share of real switches holds every share whose likelihood is within this LOD of the best
# (caller.real_range): LOD 3, the conventional level at which linkage mapping accepts or excludes.
# It covers what the blocks leave open under the two kinds of ancestry of the model, not how far real ancestry departs
# from them: in simulated lines of several unrelated founders it held the true share in 42 of 45 pairs.

RANGE_TOO_WIDE = 0.5
# A range that spans more than half of all shares from none to all says little about the share: the reader is told that
# there are too few switches to judge by instead of being given its ends. No pair is refused for it, since a small
# genome with a few clean stretches has a wide range too.

SUPPORT_LOD = 1.5
# Support interval of a switch: every junction position whose log-likelihood is within 1.5 LOD of the best
# (the conventional 1.5-LOD support interval of linkage mapping). For a step in Poisson SNV rate the
# excess of the log-likelihood over its value at the true junction is a random walk; on the divergent
# side it exceeds 1.5 LOD (3.45 nats) with probability about e^-3.45 = 3% (its Lundberg exponent is close
# to 1 for any rate ratio above 10), and on the identical side only when identical-side SNVs cluster at
# the junction. Measured coverage of the planted junction: 0.93-0.98 on simulated mosaics with one rate
# per state, 0.86-0.88 when the divergent rate varies within blocks, and 0.81 for junctions planted into
# one real dataset. It is not a fixed-coverage confidence interval.

# ---- assembly tracks (PAF) -------------------------------------------------------------------------

MAX_CHAIN_GAP_BP = 5_000_000
# Largest gap on either sequence inside one collinear chain: bridges unalignable stretches between
# collinear alignments (transposon islands, centromeric arrays are Mb-scale) without joining alignments
# from distant places.

MIN_CHAIN_MATCHES = 50_000
# A kept chain needs this many matching bases: more than two blocks of the default minimum span
# (2 x 20 kb), so a chain can hold a switch, and longer than any single transposon copy (LTR
# retrotransposons reach about 20 kb), so a repeat aligned off its chain is not kept.

CHAIN_OVERLAP_TOL_BP = 20_000
# Successive alignments of one chain may overlap by this much on either sequence: about one transposon
# length, the usual cause of overlapping alignment ends at a repeat.

# ---- read tracks (BAM pileup) ----------------------------------------------------------------------

MIN_BASEQ = 10
# Bases below Phred 10 (more than 10% chance of being wrong) are not counted.

HOM_ALT_FRACTION = 0.8
# Homozygous non-reference site: at least 80% of reads show one non-reference base. Leaves room for a
# few error or mismapped reads at a true homozygous site; a heterozygous site (50% expected) reaches 80%
# only by chance at very low depth.

HET_ALT_FRACTION = 0.25
# Heterozygous site: 25% to 80% of reads show the non-reference base. 25% is half the expected 50%, which
# keeps most heterozygous sites under sampling noise and excludes error-level fractions.

MIN_HET_ALT_READS = 3
# A heterozygous call needs at least 3 reads with the non-reference base: at a 1% read error rate, three
# identical errors among 12 reads (the depth where 25% is 3 reads) happen at about C(12,3) x (0.01/3)^3
# = 8e-6 per site, well below the identical-state SNV rate (~1e-4); at higher depth the 25% rule asks
# for more reads.

DEPTH_LOW_FACTOR = 0.5
# Callable depth is at least half the sample's median depth of covered bases on the analyzed chromosomes
# (bases without any read are left out of the median, which they would otherwise drag down): below it, too
# few reads support a call and the region is often deleted or poorly mapped.

DEPTH_HIGH_FACTOR = 2.0
# Callable depth is at most twice the median: above it lie collapsed repeats (three or more copies, and
# about half the positions of a two-copy collapse), whose reads mix paralogs.

MIN_DEPTH = 3
# Lowest callable depth whatever the median: a homozygous call needs >= 80% of reads to show one
# non-reference base; at depth 3 a site without a variant does so by chance at about (0.01/3)^3 = 4e-8 per
# base for a 1% read error rate, far below the identical-state SNV rate (~1e-4); at depth 1 the chance is
# 3e-3, which would swamp it.

DEPTH_SAMPLE_WINDOWS = 1_000
# The median depth comes from 1,000 windows spread evenly over the analyzed chromosomes: the standard
# error of a median of n independent draws is about 1.25 SD / sqrt(n), under 4% of the depth SD for
# n = 1,000.

VCF_HET_SHARE = 0.2
# A VCF column heterozygous at this share of its variant sites or more is a heterozygous individual, not an
# inbred line. A random-mating diploid against a reference from its own population is heterozygous at about
# two thirds of its variant sites (in the unrooted tree of its two haplotypes and the reference the three
# branches have one expected length, and two of them make heterozygous sites), and less against a distant
# reference; an inbred line shows heterozygous calls only from what selfing has not yet fixed and from
# collapsed repeats, a few percent. 0.2 lies between the two: a judgment, not fitted to any run. Such a
# column with phased genotypes (0|1) is compared as two haplotypes, NAME.1 and NAME.2; without phase its
# heterozygous sites are left out, and the run says so.

DEPTH_SAMPLE_WINDOW_BP = 1_000
# Each depth window is 1 kb, so the first pass reads 1 Mb of pileup in all (seconds).

READ_CHUNK_BP = 2_000_000
# Unit of parallel pileup work: the per-base counts of a 2-Mb chunk (4 x 4 bytes per base, 32 MB) fit
# easily in memory.

# ---- VCF tracks ------------------------------------------------------------------------------------

SITES_LISTED_MIN_SHARE = 0.2
# A VCF whose invariant records (ALT '.', <NON_REF> or <*>) and gVCF reference blocks cover at least this
# share of the sampled bases is an all-sites VCF or gVCF, and its callable bases are measured. A
# variants-only file lists at most a few percent of bases even when it keeps sites where the chosen samples
# match the reference (nucleotide diversity stays below 5% in nearly every species); an all-sites file
# lists every base with reads, most of an assembled genome. 0.2 lies between the two.

# ---- minimap2 presets ------------------------------------------------------------------------------

FIRST_PASS_PRESET = "asm20"
# minimap2 2.31 --help: asm5/asm10/asm20 are assembly-to-reference presets "for ~0.1/1/5% sequence
# divergence". The first pass, which measures the SNV divergence, uses the most tolerant one.

ASM_PRESET_BY_DIVERGENCE = ((0.005, "asm5"), (0.03, "asm10"))
# Preset for a measured divergence below each cut point. The cut points are the midpoints between the
# nominal divergences of neighboring presets ((0.1+1)/2 = 0.55%, rounded to 0.5%; (1+5)/2 = 3%), so each
# assembly gets the preset tuned closest to it (mismatch penalty 19/9/4 for asm5/10/20). A stricter
# preset than needed breaks alignments in divergent blocks; a looser one accepts paralogs (homoeologs of
# a polyploid at 5-7%). The divergence is a mean over identical and divergent blocks; divergent blocks
# of about 1% still align with asm5 (in real lines with such blocks, asm5 and asm10 gave the same
# callable bases and 97-99% the same switches).

ASM_PRESET_MAX = "asm20"
# Preset at or above 3% divergence: the most tolerant assembly preset of minimap2.

DIVERGENCE_PIECES = 10
# The first pass aligns 10 pieces spread evenly along the longest reference chromosome, so one atypical
# region does not decide the preset. The pieces are the query and the whole assembly the target, so each
# piece finds its closest copy; homoeologous contigs then lose to orthologous ones instead of inflating
# the estimate.

DIVERGENCE_PIECE_BP = 1_000_000
# Pieces of 1 Mb: 10 Mb at 0.1% divergence hold 10,000 SNVs, a 1% relative error on the divergence.

READ_PRESETS = {"short": "sr", "ont": "lr:hq", "hifi": "map-hifi", "rna": "splice:sr", "rna-long": "splice",
                "long": "map-ont"}
# minimap2 2.31 --help: sr = short reads; lr:hq = accurate long reads (error < 1%, current nanopore
# chemistry); map-hifi = PacBio HiFi; splice:sr = spliced short RNA-seq reads; splice = spliced long
# reads. Long reads of undeclared technology get map-ont, which also maps noisier reads.

PAIRED_PRESETS = ("sr", "splice:sr")
# Short-read presets: their files come in pairs (R1, R2) and are mapped as pairs.

BAI_MAX_BP = 2 ** 29 - 1
# A BAI index addresses positions below 2^29 (536,870,912); a reference sequence longer than this needs a
# CSI index (samtools index -c).

SHORT_READ_MAX_BP = 300
# Short-read sequencers read at most 300 bases (Illumina MiSeq 2 x 300); a median read length above that
# means long reads.

TECH_SAMPLE_READS = 10_000
# The median length of the first 10,000 reads decides short vs long: far more than such a yes/no decision
# needs, read in well under a second.

# ---- distinct events, recombination clock, planted crossovers, the genomes command ------------------

MAX_ALL_PAIRS_HAPLOTYPES = 8
# Line-against-line pairs are compared only when the run has at most 8 haplotypes (lines plus the
# reference: 28 pairs). Each pair has its own fit, so the work grows with the square of the number of
# lines; above 8, every line is compared with the reference only, and a crossover gets a lineage only when
# the lines that do not show it are identical to the reference on both sides (the others stay unresolved).

MIN_BLOCK_BP = 20_000
# Default minimum length of a block (callable bp) when no gene annotation is given: longer than about
# 99% of plant genes and than every known gene-conversion tract (a few kb at most), so neither one
# conserved gene nor one conversion tract can form a block on its own.

GENE_LENGTH_QUANTILE = 0.99
# With gene annotation, the minimum block length is this quantile of the gene lengths on the analyzed
# chromosomes: one conserved gene then cannot make an identical block by itself, while the 1% longest
# genes (long introns full of transposons) do not inflate the threshold.

MIN_GENES_FOR_QUANTILE = 100
# Below 100 genes the 99th percentile is the longest gene itself, so one gene would set the rule; the
# default MIN_BLOCK_BP is used instead.

CLOCK_CONFIDENCE = 0.95
# Interval of each recombination-clock age (the central 95% of the exponential distribution of
# (extent - minimum block) x 2 r t) and of breakpoints per SNV: the usual confidence level.

POWER_RECALL_HALF_WIDTH = 0.025
# Precision asked of a pair's planted recall: half the width of its 95% interval at most 0.025 at any recall
# (at the worst case, 0.5), so that two runs, or two pairs, can be told apart by 5 points of recall.

POWER_DETECTABLE = math.ceil((NormalDist().inv_cdf(0.975) / POWER_RECALL_HALF_WIDTH) ** 2 / 4)
# Detectable plantings (joining an identical and a divergent stretch) a pair plants until it has: 1,537,
# the binomial sample whose 95% interval is +-POWER_RECALL_HALF_WIDTH at a recall of 0.5 (+-0.015 at 0.9).
# They also set the calibration's precision: at a recall r about 768 r junctions are found in each half, so
# a pair with a recall above 0.26 has the CALIBRATION_MIN_JUNCTIONS it needs to choose drops of its own,
# and at r = 0.9 (691 per half) its coverage near 0.95 is measured to about +-0.016 (95%).

POWER_PLANTS_MAX = 100_000
# Ceiling on the plantings of one pair, whatever the share that joins two states: a planting costs about
# 1 ms of CPU on a sequence of 20 kb and about 5 ms on one of 10 Mb (spliced decode), so 100,000 take about
# 2 to 8 CPU minutes per pair (and as many again for those planted anywhere). They reach the target down to
# a share of 1.5% (1,537 / 100,000), which a reference cut into 20-kb pieces gives (one run: 2%); below it
# the run says what precision it reached.

POWER_ROW_MIN = 100
# Plantings a sequence needs for a power.tsv row of its own; a pair's other sequences share one row. At the
# shares that join two states seen (21-50%: 2f(1-f) with 12-48% identical) 100 give about 20 to 50 detectable
# ones, near the 25 the summary needs to show a row's recall (biology RECALL_ROW_MIN), whose exact interval is
# then about +-0.2, enough to see a sequence where calling fails. Rows with fewer would show 0% or 100% by
# chance; the run's row counts every planting.

RECALL_CONFIDENCE = 0.95
# Interval of each share in power.tsv (recalls, interval coverage; exact binomial, Clopper-Pearson), the
# usual confidence level.

POWER_SEED = 20261214
# Fixed seed of the planted crossovers, so a rerun gives the same power table.

CALLER_MODEL = 9
# Version of the pair caller's output (fit, blocks, switch intervals) for the same input. It is part
# of the checkpoint key of every pair, so a rerun in the same output folder recomputes the pairs after the
# caller changes; raise it with any change to the caller that can change its blocks or switches. 2: the
# class-based emission model, the minimum block on observed extent and support-interval switches. 3: the
# mosaic decision at LOD 3 on effective windows, counted from the dependence the two states leave.
# 4: no call where the reference sequences are too short to show how far the SNV rate stays alike. 5: none
# where the low-rate class lies less than MIN_FOLD below the other. 6: dependence widens only the spread term
# of that contrast's interval, not its counting noise; a contrast not measured is reported as a floor.
# 7: blocks from the best path (segment.py) instead of a filter that flipped failing blocks one after the other; no
# rate class beyond the valley; the contrast measured inside blocks; within-sample pairs of clustered sites refused.
# 8: the number of rate classes chosen per pair; switches at blocks of intermediate rate flagged; the minimum of a
# divergent block on the reference; the likelihood interval of the contrast.

TRACK_MODEL = 2
# Version of how a line's track (its callable bases and SNVs on the reference) and the run's mask are built
# from the same input. It is part of the checkpoint key of the mask and of every track, so a rerun in the
# same output folder rebuilds them after track building changes; raise it with any change that can change
# a track or the mask. It is not the package version: tracks are the slow step, and an upgrade that leaves
# their building unchanged must not redo them. 1: the first versioned tracks. 2: a VCF column's heterozygous
# sites are not callable (they were counted as matching the reference), and a phased heterozygous column
# gives two haplotype tracks.

POWER_MODEL = 7
# Version of how planted crossovers are scored (which plantings are detectable, which are found) for the
# same pair call. It is part of the checkpoint key of every pair's power table, so a rerun in the same output
# folder measures the power again after the scoring changes; raise it with any change to power.py that can
# change a power table. 1: found = a new switch (none like it in the pair's own call of the two joined
# units) less than one minimum block from the junction. 2: every planting is also recorded, each found one
# with its switch's interval at every LOD drop of the grid (the junction table beside each power table).
# 3: each found one also with the drops its edge on the identical side and on the divergent side need.
# 4: a total of plantings per pair, shared among its sequences by callable length (at most 400 each).
# 5: a pair plants in rounds until POWER_DETECTABLE are detectable (at most POWER_PLANTS_MAX), shared by
# callable length with no cap per sequence; the run's row weights pairs by detectable over planted.
# 6: chimeras are segmented like the pairs since CALLER_MODEL 7. 7: places lie in passing blocks and a found switch
# passes the filter.

SUPPORT_LOD_MAX = 7.0
# Widest LOD drop a run may calibrate an edge of its switch intervals to (power.calibrate). It is a judgment of
# how much width to trade for coverage, not a knee in a curve, and it was set on the one real dataset it was
# first applied to (three inbred lines). Nearly all the junctions an interval misses lie beyond its edge on
# the identical side (SNVs cluster in the divergent sequence, so the last one before the junction often lies
# further off than the local rate predicts); there that edge leaves 2.5% beyond it at drop 7 for 1,000
# sequence-level chimeras but only at 11 for planted junctions. Width added to that edge (median) per point
# of the junctions it holds rises steadily with the drop, planted junctions and chimeras: 360 and 460 bp from
# drop 5 to 6, 490 and 550 bp from 6 to 7, 690 and 1,310 bp from 7 to 9, 1,630 and 1,070 bp from 9 to 12. At
# 7 the 99th percentile of interval widths (19.9-21.9 kb) already passes the minimum block (18.6 kb), the
# shortest stretch the caller resolves, so wider intervals would mostly span stretches it cannot tell apart.
# The misses left at 7 lie mostly beside an SNV-poor or SNV-rich patch shorter than a block (a short
# identical stretch, a gene conversion), which the interval is not meant to span. A run whose intervals fall
# short of INTERVAL_COVERAGE at 7 says so in its notes, log and headers.

SUPPORT_LOD_STEP = 0.25
# Step of the grid of LOD drops scored for every planted junction, from SUPPORT_LOD to SUPPORT_LOD_MAX. Near
# 95% a quarter LOD moves the coverage by less than one point on real data (sequence-level chimeras: 0.949 at
# 4.5, 0.962 at 6; planted junctions: 0.934 at 5, 0.945 at 6, 0.953 at 7), less than the precision of the
# coverage itself (CALIBRATION_MIN_JUNCTIONS).

INTERVAL_COVERAGE = 0.95
# Share of planted junctions a calibrated switch interval must hold: the 95% level of the intervals the
# family and pool doors report. Its two edges are calibrated apart with equal tails, at most 2.5% of the
# junctions beyond each, as for a two-sided 95% interval: the model is wrong on one side only.

CALIBRATION_MIN_JUNCTIONS = 203
# Found planted junctions needed in each of the two halves (one chooses the drop, the other measures the
# coverage at it) to calibrate the intervals: with 203 the 95% interval of a coverage near 0.95 is +-0.03
# (1.96^2 x 0.95 x 0.05 / 0.03^2 = 203), enough to tell 95% from the 81-85% that the 1.5-LOD interval holds
# on real data. A run with fewer, all its pairs together, takes SUPPORT_LOD_FALLBACK. A pair needs as many to
# take a drop of its own below the run's: each edge is chosen on a 2.5% tail, which 203 junctions estimate
# to about +-2 points.

CALIBRATION_MIN_OWN = math.ceil(1 / ((1 - INTERVAL_COVERAGE) / 2) - 1e-9)
# Found planted junctions per half below which a pair's own drop is not estimated at all: with fewer than
# 1 / 2.5% = 40 the share beyond an edge cannot reach its 2.5% tail with even one junction. A pair with at
# least this many but fewer than CALIBRATION_MIN_JUNCTIONS, in a run whose pairs differ on an edge, takes
# the larger of the run's drop and its own there: a noisy estimate can then only widen its intervals, so a
# pair is never given the narrower intervals of cleaner pairs on too few junctions of its own.

CALIBRATION_DIFFER_P = 0.05
# The pairs of a run share one LOD drop on an edge unless a chi-square test rejects, at this conventional
# evidence level (halved for the two edges), that they leave the same share of their planted junctions
# beyond that edge at the run's drop (on half 0, the half that chooses, so the half that measures has no
# say). Where they differ, a pair with CALIBRATION_MIN_JUNCTIONS per half takes its own drop on that edge
# only if Fisher's exact test of it against the other pairs together rejects at this level over the number
# of such pairs (Bonferroni): per-edge drops chosen on a 2.5% tail are noisy, and a pair like the others
# is better served by the drop all their junctions choose. One drop is the more precise estimate where the
# pairs do not measurably differ, as on real data with two assemblies and the reference (P 0.3-0.9).

SUPPORT_LOD_FALLBACK = 3.0
# LOD drop of switch intervals that could not be calibrated (too few planted junctions): the LOD that every
# block and the mosaic decision of a pair must reach.
