"""Fixed constants of the pool command. Each one is followed by the reason for its value."""

CALL_RATE_CM = 1.0
# A read is a crossover read when one switch explains it better than no switch does even where crossovers are as rare
# as 1 cM/Mb (one in 10,000 reads with a 10-kb window), about the average of large genomes; linkage maps average 2.5
# cM/Mb in animals, 1.9 in plants and 49 in fungi (Stapley et al. 2017, doi:10.1098/rstb.2016.0455). The same bar for
# every sample, whatever rate it shows, so that the chance of calling a crossover does not vanish in a pool that has few.
# At 5 cM/Mb a read that just passes is five times, at 20 twenty times as likely a crossover as not. What a call must
# overcome besides miscalls is the share of reads with a wrong end, which is fitted in the sample (ErrorPrior.fit). If
# the read model holds, reads without a crossover pass at a rate below 1 cM/Mb at worst (Markov's inequality: evidence
# of 10,000 to 1 arises by chance in at most one of 10,000 reads).

POSTERIOR_ODDS = 20.0
# A read is parental when no switch is at least 20 times as likely as one switch at CALL_RATE_CM: the posterior odds
# that the conventional LOD 3 was chosen to deliver in linkage mapping (prior odds of linkage about 1:50; Morton 1955).

CREDIBLE = 0.95
# Crossover interval: the shortest run of inter-locus gaps holding 95% of the posterior of the switch
# position, the conventional 95% interval.

MIN_SIDE_BP = 2000
# A switch closer than 2 kb to either end of a read's informative span is not callable: there it cannot be
# told from a gene-conversion tract at the read end (tracts are tens of bp to about 2 kb across species).
# The window open to a crossover, and the read's exposure, are the informative span minus 2 kb at each end.

EM_TOLERANCE = 1e-6
# The EM for the crossover rate and the terminal-switch rate stops when both change by less than one part
# in a million between iterations: far below the Poisson error of any sample.

EM_ZERO = 1e-6
# A rate whose expected count in the whole sample falls below one millionth of an event is set to its exact
# maximum-likelihood value, 0 (EM approaches a zero maximum only geometrically and would never stop).

EM_MAX_ITER = 100_000
# Safety stop for the EM; the iterations used are reported, and reaching this many is logged as a warning.

MIN_LOD = 3.0
# A block of the most likely haplotype path, and the haplotype of a parental read, needs log10 odds >= 3
# (1000:1) over the other haplotype: the conventional evidence level of linkage analysis (Morton 1955).
# Reads whose path keeps three or more such blocks are complex (two or more switches).

SWITCH_PRIOR = 1e-3
# Prior chance of a haplotype switch between neighboring loci in the most likely path used for the
# complex-read rule. A switch then costs log10(1 / 1e-3) = 3 = MIN_LOD, so the path proposes a switch only
# where a block of LOD 3 could support it: a smaller prior would veto blocks the rule accepts, a larger
# one would propose blocks the rule must remove.

LOCUS_GAP_BP = 10
# Markers closer than 10 bp form one locus. Read errors are correlated over a few bases (a nanopore
# signal reflects about 5 to 9 bases in the pore at once; homopolymer length errors and misaligned
# clusters of differences move neighboring bases together), so such markers are not independent evidence.

MIN_ERROR = 1e-3
# Floor on the fitted miscall rate per locus. Reads can disagree with a marker for reasons the within-read
# fit cannot see (a wrongly called parental SNV, a paralogous site), and at 1e-3 one locus carries
# log10(0.999 / 0.001) < 3, so no block of the haplotype path can rest on a single locus.

HOM_FRACTION = 0.8
# Parent reads: a site is homozygous when one base holds >= 80% of the reads. A homozygous site shows
# other bases only through read errors (well under 20% even for raw nanopore reads), a heterozygous site
# at about 50%; 0.8 lies between the two.

HET_ALPHA = 0.05
# Parent reads: the minimum depth for a homozygous call is the smallest depth from which on a
# heterozygous site passes HOM_FRACTION with probability < 5% (binomial, either allele), the
# conventional evidence level.

MAX_DEPTH_FOLD = 3.0
# Parent reads: sites deeper than 3x the parent's median depth are dropped. Collapsed repeats and
# paralogs pile up reads from several copies, and their differences look like homozygous SNVs.

PLANTED_PER_CHROM = 1000
# Planted crossovers per sequence, at most. The rate divides the called reads by the share of the planted crossovers
# that were called, so this share must not blur it: about half of the plantings join reads of different haplotypes and
# can show a crossover, and with 500 of these a share of 0.6 has a relative standard error of 4%, that of a count of 750
# called crossovers. One plants some 400 per second and process.

PLANTED_TOTAL = 4000
# Planted crossovers per sample, shared among the sequences in proportion to their informative read span (at most
# PLANTED_PER_CHROM each), so that planting time does not grow with the number of sequences. About 2,000 detectable ones
# give a share of 0.6 a relative standard error of 2%. Spread over 20 sequences, a typical chromosome number (haploid
# numbers mostly lie between 5 and 40), each gets 200 and shows whether the caller works there (95% interval about +-0.1).
# A sample with many calls gets more (PLANTED_PER_CALL).
# A reference in many more pieces gets fewer per sequence, and the smallest pieces one or none, at random: their rows
# keep their exact interval, and the run is read from the overall row, where every sequence counts by its span
# (power.overall).

PLANTED_PER_CALL = 2
# Planted crossovers per called read, at least, in all and per sequence (PLANTED_TOTAL and PLANTED_PER_CHROM where they
# are more). Both follow the informative read span, and half of the plantings can show a crossover, so every window of
# the landscape holds about as many of these as a window with the average rate holds calls: where half or more are
# called, the chance of a call in a window is then known at least as well as the number of its crossovers (relative
# variance (1 - p) / (p n) against 1 / n), whatever the size of the windows.

RECALL_CONFIDENCE = 0.95
# Interval of each recall in power.tsv, and of the rates (two-sided), at the usual confidence level.

RATE_CONFIDENCE = 0.95
# Level at which a run without any crossover excludes a rate before it is refused (MAX_RATE_CM): the conventional
# one-sided 95%, the rates at which it would have shown 3.0 or more on average, since exp(-3.0) = 0.05.

EVIDENCE_NEIGHBORS = 20
# Parental reads written to reads_evidence.tsv.gz for each crossover read: enough neighbors to show both
# parental haplotypes around the event (about 10 of each) without storing the whole pool.

LONG_READ_BP = 1000
# FASTQ without a declared tech: long reads when half of the bases or more lie in reads of at least 1 kb (an N50 of
# 1 kb). Short-read platforms give at most 300 bp. The median read length does not serve: real long-read libraries
# hold many short fragments (median near 1 kb at an N50 of 12 kb).

ERROR_SPREAD_ALPHA = 0.05
# The miscall rate varies between reads when a beta-binomial fits the per-read triplet counts better than
# one rate for all reads at the conventional 5% level (likelihood ratio; the spread is tested on its
# boundary, so the critical value is that of a chi-square with 1 df at 10%, 2.71).

MARKER_ALPHA = 0.05
# A marker is dropped when the reads disagree with it more often than MARKER_ERROR_FOLD times the miscall
# rate explains: one-sided binomial test, Bonferroni over the markers tested at the conventional 5%
# family-wise level, so that a whole genome of good markers loses one by chance in 20 runs.

MARKER_ERROR_FOLD = 2.0
# The smallest marker fault that matters to a call. A marker miscalled r times as often as the read model
# says makes a false switch that rests on it r times as likely as the model says, so a crossover read
# called at posterior odds 20 there stands at 20 / r. Up to r = 2 such a call keeps odds of 10 or more,
# still "strong" evidence on Jeffreys' scale (10 to 31.6), the class the threshold of 20 lies in, and the
# false calls resting on the marker at most double (expected_false_calls is held to within 2-fold). Both
# marker checks therefore test "no worse than twice the modeled rate", not "exactly the modeled rate",
# which at very high depth drops markers for biases far too small to change a call. Disagreement check:
# rate <= 2 x the fitted one.
# Allele balance: a2 share within the miscall rate of the neighbors' share, the most that a marker no worse
# than 2-fold in the reads of either haplotype can shift it (the reads of one haplotype at 2e, the other's
# at 0: (1 - s)e + se = e at any share s).

CHUNK_READS = 200_000
# Reads per unit of work, at most: chromosomes are cut into stretches holding about this many reads (from the
# BAM index), so a worker holds at most this many reads at once (tens of MB at 100 markers per read) and one
# large chromosome does not run on a single thread.

PACK_JOBS = 100
# Small sequences are packed into one unit of work until it holds 1 / PACK_JOBS of the reads (and never more
# than CHUNK_READS): every job opens the BAM, whose header lists all sequences, and writes files of its own, so
# the number of jobs must not follow the number of sequences. A hundredth of the work per job keeps the threads
# of a server (tens) busy to the end: they wait for the last job for about 1% of the work.

CHUNK_BP_NO_INDEX_STATS = 1_000_000
# Length of a unit of work when the alignment index gives no read counts (CRAM): 1 Mb holds 50,000 reads of 20 kb at
# 1,000x, within CHUNK_READS at any depth a long-read pool reaches.

HOTSPOT_MAX_CM = 2.0
# The strongest single hotspots measured by sperm typing reach about 1-2 cM; more than that at one site,
# beyond the background, is not explained by a hotspot. A site where more reads switch than the background
# over its interval plus this much allow is a recurrent-switch site (the family door uses the same rule).

SITE_ALPHA = 0.05
# Family-wise level of that test: a site is flagged when its one-sided exact binomial p-value is below
# 0.05 divided by the number of sites tested (every place where a read is called; Bonferroni) and two or more
# reads switch there, undecided ones included: at a wrong place in the parents' sequences many reads switch, and few of
# them may have the markers to be called.

ALLELE_BALANCE_BP = 200_000
# Neighborhood of the allele-balance check, on each side of a marker. In a pool of gametes the share of
# one parent's allele changes between two markers only through recombination between them (segregation
# distortion moves a whole region together), so markers within 200 kb agree to well under 1% at a few
# cM/Mb; assembly and phasing artifacts (collapsed or misjoined segments, kb to tens of kb) stay a
# minority of a 200-kb side. A true marker agrees with at least one side even at the edge of a distorted
# region, so a marker is dropped only when it differs from both.

ALLELE_BALANCE_ALPHA = 0.05
# Family-wise level of the allele-balance check: a marker is dropped when its allele counts differ from
# those of the markers on each side by more than MARKER_ERROR_FOLD allows (two-sided exact test) at p < 0.05
# divided by the number of markers tested (Bonferroni), so that a genome of good markers loses one by
# chance in 20 runs. At a genome-scale count (10^6 markers) a marker wrong in one haplotype (a2 share ~1
# against ~0.5) is dropped with probability 0.9 from about 31-35 reads per marker on (miscall rate 0.01-0.02;
# about 40 when it lies in a long stretch of such markers, whose other markers pull its sides toward it);
# below that the site test catches such stretches at their edges.

EXPOSURE_BIN_BP = 1000
# The pool door's exposure is summed on a fixed grid of 1-kb bins (each bin gets each read window's
# overlap with it), so its memory is set by the genome size (8 bytes per kb), not by the number of reads.
# Every landscape window size (1 kb to 10 Mb, aligned at 0) is a multiple of the bin, so window exposures
# are exact; within a bin the coverage of windows of tens of kb changes by a few reads at most.

DEPTH_BIN_BP = 2_000_000
# Stretch over which the ordinary depth of the pool is taken (the median over its markers). Depth drifts along a
# chromosome over megabases (copy number of a whole arm, GC content), while collapsed repeats are kb to tens of kb,
# a small part of 2 Mb, so they do not move its median.

DEPTH_COPIES = 8
# Failing markers may be two to eight times as deep as ordinary ones (copies collapsed into one, each number equally
# likely beforehand). At eight times the ordinary depth the evidence is beyond doubt at any depth, so higher copy
# numbers need no terms of their own.

MAX_RATE_CM = 400.0
# A pool is refused when even without a single crossover read it could not exclude this rate, about the highest
# genome-wide average known (budding yeast, roughly 350 cM/Mb): such a pool has no use in any species. The span it
# needs follows from the rule of three: 3 / (span x rate per read and Mb) = 1 at 0.75 Mb.

SIDE_ALPHA = 0.05
# Level at which the called reads must show more short sides than the planted crossovers do (one-sided exact test)
# before the shortest side of a PASS call is raised; the conventional level.

FOREIGN_MIN_SHARE = 0.125
# A stretch of a read fits neither parent when an eighth or more of its markers contradict the parent it is nearer to
# (they show the other parent's allele or a third base). Read errors do not reach this: only a wrong base counts, not a
# gap, and even raw nanopore reads with 10 to 15% errors have about 6% wrong bases, half of an eighth. Sequence from
# elsewhere does: another line or a distant copy shows either allele at random and contradicts each parent at half of
# the markers, and a copy that split from one parent's lineage later, or a stretch that is foreign for a part of its
# length, at a part of that.

POOR_ALPHA = 0.001
# A stretch of a read speaks against the markers under it when its errors leave a chance below this of so many
# contradictions (binomial, at the sample's miscall rate). A marker is covered by 10 to 40 reads, so at one in 1,000 few
# good markers have even one such stretch by chance and two or three mean something at low depth. Noisy reads pass this
# too, but they lie anywhere, and a marker is weighed against their share at ordinary markers (foreign.marker_odds).

FOREIGN_ALPHA = 0.05
# Stretches that fit neither parent are looked for in a sample only when a share of them, with two numbers for how many
# markers contradict a parent there, explains the sample better than noisy reads alone at the conventional 5%
# (likelihood ratio, chi-square with 3 df: 7.8). A share of zero lies on the edge of its range, where the true level is
# below the nominal one, so the test is on the safe side.

WRONG_PARENT_SHARE = 0.25
# The markers do not describe the individual when a quarter of its read stretches fit neither parent and a quarter of
# the markers show one allele only. At a marker of the right parents the gametes show both alleles. With a wrong parent
# the individual carries the other parent's allele at about half of the markers (it has one of the two, either alike),
# or at a quarter when the wrong parent shares half of its genome with the right one (a sister line). Noisy reads or
# sequence from elsewhere leave both alleles at every marker, so they do not stop a run.

NOISY_READ_ERROR = 0.032
# Reads with more errors than this per base are mapped as noisy long reads (map-ont), others as accurate ones
# (lr:hq): the geometric middle between the 1% and 10% these minimap2 presets are made for.

COPY_REACH_BP = 128
# Two reads of one molecule end within this distance of each other: ligated adapters, trimming and bases lost at the
# ends of a nanopore read come to tens of bp. Up to here the sample's own excess over chance decides.

COPY_RING_BP = 1024
# Pairs of reads whose ends differ by COPY_REACH_BP up to this are independent molecules and give the density of reads by
# which chance is judged: far enough to hold 64 times the area in question, so that it is well measured, and still short
# against the kb over which depth and read lengths change.

COPY_CONFIDENCE = 0.975
# Lower limit of a number of pairs that counts (the lower end of a 95% interval).
