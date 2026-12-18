"""Fixed constants of the biology outputs. Each one is followed by the reason for its value."""

WINDOW_LADDER = (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000,
                 1_000_000, 2_000_000, 5_000_000, 10_000_000)
# Landscape window sizes: round 1-2-5 steps so windows line up across runs and read as plain numbers.
# 1 kb is the scale of a single recombination hotspot; 10 Mb is a whole arm of a small chromosome.

MIN_MEAN_COUNT = 10
# Default window: the smallest size holding at least 10 crossovers per window on average. A window with
# none of its 10 expected crossovers then has a Poisson probability of e^-10 = 4.5e-5 (9.1e-5 two-sided),
# which stays significant after correction across ~500 windows, so coldspots are testable, not only hotspots.

MIN_EXPOSURE_SHARE = 0.5
# A window observed (exposure per bp) at less than half its chromosome's median is mostly unobserved:
# its count speaks for a part of the window only, so it gets no rate and is not tested.

FDR = 0.05
# Benjamini-Hochberg false discovery rate for hot and cold windows: the conventional 5% level.

CONFIDENCE = 0.95
# Two-sided level of every interval (Poisson rate, interference shape, enrichment fold): the convention.

POWER = 0.8
# Power at which the smallest detectable hotspot fold is stated: the conventional 80%.

GINI_NULL_DRAWS = 200
# Poisson draws under a uniform rate used for the Gini coefficient expected from counting noise alone;
# the Monte Carlo error of the mean is below 0.005 for any landscape with 10 or more windows.

SEED = 20261214
# Fixed seed for every random draw of the report, so a rerun on the same data gives the same tables.

MIN_INTERCO_PAIRS = 66
# Fewest pairs of neighboring crossovers for a gamma shape fit. Under the thinned gamma chiasma model one gap
# between crossovers carries a Fisher information of 0.058 about nu at nu = 2 (computed numerically from the
# model's gap density), so n = 1.96^2 / 0.058 = 66 gaps give a standard error of 0.51: moderate interference
# (nu = 2) is then just told apart from none (nu = 1) at the 5% level. Fewer pairs cannot separate the two.

NU_RANGE = (0.05, 200.0)
# Search range of the gamma shape: below 0.05 crossovers would cluster far beyond any reported meiosis and
# above 200 spacing is regular to within 7%, more than any organism shows (reported shapes run 1-20).

CHIASMA_SPACING_M = 0.5
# Mean spacing of chiasmata on the four-strand bundle in the gamma model of interference, in Morgans: each
# chiasma reaches a given chromatid with probability 1/2 and a Morgan is one expected crossover per chromatid,
# so chiasmata average one per 0.5 M. Fixing it leaves the shape nu as the only free parameter.

GEOMETRIC_TERMS = 30
# Fewest terms kept of the sum over k chiasmata between two crossovers of one chromatid (weight 2^-k): the
# dropped weight is below 1e-9; more are added for long chromosomes (two per 0.5 M of map length).

NU_NULL_DRAWS = 200
# Replicates of the run's own chains simulated with no interference (nu = 1) and passed through its resolution,
# for the estimate of nu that resolution alone produces: the 2.5% and 97.5% percentiles of their estimates rest
# on 5 replicates each, and the step costs a few seconds for 400 meioses on 10 chromosomes.

NU_NULL_GRID = (0.2, 30.0, 121)
# Shapes (from, to, points; even on a log scale, 4% apart) at which the likelihood of the null replicates is
# tabulated: wider than resolution alone ever pushes nu (about 2 with 10-cM marker gaps); an estimate beyond
# the end is held there, which can only make the call more cautious.

MAX_INTERFERENCE_GAP_CM = 10.0
# Widest median crossover interval (cM on the run's own map, rounded to 0.1 cM, which is how summary.md and
# the reason in interference.tsv print it) at which interference is called against the resolution null: the
# largest marker spacing of the calibration tests (true nu = 1; 400 meioses x 2 chromosomes and 2,000 x 10;
# spacings of 2, 5 and 10 cM; seeds 0-19), where interference was called in none of the 120 runs. At 10-cM
# spacing the run's median interval read 8.75-10.00003 cM, so a call is still made in every run of that
# cell. Beyond it the estimate and the null are reported but no call is made.

COINCIDENCE_STEP_CM = 5.0
# Interval size of the coincidence curve, in cM: well under the 20-60 cM over which interference fades in
# plants, fungi and animals, so the curve resolves the dip at short distances.

F2_NU_GRID = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0)
# Gamma shapes at which the two-meiosis (F2) likelihood is simulated: from mild clustering through no
# interference (1) to stronger interference than reported in any organism, roughly even on a log scale.

F2_SIMULATIONS = 4000
# Simulated offspring per chromosome and grid value: bin probabilities then carry a relative error of a
# few percent, far below the 1.92 log-likelihood units that set the interval.

F2_BOOT = 200
# Data sets simulated and refitted at each grid value for the 95% interval of nu in F2 offspring (test
# inversion): the 2.5% and 97.5% percentiles then rest on 5 data sets each.

N_NULL = 1000
# Null draws for feature enrichment, each placing every crossover once: they give the share expected in each class
# (not the p-value), with a Monte Carlo error of at most 1/sqrt(1000) = 3% of the Poisson error of the count.

MIN_CLASS_SHARE = 0.01
# A GFF feature type is reported when it makes up at least 1% of the records: rarer types (a few tRNAs or
# pseudogene fragments among tens of thousands of genes) cover too little sequence for a usable estimate.

MAX_BED_CLASSES = 20
# A BED name column with more distinct values than this names single features (gene IDs), not classes, so
# the whole file is one class named after the file.

CHUNK_ROWS = 100_000
# Rows of a large table (per-read evidence, blocks, no-call stretches, feature records) held in memory at
# once. Measured on reads_evidence.tsv.gz of a pool run of one million reads (2.5 million rows, 6 columns, 4 of
# them text): 26 MB per chunk against 650 MB for the whole table, read as fast (2.3-3.2 against 2.5-2.7 CPU
# seconds), so the report's memory no longer grows with the number of reads, blocks or feature records.

RECALL_ROW_MIN = 25
# Detectable planted crossovers a row of power.tsv (a sequence, or a pair and sequence) needs before summary.md
# shows its recall in the range by chromosome. With 25 the exact 95% interval of a row's recall is at most about
# +-0.2 (widest at a recall of 0.5: 0.28 to 0.69 for 12 of 25), narrower than the gap between a sequence where
# calling works and one where it fails or finds half as much (0.25 or more at recalls of 0.5 to 0.95). With one
# or two, a row's recall is 0% or 100% by chance (1 of 2: 0.01 to 0.99). The bound is on the count, not on a
# row's own interval, so rows at 0% or 100% (whose intervals are narrowest) are not favored.

WAIT_SHARE = 0.125
# Feature records waiting to be merged into their class and sequence, over all of them together: at most
# CHUNK_ROWS or this share of the merged intervals, whichever is more. Each merge copies the merged intervals
# of the keys it touches, so a smaller share costs time, and the records waiting (with the temporary arrays
# of merging them) cost memory. Measured on 17.9 million unsorted, hardly overlapping records over 3,000
# sequences (13.6 million merged intervals, 217 MB): 507 MB and 73 s at 1/8, 630 MB and 62 s at 1/4, against
# 1,522 MB and 148 s when each class and sequence waited on its own.
