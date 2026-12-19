# How xocall calls crossovers

Every call carries its evidence and a `filter` value. A call that fails a check stays in `crossovers.tsv` with the reason in `filter` and is left out of every rate and map and of `crossovers.bed`; `PASS` means counted. Where the data cannot show a crossover, xocall writes no call and lists the stretch in `details/nocall.bed` with the reason. Evidence levels follow convention: odds of 1000:1 (LOD 3) for linkage statements, 95% for intervals, 5% false discovery rate for hot and cold regions. Each constant and the reason for its value is in `xocall/constants.py` and the `_constants.py` of each part.

## family: crossovers per meiosis

**Compared:** each offspring with the haplotypes of its parent or parents, along the markers.
1. Markers are sites where the parents differ (found from the offspring's own inheritance when a parent is missing). A site is dropped when it does not segregate as the design says, when its depth is more than three times the sample median (collapsed repeats, DNA only), or when its class shares differ from the median of the 20 nearest markers of its class on each side at p < 0.001.
2. Markers are put on haplotypes only at LOD 3. A stretch the offspring show is inherited like another place of the genome is marked `misplaced`, and a stretch linked to nothing `unlinked`.
3. Each offspring is decoded with a hidden Markov model (two states for F1, backcross, doubled haploid and gametes; the dosage of two meioses for F2; two homozygous states and a rare heterozygous one for RIL). A block is kept at LOD 3 against its neighbor and on two loci or more; markers within one read length count once.
4. A switch between two kept blocks is a crossover, with its 95% credible interval. A block that leaves a state and returns within 10 kb is a short tract (gene conversion, or an error), not two crossovers, and is written to `details/short_tracts.tsv`.
5. The map in cM is 100 times the crossovers per meiosis in each window, over the meioses that could show one there. Windows are the smallest round size holding 10 crossovers on average; hot and cold windows are Poisson tests with a 5% false discovery rate. Interference is a gamma shape fitted from at least 66 pairs of neighboring crossovers, set against what no interference gives at the run's own resolution.
6. Power: 200 crossovers per chromosome are planted into the real data and called again.

**`filter` of a crossover** (the first that applies):

| Value | Meaning |
|---|---|
| `shared_breakpoint` | more offspring switch at one place than the background plus the strongest known hotspot (2 cM) allow: an assembly or phasing error |
| `ambiguous_parent` | parents unknown and the two parents' haplotypes are inherited alike there |
| `too_little_data`, `mixed_sample`, `not_inbred`, `outlier_count` | the offspring's flag (below) applies to all its crossovers |
| `low_support` | a flanking block is below LOD 3 |
| `near_end` | the interval lies outside the stretch where the offspring's own markers carry enough evidence, mostly near a chromosome end |
| `close_pair` | closer than 100 kb to another crossover of the same offspring, in a family with more such pairs than chance gives |
| `PASS` | counted |

**Sample flags** (`samples.tsv`, column `flags`; `--keep-sample` counts an offspring anyway):

| Flag | Meaning |
|---|---|
| `too_little_data` | a crossover is less than half as likely to be seen in this offspring as in its well-covered sibs, so its zero count says nothing |
| `mixed_sample` | reads of a second genome: the offspring shows the allele it should lack more than error allows (2% of reads or more), or an RIL or F2 looks heterozygous too widely |
| `not_inbred` | a line that is heterozygous over more of the map than selfing leaves |
| `outlier_count` | more or fewer crossovers than the family's rate allows at its own coverage (Bonferroni, 5%) |
| `duplicate` | the same individual as another sample (`duplicate_of`); counted once |

Marker statuses in `details/markers.tsv.gz` that need a word: `allele_shares` (the marker's allele counts do not fit the shares its haplotype gives), `segregation_not_shown`, `phase_ambiguous` and `phase_mismatch` (no clear phase, or it contradicts the offspring), `parent_heterozygous` and `parent_missing` (inbred designs), `local_ratio`, `excess_depth`.

## pool: crossovers on single molecules

**Compared:** each long read with the two parental haplotypes at the markers it covers.
1. Per read, one switch is weighed against none, averaged over the switch position and over the read's own error rate (fitted from the sample). A read is a crossover read when one switch is at least as likely as none at a prior of 1 cM/Mb, and parental when no switch is at least 20 times as likely. A switch within 2 kb of the end of a read's marker span cannot be told from a conversion tract and is not callable.
2. Reads with a supplementary alignment (a chimera), two or more switches, or a part that fits neither parent are set aside (`details/complex_reads.tsv`; reason `supplementary`, `multiple_switches` or `fits_neither`). A molecule read twice counts once (`details/read_twice.tsv`). Markers that the pool's reads contradict are dropped first (`details/markers_dropped.bed.gz`: `allele_balance`, `disagreement`, `reads_fit_neither_parent`, `one_allele_missing`, `one_parent_switches`, `too_deep`, `parent_reads_mixed`).
3. `recurrent_switch`: more reads switch at one site than the background plus a 2 cM hotspot allow, so the phase, a marker or the assembly is wrong there; those reads are flagged and the phase set is cut.
4. The rate is crossover reads divided by the informative span and by the chance that a crossover there is called, which crossovers planted into the same reads give. A control library is run the same way: its crossover reads are false calls (`details/control_crossovers.tsv`) and are subtracted. A second rate fitted to all reads, the undecided ones too, is given beside it.

**`filter`:** `PASS` (counted) or `recurrent_switch`.

## genomes: historical crossovers

**Compared:** every line with the reference and, up to 7 lines (a phased column counts as two), every two lines with each other. A diploid sample given as reads or a phased VCF column is also compared with its own other haplotype.
1. A pair is cut into 20-kb windows. It is called only when its SNV rates are a mosaic of two classes (LOD 3 over one class) and the low-rate class is at least 10-fold below the high one, with the low end of the 95% interval at 10. Otherwise it is listed in `details/pairs.tsv` as `cannot tell` or `not called`, with the reason. `--call-uncertain` calls the first kind anyway, marked uncertain.
2. The pair is cut into identical and divergent blocks. A block must reach the minimum length (20 kb, or the 99th percentile of gene length with `--features`) and LOD 3. A switch between them is a crossover.
3. Its interval is cut at LOD drops calibrated on crossovers planted into the same pair, so that it holds 95% of the planted junctions. Planted crossovers also give each pair's power.
4. Switches of different pairs at one place are one distinct event, given to the lineage whose split of the lines explains which pairs switch. `unresolved` means the data cannot name one. The rate is distinct crossovers per callable Mb, not per meiosis.
5. `details/pairs.tsv` gives for each pair `precision_lo` and `precision_hi`, the range of the share of its passing switches expected to be crossovers since a recent ancestor (the LOD 3 range), and `flagged`, the number of its switches flagged below. `prob` in `details/switches.tsv.gz` and `details/blocks.tsv.gz` is the chance that the block is of the state called.
6. The recombination clock (`details/clock.tsv`; its tracts in `details/tracts.tsv`) reads each identical block of a pair as a tract inherited from a shared ancestor and counts the switches at tract ends per SNV of the tracts, an estimate of the ratio of the crossover rate to the mutation rate (r / mu) that needs neither rate, with tracts cut by a sequence end taken as censored. With `--mu` or `--rec-rate` (or `--map`), a tract's SNV density and its length beyond the minimum block also give its age in generations, by mutation and by recombination (selfing makes the recombination age too young).

**`filter`:**

| Value | Meaning |
|---|---|
| `intermediate_rate` | the switch lies beside a block whose few SNVs fit older ancestry better than recent sharing (`prob` below 0.5); left out of every rate |
| `phase_switch` | the two haplotypes of a phased column switch at one place in opposite directions against the same genome: a phasing error, not two crossovers |
| `inconsistent_pairs` | no split of the lines explains which pairs switch |
| `PASS` | counted |

## The tables in `details/`

| File | Command | What it holds |
|---|---|---|
| `power.tsv` | all | how many crossovers planted into your own data the run finds again |
| `nocall.bed` | all | stretches where no crossover could be seen, with the reason |
| `run.json` | all | the settings, tool versions, notes and main numbers |
| `blocks.tsv.gz` | `family`, `genomes` | the stretches of one parent or state that the crossovers separate |
| `markers.tsv.gz` | `family` | every site looked at, and why it was kept or dropped |
| `short_tracts.tsv` | `family` | switches that return within 10 kb |
| `shared_sites.tsv` | `family` | places where several offspring switch |
| `segregation.tsv` | `family` | allele shares along the chromosomes against those expected |
| `reads_evidence.tsv.gz` | `pool` | the markers on each crossover read |
| `complex_reads.tsv`, `read_twice.tsv` | `pool` | reads set aside, and molecules read twice |
| `control_crossovers.tsv` | `pool` | crossover reads of the control library |
| `markers.bed.gz`, `markers_dropped.bed.gz` | `pool` | the markers used, and those dropped with the reason |
| `pairs.tsv` | `genomes` | each pair of lines: called or not, and why |
| `switches.tsv.gz` | `genomes` | every switch of every pair, before shared ones are counted once |
| `tracts.tsv`, `clock.tsv` | `genomes` | identical tracts, and the recombination clock made from them |
| `historical_map.tsv` | `genomes` | the cumulative share of historical crossovers along each chromosome |

## Limits written into the runs

- Two crossovers inside one marker gap, or inside one read, look like none: maps and rates are lower bounds where markers are sparse.
- The rates are not corrected for planted-crossover recall in `family` and `genomes`; `pool` corrects for it.
- A VCF of variant sites only makes every base callable, so deleted or unmappable regions look identical and hide crossovers. A mask, an all-sites VCF or the reads remove this.
- With one parent of an inbred cross, the other parent is assumed to carry the other allele at every site, which lets false markers in.
- Historical crossovers (`genomes`) carry no cM and no interference. A pool gives no interference and no counts per individual.
- The numbers in [benchmarks.md](benchmarks.md) come from simulated data without repeats or assembly errors, and from real reads of Arabidopsis and rice.
