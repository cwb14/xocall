# How well xocall works

Each table shows how many true crossovers were found, how many calls were real, and how finely they were placed. The numbers come from simulated data with known crossovers and from real reads of four public datasets:

- **Arabidopsis F2** (Col x Ler; Rowan et al. 2019, doi:10.1534/genetics.119.302406). A call counts as real when the plant's own reads confirm it.
- **Rice F2** (Nipponbare x 93-11; NCBI BioProject PRJNA1134779). Each plant was sequenced as two libraries. xocall got 1x of the first; the truth came from 9x of the second, mapped with another aligner and called by a separate script. Both used the same reads of the 93-11 parent, except the run without a parent.
- **Arabidopsis doubled haploids** (Col x Ler, 10 lines; Wijnker et al. 2013, doi:10.7554/eLife.01426). The truth is the paper's list of 60 crossovers, found by the authors in the same reads.
- **Arabidopsis pollen** (Col x Ler F1, nanopore reads; Byun et al. 2025, doi:10.1111/nph.70304), with leaf of the same F1 and pollen of the `recq4` mutant.

Simulated reads and assemblies hold no repeats or assembly errors; real genomes have both.

## family

| Family | Crossovers found | Calls that are real | Typical interval |
|---|---|---|---|
| Simulated F1, F2, backcross, RIL or doubled haploids; 16 to 200 offspring at 3x; parents sequenced or not | 98-100% | 100% | 2-8 kb |
| Simulated F2 at 0.5x / 1x / 10x | 98% / 99% / 100% | 99% / 100% / 100% | 22 / 11 / 2 kb |
| Arabidopsis F2, 192 plants at about 1x, one parent sequenced / no parent | 98% / 98% | 99% / 99% | 14 kb / 14 kb |
| The same 192 plants thinned to 0.2x, one parent sequenced | 98% | 99% | 74 kb |
| Arabidopsis F2, 24 to 48 plants, one parent sequenced | 91-100% | 91-99% | 13-15 kb |
| Arabidopsis F2, 36 to 48 plants, no parent sequenced | 90-100% | 88-98% | 16-31 kb |
| Rice F2, 47 plants at 1x, parents sequenced / no parent | 94-98% / 94-98% | 98-99% / 96-98% | 6 kb / 6 kb |
| The same rice plants thinned to 0.2x, parents sequenced | 93-98% | 98-99% | 24 kb |
| Rice F2, 24 of the plants at 1x, parents sequenced | 95-98% | 98-99% | 5 kb |
| Arabidopsis doubled haploids, 10 lines at 1x, both parents as assemblies | 100% | 100% | 1.5 kb |

A family is limited by how many offspring it has for its read depth: the offspring themselves show which alleles travel together and which stretches of the reference are repeated or misplaced.

**How many offspring?** At about 1x per plant, 24 or more plants with one parent sequenced and 36 or more without gave sound calls on Arabidopsis. Fewer gave unreliable ones (16 plants with a parent: 78-90% real; 12 plants: 28-62%), and without a parent, 16 plants or fewer left whole chromosomes without calls. Deeper reads or more offspring help. A run that is too small for its reads says so itself, in a line starting "Caution:" at the top of its summary. All runs of 16 plants or fewer and the 24-plant runs without a parent did; one 36-plant run without a parent (88% real) did not.

**Rice.** Of the 47 plants, 44 were scored. The second library of two plants was a mixture of plants, so they had no truth. xocall flagged a third plant as a mixed sample and left it out; a separate check of its reads agreed. A true crossover is a change of genotype between two stretches of at least 100 kb, the distance below which xocall itself sets a pair of switches aside as `close_pair`. Two scores are given for each run:

| Run | Found, every place | Real, every call | Found, sure places | Real, sure places |
|---|---|---|---|---|
| 47 plants at 1x, parents | 94% (1,349 of 1,441) | 98% (1,349 of 1,380) | 98% (1,281 of 1,306) | 99% (1,284 of 1,295) |
| 47 plants at 1x, no parent | 94% | 96% | 98% | 98% |
| 47 plants at 0.2x, parents | 93% | 98% | 98% | 99% |
| 24 plants at 1x, parents | 95% | 98% | 98% | 99% |

- **"Sure places" leave out where the truth could not decide.** These are 140 spots where 4 or more plants break at the same place (3% of the genome), and about 40 short stretches per plant with a second genotype inside. Many plants breaking at one spot points to duplicated or misplaced sequence, not to crossovers. xocall's calls there were right 4 times in 5.
- **Shorter stretches are not counted as crossovers.** The truth holds 196 stretches under 100 kb, typically 13 kb, 4 to 5 per plant; xocall called 3 of their 388 ends. Counted as crossovers they would lower "found" to 76%. They are not pairs of crossovers. Chance would put 0.2 such pairs in a plant. In 191 of the 196 the plant goes from heterozygous to Nipponbare-like and back, or the reverse, and never to 93-11-like, which crossovers would do as often. Read depth inside is a third lower or higher. They sit where other plants show the same thing. They fit sequence that is in one place in Nipponbare and elsewhere in 93-11.
- **Two crossovers 100 to 500 kb apart in one plant are found less often** (91%) than lone ones (99%).
- **The cross type.** With both parents, xocall names the F2 by itself from the reads of all three runs: the inbred 93-11 parent looks heterozygous at a fifth of the sites where the parents differ (collapsed repeats), so it reads the cross from the offspring at the well-covered sites where both parents are homozygous (about 16% : 59% : 25% of the three genotypes). The 24-plant run without `--cross` gave the same crossovers as with it. Without a parent the run stops and asks for `--cross`, naming all five cross types, since with 47 plants at 1x a site that segregates 1:2:1 is hardly ever recognized. Given `--cross f2`, the run without a parent opened with "Caution:".
- **Intervals.** 92-93% of the stated intervals held the truth.

**Doubled haploids.** At 1x per line, all 60 published crossovers were found, no call was extra, and 59 of the 60 stated intervals held the published position.

Two sibs that inherited the same crossover from a premeiotic event can be counted once. Phasing 1,000 F1 offspring took about 6.5 minutes per 10-Mb chromosome.

## pool

| Pool | Crossovers found | Calls that are real | Typical interval |
|---|---|---|---|
| Typical: nanopore reads of 15 kb, 30x, a marker every 300 bp, 5 cM/Mb | 91% | 90% | 0.5 kb |
| Reads of 5 kb / 40 kb | 79% / 98% | 75% / 98% | 0.5 kb / 0.5 kb |
| HiFi reads | 92% | 88% | 0.5 kb |
| A marker every 100 bp / 1 kb / 2 kb | 97% / 74% / 60% | 96% / 91% / 97% | 0.2 / 1.6 / 3.1 kb |
| Depth 10x / 100x | 94% / 92% | 86% / 90% | 0.5 kb / 0.5 kb |
| True rate 1 / 30 cM/Mb | 90% / 89% | 77% / 97% | 0.5 kb / 0.5 kb |

Real nanopore reads of Arabidopsis pollen have no known answer for each read, so they were checked by what the rate should be:

| Sample | Crossover reads | Rate, cM/Mb (95% interval) |
|---|---|---|
| Leaf alone, run as the pool (no crossovers) | 5 | 0.12 (0-0.27) |
| Wild-type pollen, leaf as the control | 249 | 2.27 (1.94-2.60) |
| `recq4` pollen, leaf as the control | 430 | 3.66 (3.26-4.06) |

- **Leaf.** All 5 reads truly switch parent, so they are joined molecules, not misread bases.
- **Wild-type pollen.** The male genetic map of this cross gives 4.8 cM/Mb (Giraut et al. 2011, doi:10.1371/journal.pgen.1002354). How much of the pollen DNA came from other cells is not known, so the gap cannot be split into such DNA and missed crossovers.
- **`recq4`.** The rate rose 1.6 times (1.3 to 1.9). Published values are 2.4 times from the same kind of reads (Byun et al. 2025) and 3.3 times from genotyped offspring (Serra et al. 2018, doi:10.1073/pnas.1713071115).
- **Reads.** Of the 675 crossover reads with enough SNVs to check, 670 switch parent at SNVs called by a separate script from the same Ler assembly. This shows that the switch is in the read. It cannot tell a crossover from two molecules joined in the library: the 5 leaf reads pass it too. Only the control measures those.
- **Map.** The rate along the chromosomes did not reproduce the F2 map of the same cross. In 1-Mb windows, wild-type pollen gave r = 0.37 where sampling alone allows 0.50, and `recq4` pollen gave r = -0.06 where it allows 0.60. The two pollen samples agreed with each other at r = 0.10. Pollen shows male meioses only and `recq4` is a mutant, so some difference is expected, but the landscape of a pool has no real-read support yet.

A pool is limited by its false reads: simulated pools with no crossovers at all still read 0.5 cM/Mb on average, so a rate below about 2 cM/Mb needs a control (DNA of a somatic tissue of the same individual, such as leaf or blood, sequenced the same way). With 5-kb reads the rate came out at 7.2 instead of 5 cM/Mb. A pool gives no interference and no counts per offspring, because a read is one molecule.

## genomes

| Lines compared | Crossovers found | Calls that are real | Typical interval |
|---|---|---|---|
| Assemblies that differ at 0.5-2% of sites, stretches of 80 kb or more | 100% | 100% | 0.5 kb |
| Assemblies that differ at 0.1-0.2% of sites | 100% | 100% | 4 kb |
| Assemblies that differ at 0.05% of sites | 97% | 100% | 12 kb |
| Short reads at 10x or 30x, lines that differ at 0.2-2% of sites | 100% | 100% | 1 kb |
| Lines descended from 3 to 6 unrelated founders | 83-95% | 76-90% | |
| The same with 4 founders that differ at only 0.2% of sites | 74% | 68% | |
| Real reads: 10 Arabidopsis doubled haploids at 8-20x, each against the reference | 95% | 89% | 5 kb |
| The same, lines above 10x thinned to 10x | 95% | 89% | 5 kb |

In the first four rows, stretches of shared recent ancestry sit between stretches of one older ancestry. With several unrelated founders (last two rows), some switches between two older ancestries are called too; the run states the range it expects and warns when it may be below 90% (the warning also appears on some good runs). Stretches shorter than the minimum length are not reported: 20 kb by default, or the 99th percentile of gene length when you give genes with `--features`.

**Real reads.** Each doubled haploid is a mosaic of its two parents, and one parent is the reference. xocall found 57 of the 60 published crossovers, and 57 of its 64 calls were real. Another 297 switches were flagged `intermediate_rate` and not counted. The 7 wrong calls were of two kinds:

- **3 crossovers called 90-270 kb to one side.** The parents are nearly identical beside these crossovers (a difference every 4-7 kb instead of every 300-400 bp), so the line looks identical to the reference until the differences resume. The stated intervals (5-16 kb) did not hold them. Of the 57 right calls, 54 intervals held the published position.
- **4 false calls at three places next to the centromeres of chromosomes 1 and 5,** all with weak support (LOD 13-20, against 30 or more for every correct call).

Four of the lines were single-end reads at 8x, and all their calls were right.

## Run time

Measured on a shared server, so other jobs were running.

| Run | Threads | Time |
|---|---|---|
| The bundled example (`examples/run_example.sh`), three runs | 4 | 1 min |
| `family`: 192 Arabidopsis F2 plants from aligned reads (BAM), about 1x each, 119-Mb genome | 8 | 52 min |
| `pool`: 1.7 million aligned nanopore reads on two chromosomes | 6 | 3 min |
| `genomes`: nanopore reads of one plant (BAM) against a 1.8-Gb reference | 8 | 14 min |
| `genomes`: two aligned assemblies (PAF) against the same reference | 4 | 5 min |
| `xocall report` on the 192-plant run | 1 | 6 s |
| `family`: 47 rice F2 plants from aligned reads (BAM), about 1x each, 373-Mb genome | 16 | 21 min |
| `family`: 10 Arabidopsis doubled haploids from aligned reads (BAM), 1x each | 8 | 4 min |
| `genomes`: 10 Arabidopsis lines at 8-20x, 4 from reads and 6 from BAM | 16 | 25 min |
| `pool`: 5.1 million nanopore reads (FASTQ) with a control (BAM), 119-Mb genome | 32 | 1 h 47 min |
