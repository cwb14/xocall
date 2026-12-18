# xocall

xocall finds meiotic crossovers (recombination events) in sequencing data and turns them into a genetic map, a recombination landscape with hot and cold regions, and an estimate of crossover interference. It reads the offspring of a cross (F2, backcross, RIL, doubled haploid, outcross), long reads of pollen or sperm, or the genomes of inbred lines and assemblies. Each run writes tables and a publication-quality figure (PDF and PNG).

## What do you have?

| You have | Run | You get |
|---|---|---|
| Offspring of a cross (F2, backcross, RIL, doubled haploid) as a VCF, BAM or reads, with both parents, one or none. Low coverage and RNA-seq are fine | `xocall family` | crossovers of every offspring, a genetic map in cM, recombination landscape, interference |
| Offspring of an outcross (F1) with both parents, one parent, a relative of each parent, or no parent at all | `xocall family` | the same, a map for each parent (named A and B without parents) |
| Single gametes (sperm, pollen nuclei, microspores) genotyped one by one, or a single-cell BAM with cell barcodes | `xocall family` | the same, for the individual that made them |
| Long reads (nanopore or HiFi) of pollen or sperm, ideally with reads of a somatic tissue (leaf, blood) of the same individual as a control, and the parents | `xocall pool` | crossovers on single molecules, a landscape at fine resolution, a rate in cM/Mb |
| Variant calls (VCF or gVCF), assemblies or reads of inbred lines, or the two haplotypes of one individual | `xocall genomes` | historical crossovers, where they lie, which line carries each, a relative landscape, a recombination clock |
| Finished runs | `xocall report` | tables and figures again, genes or repeats added, runs side by side |

Every accepted input, with the exact command, is in [docs/inputs.md](docs/inputs.md).

## Install

```
git clone https://github.com/cwb14/xocall.git
cd xocall
conda env create -f environment.yml
conda activate xocall
pip install --no-deps .
xocall --help
```

This installs Python 3.11 with numpy, numba, pandas, scipy, pysam, matplotlib, minimap2, samtools and bcftools. xocall runs minimap2, samtools and bcftools itself when you give it reads or assemblies.

## Run

The script `examples/run_example.sh` simulates a small plant species into `xocall_example/` and runs the four commands below on it, in about two minutes on 4 threads. [docs/tutorial.md](docs/tutorial.md) walks through its output.

```
bash examples/run_example.sh
```

The commands it runs, one per part, from inside `xocall_example/`:

```
xocall genomes -r ref.fa.gz --vcf lines.vcf.gz --features genes.gff3 -o lines -t 4
xocall family -r ref.fa.gz --vcf f2.vcf.gz --parents Hil-2,Far-1 -o f2 -t 4
xocall pool -r ref.fa.gz --pool pollen=pollen.fq.gz --control leaf=leaf.fq.gz --parent2 Far-1.vcf.gz -o pollen -t 4
xocall report lines f2 pollen --features genes.gff3
```

`-r` is the reference genome, `-o` the output folder, `-t` the threads. `xocall <part> --help` lists every option. The first three commands are the three parts; the last draws them side by side.

## What a run writes

Every run folder holds these files (coordinates are 0-based, half-open).

| File | What it holds |
|---|---|
| `summary.md` | start here: what was found, what the data could not show, what more data would add |
| `crossovers.tsv` | one row per crossover with its 95% interval, the sample, the evidence and a `filter` (`PASS` means counted; any other value says why not) |
| `crossovers.bed` | the crossovers that passed every filter, for a genome browser (name: the event id; score: 10 x LOD, at most 1000) |
| `landscape.tsv`, `landscape.bedgraph` | the rate in windows, with its interval |
| `hotspots.bed`, `coldspots.bed` | windows with a rate above or below the chromosome's, at a 5% false discovery rate |
| `map.tsv` | the genetic map in cM (`family`, `pool`) |
| `interference.tsv` | crossover interference (`family`; the other parts say why they give none) |
| `features.tsv` | how often crossovers fall in genes or other features you gave with `--features` |
| `power.tsv`, `nocall.bed` | how many planted crossovers the run finds, and the stretches where none could be seen |
| `xocall_report.pdf`, `xocall_report.png`, `xocall_report_numbers.tsv` | the figure with its legend, and every number printed in it with its source |
| `methods.md`, `run.json`, `xocall.log` | a methods paragraph to adapt, the settings and tools used, the log |

Each part adds its own tables. `family`: `samples.tsv` (one row per offspring with its quality flags), `short_tracts.tsv`, `shared_sites.tsv`, `segregation.tsv`, `blocks.tsv.gz`, `markers.tsv.gz`. `pool`: `samples.tsv` (pool and control), `complex_reads.tsv`, `control_crossovers.tsv`, `read_twice.tsv`, `markers.bed.gz`, `markers_dropped.bed.gz`, `reads_evidence.tsv.gz`. `genomes`: `pairs.tsv` (every pair of lines compared and whether it was called), `switches.tsv.gz`, `blocks.tsv.gz`, `tracts.tsv`, `clock.tsv`, `historical_map.tsv`. The folder `work/` holds intermediate files that let a stopped run resume. What each `filter` value and flag means is in [docs/design.md](docs/design.md).

The recombination clock of `genomes` (`clock.tsv`) counts, for each pair of lines, the crossovers per SNV along the stretches the two share from a common ancestor, which estimates the ratio of the crossover rate to the mutation rate without knowing either; with `--mu`, `--rec-rate` or `--map` each stretch in `tracts.tsv` also gets an age in generations.

### Reading the figure

Each run's `xocall_report.png` is built from your own run, and its legend says how each panel was made.

**family.** Panel A has one row per plant, painted by the parent each stretch of its chromosomes comes from (blue the first parent, orange the second, yellow one copy of each); every change of color is a crossover. The strip under it is the rate in cM/Mb, with hot regions as filled bars and cold ones as open bars. Panel C compares crossovers per chromosome pair with a Poisson count, panel D is the genetic map, and panel E shows how finely crossovers were placed, next to crossovers planted into the data.

![family](docs/img/family.png)

**pool.** Panel A is one crossover read with its markers colored by parent. Panel B lines up all crossover reads at their switch, above the reads without one. Panel D compares the pollen rate with the control (the control has no meiosis, so what it shows is false), and panel E shows how finely crossovers were placed.

![pool](docs/img/pool.png)

**genomes.** Each row of panel A is a pair of lines, blue where the two are identical and orange where they differ; ticks above mark the crossovers, and the strip below is the rate per Mb. Panel D shows the SNV density around the switches of the real crossovers beside crossovers planted into the data, and they should look alike. Panel E says which line carries each crossover; "unresolved" means the data cannot name one.

![genomes](docs/img/genomes.png)

**report with several runs.** The landscapes of the runs are drawn side by side, each as a multiple of its own chromosome mean, because the runs measure different things. Panel B plots shared windows against each other and panel C shows how finely each kind of data places a crossover.

![compare](docs/img/compare.png)

## How well it works

Each table shows how many true crossovers were found, how many calls were real, and how finely they were placed. The numbers come from simulated data with known crossovers and from real Arabidopsis data (Col x Ler F2 reads from Rowan et al. 2019, doi:10.1534/genetics.119.302406), where a call counts as real when the plant's own reads confirm it.

### family

| Family | Crossovers found | Calls that are real | Typical interval |
|---|---|---|---|
| Simulated F1, F2, backcross, RIL or doubled haploids; 16 to 200 offspring at 3x; parents sequenced or not | 98-100% | 100% | 2-8 kb |
| Simulated F2 at 0.5x / 1x / 10x | 98% / 99% / 100% | 99% / 100% / 100% | 22 / 11 / 2 kb |
| Arabidopsis F2, 192 plants at about 1x, one parent sequenced / no parent | 98% / 98% | 99% / 99% | 14 kb / 14 kb |
| The same 192 plants thinned to 0.2x, one parent sequenced | 98% | 99% | 74 kb |
| Arabidopsis F2, 24 to 48 plants, one parent sequenced | 91-100% | 91-99% | 13-15 kb |
| Arabidopsis F2, 36 to 48 plants, no parent sequenced | 90-100% | 88-98% | 16-31 kb |

A family is limited by how many offspring it has for its read depth: the offspring themselves show which alleles travel together and which stretches of the reference are repeated or misplaced. On the Arabidopsis reads (about 1x) fewer than 24 plants with a parent, or fewer than 36 without, gave unreliable calls (16 plants with a parent: 78-90% real; 12 plants: 28-62%); without a parent, 16 plants or fewer left whole chromosomes without calls. A run that is too small for its reads says so itself, in a line starting "Caution:" at the top of its summary (all runs of 16 plants or fewer and the 24-plant runs without a parent did; one 36-plant run without a parent, 88% real, did not).
Simulated reads hold no repeats or assembly errors; real genomes have both.

### pool

| Pool | Crossovers found | Calls that are real | Typical interval |
|---|---|---|---|
| Typical: nanopore reads of 15 kb, 30x, a marker every 300 bp, 5 cM/Mb | 91% | 90% | 0.5 kb |
| Reads of 5 kb / 40 kb | 79% / 98% | 75% / 98% | 0.5 kb / 0.5 kb |
| HiFi reads | 92% | 88% | 0.5 kb |
| A marker every 100 bp / 1 kb / 2 kb | 97% / 74% / 60% | 96% / 91% / 97% | 0.2 / 1.6 / 3.1 kb |
| Depth 10x / 100x | 94% / 92% | 86% / 90% | 0.5 kb / 0.5 kb |
| True rate 1 / 30 cM/Mb | 90% / 89% | 77% / 97% | 0.5 kb / 0.5 kb |

A pool is limited by its false reads: pools with no crossovers at all still read 0.5 cM/Mb on average, so a rate below about 2 cM/Mb needs a control (DNA of a somatic tissue of the same individual, such as leaf or blood, sequenced the same way). With 5-kb reads the rate came out at 7.2 instead of 5 cM/Mb.
Simulated reads hold no repeats; real genomes do.

### genomes

| Lines compared | Crossovers found | Calls that are real | Typical interval |
|---|---|---|---|
| Assemblies that differ at 0.5-2% of sites, stretches of 80 kb or more | 100% | 100% | 0.5 kb |
| Assemblies that differ at 0.1-0.2% of sites | 100% | 100% | 4 kb |
| Assemblies that differ at 0.05% of sites | 97% | 100% | 12 kb |
| Short reads at 10x or 30x, lines that differ at 0.2-2% of sites | 100% | 100% | 1 kb |
| Lines descended from 3 to 6 unrelated founders | 83-95% | 76-90% | |
| The same with 4 founders that differ at only 0.2% of sites | 74% | 68% | |

In the first four rows, stretches of shared recent ancestry sit between stretches of one older ancestry. With several unrelated founders (last two rows), some switches between two older ancestries are called too; the run states the range it expects and warns when it may be below 90% (the warning also appears on some good runs). Stretches shorter than the minimum length (20 kb by default) are not reported.
Simulated reads and assemblies hold no repeats or assembly errors; real genomes have both.

## How many offspring?

At about 1x per plant, 24 or more plants with one parent sequenced and 36 or more without gave sound calls on Arabidopsis; fewer gave unreliable ones. Deeper reads or more offspring help. If your family is too small for its reads, `summary.md` starts with a line beginning "Caution:" and says what was left without calls. Read that line before you use the map.

## Limits

- `family` needs enough offspring for its read depth (numbers above). Two sibs that inherited the same crossover from a premeiotic event can be counted once. Phasing 1,000 F1 offspring took about 6.5 minutes per 10-Mb chromosome in our test.
- `genomes` gives historical crossovers, not dated to a generation, so no centimorgans. With several old haplotypes in the sample, 76-90% of calls are real, and 68% when the lines also differ at only 0.2% of sites; the run states the range it expects and warns. Stretches shorter than the minimum block are not reported: 20 kb by default, or the 99th percentile of gene length when you give genes with `--features`.
- `pool` reads about 0.5 cM/Mb even without crossovers, so rates under about 2 cM/Mb need a control. Reads of only 5 kb overstate the rate (7.2 instead of 5 cM/Mb in the simulation). It gives no interference and no counts per offspring, because a read is one molecule.
- All simulated reads and assemblies in the tables hold no repeats or assembly errors; real genomes have both. Only the `family` table includes real reads (Arabidopsis); the `genomes` and `pool` numbers come from simulations.

## Cite

There is no paper yet. Please cite the software: cwb14, xocall, version 0.1.0 (see `CITATION.cff`).

## License

MIT. See `LICENSE`.
