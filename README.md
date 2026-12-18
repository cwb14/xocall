# xocall

**Find meiotic crossovers in sequencing data and get the recombination map of your species: a genetic (linkage) map in cM, the recombination landscape with its hotspots and cold regions, and crossover interference.** One command per kind of data: a cross (F2, backcross, RIL, doubled haploids, outcross, single gametes; low coverage is fine), long reads of pollen or sperm, or the genomes of inbred lines.

![192 Arabidopsis F2 plants painted by parent, with the recombination rate beneath](docs/img/arabidopsis_f2.png)

*192 Arabidopsis F2 plants (Col x Ler, about 1x of short reads each; Rowan et al. 2019), called with one `xocall family` command and drawn with short chromosome names by `xocall report --names`. Each row is a plant, painted by the parent each stretch of its chromosomes came from. Every change of color is a crossover: 1,454 in the 178 plants that passed the sample checks. Beneath is the recombination rate. Five of the six cold regions (gray) cover the centromeres.*

## What you get

- **Every crossover** with its 95% interval and the evidence behind it, in one table.
- **A genetic map** in cM and the **recombination rate** along each chromosome, with hot and cold regions at a 5% false discovery rate.
- **Crossover interference**, and how often crossovers fall in genes or repeats when you give an annotation.
- **Figures that each show one thing**, as PDF and PNG, drawn from your own run.
- **A plain-language summary** of what was found and what your data could not show, and a methods paragraph to adapt.

## Install

```
git clone https://github.com/cwb14/xocall.git
cd xocall
conda env create -f environment.yml
conda activate xocall
pip install --no-deps .
```

This installs Python 3.11 with numpy, numba, pandas, scipy, pysam and matplotlib, plus minimap2, samtools and bcftools, which xocall runs itself when you give it reads or assemblies.

## Run

Pick the line that matches your data. `-r` is the reference genome, `-o` the output folder, `-t` the threads.

```
# offspring of a cross, or single gametes: crossovers per meiosis
xocall family -r ref.fa --vcf offspring.vcf.gz --parents P1,P2 -o my_cross -t 8

# long reads of pollen or sperm, with leaf or blood as the control: crossovers on single molecules
xocall pool -r ref.fa --pool pollen=pollen.fq.gz --control leaf=leaf.fq.gz --parent1 P1.fa --parent2 P2.fa -o my_pollen -t 8

# inbred lines or assemblies: historical crossovers
xocall genomes -r ref.fa --vcf lines.vcf.gz -o my_lines -t 8
```

Each command also takes reads (FASTQ, BAM, CRAM), assemblies or a sample sheet, and `family` works with one parent or none. [docs/inputs.md](docs/inputs.md) has the exact command for every kind of data.

`xocall report` redraws a finished run in seconds, without calling anything again. Use it to add genes or repeats, to show short chromosome names, or to set several runs side by side:

```
xocall report my_cross --features genes.gff3 --names names.tsv
```

## Try it

```
bash examples/run_example.sh
```

This simulates a small species studied three ways (inbred lines, an F2 family, pollen) and runs every command on it, in about a minute on 4 threads. [docs/tutorial.md](docs/tutorial.md) walks through the results.

## Outputs

Start with `summary.md`, then open `crossovers.png`.

| File | What it holds |
|---|---|
| `summary.md` | what was found, what the data could not show, what more data would add, and how to read each figure |
| `crossovers.tsv` | one row per crossover with its 95% interval, sample and evidence. `filter` is `PASS` for the crossovers that are counted; any other value says why not |
| `crossovers.bed` | the counted crossovers, for a genome browser |
| `landscape.tsv`, `landscape.bedgraph` | the recombination rate in windows, with its 95% interval |
| `hotspots.bed`, `coldspots.bed` | windows above or below their chromosome's average |
| `map.tsv` | the genetic map in cM (`family`, `pool`) |
| `interference.tsv` | crossover interference (`family`; the other commands say why they give none) |
| `features.tsv` | crossovers in genes or other features given with `--features` |
| `samples.tsv` | one row per offspring or library, with quality flags (`family`, `pool`) |
| `power.tsv`, `nocall.bed` | how many planted crossovers the run finds again, and where none could be seen |
| `methods.md`, `run.json`, `xocall.log` | a methods paragraph, the settings and tool versions, the log |

Coordinates are 0-based, half-open. Each command adds tables of its own. `family`: `short_tracts.tsv`, `shared_sites.tsv`, `segregation.tsv`, `blocks.tsv.gz`, `markers.tsv.gz`. `pool`: `complex_reads.tsv`, `control_crossovers.tsv`, `read_twice.tsv`, `markers.bed.gz`, `markers_dropped.bed.gz`, `reads_evidence.tsv.gz`. `genomes`: `pairs.tsv`, `switches.tsv.gz`, `blocks.tsv.gz`, `tracts.tsv`, `clock.tsv`, `historical_map.tsv`. The folder `work/` holds what a stopped run needs to resume. [docs/design.md](docs/design.md) explains how the calls are made and what every `filter` value and flag means.

Each figure is written as a PDF (the figure, then its caption) and a PNG, and is named after the table it draws.

| `crossovers` (every run) | `map` (family) |
|---|---|
| ![crossovers](docs/img/family_crossovers.png) | ![map](docs/img/arabidopsis_map.png) |
| **`interference` (family)** | **`reads` (pool)** |
| ![interference](docs/img/arabidopsis_interference.png) | ![reads](docs/img/pool_reads.png) |
| **`switches` (genomes)** | **`compare` (several runs)** |
| ![switches](docs/img/genomes_switches.png) | ![compare](docs/img/compare.png) |

Every run also writes `resolution` (how finely the crossovers were placed), and `pool` writes `control` when a control library was given.

## Reading the results

- **`crossovers`**: one row per offspring (or per pair of lines, or one tick per crossover read). A change of color along a row is a crossover. The strip beneath is the rate, with a green bar over hot windows and gray shading over cold ones. Pale rows are samples that failed a check and are not counted.
- **`map`**: the line climbs where crossovers are frequent and runs flat where they are rare, as around a centromere.
- **`interference`**: bars are your data, the gray line is chance. With interference, fewer chromosomes have no crossover and fewer have many.
- **`reads`**: every crossover read lined up at its switch. Each read should change parent once and stay changed.
- **`switches`**: every historical crossover lined up at its switch. The two lines differ on the left and are identical on the right.
- **A line starting "Caution:"** at the top of `summary.md` means the run is too small for its data. Read it before you use the map.

## How well it works

How many true crossovers were found, how many calls were real, and how finely they were placed.

| Data | Found | Real | Typical interval |
|---|---|---|---|
| `family`: Arabidopsis F2, 192 plants at about 1x, one parent sequenced or none (real reads) | 98% | 99% | 14 kb |
| `family`: the same plants thinned to 0.2x, one parent sequenced | 98% | 99% | 74 kb |
| `pool`: nanopore reads of 15 kb at 30x, a marker every 300 bp (simulated) | 91% | 90% | 0.5 kb |
| `genomes`: assemblies or short reads of lines that differ at 0.1-2% of sites (simulated) | 100% | 100% | 0.5-4 kb |

On the Arabidopsis reads (Rowan et al. 2019) a call counts as real when the plant's own reads confirm it. Smaller families, shorter reads, sparser markers and the other cases we tested are in [docs/benchmarks.md](docs/benchmarks.md).

Run times we measured on a shared server:

| Run | Threads | Time |
|---|---|---|
| The bundled example, three runs | 4 | 1 min |
| `family`: 192 Arabidopsis F2 plants from aligned reads (BAM), 119-Mb genome | 8 | 52 min |
| `pool`: 1.7 million aligned nanopore reads on two chromosomes | 6 | 3 min |
| `genomes`: nanopore reads of one plant (BAM) against a 1.8-Gb reference | 8 | 14 min |
| `genomes`: two aligned assemblies (PAF) against the same reference | 4 | 5 min |

A stopped run resumes where it left off when you repeat the command.

## Know the limits

- **`family` needs enough offspring for its read depth.** At about 1x, Arabidopsis needed 24 plants with one parent sequenced and 36 with none. Smaller runs gave unreliable calls and said so with "Caution:".
- **`pool` needs a control at low rates.** Pools without any crossover still read about 0.5 cM/Mb, so a rate below about 2 cM/Mb is trustworthy only with a control library. Reads of only 5 kb overstate the rate.
- **`genomes` gives historical crossovers.** Nobody knows how many generations made them, so there are no cM and no interference. With several unrelated founders 76-90% of calls are real, and the run warns.
- **Rates are lower bounds where markers are sparse.** Two crossovers between two neighboring markers, or inside one read, look like none.
- **Only the `family` numbers come from real reads.** The `pool` and `genomes` numbers come from simulations without repeats or assembly errors, which real genomes have.

## Citing

There is no paper yet. Please cite the software (cwb14, xocall, version 0.1.0; see `CITATION.cff`) and the tools it runs:

- minimap2: Li 2018, *Bioinformatics* 34:3094. doi:10.1093/bioinformatics/bty191
- samtools and bcftools: Danecek et al. 2021, *GigaScience* 10:giab008. doi:10.1093/gigascience/giab008

The Arabidopsis reads are from Rowan et al. 2019, *Genetics* 213:771. doi:10.1534/genetics.119.302406

## License

MIT. See `LICENSE`.
