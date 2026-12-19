# xocall

[![tests](https://github.com/cwb14/xocall/actions/workflows/tests.yml/badge.svg)](https://github.com/cwb14/xocall/actions/workflows/tests.yml)

**Find meiotic crossovers in sequencing data and get the recombination map of your species: a genetic (linkage) map in cM, the recombination landscape with its hotspots and cold regions, and crossover interference.** One command per kind of data: a cross (F2, backcross, RIL, doubled haploids, outcross, single gametes; low coverage is fine), long reads of pollen or sperm, or the genomes of inbred lines.

![192 Arabidopsis F2 plants painted by parent, with the recombination rate beneath](docs/img/arabidopsis_f2.png)

*192 Arabidopsis F2 plants (Col x Ler, about 1x of short reads each; Rowan et al. 2019), called with one `xocall family` command. Each row is a plant, painted by the parent each stretch of its chromosomes came from. Every change of color is a crossover: 1,454 in the 178 plants that passed the sample checks. Beneath is the recombination rate. Five of the six cold regions (gray) cover the centromeres.*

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

Each command also takes reads (FASTQ, BAM, CRAM), assemblies or a sample sheet. `family` works with one parent or none; tell it the cross then, for example `--cross f2`. [docs/inputs.md](docs/inputs.md) has the exact command for every kind of data.

`xocall report` redraws a finished run in seconds, to add genes or repeats or to set several runs side by side:

```
xocall report my_cross --features genes.gff3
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
| `summary.md` | what was found, what the data could not show, and how to read each figure |
| `crossovers.tsv`, `crossovers.bed` | one row per crossover with its 95% interval, sample and evidence. `filter` is `PASS` for those that are counted; any other value says why not. The BED file holds the counted ones, for a genome browser |
| `landscape.tsv`, `landscape.bedgraph` | the recombination rate in windows, with its 95% interval |
| `hotspots.bed`, `coldspots.bed` | windows above or below their chromosome's average |
| `map.tsv` | the genetic map in cM (`family`, `pool`) |
| `interference.tsv` | crossover interference (`family`; the other commands say here why they give none) |
| `samples.tsv` | one row per offspring or library, with quality flags (`family`, `pool`) |
| `features.tsv` | crossovers in genes or other features, when you give `--features` |
| `methods.md` | a methods paragraph to adapt |
| `details/` | markers, blocks, reads and checks behind the calls. `nocall.bed` there lists where no crossover could be seen |

Coordinates are 0-based, half-open. [docs/design.md](docs/design.md) explains how the calls are made, every `filter` value and the tables in `details/`. The folder `work/` lets a stopped run resume where it left off when you repeat the command, and `xocall report` needs it.

## Reading the figures

Each figure is a PDF (the figure, then its caption) and a PNG. Every run draws `crossovers`, like the figure at the top of this page: one row per offspring (or pair of lines, or one tick per crossover read), where a change of color is a crossover. Beneath it runs the recombination rate, with a green bar over hot windows and gray shading over cold ones. These examples are from real Arabidopsis data.

| | |
|---|---|
| ![genetic map](docs/img/arabidopsis_map.png) | ![interference](docs/img/arabidopsis_interference.png) |
| **`map`** (family): the line climbs where crossovers are frequent and runs flat where they are rare, as around a centromere. | **`interference`** (family): bars are the data, the gray line is chance. With interference, fewer chromosomes have no crossover and fewer have many. |
| ![crossover reads](docs/img/pollen_reads.png) | ![switches](docs/img/lines_switches.png) |
| **`reads`** (pool): every crossover read lined up at its switch. Each should change parent once and stay changed. | **`switches`** (genomes): every crossover lined up at its switch. The two genomes differ on the left and are identical on the right. |

## How well it works

Tested on real reads, with simulated data only where no real answer exists:

| Data | True crossovers found | Calls that are real | Typical interval |
|---|---|---|---|
| `family`: 192 Arabidopsis F2 plants at 1x / 0.2x | 98% / 98% | 99% / 99% | 14 / 74 kb |
| `family`: 47 rice F2 plants at 1x / 0.2x, parents sequenced | 94-99% / 93-98% | 98-99% / 98-99% | 6 / 24 kb |
| `family`: 10 Arabidopsis doubled haploids at 1x | 100% | 100% | 1.5 kb |
| `genomes`: the same 10 lines at 8-20x | 95% | 89% | 5 kb |
| `pool`: nanopore reads of 15 kb at 30x (simulated) | 91% | 90% | 0.5 kb |

On real Arabidopsis pollen, `pool` gave 2.3 cM/Mb, where the male genetic map gives 4.8. Leaf DNA, which has no crossovers, gave 0.12. [docs/benchmarks.md](docs/benchmarks.md) says how each number was measured and has the other cases and the run times. The 192 F2 plants took 52 minutes on 8 threads from aligned reads.

## Know the limits

- **`family` needs enough offspring.** At about 1x per plant, Arabidopsis needed 24 plants with one parent sequenced and 36 with none. A run too small for its data usually says so, in a line starting "Caution:" at the top of `summary.md`.
- **`pool` needs a control, and its map is not confirmed.** A rate below about 2 cM/Mb can be trusted only with a control library. Where pollen reads placed the hot and cold regions did not match the F2 map of the same cross, so trust the overall rate more than the landscape.
- **`genomes` gives historical crossovers.** They built up over an unknown number of generations, so there is no map in cM and no interference. With several unrelated founders 76-90% of the calls are real, and the run warns.
- **Close crossovers can be missed.** Two crossovers between neighboring markers, or inside one read, look like none, so rates are lower bounds where markers are sparse.

## Citing

There is no paper yet. Please cite the software (cwb14, xocall, version 0.2.0; see `CITATION.cff`) and the tools it runs:

- minimap2: Li 2018, *Bioinformatics* 34:3094. doi:10.1093/bioinformatics/bty191
- samtools and bcftools: Danecek et al. 2021, *GigaScience* 10:giab008. doi:10.1093/gigascience/giab008

The reads used to test xocall:

- Arabidopsis F2: Rowan et al. 2019, *Genetics* 213:771. doi:10.1534/genetics.119.302406
- Arabidopsis doubled haploids: Wijnker et al. 2013, *eLife* 2:e01426. doi:10.7554/eLife.01426
- Arabidopsis pollen: Byun et al. 2025, *New Phytologist* 247:1942. doi:10.1111/nph.70304
- Rice F2: NCBI BioProject PRJNA1134779

## License

MIT. See `LICENSE`.
