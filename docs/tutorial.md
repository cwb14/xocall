# Tutorial

This tutorial runs xocall on one imaginary plant species studied three ways: inbred lines, a family, and the pollen of one plant. Each kind of data has its own command, and `xocall report` sets the results side by side. If your data are of another kind, [inputs.md](inputs.md) lists every kind xocall takes.

## The example data

```
bash examples/run_example.sh
```

The script simulates the data into `xocall_example/` from fixed seeds, so your numbers will match the ones below. Then it runs the four commands of this tutorial, which takes about a minute.

The species has two chromosomes, and its reference genome comes from the inbred line Hil-2. Along both chromosomes crossovers are frequent near the ends and rare in the middle, and chr2 has one hot region near its start. A good result shows exactly that. The true crossovers are in `xocall_example/truth/`.

## Inbred lines: `xocall genomes`

Three more inbred lines (Mor-5, Ste-1 and Vel-4) were sequenced and their variants called against the reference, as many labs have them in a VCF. Lines of one species are mosaics of a few old haplotypes. Where two lines switch from identical to different sequence, a crossover happened some generations ago.

```
cd xocall_example
xocall genomes -r ref.fa.gz --vcf lines.vcf.gz --features genes.gff3 -o lines -t 4
```

![Pairs of lines painted identical or divergent, with the crossovers and their rate](img/genomes_crossovers.png)

xocall compares each line with the reference and with every other line: 6 pairs, of which 6 could be called. Open `lines/crossovers.png` first. Each row is one pair, blue where the two are identical and orange where they differ, and the ticks above mark the 102 distinct crossovers. The strip under each chromosome is the crossover rate, with a green bar over hot windows and gray shading over cold ones: both ends are hot and the middle is cold, as simulated. `switches.png` is the evidence behind the calls. It lines up every crossover at its switch, with the SNVs between the two lines dense on one side and nearly absent on the other. Half of the crossovers are placed within 974 bp (`resolution.png`). `crossovers.tsv` says which line carries each crossover, and "unresolved" means that the data cannot name one. Because genes were given with `--features`, a stretch is called only when it is at least as long as the 99th percentile of gene length, 7.7 kb here, instead of the default 20 kb, so that a conserved gene cannot pass for a shared stretch. The same VCF without genes gives fewer calls, so compare only runs made the same way.

What would make you doubt it: the VCF lists variant sites only, so xocall assumes that every other base was seen, and warns about it. In real data a deleted or unmappable region then looks identical to the reference and hides crossovers. An all-sites VCF, a mask of repeats or the reads remove this doubt. Pairs marked "cannot tell" in `details/pairs.tsv` are left out. The run also warns about two pairs (Mor-5 with Vel-4, and Ste-1 with Vel-4) whose divergence may have more than two levels. A few of their switches lie beside a stretch that fits older ancestry better than recent sharing. These are flagged `intermediate_rate` in `crossovers.tsv` and left out of the rates, and `summary.md` gives the range of calls expected to be real. The rate is in crossovers per callable Mb, not in centimorgans, because nobody knows how many generations made these crossovers.

## A family: `xocall family`

The lab crossed Hil-2 with Far-1, a line from a distant population, and sequenced 96 F2 plants and both parents at low depth. The VCF holds each plant's read counts at the sites where the parents differ.

```
xocall family -r ref.fa.gz --vcf f2.vcf.gz --parents Hil-2,Far-1 -o f2 -t 4
```

![The F2 plants painted by parent, with the recombination rate beneath](img/family_crossovers.png)

xocall recognized the F2 from the genotypes. In `f2/crossovers.png` each row is one plant, colored by the parent that each stretch of its chromosomes comes from. Yellow stretches carry one copy from each parent. The first parent given to `--parents` is drawn blue (Hil-2) and the second orange (Far-1). Every change of color is a crossover: 360 passed in the 96 plants, 1.88 per meiosis, a map of 189 cM. The strip beneath shows the hot ends, the cold middle and the hot region near the start of chr2. `map.png` is the genetic map along each chromosome, and `interference.png` compares the number of crossovers per chromosome pair with chance. The simulated crossovers do not interfere, and the figure's caption says that the run shows none. Half of the crossovers are placed within 12.9 kb, because the markers lie a few kb apart and each plant was read at low depth.

What would make you doubt it: `samples.tsv` flags plants that look mixed, duplicated or not inbred, and a mixed sample shows far more crossovers than its sibs. A crossover at the same place in many plants points to an error in the reference assembly, not to biology. `summary.md` lists the crossovers set aside (8 here, most of them near a chromosome end).

## Pollen: `xocall pool`

The lab also sequenced pollen of one Hil-2 x Far-1 F1 plant with long reads, and leaf of the same plant as a control. Each pollen read is one molecule from one gamete, and a read that switches from Hil-2 alleles to Far-1 alleles carries a crossover. Hil-2 is the reference line, so the variants of Far-1 alone tell the two parents apart. Because only `--parent2` is given, xocall uses the reference as the first parent and warns about it. In the figures the first parent is blue and Far-1, the second, is orange. To keep the files small, the example has hundreds of reads instead of millions, and its F1 makes 60 times the crossovers of the F2 plants. Real pollen gives far fewer crossover reads, and a rate close to the family's.

```
xocall pool -r ref.fa.gz --pool pollen=pollen.fq.gz --control leaf=leaf.fq.gz --parent2 Far-1.vcf.gz -o pollen -t 4
```

![Every crossover read lined up at its switch, above reads without one](img/pool_reads.png)

Of 627 informative pollen reads, 97 switch from one parent's alleles to the other's. `pollen/reads.png` lines up all 97 at the switch, above reads without one: each crossover read changes parent once and stays changed. The 60 leaf reads show no switch, so chimeras and read errors made no false crossovers here (`control.png`). Half of the crossovers are placed within 132 bp, because each read carries many markers. `crossovers.png` shows where the crossover reads lie, with the hot ends and the cold middle.

What would make you doubt it: crossover reads in the control (`details/control_crossovers.tsv`) come from library chimeras. xocall subtracts them, but many of them make the rate uncertain. Several reads that switch at exactly one site are flagged `recurrent_switch`, since that is more often an error in the phase or the assembly than a hotspot. The overall rate here, 1,878 cM/Mb, is inflated by the design described above. It counts the called reads and corrects for the crossovers that could not be called, a share that xocall measures by planting crossovers into the same reads. The run also gives the rate with the undecided reads added. If that rate is clearly higher, some markers are wrong, and the first rate is the one to use.

## Side by side: `xocall report`

```
xocall report lines f2 pollen --features genes.gff3
```

![The recombination rate of the three runs along the chromosomes](img/compare.png)

`xocall report` rebuilds the tables and figures of finished runs in seconds, and `--features` adds the overlap of crossovers with genes to the two runs made without them. Given several runs, it also draws them side by side in `lines/compare.png`. Each run's rate is shown as a multiple of its own chromosome average, because the three measure different things: historical crossovers per callable Mb, and centimorgans per Mb in meioses or in molecules. All three show hot ends and a cold middle. Where the bands of two runs overlap, the data cannot tell them apart.

Chromosomes named by accession (NC_003070.9) are shown as Chr1, Chr2 and so on when the reference file says which chromosome each one is. For other names, give `--names` a table with two tab-separated columns, the name in your files and the name to show (see [inputs.md](inputs.md)).

## What each run writes

Every output folder holds `summary.md` (what was found, what the data could not show, what more data would add, and how to read each figure), `crossovers.tsv` (one row per crossover, in 0-based, half-open coordinates), the figures as PDF and PNG, `landscape.tsv`, `hotspots.bed`, `coldspots.bed`, `methods.md` and `xocall.log`. The tables behind the calls are in `details/`. The README lists the main files, and [design.md](design.md) says what each `filter` value means and what is in `details/`.
