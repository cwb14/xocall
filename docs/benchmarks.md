# How well xocall works

Each table shows how many true crossovers were found, how many calls were real, and how finely they were placed. The numbers come from simulated data with known crossovers and from real Arabidopsis data (Col x Ler F2 reads from Rowan et al. 2019, doi:10.1534/genetics.119.302406), where a call counts as real when the plant's own reads confirm it. Simulated reads and assemblies hold no repeats or assembly errors; real genomes have both.

## family

| Family | Crossovers found | Calls that are real | Typical interval |
|---|---|---|---|
| Simulated F1, F2, backcross, RIL or doubled haploids; 16 to 200 offspring at 3x; parents sequenced or not | 98-100% | 100% | 2-8 kb |
| Simulated F2 at 0.5x / 1x / 10x | 98% / 99% / 100% | 99% / 100% / 100% | 22 / 11 / 2 kb |
| Arabidopsis F2, 192 plants at about 1x, one parent sequenced / no parent | 98% / 98% | 99% / 99% | 14 kb / 14 kb |
| The same 192 plants thinned to 0.2x, one parent sequenced | 98% | 99% | 74 kb |
| Arabidopsis F2, 24 to 48 plants, one parent sequenced | 91-100% | 91-99% | 13-15 kb |
| Arabidopsis F2, 36 to 48 plants, no parent sequenced | 90-100% | 88-98% | 16-31 kb |

A family is limited by how many offspring it has for its read depth: the offspring themselves show which alleles travel together and which stretches of the reference are repeated or misplaced.

**How many offspring?** At about 1x per plant, 24 or more plants with one parent sequenced and 36 or more without gave sound calls on Arabidopsis. Fewer gave unreliable ones (16 plants with a parent: 78-90% real; 12 plants: 28-62%), and without a parent, 16 plants or fewer left whole chromosomes without calls. Deeper reads or more offspring help. A run that is too small for its reads says so itself, in a line starting "Caution:" at the top of its summary. All runs of 16 plants or fewer and the 24-plant runs without a parent did; one 36-plant run without a parent (88% real) did not.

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

A pool is limited by its false reads: pools with no crossovers at all still read 0.5 cM/Mb on average, so a rate below about 2 cM/Mb needs a control (DNA of a somatic tissue of the same individual, such as leaf or blood, sequenced the same way). With 5-kb reads the rate came out at 7.2 instead of 5 cM/Mb. A pool gives no interference and no counts per offspring, because a read is one molecule.

## genomes

| Lines compared | Crossovers found | Calls that are real | Typical interval |
|---|---|---|---|
| Assemblies that differ at 0.5-2% of sites, stretches of 80 kb or more | 100% | 100% | 0.5 kb |
| Assemblies that differ at 0.1-0.2% of sites | 100% | 100% | 4 kb |
| Assemblies that differ at 0.05% of sites | 97% | 100% | 12 kb |
| Short reads at 10x or 30x, lines that differ at 0.2-2% of sites | 100% | 100% | 1 kb |
| Lines descended from 3 to 6 unrelated founders | 83-95% | 76-90% | |
| The same with 4 founders that differ at only 0.2% of sites | 74% | 68% | |

In the first four rows, stretches of shared recent ancestry sit between stretches of one older ancestry. With several unrelated founders (last two rows), some switches between two older ancestries are called too; the run states the range it expects and warns when it may be below 90% (the warning also appears on some good runs). Stretches shorter than the minimum length are not reported: 20 kb by default, or the 99th percentile of gene length when you give genes with `--features`.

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
