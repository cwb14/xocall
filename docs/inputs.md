# What do you have?

Find your data in the left column. The rows run from the easiest data to collect to the most demanding. Every command takes the reference genome (`-r ref.fa`) and an output folder (`-o OUT`). A `NAME=` in front of a file names the sample; without it the file name is used.

## Genomes of lines or individuals: historical crossovers

Lines of one species that descend from shared ancestors are mosaics of old haplotypes. Where two lines switch from identical to different sequence, a crossover happened in some past generation. From any row below you get where these historical crossovers lie, how they crowd into hot and cold regions, and which line carries each one. You do not get centimorgans, because nobody knows how many generations made them.

| What you have | What you get | Command |
|---|---|---|
| Variant calls of the lines in one VCF (one column per line) | the crossovers; every base is assumed callable | `xocall genomes -r ref.fa --vcf lines.vcf.gz -o OUT` |
| A gVCF per line, or an all-sites VCF | the crossovers; callable bases measured | `xocall genomes -r ref.fa --vcf L1.g.vcf.gz --vcf L2.g.vcf.gz -o OUT` |
| A VCF column of one outbred individual with phased genotypes (`0\|1`) | the crossovers between its two haplotypes, which count as two lines named `NAME.1` and `NAME.2` | `xocall genomes -r ref.fa --vcf D1.phased.vcf.gz -o OUT` |
| Genome assemblies of the lines, or the two haplotype assemblies of one individual | the crossovers; callable bases from the alignment | `xocall genomes -r ref.fa --asm L1=L1.fa --asm L2=L2.fa -o OUT` |
| Assemblies already aligned to the reference (`minimap2 -c --cs`) | the same, without aligning again | `xocall genomes -r ref.fa --paf L1=L1.paf --paf L2=L2.paf -o OUT` |
| Short reads of each line (FASTQ, a read pair, or a BAM or CRAM on the reference) | the crossovers; callable bases from read depth | `xocall genomes -r ref.fa --reads L1=L1.fq.gz --reads L2=L2_R1.fq.gz,L2_R2.fq.gz --reads L3=L3.bam -o OUT` |
| Long reads of each line (nanopore or HiFi) | the same | `xocall genomes -r ref.fa --reads L1=L1.ont.fq.gz -o OUT` |
| RNA-seq reads of each line | the crossovers in expressed genes only | `xocall genomes -r ref.fa -s lines.tsv -o OUT`, with `rna` in the tech column |
| Reads of one outbred individual | also the crossovers between its own two haplotypes | `xocall genomes -r ref.fa --reads D1=D1_R1.fq.gz,D1_R2.fq.gz -o OUT` |

A VCF may be bgzipped, plain text or BCF. In a VCF every sample column is one line, named as in the file. `NAME=file.vcf.gz` takes only the column called `NAME`. A phased column is cut where its phase set (`PS`) changes, and no crossover is called across the cut. A heterozygous column without phase has its heterozygous sites left out, and the run says so. A VCF that lists variant sites only is read as if every base had been seen, unless you give a mask (`--mask BED`) or use one of the other kinds of data. Up to 7 lines are compared with the reference and with each other (a phased column counts as two lines). With more, each line is compared with the reference only, except that the two haplotypes of a phased column are still compared with each other.

Short and long reads are told apart by their length. To say a file is HiFi or RNA, use a sample sheet: a table with the columns `sample`, `role` (here `line`), `file`, and optionally `file2` (the second read of a pair) and `tech` (`short`, `hifi`, `ont`, `rna` or `rna-long`).

## A family: crossovers per meiosis

The offspring of a cross show the crossovers of their parents' meioses. You get each offspring's crossovers, a genetic map in centimorgans, the landscape of hot and cold regions, and crossover interference.

| What you have | What you get | Command |
|---|---|---|
| A VCF of an F2, backcross, RIL or doubled-haploid family with both parents (read counts or genotypes only, including low-coverage reads) | one map of the cross | `xocall family -r ref.fa --vcf f2.vcf.gz --parents P1,P2 -o OUT` |
| The same with one parent only | the same | `xocall family -r ref.fa --vcf bc.vcf.gz --parents P1,. --cross bc -o OUT` |
| The same with no parent | the same | `xocall family -r ref.fa --vcf f2.vcf.gz --cross f2 -o OUT` |
| An outcross: offspring of two heterozygous parents | one map for each parent | `xocall family -r ref.fa --vcf f1.vcf.gz --parents mother,father --cross f1 -o OUT` |
| An outcross whose parents were not sequenced, with a relative of each | one map for each parent | `xocall family -r ref.fa --vcf f1.vcf.gz --relative1 R1 --relative2 R2 --cross f1 -o OUT` |
| An outcross with no parent and no relative | two maps, named A and B | `xocall family -r ref.fa --vcf f1.vcf.gz --cross f1 -o OUT` |
| RNA-seq allele counts of the offspring in a VCF | the same as from DNA, in expressed genes | as in the first row: expression data are recognized from the uneven depth |
| Reads of each offspring (FASTQ, BAM or CRAM; short, long or RNA-seq), parents as reads, assemblies or VCF columns | the same as from a VCF | `xocall family -r ref.fa -s family.tsv --cross f2 -o OUT`; `--cross` is needed when a parent is missing |
| Gametes genotyped one by one (sperm, pollen nuclei, microspores) as haploid VCF columns | one map of the individual that made them | `xocall family -r ref.fa --vcf gametes.vcf.gz --parents P1,P2 -o OUT` |
| Single-cell sequencing of gametes in one BAM with cell barcodes (CB tag) | the same | `xocall family -r ref.fa -s cells.tsv -o OUT`, with the BAM in role `gametes` and the parents as VCF columns |

A VCF may come straight from `bcftools mpileup` or a gVCF caller: the placeholder alleles `<*>` and `<NON_REF>` that these write after the real allele are ignored. A file needs genotypes (`GT`) or allele depths (`AD`); with depths the run counts reads, with genotypes only each call counts as two reads. It may be bgzipped, plain text or BCF, and a VCF split by chromosome is given as several `--vcf` files, in which a sample of one name is one individual. Beside a VCF of the offspring, `--parents` also takes files: an assembly, reads, or the reference FASTA itself when the reference genome is that parent (`--parents ref.fa,P2.fa`). A barcoded single-cell BAM can also be given with `--gametes cells.bam` (repeatable) instead of a sample sheet.

xocall works out the design (F2, backcross, RIL and so on) from the genotypes. When two designs fit the data equally well, it stops and asks for `--cross`. Give `--cross` whenever you know the cross: a backcross of few plants without both parents can be taken for an outcross. Reads of offspring without both parents rarely show the design, so there xocall asks for `--cross` before it maps anything. In a family sample sheet the roles are `parent1`, `parent2`, `offspring`, `gametes`, `relative1` and `relative2`. Several rows with one name are libraries of one individual.

## Long reads of pooled gametes: crossovers on single molecules

Each long read of pollen or sperm DNA is one gamete's molecule, and a read that switches from one parent's alleles to the other's carries a crossover. You get the landscape at fine resolution and a rate in cM/Mb. You get no interference and no counts per individual, because a read shows one molecule, never a whole gamete. Reads of a somatic tissue of the same individual (leaf, blood) are the control for false switches.

| What you have | What you get | Command |
|---|---|---|
| Long reads of the pool and of a control, and both parents' assemblies | crossover reads, the rate net of the control | `xocall pool -r ref.fa --pool pollen=pollen.fq.gz --control leaf=leaf.fq.gz --parent1 P1.fa --parent2 P2.fa -o OUT` |
| The parents as two columns of one VCF | crossover reads and the rate | `xocall pool -r ref.fa --pool pollen=pollen.fq.gz --parent1 P1=parents.vcf.gz --parent2 P2=parents.vcf.gz -o OUT` |
| One parent only, when the other is the reference line | the same, from the sites where that parent differs | `xocall pool -r ref.fa --pool pollen=pollen.fq.gz --parent2 P2.vcf.gz -o OUT` |
| The parents as short reads (FASTQ or BAM) | the same, from the sites called in both | `xocall pool -r ref.fa --pool pollen=pollen.fq.gz --parent1 P1.fq.gz --parent2 P2.fq.gz -o OUT` |
| No parents, but the individual's own phased SNVs (the first sample column of the file is read) | the same, within each phase set | `xocall pool -r ref.fa --pool pollen=pollen.fq.gz --phased-vcf F1.phased.vcf.gz -o OUT` |
| The pool already aligned (sorted BAM) | the same, without aligning again | `xocall pool -r ref.fa --pool pollen=pollen.bam --parent1 P1.fa --parent2 P2.fa -o OUT` |

`--pool` and `--control` can be repeated, each file with its own name (`--pool pollenA=a.fq.gz --pool pollenB=b.fq.gz`); each is a sample of its own in `samples.tsv`. Add a control whenever you can. The run sets aside reads from collapsed or wrong parts of the parents' sequence, but only a control shows molecules joined in the library and what else is left, and it matters most when the rate is low (a few cM/Mb or less). A molecule that was read twice, once from each strand, counts once. The pool and control must be long DNA reads: short reads rarely span two markers and a crossover, and RNA is refused. To say the reads are HiFi or nanopore, add the technology after the file, as in `--pool pollen=pollen.fq.gz:ont`; without it xocall tells the kind from read lengths and qualities.

How well wrong markers are found depends on depth. A stretch of several wrong markers is found from about 10 reads per position on, because their evidence adds up. A single wrong marker needs more: two reads or more must contradict it, and a marker wrong in one of the two haplotypes is dropped with a 90% chance only from about 30 to 35 reads on. So at 10x a few more false crossovers pass than at 40x.

## Finished runs

| What you have | What you get | Command |
|---|---|---|
| One finished run | its tables and figures again in seconds, with genes or repeats added | `xocall report OUT --features genes.gff3` |
| A run whose chromosomes or samples have long names | the figures with the names you choose (accessions such as NC_003070.9 become Chr1 without it when the FASTA header says which chromosome it is) | `xocall report OUT --names names.tsv` |
| Several finished runs of one species | each run redrawn, and their landscapes side by side | `xocall report OUT1 OUT2` |

`names.tsv` has two tab-separated columns: a name as the run has it (a chromosome, sample, line or parent) and the name to show, for example `scaffold_12` and `Chr12`. A parent that was not named is `parent 1` or `parent 2`. Only the figures change; the tables keep the names of your files. Several runs of one species are drawn side by side in `compare.pdf` in the first folder.
