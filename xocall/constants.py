"""Fixed constants shared by all commands. Each one is followed by the reason for its value."""

CHROM_LENGTH_SHARE = 0.95
# Default chromosome set: the longest sequences that together hold 95% of the reference length.
# This keeps the assembled chromosomes and drops unplaced scaffolds by a length rule, never by name.

GT_PSEUDO_DEPTH = 2
# A genotype call without allele depths counts as this many reads: 2 is the smallest whole depth at
# which a heterozygous call is one read of each allele, so a bare call weighs no more than the least
# evidence a caller needs to see both alleles.

MIN_MAPQ = 20
# Reads with mapping quality below 20 have a > 1% chance of being misplaced (Phred scale); a misplaced
# read carries a paralog's alleles, which look like a haplotype switch.
