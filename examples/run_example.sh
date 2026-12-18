#!/usr/bin/env bash
# Make the tutorial's example data and run xocall on it: about 2 minutes on 4 threads, under 20 MB.
# usage: bash run_example.sh [FOLDER]      (default folder: xocall_example; THREADS=n changes the 4 threads)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-xocall_example}
threads=${THREADS:-4}

python3 "$here/make_example.py" -o "$out"
cd "$out"

# inbred lines against the reference: historical crossovers
xocall genomes -r ref.fa.gz --vcf lines.vcf.gz --features genes.gff3 -o lines -t "$threads"
# 96 F2 plants: crossovers per meiosis
xocall family -r ref.fa.gz --vcf f2.vcf.gz --parents Hil-2,Far-1 -o f2 -t "$threads"
# long reads of pollen, with leaf as the control: crossovers on single molecules
xocall pool -r ref.fa.gz --pool pollen=pollen.fq.gz --control leaf=leaf.fq.gz --parent2 Far-1.vcf.gz \
    -o pollen -t "$threads"
# the three runs side by side (lines/xocall_compare.png), and genes added to the two runs made without them
xocall report lines f2 pollen --features genes.gff3
