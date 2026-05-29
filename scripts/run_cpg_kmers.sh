#!/bin/bash

module load python/3.9.6
export PATH=$HOME/.local/bin:$PATH

cd ~/project-pellegrini

python scripts/bam_target_cpg_kmers.py \
$1 \
/u/project/pellegrini/alexwu/methylation/sorted_correlations.tsv \
31 \
500 \
runs/$(basename $1 .bam)_cpg_kmers.tsv
