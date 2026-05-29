#!/bin/bash

module load python

set -e

BAM=$1
CORES=$NSLOTS
K=31

NAME=$(basename $BAM .bam)

python scripts/bam_kmer_counts_parallel.py \
    $BAM \
    $K \
    kmer-tsv/${NAME}.tsv \
    $CORES
