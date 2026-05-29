#!/bin/bash

module load python/3.9.6
export PATH=$HOME/.local/bin:$PATH

cd ~/project-pellegrini

bsbolt AggregateMatrix \
-F cgmap_list.txt \
-O methylation_matrix.tsv
