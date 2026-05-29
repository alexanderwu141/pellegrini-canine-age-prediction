#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -N make_anndata
#$ -l h_rt=1:00:00
#$ -l h_data=8G
#$ -o anndata_output.log
#$ -e anndata_error.log

source /u/local/Modules/default/init/modules.sh
module load python/3.9.6

export PYTHONPATH=$HOME/.local/lib/python3.9/site-packages:$PYTHONPATH

python make_anndata.py

