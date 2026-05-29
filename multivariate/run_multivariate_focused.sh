#!/bin/bash
#$ -S /bin/bash
#$ -N multivariate_focused
#$ -cwd
#$ -j n
#$ -o logs/focused_$JOB_ID.log
#$ -e logs/focused_$JOB_ID.err
#$ -l h_rt=12:00:00
#$ -l h_data=16G
#$ -pe shared 8

echo "Job started: $(date)"
echo "Focus site : chr25:26871191"
echo "K-mer size : 31"
echo "Kmer file  : ../methylation/combined_kmer_props_chr25.tsv"

source /u/local/Modules/default/init/bash
module load conda
source activate agenet


export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

python multivariate_age.py \
    --kmer_file ../methylation/combined_kmer_props_chr25.tsv \
    --kmer_size 31 \
    --focus_site chr25:26871191

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    curl -s -d "✅ focused job done (job $JOB_ID)" ntfy.sh/alexwu-hoffman2-job
else
    curl -s -d "❌ focused job FAILED (job $JOB_ID, exit $EXIT_CODE)" ntfy.sh/alexwu-hoffman2-job
fi

echo "Job finished: $(date)"
exit $EXIT_CODE

