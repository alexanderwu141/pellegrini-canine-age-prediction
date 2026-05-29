#!/bin/bash
#$ -S /bin/bash
#$ -N ensemble_multi_model
#$ -cwd
#$ -j n
#$ -o logs/ensemble_multimodel_$JOB_ID.log
#$ -e logs/ensemble_multimodel_$JOB_ID.err
#$ -l h_rt=24:00:00
#$ -l h_data=64G
#$ -pe shared 8

source /u/local/Modules/default/init/bash
module load conda
source activate agenet

mkdir -p logs runs

echo "Job started: $(date)"
echo "Running on: $(hostname)"

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

python ensemble_multilocus_multimodel.py \
    --kmer_file ../methylation/combined_kmer_props.tsv \
    --top_n 10 \
    --use_log

EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    curl -s -d "✅ multimodel ensemble done (job $JOB_ID)" ntfy.sh/alexwu-hoffman2-job
else
    curl -s -d "❌ multimodel ensemble FAILED (job $JOB_ID, exit $EXIT_CODE)" ntfy.sh/alexwu-hoffman2-job
fi

echo "Job finished: $(date)"
exit $EXIT_CODE
