#!/bin/bash
#$ -S /bin/bash
#$ -N ensemble_combine
#$ -cwd
#$ -j n
#$ -o logs/ensemble_combine_$JOB_ID.log
#$ -e logs/ensemble_combine_$JOB_ID.err
#$ -l h_rt=4:00:00
#$ -l h_data=32G
#$ -pe shared 4

# Run this AFTER all array tasks finish
# Usage: qsub -v RUN_DIR=runs/ensemble_multimodel_XXXX run_ensemble_genome_combine.sh

source /u/local/Modules/default/init/bash
module load conda
source activate agenet

echo "Job started: $(date)"
echo "Run dir: $RUN_DIR"

export PYTHONUNBUFFERED=1

python -u ensemble_genome_combine_k2.py --run_dir "$RUN_DIR"

EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    curl -s -d "✅ genome combine done (job $JOB_ID)" ntfy.sh/alexwu-hoffman2-job
else
    curl -s -d "❌ genome combine FAILED (job $JOB_ID)" ntfy.sh/alexwu-hoffman2-job
fi

echo "Job finished: $(date)"
exit $EXIT_CODE

