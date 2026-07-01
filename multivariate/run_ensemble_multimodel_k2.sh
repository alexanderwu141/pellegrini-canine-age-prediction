#!/bin/bash
#$ -S /bin/bash
#$ -N ensemble_mm
#$ -cwd
#$ -j n
#$ -o logs/ensemble_mm_$JOB_ID_$TASK_ID.log
#$ -e logs/ensemble_mm_$JOB_ID_$TASK_ID.err
#$ -l h_rt=24:00:00
#$ -l h_data=32G
#$ -pe shared 4
#$ -t 1-10

# Array job: one task per locus (tasks 1-10 for top_n=10)
# After ALL tasks complete, run:
#   python ensemble_genome_combine.py --run_dir runs/ensemble_multimodel_XXXX/

source /u/local/Modules/default/init/bash
module load conda
source activate agenet

mkdir -p logs runs

# Shared run directory: all tasks write to the same folder
# Use a fixed timestamp set by task 1, stored in a file
RUN_DIR_FILE="runs/.current_multimodel_run"

if [ "$SGE_TASK_ID" -eq 1 ]; then
    TIMESTAMP=$(date +%Y%m%d_%H%M%S)
    RUN_DIR="runs/ensemble_multimodel_${TIMESTAMP}_job${JOB_ID}"
    mkdir -p "$RUN_DIR"
    echo "$RUN_DIR" > "$RUN_DIR_FILE"
    echo "Task 1 created run dir: $RUN_DIR"
else
    # Wait for task 1 to create the directory (up to 60s)
    for i in $(seq 1 12); do
        if [ -f "$RUN_DIR_FILE" ]; then
            break
        fi
        echo "Waiting for run dir file... ($i/12)"
        sleep 5
    done
    RUN_DIR=$(cat "$RUN_DIR_FILE")
    echo "Task $SGE_TASK_ID using run dir: $RUN_DIR"
fi

echo "Job started: $(date)"
echo "Running on: $(hostname)"
echo "Task ID: $SGE_TASK_ID"
echo "Run dir: $RUN_DIR"
echo ""

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1

python -u ensemble_multilocus_multimodel.py \
    --kmer_file ../methylation/combined_kmer_props_k2.tsv \
    --top_n 10 \
    --use_log \
    --run_dir "$RUN_DIR" \
    --task_id "$SGE_TASK_ID"

EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    curl -s -d "✅ ensemble_mm task $SGE_TASK_ID done (job $JOB_ID)" \
        ntfy.sh/alexwu-hoffman2-job
else
    curl -s -d "❌ ensemble_mm task $SGE_TASK_ID FAILED (job $JOB_ID)" \
        ntfy.sh/alexwu-hoffman2-job
fi

echo ""
echo "Job finished: $(date)"
exit $EXIT_CODE

