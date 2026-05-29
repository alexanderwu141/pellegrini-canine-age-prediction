#!/bin/bash
#$ -cwd
#$ -V
#$ -N mv_age
#$ -l h_rt=36:00:00
#$ -l h_data=64G
#$ -o logs/multivariate_$JOB_ID_$TASK_ID.log
#$ -e logs/multivariate_$JOB_ID_$TASK_ID.err
#$ -t 1-3

source /u/local/Modules/default/init/bash
module load conda
source activate agenet

mkdir -p logs
mkdir -p runs

echo "Job started: $(date)"
echo "Running on: $(hostname)"
echo "Task ID: $SGE_TASK_ID"
echo ""

# ─────────────────────────────────────────────
# Map task ID to k-mer size and input file
# ─────────────────────────────────────────────
if [ "$SGE_TASK_ID" -eq 1 ]; then
    KSIZE=11
    KMER_FILE="../methylation/combined_kmer_props_k11.tsv"
elif [ "$SGE_TASK_ID" -eq 2 ]; then
    KSIZE=21
    KMER_FILE="../methylation/combined_kmer_props_k21.tsv"
elif [ "$SGE_TASK_ID" -eq 3 ]; then
    KSIZE=31
    KMER_FILE="../methylation/combined_kmer_props.tsv"
else
    echo "Unknown task ID: $SGE_TASK_ID"
    exit 1
fi

echo "K-mer size : $KSIZE"
echo "Kmer file  : $KMER_FILE"
echo ""

# Check kmer file exists
if [ ! -f "$KMER_FILE" ]; then
    echo "ERROR: kmer file not found: $KMER_FILE"
    exit 1
fi

# Run pipeline — output dir is auto-generated inside the script
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

python multivariate_age.py \
    --kmer_file  "$KMER_FILE" \
    --kmer_size  "$KSIZE"

if [ $? -eq 0 ]; then
    curl -s -d "✅ multivariate k${KSIZE} done (job $JOB_ID task $SGE_TASK_ID)" ntfy.sh/alexwu-hoffman2-job
else
    curl -s -d "❌ multivariate k${KSIZE} FAILED (job $JOB_ID task $SGE_TASK_ID)" ntfy.sh/alexwu-hoffman2-job
fi

# Capture the run directory that was just created
RUN_DIR=$(ls -td runs/run_*_k${KSIZE}_* 2>/dev/null | head -1)

# Copy log files into the run folder
if [ -n "$RUN_DIR" ]; then
    cp logs/multivariate_${JOB_ID}_${SGE_TASK_ID}.log "$RUN_DIR/job.log" 2>/dev/null || true
    cp logs/multivariate_${JOB_ID}_${SGE_TASK_ID}.err "$RUN_DIR/job.err" 2>/dev/null || true
    echo ""
    echo "Logs copied to: $RUN_DIR"
fi

echo ""
echo "Job finished: $(date)"

