#!/bin/bash
#$ -S /bin/bash
#$ -N kmer_k2
#$ -cwd
#$ -j n
#$ -o logs/kmer_k2_$JOB_ID.log
#$ -e logs/kmer_k2_$JOB_ID.err
#$ -l h_rt=8:00:00
#$ -l h_data=16G
#$ -t 1-193
#$ -tc 32

source /u/local/Modules/default/init/bash
module load conda
source activate agenet

mkdir -p logs

PROJECT="/u/project/pellegrini/alexwu"
BAM_DIR="$PROJECT/bam-files"
SCRIPTS_DIR="$PROJECT/scripts"
CORR_FILE="$PROJECT/methylation/sorted_correlations.tsv"
TEMP_DIR="$PROJECT/runs/k2_props"
K=2
TOP_N=50

mkdir -p "$TEMP_DIR"

# Get the Nth BAM file for this task
BAM=$(ls $BAM_DIR/DT*.bam | sed -n "${SGE_TASK_ID}p")
if [ -z "$BAM" ]; then
    echo "No BAM for task $SGE_TASK_ID"; exit 1
fi

SAMPLE=$(basename "$BAM" .bam)
KMERS_OUT="$TEMP_DIR/${SAMPLE}_cpg_kmers_k${K}.tsv"
PROPS_OUT="$TEMP_DIR/${SAMPLE}_kmer_props_k${K}.tsv"

echo "Job started: $(date)"
echo "Task: $SGE_TASK_ID  Sample: $SAMPLE  K: $K"

if [ -f "$PROPS_OUT" ]; then
    echo "Already done, skipping."
    exit 0
fi

# Extract k=2 kmers with offsets -15 to +15
python "$SCRIPTS_DIR/bam_target_cpg_kmers.py" \
    "$BAM" \
    "$CORR_FILE" \
    $K \
    $TOP_N \
    "$KMERS_OUT" \
    -15 15

if [ $? -ne 0 ]; then
    echo "Extraction failed for $SAMPLE"; exit 1
fi

# Normalize to proportions
python "$SCRIPTS_DIR/kmer_counts_to_proportions.py" \
    "$KMERS_OUT" \
    "$PROPS_OUT"

if [ $? -ne 0 ]; then
    echo "Proportion step failed for $SAMPLE"; exit 1
fi

echo "Done: $(date)"
