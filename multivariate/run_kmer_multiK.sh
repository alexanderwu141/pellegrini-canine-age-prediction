#!/bin/bash
#$ -cwd
#$ -V
#$ -N kmer_multiK
#$ -l h_rt=8:00:00
#$ -l h_data=16G
#$ -o logs/kmer_multiK_$TASK_ID.log
#$ -e logs/kmer_multiK_$TASK_ID.err
#$ -t 1-3

# Regenerates centered k-mer files for k=11, 21, 31
# Uses corrected bam_target_cpg_kmers.py where CpG is at center of kmer
# Task 1 → k=11
# Task 2 → k=21
# Task 3 → k=31

source /u/local/Modules/default/init/bash
module load conda
source activate agenet

mkdir -p logs

PROJECT="/u/project/pellegrini/alexwu"
BAM_DIR="$PROJECT/bam-files"
SCRIPTS_DIR="$PROJECT/scripts"
CORR_FILE="$PROJECT/methylation/sorted_correlations.tsv"
TOP_N=60

# Map task to k size and output directories
if [ "$SGE_TASK_ID" -eq 1 ]; then
    K=11
    TEMP_DIR="$PROJECT/runs/k11_props"
    SUFFIX="_kmer_props_k11.tsv"
elif [ "$SGE_TASK_ID" -eq 2 ]; then
    K=21
    TEMP_DIR="$PROJECT/runs/k21_props"
    SUFFIX="_kmer_props_k21.tsv"
elif [ "$SGE_TASK_ID" -eq 3 ]; then
    K=31
    TEMP_DIR="$PROJECT/runs"
    SUFFIX="_kmer_props.tsv"
else
    echo "Unknown task: $SGE_TASK_ID"; exit 1
fi

mkdir -p "$TEMP_DIR"

echo "Job started: $(date)"
echo "K-mer size : $K  (CpG at center index $((K/2)))"
echo "Temp dir   : $TEMP_DIR"
echo ""

# ─────────────────────────────────────────────
# Process each BAM file
# ─────────────────────────────────────────────
TOTAL=0
SKIPPED=0
FAILED=0

for BAM in $BAM_DIR/DT*.bam; do
    SAMPLE=$(basename "$BAM" .bam)
    KMERS_OUT="$TEMP_DIR/${SAMPLE}_cpg_kmers_k${K}.tsv"
    PROPS_OUT="$TEMP_DIR/${SAMPLE}${SUFFIX}"

    # Skip if already done
    if [ -f "$PROPS_OUT" ]; then
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    echo "  [$((TOTAL+1))] $SAMPLE"

    # Step 1: Extract centered k-mers
    # Set offset range based on k size
    # k=31: use ±15 to slide window across full CpG island
    # k=11/21: use ±5 for moderate context
    if [ "$K" -eq 31 ]; then
        MIN_OFF=-15
        MAX_OFF=15
    else
        MIN_OFF=-5
        MAX_OFF=5
    fi

    python "$SCRIPTS_DIR/bam_target_cpg_kmers.py" \
        "$BAM" \
        "$CORR_FILE" \
        $K \
        $TOP_N \
        "$KMERS_OUT" \
        $MIN_OFF $MAX_OFF

    if [ $? -ne 0 ]; then
        echo "  WARNING: extraction failed for $SAMPLE"
        FAILED=$((FAILED + 1))
        continue
    fi

    # Step 2: Normalize counts to proportions
    python "$SCRIPTS_DIR/kmer_counts_to_proportions.py" \
        "$KMERS_OUT" \
        "$PROPS_OUT"

    if [ $? -ne 0 ]; then
        echo "  WARNING: proportion step failed for $SAMPLE"
        FAILED=$((FAILED + 1))
        continue
    fi

    TOTAL=$((TOTAL + 1))
done

echo ""
echo "Processed : $TOTAL"
echo "Skipped   : $SKIPPED (already done)"
echo "Failed    : $FAILED"
echo "Job finished: $(date)"

