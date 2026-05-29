#!/bin/bash
#$ -S /bin/bash
#$ -N kmer_new4
#$ -cwd
#$ -j n
#$ -o logs/kmer_new4_$JOB_ID.log
#$ -e logs/kmer_new4_$JOB_ID.err
#$ -l h_rt=8:00:00
#$ -l h_data=16G

source /u/local/Modules/default/init/bash
module load conda
source activate agenet

PROJECT="/u/project/pellegrini/alexwu"
BAM_DIR="$PROJECT/bam-files"
SCRIPTS_DIR="$PROJECT/scripts"
CORR_FILE="$PROJECT/methylation/new4_sites.tsv"
TEMP_DIR="$PROJECT/runs/new4_props"
TOP_N=4
K=31
MIN_OFF=-15
MAX_OFF=15

mkdir -p "$TEMP_DIR"
mkdir -p logs

echo "Job started: $(date)"
echo "Extracting 4 new sites for all BAMs"

TOTAL=0
FAILED=0

for BAM in $BAM_DIR/DT*.bam; do
    SAMPLE=$(basename "$BAM" .bam)
    KMERS_OUT="$TEMP_DIR/${SAMPLE}_cpg_kmers_new4.tsv"
    PROPS_OUT="$TEMP_DIR/${SAMPLE}_kmer_props_new4.tsv"

    python "$SCRIPTS_DIR/bam_target_cpg_kmers.py" \
        "$BAM" "$CORR_FILE" $K $TOP_N "$KMERS_OUT" $MIN_OFF $MAX_OFF

    if [ $? -ne 0 ]; then
        echo "WARNING: extraction failed for $SAMPLE"
        FAILED=$((FAILED + 1))
        continue
    fi

    python "$SCRIPTS_DIR/kmer_counts_to_proportions.py" \
        "$KMERS_OUT" "$PROPS_OUT"

    TOTAL=$((TOTAL + 1))
done

echo "Processed: $TOTAL  Failed: $FAILED"
echo "Job finished: $(date)"

curl -s -d "✅ new4 extraction done (job $JOB_ID)" ntfy.sh/alexwu-hoffman2-job
