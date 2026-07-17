# Canine Epigenetic Age Clock — Pellegrini Lab UCLA

Predicts dog age from buccal swab WGBS using k-mer methylation haplotypes and a three-level hierarchical ensemble.

## Requirements
- Hoffman2 HPC, SGE scheduler
- conda environment: `agenet` (Python 3.10, pysam, scikit-learn, numpy, pandas, scipy, matplotlib)
- bsbolt at `~/.local/bin/bsbolt` (Python 3.9, separate from agenet)

## Inputs
- `bam-files/*.bam` + `.bai` — Bismark-aligned BAM files
- `cgmap/*.CGmap` — per-site methylation summaries
- `methylation/ordered_age.tsv` — sample ID and age (tab-separated, no header)

## Pipeline

All steps run from the project root directory.

### Step 1 — K-mer extraction
Extracts k-mers at target CpG positions, offsets −15 to +15, both strands.
```bash
mkdir -p cpg-kmer-tsv logs
for BAM in bam-files/*.bam; do
    qsub scripts/run_cpg_kmers.sh $BAM
done
```
Output: `cpg-kmer-tsv/<sample>_cpg_kmers.tsv`

### Step 2 — Normalize to proportions
```bash
mkdir -p cpg-kmer-props
for TSV in cpg-kmer-tsv/*.tsv; do
    qsub scripts/run_proportions.sh $TSV
done
```
Output: `cpg-kmer-props/<sample>_kmer_props.tsv`

### Step 3 — Aggregate CGmap matrix
```bash
qsub scripts/run_aggregate.sh
```
Output: `methylation/methylation_matrix.tsv`

### Step 4 — Spearman CpG-age correlations
```bash
qsub scripts/run_correlations.sh
```
Output: `methylation/sorted_correlations.tsv`

Note: if `sorted_correlations.tsv` already exists, Steps 3–4 can be skipped.

### Step 5 — Combine proportion files
Use `combine_kmer_props_streaming.py` (not `combine_kmer_props.py` — that version loads everything into memory and will be killed on large cohorts).
```bash
qsub scripts/run_combine.sh
```
Output: `methylation/combined_kmer_props.tsv`

Verify columns: `head -1 methylation/combined_kmer_props.tsv`
Should be: `sample chrom cpg_pos kmer_start strand offset kmer count proportion`

### Step 6 — Hierarchical ensemble
10-task SGE array job, one task per locus.
```bash
cd multivariate/
mkdir -p logs runs
qsub run_ensemble_multimodel.sh
```

### Step 7 — Genome meta-learner
```bash
cd multivariate/
source activate agenet
python ensemble_genome_combine.py --run_dir runs/ensemble_multimodel_<timestamp>/
```

### k=2 control
Repeat Steps 1–2 using `run_cpg_kmers_k2.sh` and `run_proportions_k2.sh`, combine with `run_combine_k2.sh`, then:
```bash
qsub run_ensemble_multimodel_k2.sh
python ensemble_genome_combine_k2.py --run_dir runs/ensemble_multimodel_<timestamp>/
```

## Results

### k=31 — 8 loci, n=162

| Model | MAE | MdAE | r |
|-------|-----|------|---|
| GBM | 1.078 | 0.529 | 0.935 |
| RF | 1.242 | 0.586 | 0.921 |
| Ridge | 5.406 | 2.002 | 0.497 |
| Lasso | 5.663 | 1.885 | 0.517 |
| ElasticNet | 6.534 | 1.961 | 0.500 |

### k=2 control — 10 loci, n=162

| Model | MAE | MdAE | r |
|-------|-----|------|---|
| GBM | 0.982 | 0.429 | 0.948 |
| RF | 1.044 | 0.553 | 0.949 |
| Ridge | 4.942 | 1.776 | 0.518 |
| Lasso | 3.790 | 1.453 | 0.623 |
| ElasticNet | 4.265 | 1.709 | 0.563 |

Thesis values (k=31 GBM): MAE=1.005, MdAE=0.419, r=0.946. Minor differences due to recomputed Spearman correlations producing slightly different locus rankings.
