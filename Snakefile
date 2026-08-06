# ──────────────────────────────────────────────────────────────────────────────
# Canine Epigenetic Age Clock Pipeline
# Pellegrini Lab UCLA / Hoffman2 SGE
#
# Steps:
#   1. kmer_extraction        — bam_target_cpg_kmers.py        (per sample)
#   2. kmer_proportions       — kmer_counts_to_proportions.py  (per sample)
#   3. combine_props          — combine_kmer_props_streaming.py (once)
#   4. ensemble_locus         — ensemble_multilocus_multimodel.py (per locus)
#   5. ensemble_genome_combine— ensemble_genome_combine.py     (once)
#
# Usage (from project root on Hoffman2):
#   snakemake --profile profiles/hoffman2 --jobs 150
#
# Dry-run to check the DAG first:
#   snakemake --profile profiles/hoffman2 -n
# ──────────────────────────────────────────────────────────────────────────────

configfile: "config.yaml"

import os

# ──────────────────────────────────────────────────────────────────────────────
# SAMPLES — inferred from BAM directory at parse time
# ──────────────────────────────────────────────────────────────────────────────
SAMPLES, = glob_wildcards(os.path.join(config["bam_dir"], "{sample}.bam"))

if not SAMPLES:
    raise ValueError(
        f"No BAM files found in '{config['bam_dir']}'. "
        "Check bam_dir in config.yaml."
    )

# ──────────────────────────────────────────────────────────────────────────────
# LOCI — parsed from sorted_correlations.tsv at pipeline start
#
# Mirrors the selection logic in ensemble_multilocus_multimodel.py so that
# the Snakefile knows which per-locus subdirectories to expect as outputs.
# sorted_correlations.tsv must exist before running snakemake.
# ──────────────────────────────────────────────────────────────────────────────
def _parse_loci(corr_file, top_n, min_dist):
    """Return [(chrom, pos), ...] after applying distance filter."""
    loci = []
    selected_by_chrom = {}
    try:
        with open(corr_file) as fh:
            for line in fh:
                parts = line.strip().split()
                if not parts:
                    continue
                chrom, pos = parts[0].split(":")
                pos = int(pos)
                if any(abs(pos - p) < min_dist
                       for p in selected_by_chrom.get(chrom, [])):
                    continue
                selected_by_chrom.setdefault(chrom, []).append(pos)
                loci.append((chrom, pos))
                if len(loci) >= top_n:
                    break
    except FileNotFoundError:
        raise FileNotFoundError(
            f"sorted_correlations.tsv not found at '{corr_file}'. "
            "This file must exist before running the pipeline."
        )
    return loci


LOCI = _parse_loci(
    config["sorted_correlations"],
    config["top_n_loci"],
    config["min_dist"],
)

# Directory name used by ensemble_multilocus_multimodel.py:
#   locus_label.replace(":", "_")  → e.g. "chr1_12345678"
LOCUS_LABELS = [f"{chrom}_{pos}" for chrom, pos in LOCI]

# 1-based task_id for each locus (mirrors SGE_TASK_ID convention)
LOCUS_TASK_ID = {label: i + 1 for i, label in enumerate(LOCUS_LABELS)}

RUN_DIR = config["run_dir"]


# ──────────────────────────────────────────────────────────────────────────────
# TARGETS
# ──────────────────────────────────────────────────────────────────────────────
rule all:
    input:
        os.path.join(RUN_DIR, "model_comparison.csv"),


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 — K-mer extraction from BAM at target CpG sites
#
# Script : scripts/bam_target_cpg_kmers.py
# Args   : <bam> <sorted_correlations.tsv> <k> <top_n> <output.tsv>
#          [min_offset] [max_offset]
# Output : cpg-kmer-tsv/<sample>_cpg_kmers.tsv
# ──────────────────────────────────────────────────────────────────────────────
rule kmer_extraction:
    input:
        bam  = os.path.join(config["bam_dir"], "{sample}.bam"),
        bai  = os.path.join(config["bam_dir"], "{sample}.bam.bai"),
        corr = config["sorted_correlations"],
    output:
        tsv  = os.path.join(config["kmer_tsv_dir"], "{sample}_cpg_kmers.tsv"),
    log:
        "logs/kmer_extraction/{sample}.log",
    params:
        k          = config["k"],
        top_n      = config["top_n_cpg"],
        min_offset = config["min_offset"],
        max_offset = config["max_offset"],
    threads: config["kmer_extraction"]["slots"]
    resources:
        mem_mb  = config["kmer_extraction"]["mem_mb"],
        runtime = config["kmer_extraction"]["runtime"],
    shell:
        """
        source /u/local/Modules/default/init/bash
        module load conda
        source activate agenet
        mkdir -p $(dirname {output.tsv}) logs/kmer_extraction
        python scripts/bam_target_cpg_kmers.py \
            {input.bam} \
            {input.corr} \
            {params.k} \
            {params.top_n} \
            {output.tsv} \
            {params.min_offset} \
            {params.max_offset} \
        > {log} 2>&1
        """


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 — Normalize kmer counts to proportions
#
# Script : scripts/kmer_counts_to_proportions.py
# Args   : <input.tsv> <output.tsv>
# Output : cpg-kmer-props/<sample>_kmer_props.tsv
# ──────────────────────────────────────────────────────────────────────────────
rule kmer_proportions:
    input:
        tsv   = os.path.join(config["kmer_tsv_dir"], "{sample}_cpg_kmers.tsv"),
    output:
        props = os.path.join(config["kmer_props_dir"], "{sample}_kmer_props.tsv"),
    log:
        "logs/kmer_proportions/{sample}.log",
    threads: config["kmer_proportions"]["slots"]
    resources:
        mem_mb  = config["kmer_proportions"]["mem_mb"],
        runtime = config["kmer_proportions"]["runtime"],
    shell:
        """
        source /u/local/Modules/default/init/bash
        module load conda
        source activate agenet
        mkdir -p $(dirname {output.props}) logs/kmer_proportions
        python scripts/kmer_counts_to_proportions.py \
            {input.tsv} \
            {output.props} \
        > {log} 2>&1
        """


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 — Combine per-sample proportion files (streaming)
#
# Script : scripts/combine_kmer_props_streaming.py
# Args   : --k <k> --runs_dir <props_dir> --age_file <age_file> --out <out>
# Output : methylation/combined_kmer_props.tsv
#
# Note: the streaming script looks for files ending in:
#   k=31  → <sample>_kmer_props.tsv       (directly in --runs_dir)
#   k≠31  → <sample>_kmer_props_k<k>.tsv  (in --runs_dir/k<k>_props/)
# Our kmer_props_dir stores k=31 files as <sample>_kmer_props.tsv, so
# --runs_dir=cpg-kmer-props works for the default k=31 run.
# ──────────────────────────────────────────────────────────────────────────────
rule combine_props:
    input:
        props    = expand(
            os.path.join(config["kmer_props_dir"], "{sample}_kmer_props.tsv"),
            sample=SAMPLES,
        ),
        age_file = config["ordered_age"],
    output:
        combined = config["combined_kmer_props"],
    log:
        "logs/combine_props/combine.log",
    params:
        props_dir = config["kmer_props_dir"],
    threads: config["combine_props"]["slots"]
    resources:
        mem_mb  = config["combine_props"]["mem_mb"],
        runtime = config["combine_props"]["runtime"],
    shell:
        """
        source /u/local/Modules/default/init/bash
        module load conda
        source activate agenet
        mkdir -p $(dirname {output.combined}) logs/combine_props
        python scripts/combine_kmer_props_streaming.py \
            --runs_dir {params.props_dir} \
            --age_file {input.age_file} \
            --out {output.combined} \
        > {log} 2>&1
        """


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 — Hierarchical ensemble: Level 1 + Level 2 (per locus)
#
# Script : multivariate/ensemble_multilocus_multimodel.py
# Args   : --kmer_file --top_n [--use_log] --run_dir --task_id
# Output : {run_dir}/{locus}/offset_summary.csv  (+ predictions_*.csv)
#
# The script must be run from the multivariate/ directory because it uses
# hardcoded relative paths: "../methylation/ordered_age.tsv" and
# "../methylation/sorted_correlations.tsv".
#
# A .done sentinel is created after each task so Snakemake can track
# completion even for loci that produce no ML output (insufficient data).
# ──────────────────────────────────────────────────────────────────────────────
rule ensemble_locus:
    input:
        kmer_file = config["combined_kmer_props"],
        # Declare these so Snakemake rebuilds if they change, even though
        # the script resolves them via hardcoded relative paths.
        age_file  = config["ordered_age"],
        corr      = config["sorted_correlations"],
    output:
        done = os.path.join(RUN_DIR, "{locus}", ".done"),
    log:
        "logs/ensemble_locus/{locus}.log",
    params:
        top_n       = config["top_n_loci"],
        use_log_flag = "--use_log" if config["use_log"] else "",
        run_dir     = RUN_DIR,
        task_id     = lambda wildcards: LOCUS_TASK_ID[wildcards.locus],
        locus_dir   = lambda wildcards: os.path.join(RUN_DIR, wildcards.locus),
    threads: config["ensemble_locus"]["slots"]
    resources:
        mem_mb  = config["ensemble_locus"]["mem_mb"],
        runtime = config["ensemble_locus"]["runtime"],
    shell:
        """
        source /u/local/Modules/default/init/bash
        module load conda
        source activate agenet
        mkdir -p {params.locus_dir} logs/ensemble_locus
        export OMP_NUM_THREADS=2
        export MKL_NUM_THREADS=2
        export OPENBLAS_NUM_THREADS=2
        export PYTHONUNBUFFERED=1
        cd multivariate
        python -u ensemble_multilocus_multimodel.py \
            --kmer_file ../{input.kmer_file} \
            --top_n {params.top_n} \
            {params.use_log_flag} \
            --run_dir ../{params.run_dir} \
            --task_id {params.task_id} \
        > ../{log} 2>&1
        # Verify the script produced at least one real output file (predictions_*.csv
        # or offset_summary.csv). If the locus had no usable data the script exits 0
        # but writes nothing — treat that as a failure so Snakemake doesn't silently
        # skip the locus and let the genome combiner run on incomplete results.
        if ! ls ../{params.locus_dir}/predictions_*.csv ../{params.locus_dir}/offset_summary.csv \
               > /dev/null 2>&1; then
            echo "ERROR: no output files in {params.locus_dir} — locus may have had insufficient data" \
                >> ../{log}
            exit 1
        fi
        touch ../{output.done}
        """


# ──────────────────────────────────────────────────────────────────────────────
# STEP 5 — Genome meta-learner: Level 3
#
# Script : multivariate/ensemble_genome_combine.py
# Args   : --run_dir <run_dir>
# Output : {run_dir}/model_comparison.csv  (+ predictions_genome_*.csv)
#
# Waits for ALL per-locus .done sentinels before running.
# Must also run from multivariate/ for the hardcoded "../methylation/" paths.
# ──────────────────────────────────────────────────────────────────────────────
rule ensemble_genome_combine:
    input:
        done_files = expand(
            os.path.join(RUN_DIR, "{locus}", ".done"),
            locus=LOCUS_LABELS,
        ),
        age_file = config["ordered_age"],
    output:
        comparison = os.path.join(RUN_DIR, "model_comparison.csv"),
    log:
        "logs/ensemble_genome_combine/combine.log",
    params:
        run_dir = RUN_DIR,
    threads: config["ensemble_genome_combine"]["slots"]
    resources:
        mem_mb  = config["ensemble_genome_combine"]["mem_mb"],
        runtime = config["ensemble_genome_combine"]["runtime"],
    shell:
        """
        source /u/local/Modules/default/init/bash
        module load conda
        source activate agenet
        mkdir -p logs/ensemble_genome_combine
        export PYTHONUNBUFFERED=1
        cd multivariate
        python -u ensemble_genome_combine.py \
            --run_dir ../{params.run_dir} \
        > ../{log} 2>&1
        """
