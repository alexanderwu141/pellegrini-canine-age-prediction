# -*- coding: utf-8 -*-
"""
Multi-Locus Hierarchical Ensemble Epigenetic Age Clock — Multi-Model
Canine Bisulfite Sequencing — Pellegrini Lab UCLA

Architecture: 3-level hierarchical ensemble with 5 model families.
This script handles ONE locus per SGE array task (Level 1 + Level 2).
After all tasks complete, run ensemble_genome_combine.py for Level 3.

Fixes:
  - load_loci tracks ALL selected positions per chrom (correct 500bp filter)
  - MIN_OFFSET_SAMPLES=50 prevents bad strand collapsing intersection
  - PYTHONUNBUFFERED output via flush=True
  - Array job: one task per locus
"""

import os
import re
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn.base
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
ORDERED_AGE            = "../methylation/ordered_age.tsv"
CORR_FILE              = "../methylation/sorted_correlations_rubbi.tsv"
SEED                   = 42
MIN_SAMPLES_PER_OFFSET = 30
MIN_OFFSET_SAMPLES     = 50    # per-offset minimum for intersection
MIN_STRAND_MEDIAN      = 100   # drop strand if median n < this (handles chr21 F-strand)
MIN_DIST               = 500
TOP_N_CPGS             = 10
EPS                    = 1e-8
np.random.seed(SEED)

# ─────────────────────────────────────────────
# MODEL REGISTRY
# ─────────────────────────────────────────────
def get_models():
    return {
        "RF": RandomForestRegressor(
            n_estimators=200, max_features="sqrt",
            min_samples_leaf=3, n_jobs=-1, random_state=SEED),
        "GBM": GradientBoostingRegressor(
            n_estimators=200, max_depth=3,
            learning_rate=0.05, random_state=SEED),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01, max_iter=5000),
        "ElasticNet": ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000),
    }

def fit_predict(model, X_train, y_train, X_test):
    model.fit(X_train, np.log1p(y_train))
    return np.clip(np.expm1(model.predict(X_test)), 0, None)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def get_dog_id(sample):
    m = re.match(r"^(DT\w+?)(?:_R\d+)?$", sample)
    return m.group(1) if m else sample

def load_ages(path):
    df = pd.read_csv(path, sep="\t", header=None, names=["sample", "age"])
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df.dropna()
    age_map = dict(zip(df["sample"], df["age"]))
    vals = list(age_map.values())
    print(f"Loaded {len(age_map)} samples  "
          f"(age range: {min(vals):.2f} to {max(vals):.1f} yrs)",
          flush=True)
    return age_map

def load_loci(corr_file, top_n, min_dist):
    """
    Select top N loci by Spearman r.
    Distance checked against ALL previously selected sites on same chrom.
    """
    loci = []
    selected_by_chrom = {}

    with open(corr_file) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            chrom, pos = parts[0].split(":")
            pos = int(pos)
            r   = float(parts[1])

            too_close = any(
                abs(pos - prev) < min_dist
                for prev in selected_by_chrom.get(chrom, [])
            )
            if too_close:
                continue

            if chrom not in selected_by_chrom:
                selected_by_chrom[chrom] = []
            selected_by_chrom[chrom].append(pos)
            loci.append((chrom, pos, r))

            if len(loci) >= top_n:
                break

    return loci

def load_kmer_for_locus(path, age_map, chrom, pos):
    """Load kmer data for a single locus only."""
    target = f"{chrom}:{pos}"
    chunks = []
    for chunk in pd.read_csv(path, sep="\t", chunksize=500_000):
        chunk["locus"] = (chunk["chrom"].astype(str) + ":"
                          + chunk["cpg_pos"].astype(str))
        chunk = chunk[chunk["locus"] == target]
        chunk = chunk[chunk["sample"].str.startswith("DT")]
        chunk = chunk[chunk["sample"].isin(age_map)]
        if not chunk.empty:
            chunks.append(chunk)
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)

# ─────────────────────────────────────────────
# LEVEL 1 — per-offset features
# ─────────────────────────────────────────────
def build_offset_features(grp_df, prop_col, age_map, use_log):
    pivot = grp_df.pivot_table(
        index="sample", columns="kmer",
        values=prop_col, aggfunc="mean", fill_value=0.0)
    pivot = pivot[pivot.index.isin(age_map)]
    if len(pivot) < MIN_SAMPLES_PER_OFFSET:
        return None, None, None

    raw_vals = pivot.values
    row_sums = raw_vals.sum(axis=1, keepdims=True) + EPS
    p        = raw_vals / row_sums
    entropy  = -np.sum(p * np.log2(p + EPS), axis=1, keepdims=True)

    prop_matrix = np.log(raw_vals + EPS) if use_log else raw_vals
    X       = np.hstack([prop_matrix, entropy]).astype(np.float32)
    samples = list(pivot.index)
    y       = np.array([age_map[s] for s in samples], dtype=np.float32)
    return X, y, samples

def run_offset_logo_cv_multimodel(X, y, samples):
    groups   = np.array([get_dog_id(s) for s in samples])
    logo     = LeaveOneGroupOut()
    models   = get_models()
    oof_dict = {name: np.full(len(y), np.nan, dtype=np.float32)
                for name in models}

    for train_idx, test_idx in logo.split(X, y, groups=groups):
        for name, model in models.items():
            m = sklearn.base.clone(model)
            oof_dict[name][test_idx] = fit_predict(
                m, X[train_idx], y[train_idx], X[test_idx])

    return oof_dict

# ─────────────────────────────────────────────
# HEATMAP
# ─────────────────────────────────────────────
def plot_heatmap(offset_results, model_name, metric, locus_label, output_dir):
    strands = sorted({r["strand"] for r in offset_results})
    offsets = sorted({r["offset"] for r in offset_results})

    grid = np.full((len(strands), len(offsets)), np.nan)
    for r in offset_results:
        si = strands.index(r["strand"])
        oi = offsets.index(r["offset"])
        val = r.get(f"{metric}_{model_name}")
        if val is not None:
            grid[si, oi] = val

    fig, ax = plt.subplots(figsize=(max(10, len(offsets) * 0.4),
                                    2.5 + len(strands) * 0.8))
    cmap = "RdYlGn_r" if metric == "mae" else "RdYlGn"
    vmin = np.nanmin(grid) if not np.all(np.isnan(grid)) else 0
    vmax = np.nanmax(grid) if not np.all(np.isnan(grid)) else 1
    im   = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xticks(range(len(offsets)))
    ax.set_xticklabels([f"{o:+d}" for o in offsets], fontsize=7, rotation=90)
    ax.set_yticks(range(len(strands)))
    ax.set_yticklabels(strands)
    ax.set_xlabel("Offset")
    ax.set_title(f"{locus_label} — {model_name} — {metric.upper()}")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir,
                f"heatmap_{metric}_{model_name}.png"), dpi=120)
    plt.close()

# ─────────────────────────────────────────────
# LEVEL 1 + 2 — one locus
# ─────────────────────────────────────────────
def run_locus_pipeline(locus_df, prop_col, age_map, locus_label,
                       use_log, locus_output_dir):
    os.makedirs(locus_output_dir, exist_ok=True)
    model_names = list(get_models().keys())

    print(f"\n  {'─'*50}")
    print(f"  Locus: {locus_label}  ({'log' if use_log else 'linear'} props)")
    print(f"  {'─'*50}", flush=True)

    strands = sorted(locus_df["strand"].unique())
    offsets = sorted(locus_df["offset"].unique())

    offset_results = []
    for strand in strands:
        for offset in offsets:
            grp = locus_df[(locus_df["strand"] == strand) &
                           (locus_df["offset"] == offset)]
            if grp.empty:
                continue

            X, y, samples = build_offset_features(
                grp, prop_col, age_map, use_log)
            if X is None:
                continue

            oof_dict = run_offset_logo_cv_multimodel(X, y, samples)

            row = {"strand": strand, "offset": offset,
                   "samples": samples, "y": y, "n": len(samples)}
            for name, oof in oof_dict.items():
                mae  = mean_absolute_error(y, oof)
                corr = np.corrcoef(y, oof)[0, 1] if len(y) > 2 else np.nan
                row[f"oof_{name}"]  = oof
                row[f"mae_{name}"]  = mae
                row[f"corr_{name}"] = corr
                print(f"    {strand} offset={offset:+3d}  n={len(samples):3d}  "
                      f"{name}: MAE={mae:.3f}  r={corr:.3f}", flush=True)

            offset_results.append(row)

    if not offset_results:
        print(f"  No offsets passed filter for {locus_label}", flush=True)
        return False

    # Save offset summary
    summary_rows = []
    for r in offset_results:
        base = {"locus": locus_label, "strand": r["strand"],
                "offset": r["offset"], "n": r["n"]}
        for name in model_names:
            base[f"mae_{name}"]  = r.get(f"mae_{name}")
            base[f"corr_{name}"] = r.get(f"corr_{name}")
        summary_rows.append(base)
    pd.DataFrame(summary_rows).to_csv(
        os.path.join(locus_output_dir, "offset_summary.csv"), index=False)

    # Heatmaps
    for name in model_names:
        for metric in ("mae", "corr"):
            plot_heatmap(offset_results, name, metric,
                         locus_label, locus_output_dir)

    # Two-stage filter before computing sample intersection
    # Stage 1: per-offset coverage filter
    good_offsets = [r for r in offset_results
                    if len(r["samples"]) >= MIN_OFFSET_SAMPLES]
    if not good_offsets:
        good_offsets = offset_results

    # Stage 2: per-strand median filter
    # Drops entire strands where median n is systematically low
    # (e.g. chr21 F-strand has ~40 samples vs R-strand ~163)
    strands_present = set(r["strand"] for r in good_offsets)
    strand_medians = {}
    for s in strands_present:
        ns = [len(r["samples"]) for r in good_offsets if r["strand"] == s]
        strand_medians[s] = float(np.median(ns))

    good_strands = {s for s, med in strand_medians.items()
                    if med >= MIN_STRAND_MEDIAN}
    if not good_strands:
        good_strands = {max(strand_medians, key=strand_medians.get)}

    for s in strands_present - good_strands:
        print(f"    Dropping strand {s} at {locus_label} "
              f"(median n={strand_medians[s]:.0f} < {MIN_STRAND_MEDIAN})",
              flush=True)

    good_offsets = [r for r in good_offsets if r["strand"] in good_strands]

    sample_sets    = [set(r["samples"]) for r in good_offsets]
    common_samples = sorted(sample_sets[0].intersection(*sample_sets[1:]))

    if len(common_samples) < MIN_SAMPLES_PER_OFFSET:
        print(f"  Too few common samples ({len(common_samples)}) "
              f"for locus meta-learner at {locus_label}", flush=True)
        return False

    meta_y      = np.array([age_map[s] for s in common_samples],
                            dtype=np.float32)
    meta_groups = np.array([get_dog_id(s) for s in common_samples])
    logo        = LeaveOneGroupOut()

    print(f"\n  Locus meta-learners (n={len(common_samples)}):", flush=True)

    for name in model_names:
        meta_X = np.column_stack([
            np.array([r[f"oof_{name}"][r["samples"].index(s)]
                      for s in common_samples], dtype=np.float32)
            for r in good_offsets
        ])

        meta_oof = np.full(len(meta_y), np.nan, dtype=np.float32)
        for train_idx, test_idx in logo.split(meta_X, meta_y,
                                               groups=meta_groups):
            m = sklearn.base.clone(get_models()[name])
            meta_oof[test_idx] = fit_predict(
                m, meta_X[train_idx], meta_y[train_idx],
                meta_X[test_idx])

        meta_oof = np.clip(meta_oof, 0, 25).astype(np.float32)
        mae  = mean_absolute_error(meta_y, meta_oof)
        mdae = float(np.median(np.abs(meta_oof - meta_y)))
        corr = np.corrcoef(meta_y, meta_oof)[0, 1]
        bias = (meta_oof - meta_y).mean()
        print(f"    {name:12s}  MAE={mae:.3f}  MdAE={mdae:.3f}  "
              f"r={corr:.3f}  bias={bias:.3f}", flush=True)

        # Save per-locus predictions for genome combiner
        pd.DataFrame({
            "sample":    common_samples,
            "true_age":  meta_y,
            "pred_age":  meta_oof,
            "error":     meta_oof - meta_y,
            "abs_error": np.abs(meta_oof - meta_y),
            "locus":     locus_label,
            "model":     name,
            "mae":       mae,
            "mdae":      mdae,
            "corr":      corr,
            "bias":      bias,
            "n":         len(common_samples)
        }).to_csv(os.path.join(locus_output_dir,
                               f"predictions_{name}.csv"), index=False)

    print(f"\n  Done: {locus_label}", flush=True)
    return True

# ─────────────────────────────────────────────
# MAIN — one locus per SGE task
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kmer_file",
                        default="../methylation/combined_kmer_props.tsv")
    parser.add_argument("--top_n",    type=int, default=TOP_N_CPGS)
    parser.add_argument("--use_log",  action="store_true")
    parser.add_argument("--run_dir",  default=None,
                        help="Shared run directory (all tasks write here)")
    parser.add_argument("--task_id",  type=int, default=None,
                        help="1-based locus index (SGE_TASK_ID). "
                             "If None, runs all loci sequentially.")
    args = parser.parse_args()

    # Determine run directory — shared across all array tasks
    if args.run_dir:
        run_dir = args.run_dir
    else:
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        job_id    = os.environ.get("JOB_ID", "local")
        run_dir   = f"runs/ensemble_multimodel_{timestamp}_job{job_id}"
    os.makedirs(run_dir, exist_ok=True)

    # Task ID from SGE or argument
    task_id = args.task_id
    if task_id is None:
        task_id = int(os.environ.get("SGE_TASK_ID", 0))

    age_map = load_ages(ORDERED_AGE)

    loci = load_loci(CORR_FILE, args.top_n, MIN_DIST)

    # Save selected loci on task 1 only
    if task_id <= 1:
        loci_df = pd.DataFrame([
            {"chrom": c, "pos": p, "correlation": r}
            for c, p, r in loci])
        loci_df.to_csv(os.path.join(run_dir, "selected_loci.csv"),
                       index=False)
        print(f"\nSelected {len(loci)} loci (min distance {MIN_DIST} bp):")
        for c, p, r in loci:
            print(f"  {c}:{p:<12d}  r={r:.4f}")
        print(flush=True)

    # Determine which locus this task handles
    if task_id > 0:
        # SGE array mode: task_id is 1-based index into loci list
        if task_id > len(loci):
            print(f"Task {task_id} > n_loci {len(loci)}, nothing to do.")
            return
        loci_to_run = [loci[task_id - 1]]
        print(f"\n=== Task {task_id}/{len(loci)}: "
              f"{loci_to_run[0][0]}:{loci_to_run[0][1]} ===", flush=True)
    else:
        # Sequential mode: run all
        loci_to_run = loci

    prop_col = "proportion"
    for chrom, pos, r_val in loci_to_run:
        locus_label = f"{chrom}:{pos}"
        print(f"\nLoading kmer data for {locus_label} ...", flush=True)
        locus_df = load_kmer_for_locus(
            args.kmer_file, age_map, chrom, pos)

        if locus_df.empty:
            print(f"  No data for {locus_label}, skipping.", flush=True)
            continue

        print(f"  {len(locus_df):,} rows, "
              f"{locus_df['sample'].nunique()} samples", flush=True)

        locus_out = os.path.join(run_dir,
                                 locus_label.replace(":", "_"))
        run_locus_pipeline(locus_df, prop_col, age_map, locus_label,
                           args.use_log, locus_out)

    print(f"\nTask {task_id} complete.", flush=True)


if __name__ == "__main__":
    main()

