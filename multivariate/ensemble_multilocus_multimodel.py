# -*- coding: utf-8 -*-
"""
Multi-Locus Hierarchical Ensemble Epigenetic Age Clock — Multi-Model
Canine Bisulfite Sequencing — Pellegrini Lab UCLA

Same architecture as ensemble_multilocus.py but tests multiple models
at each level and compares performance. Produces heatmaps per locus.
"""

import os
import re
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
ORDERED_AGE            = "../methylation/ordered_age.tsv"
CORR_FILE              = "../methylation/sorted_correlations.tsv"
SEED                   = 42
MIN_SAMPLES_PER_OFFSET = 30
MIN_DIST               = 500
TOP_N_CPGS             = 10
EPS                    = 1e-8
np.random.seed(SEED)

# ─────────────────────────────────────────────
# MODEL REGISTRY
# Each model gets its own LOGO-CV run at every level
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
    """Fit on log1p(age), predict and back-transform."""
    model.fit(X_train, np.log1p(y_train))
    return np.clip(np.expm1(model.predict(X_test)), 0, None)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def get_dog_id(sample):
    m = re.match(r"^(DT\w+?)(?:_R\d+)?$", sample)
    return m.group(1) if m else sample

def load_ages(path):
    age_map = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                age_map[parts[0]] = float(parts[1])
    return age_map

def load_loci(corr_file, top_n, min_dist):
    loci, last_chrom, last_pos = [], None, -10**9
    with open(corr_file) as f:
        for line in f:
            parts = line.strip().split()
            if not parts: continue
            chrom, pos = parts[0].split(":")
            pos = int(pos)
            r   = float(parts[1])
            if chrom == last_chrom and abs(pos - last_pos) < min_dist:
                continue
            loci.append((chrom, pos, r))
            last_chrom, last_pos = chrom, pos
            if len(loci) >= top_n:
                break
    return loci

def load_kmer_file(path, age_map, loci):
    target_set = {f"{c}:{p}" for c, p, _ in loci}
    chunks = []
    for chunk in pd.read_csv(path, sep="\t", chunksize=500_000):
        chunk["locus"] = chunk["chrom"].astype(str) + ":" + chunk["cpg_pos"].astype(str)
        chunk = chunk[chunk["locus"].isin(target_set)]
        chunk = chunk[chunk["sample"].str.startswith("DT")]
        chunk = chunk[chunk["sample"].isin(age_map)]
        if not chunk.empty:
            chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    print(f"  Retained {len(df):,} rows across {df['sample'].nunique()} samples")
    return df

# ─────────────────────────────────────────────
# LEVEL 1 — per-offset, per-model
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
    """Run LOGO-CV for all models at one offset. Returns dict of OOF preds."""
    groups   = np.array([get_dog_id(s) for s in samples])
    logo     = LeaveOneGroupOut()
    models   = get_models()
    oof_dict = {name: np.full(len(y), np.nan, dtype=np.float32)
                for name in models}

    for train_idx, test_idx in logo.split(X, y, groups=groups):
        for name, model in models.items():
            import sklearn.base
            m = sklearn.base.clone(model)
            oof_dict[name][test_idx] = fit_predict(
                m, X[train_idx], y[train_idx], X[test_idx])

    return oof_dict  # {model_name: oof_predictions array}

# ─────────────────────────────────────────────
# HEATMAP
# ─────────────────────────────────────────────
def plot_heatmap(offset_results, model_name, metric, locus_label, output_dir):
    """
    2D heatmap: rows=strands, cols=offsets, color=MAE or r.
    """
    strands = sorted({r["strand"] for r in offset_results})
    offsets = sorted({r["offset"] for r in offset_results})

    grid = np.full((len(strands), len(offsets)), np.nan)
    for r in offset_results:
        si = strands.index(r["strand"])
        oi = offsets.index(r["offset"])
        grid[si, oi] = r[f"{metric}_{model_name}"]

    fig, ax = plt.subplots(figsize=(max(10, len(offsets)*0.4), 2.5 + len(strands)*0.6))

    cmap  = "RdYlGn_r" if metric == "mae" else "RdYlGn"
    vmin  = np.nanmin(grid)
    vmax  = np.nanmax(grid)
    im    = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xticks(range(len(offsets)))
    ax.set_xticklabels([f"{o:+d}" for o in offsets], fontsize=7, rotation=90)
    ax.set_yticks(range(len(strands)))
    ax.set_yticklabels(strands)
    ax.set_xlabel("Offset")
    ax.set_title(f"{locus_label} — {model_name} — {metric.upper()}")
    plt.colorbar(im, ax=ax)
    plt.tight_layout()

    fname = os.path.join(output_dir,
                         f"heatmap_{metric}_{model_name}.png")
    plt.savefig(fname, dpi=120)
    plt.close()

# ─────────────────────────────────────────────
# LEVEL 2 — locus meta-learner, per model
# ─────────────────────────────────────────────
def run_locus_pipeline(locus_df, prop_col, age_map, locus_label,
                       use_log, locus_output_dir):
    os.makedirs(locus_output_dir, exist_ok=True)
    model_names = list(get_models().keys())

    print(f"\n  {'─'*50}")
    print(f"  Locus: {locus_label}  ({'log' if use_log else 'linear'} props)")
    print(f"  {'─'*50}")

    strands = sorted(locus_df["strand"].unique())
    offsets = sorted(locus_df["offset"].unique())

    offset_results = []
    for strand in strands:
        for offset in offsets:
            grp = locus_df[(locus_df["strand"] == strand) &
                           (locus_df["offset"] == offset)]
            if grp.empty: continue

            X, y, samples = build_offset_features(grp, prop_col, age_map, use_log)
            if X is None: continue

            oof_dict = run_offset_logo_cv_multimodel(X, y, samples)

            row = {"strand": strand, "offset": offset,
                   "samples": samples, "y": y, "n": len(samples)}
            for name, oof in oof_dict.items():
                mae  = mean_absolute_error(y, oof)
                corr = np.corrcoef(y, oof)[0, 1] if len(y) > 2 else np.nan
                row[f"oof_{name}"]  = oof
                row[f"mae_{name}"]  = mae
                row[f"corr_{name}"] = corr
                print(f"    {strand} offset={offset:+3d}  "
                      f"n={len(samples):3d}  "
                      f"{name}: MAE={mae:.3f}  r={corr:.3f}")

            offset_results.append(row)

    if not offset_results:
        print(f"  No offsets passed filter for {locus_label}")
        return None, None, None

    # Heatmaps for each model × metric
    for name in model_names:
        for metric in ("mae", "corr"):
            plot_heatmap(offset_results, name, metric,
                         locus_label, locus_output_dir)

    # Per-model locus meta-learner
    MIN_OFFSET_SAMPLES = 50
    good_offsets = [r for r in offset_results
                    if len(r["samples"]) >= MIN_OFFSET_SAMPLES]
    if not good_offsets:
        good_offsets = offset_results

    sample_sets    = [set(r["samples"]) for r in good_offsets]
    common_samples = sorted(sample_sets[0].intersection(*sample_sets[1:]))

    if len(common_samples) < MIN_SAMPLES_PER_OFFSET:
        print(f"  Too few common samples ({len(common_samples)}) "
              f"for locus meta-learner at {locus_label}")
        return None, None, None

    meta_y      = np.array([age_map[s] for s in common_samples], dtype=np.float32)
    meta_groups = np.array([get_dog_id(s) for s in common_samples])
    logo        = LeaveOneGroupOut()

    locus_oof_by_model = {}
    print(f"\n  Locus meta-learners (n={len(common_samples)}):")

    for name in model_names:
        meta_X = np.column_stack([
            np.array([r[f"oof_{name}"][r["samples"].index(s)]
                      for s in common_samples], dtype=np.float32)
            for r in good_offsets
        ])

        meta_oof = np.full(len(meta_y), np.nan, dtype=np.float32)
        for train_idx, test_idx in logo.split(meta_X, meta_y, groups=meta_groups):
            import sklearn.base
            m = sklearn.base.clone(get_models()[name])
            meta_oof[test_idx] = fit_predict(
                m, meta_X[train_idx], meta_y[train_idx], meta_X[test_idx])

        mae  = mean_absolute_error(meta_y, meta_oof)
        corr = np.corrcoef(meta_y, meta_oof)[0, 1]
        bias = (meta_oof - meta_y).mean()
        print(f"    {name:12s}  MAE={mae:.3f}  r={corr:.3f}  bias={bias:.3f}")
        locus_oof_by_model[name] = (common_samples, meta_oof)

    return common_samples, locus_oof_by_model, offset_results

# ─────────────────────────────────────────────
# LEVEL 3 — genome meta-learner, per model
# ─────────────────────────────────────────────
def run_genome_meta_learner(locus_results, age_map, output_dir):
    model_names = list(get_models().keys())
    all_samples = sorted(age_map.keys())

    # Build per-model genome feature matrices
    # locus_results: list of (locus_label, common_samples, locus_oof_by_model)
    print(f"\n{'='*60}")
    print(f"  GENOME META-LEARNER")
    print(f"{'='*60}")

    genome_results = {}
    for model_name in model_names:
        # Collect loci that have predictions for this model
        valid_loci = [(label, cs, oof_by_model[model_name])
                      for label, cs, oof_by_model in locus_results
                      if oof_by_model is not None and model_name in oof_by_model]

        if len(valid_loci) < 2:
            print(f"  {model_name}: insufficient loci, skipping")
            continue

        # Union of all samples across loci
        all_s = sorted({s for _, cs, _ in valid_loci for s in cs})
        genome_y      = np.array([age_map[s] for s in all_s], dtype=np.float32)
        genome_groups = np.array([get_dog_id(s) for s in all_s])

        # Feature matrix: one column per locus (NaN-fill missing)
        genome_X = np.full((len(all_s), len(valid_loci)), np.nan, dtype=np.float32)
        for j, (_, cs, (_, locus_oof)) in enumerate(valid_loci):
            idx_map = {s: i for i, s in enumerate(cs)}
            for i, s in enumerate(all_s):
                if s in idx_map:
                    genome_X[i, j] = locus_oof[idx_map[s]]

        # Drop samples with any NaN locus prediction
        mask = ~np.isnan(genome_X).any(axis=1)
        genome_X      = genome_X[mask]
        genome_y      = genome_y[mask]
        genome_groups = genome_groups[mask]
        common_s      = [all_s[i] for i in range(len(all_s)) if mask[i]]

        logo     = LeaveOneGroupOut()
        oof_pred = np.full(len(genome_y), np.nan, dtype=np.float32)
        for train_idx, test_idx in logo.split(genome_X, genome_y, groups=genome_groups):
            import sklearn.base
            m = sklearn.base.clone(get_models()[model_name])
            oof_pred[test_idx] = fit_predict(
                m, genome_X[train_idx], genome_y[train_idx], genome_X[test_idx])

        mae  = mean_absolute_error(genome_y, oof_pred)
        corr = np.corrcoef(genome_y, oof_pred)[0, 1]
        bias = (oof_pred - genome_y).mean()
        print(f"  {model_name:12s}  MAE={mae:.3f}  r={corr:.3f}  "
              f"bias={bias:.3f}  n={len(genome_y)}")
        genome_results[model_name] = {
            "mae": mae, "corr": corr, "bias": bias,
            "n": len(genome_y), "samples": common_s,
            "true": genome_y, "pred": oof_pred
        }

        # Save predictions
        pd.DataFrame({
            "sample": common_s,
            "true_age": genome_y,
            "pred_age": oof_pred
        }).to_csv(os.path.join(output_dir,
                  f"predictions_genome_{model_name}.csv"), index=False)

    # Summary table
    print(f"\n{'='*60}")
    print(f"  FINAL SUMMARY — all models")
    print(f"{'='*60}")
    rows = []
    for name, res in genome_results.items():
        print(f"  {name:12s}  MAE={res['mae']:.3f}  "
              f"r={res['corr']:.3f}  n={res['n']}")
        rows.append({"model": name, "MAE": res["mae"],
                     "r": res["corr"], "bias": res["bias"], "n": res["n"]})

    pd.DataFrame(rows).to_csv(
        os.path.join(output_dir, "model_comparison.csv"), index=False)
    return genome_results

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kmer_file",  default="../methylation/combined_kmer_props.tsv")
    parser.add_argument("--top_n",      type=int, default=TOP_N_CPGS)
    parser.add_argument("--use_log",    action="store_true")
    args = parser.parse_args()

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    import subprocess
    job_id = os.environ.get("JOB_ID", "local")
    run_dir = f"runs/ensemble_multimodel_{timestamp}_job{job_id}"
    os.makedirs(run_dir, exist_ok=True)

    print("=== Multi-Model Hierarchical Ensemble Clock ===")
    print(f"  Kmer file : {args.kmer_file}")
    print(f"  Top N loci: {args.top_n}")
    print(f"  Output dir: {run_dir}")

    age_map = load_ages(ORDERED_AGE)
    print(f"\nLoaded {len(age_map)} samples  "
          f"(age range: {min(age_map.values()):.2f} to {max(age_map.values()):.1f} yrs)")

    loci = load_loci(CORR_FILE, args.top_n, MIN_DIST)
    print(f"\nSelected {len(loci)} loci:")
    for c, p, r in loci:
        print(f"  {c}:{p:<12d}  r={r:.4f}")

    prop_col = "proportion"
    print(f"\nReading {args.kmer_file} ...")
    df = load_kmer_file(args.kmer_file, age_map, loci)

    locus_results = []
    for chrom, pos, r_val in loci:
        locus_label  = f"{chrom}:{pos}"
        locus_df     = df[df["locus"] == locus_label].copy()
        locus_out    = os.path.join(run_dir, locus_label.replace(":", "_"))

        if locus_df.empty:
            print(f"\n  No data for {locus_label}, skipping.")
            continue

        common_samples, locus_oof_by_model, offset_results = run_locus_pipeline(
            locus_df, prop_col, age_map, locus_label, args.use_log, locus_out)

        if common_samples is None:
            continue

        locus_results.append((locus_label, common_samples, locus_oof_by_model))

    genome_results = run_genome_meta_learner(locus_results, age_map, run_dir)

    print(f"\nOutputs saved to: {run_dir}/")
    print("  model_comparison.csv")
    print("  predictions_genome_<model>.csv")
    print("  <locus>/ — heatmaps and offset summaries per locus")

if __name__ == "__main__":
    main()
