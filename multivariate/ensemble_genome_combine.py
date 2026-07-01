# -*- coding: utf-8 -*-
"""
ensemble_genome_combine.py — Level 3 genome meta-learner
Canine Bisulfite Sequencing — Pellegrini Lab UCLA

Run this AFTER all array tasks of ensemble_multilocus_multimodel.py finish.
Reads per-locus predictions_{model}.csv files and runs the genome meta-learner.

Usage:
  python ensemble_genome_combine.py --run_dir runs/ensemble_multimodel_XXXX/
"""

import os
import re
import argparse
import warnings
import numpy as np
import pandas as pd
import sklearn.base
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error
warnings.filterwarnings("ignore")

ORDERED_AGE        = "../methylation/ordered_age.tsv"
SEED               = 42
MIN_LOCUS_COVERAGE = 150   # loci with fewer samples excluded from genome meta-learner
np.random.seed(SEED)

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

def get_dog_id(sample):
    m = re.match(r"^(DT\w+?)(?:_R\d+)?$", sample)
    return m.group(1) if m else sample

def load_ages(path):
    df = pd.read_csv(path, sep="\t", header=None, names=["sample", "age"])
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    return dict(zip(df.dropna()["sample"], df.dropna()["age"]))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True,
                        help="Run directory containing per-locus subfolders")
    args = parser.parse_args()

    run_dir  = args.run_dir
    age_map  = load_ages(ORDERED_AGE)
    model_names = list(get_models().keys())

    print(f"=== Genome Meta-Learner ===")
    print(f"Run dir: {run_dir}", flush=True)

    # Discover locus subfolders
    locus_dirs = sorted([
        d for d in os.listdir(run_dir)
        if os.path.isdir(os.path.join(run_dir, d))
        and re.match(r"chr\d+_\d+", d)
    ])
    print(f"Found {len(locus_dirs)} locus folders: {locus_dirs}", flush=True)

    # Load per-locus predictions for each model
    locus_preds = {}  # model -> {locus -> (samples, pred_age)}
    for model_name in model_names:
        locus_preds[model_name] = {}
        for locus_dir in locus_dirs:
            pred_path = os.path.join(run_dir, locus_dir,
                                     f"predictions_{model_name}.csv")
            if not os.path.exists(pred_path):
                print(f"  Missing: {locus_dir}/predictions_{model_name}.csv",
                      flush=True)
                continue
            df = pd.read_csv(pred_path)
            locus_label = df["locus"].iloc[0] if "locus" in df.columns \
                          else locus_dir.replace("_", ":", 1)
            locus_preds[model_name][locus_label] = {
                "samples":  list(df["sample"]),
                "pred_age": df["pred_age"].values.astype(np.float32),
                "true_age": df["true_age"].values.astype(np.float32),
            }
            print(f"  Loaded {locus_dir}/{model_name}: "
                  f"{len(df)} samples", flush=True)

    print(f"\n{'='*60}")
    print(f"  GENOME META-LEARNER RESULTS")
    print(f"{'='*60}", flush=True)

    summary_rows = []
    for model_name in model_names:
        loci_data = locus_preds[model_name]
        if len(loci_data) < 2:
            print(f"  {model_name}: only {len(loci_data)} loci, skipping",
                  flush=True)
            summary_rows.append({"model": model_name, "MAE": None,
                                  "r": None, "bias": None, "n": 0,
                                  "n_loci": len(loci_data),
                                  "status": "insufficient_loci"})
            continue

        # Filter to high-coverage loci only
        locus_labels_all = list(loci_data.keys())
        locus_labels = [
            label for label in locus_labels_all
            if len(loci_data[label]["samples"]) >= MIN_LOCUS_COVERAGE
        ]
        excluded = [l for l in locus_labels_all if l not in locus_labels]
        if excluded:
            for ex in excluded:
                n_ex = len(loci_data[ex]["samples"])
                print(f"  Excluding {ex}: n={n_ex} < {MIN_LOCUS_COVERAGE}",
                      flush=True)
        if len(locus_labels) < 2:
            print(f"  {model_name}: fewer than 2 high-coverage loci, skipping",
                  flush=True)
            summary_rows.append({"model": model_name, "MAE": None,
                                  "MdAE": None, "r": None, "bias": None,
                                  "n": 0, "n_loci": len(locus_labels),
                                  "status": "insufficient_coverage"})
            continue

        all_s = sorted({s for label in locus_labels
                        for s in loci_data[label]["samples"]})
        genome_y      = np.array([age_map[s] for s in all_s
                                  if s in age_map], dtype=np.float32)
        all_s         = [s for s in all_s if s in age_map]
        genome_groups = np.array([get_dog_id(s) for s in all_s])

        # Build genome feature matrix
        genome_X = np.full((len(all_s), len(locus_labels)), np.nan,
                            dtype=np.float32)
        for j, label in enumerate(locus_labels):
            d       = loci_data[label]
            idx_map = {s: i for i, s in enumerate(d["samples"])}
            for i, s in enumerate(all_s):
                if s in idx_map:
                    genome_X[i, j] = d["pred_age"][idx_map[s]]

        print(f"  {model_name}: {len(locus_labels)} loci after coverage "
              f"filter (excluded: {excluded})", flush=True)

        # Drop samples missing any locus
        mask          = ~np.isnan(genome_X).any(axis=1)
        genome_X      = genome_X[mask]
        genome_y      = genome_y[mask]
        genome_groups = genome_groups[mask]
        common_s      = [all_s[i] for i in range(len(all_s)) if mask[i]]

        print(f"\n  {model_name}: {genome_X.shape[1]} loci, "
              f"{len(common_s)} samples", flush=True)

        logo            = LeaveOneGroupOut()
        oof_pred        = np.full(len(genome_y), np.nan, dtype=np.float32)
        all_importances = []

        try:
            for train_idx, test_idx in logo.split(genome_X, genome_y,
                                                   groups=genome_groups):
                m = sklearn.base.clone(get_models()[model_name])
                m.fit(genome_X[train_idx], np.log1p(genome_y[train_idx]))
                raw = m.predict(genome_X[test_idx])
                # clip to safe range before exp transform
                raw = np.clip(raw, -10, 10)
                oof_pred[test_idx] = np.clip(np.expm1(raw), 0, 100)
                if hasattr(m, "feature_importances_"):
                    all_importances.append(m.feature_importances_)
        except Exception as e:
            print(f"  {model_name} FAILED: {e}", flush=True)
            summary_rows.append({"model": model_name, "MAE": None,
                                  "MdAE": None, "r": None, "bias": None,
                                  "n": len(genome_y),
                                  "n_loci": len(locus_labels),
                                  "status": f"error: {e}"})
            continue

        # Check for remaining NaN/inf
        valid = np.isfinite(oof_pred)
        if not valid.all():
            n_bad = (~valid).sum()
            print(f"  WARNING: {n_bad} non-finite predictions, "
                  f"replacing with mean", flush=True)
            oof_pred[~valid] = genome_y.mean()

        mae  = mean_absolute_error(genome_y, oof_pred)
        mdae = float(np.median(np.abs(oof_pred - genome_y)))
        corr = np.corrcoef(genome_y, oof_pred)[0, 1]
        bias = (oof_pred - genome_y).mean()
        print(f"  {model_name:12s}  MAE={mae:.3f}  MdAE={mdae:.3f}  "
              f"r={corr:.3f}  bias={bias:.3f}  n={len(genome_y)}",
              flush=True)

        # Locus importances
        if all_importances:
            mean_imp = np.mean(all_importances, axis=0)
            imp_df = pd.DataFrame({
                "locus":      locus_labels,
                "importance": mean_imp
            }).sort_values("importance", ascending=False)
            print(f"  Locus importances:")
            for _, row in imp_df.iterrows():
                print(f"    {row['locus']:<28} {row['importance']:.4f}",
                      flush=True)
            imp_df.to_csv(os.path.join(run_dir,
                f"locus_importances_{model_name}.csv"), index=False)

        # Save predictions
        pd.DataFrame({
            "sample":    common_s,
            "true_age":  genome_y,
            "pred_age":  oof_pred,
            "error":     oof_pred - genome_y,
            "abs_error": np.abs(oof_pred - genome_y)
        }).to_csv(os.path.join(run_dir,
                  f"predictions_genome_{model_name}.csv"), index=False)
        print(f"  Saved predictions_genome_{model_name}.csv "
              f"({len(common_s)} samples)", flush=True)

        summary_rows.append({
            "model": model_name, "MAE": mae, "MdAE": mdae,
            "r": corr, "bias": bias, "n": len(genome_y),
            "n_loci": len(locus_labels), "status": "ok"
        })

    # Final summary table
    # Always write model_comparison.csv, even with partial results
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows).sort_values(
            "MAE", na_position="last")
        summary_df.to_csv(os.path.join(run_dir, "model_comparison.csv"),
                          index=False)
        print(f"\n{'='*60}")
        print(f"  FINAL SUMMARY")
        print(f"{'='*60}")
        print(summary_df.to_string(index=False), flush=True)

    print(f"\nDone. Results in: {run_dir}/", flush=True)

if __name__ == "__main__":
    main()

