"""
Epigenetic Age Prediction — Canine Bisulfite Sequencing
PI-specified design (updated):
  Features    : raw k-mer proportions at each CpG site — one feature per
                unique k-mer sequence. Let the model decide which k-mers
                are informative rather than pre-summarizing into entropy/frequency.
  Model       : Lasso regression with cross-validated alpha (LassoCV)
                L1 penalty zeroes out uninformative k-mers automatically.
                Also runs ElasticNetCV for comparison.
  Evaluation  : Leave-One-Dog-Out CV (all replicates of a dog left out together)
  Extras      : per-site heatmaps, feature coefficient analysis

Input files (edit paths in CONFIG):
  combined_kmer_props_k11.tsv  : sample chrom cpg_pos kmer_start kmer count proportion
  sorted_correlations.tsv      : chr21:49133870  0.875878  (no header, pre-sorted)
  ordered_age.tsv              : sample_id  age  (tab-separated, no header)
  cgmap_dir                    : folder containing per-sample *.CGmap files
"""

import os
import re
import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, ElasticNetCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import mean_absolute_error
from scipy.stats import entropy as scipy_entropy
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CORR_FILE       = "../methylation/sorted_correlations.tsv"
ORDERED_AGE     = "../methylation/ordered_age.tsv"
CGMAP_DIR       = "../cgmap"

TOP_N_CPGS      = 10       # used when not in focused mode
MIN_DIST        = 500      # min bp between selected CpG sites

# Focused single-site mode
# Set FOCUS_SITE to a specific locus to override the top-N selection
# This is used when your PI wants to analyze one CpG-dense site in depth
FOCUS_SITE      = None     # e.g. ("chr25", 26871191) or None for top-N mode
SEED            = 42

# Coverage filters
MIN_ROWS_TOTAL    = 20     # minimum total kmer rows per sample
MIN_ROWS_PER_SITE = 5      # minimum rows at each individual CpG site

# Lasso / ElasticNet
CV_FOLDS        = 5        # inner CV folds for alpha selection
ALPHAS          = np.logspace(-4, 2, 50)   # alpha search range

# Variance filter — drop features with variance below this threshold
# Reduces feature count dramatically before fitting (speeds up Lasso ~5-10x)
VAR_THRESHOLD   = 0.001

# These are set dynamically in main() via argparse
KMER_FILE       = None
OUTPUT_DIR      = None

np.random.seed(SEED)


# ─────────────────────────────────────────────
# UTILITY
# ─────────────────────────────────────────────
def get_dog_id(sample_id):
    return re.sub(r'R\d+$', '', sample_id)


# ─────────────────────────────────────────────
# 1. LOAD AGES
# ─────────────────────────────────────────────
def load_ages(path):
    df = pd.read_csv(path, sep="\t", header=None, names=["sample", "age"])
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df.dropna()
    age_map = dict(zip(df["sample"], df["age"]))
    vals = list(age_map.values())
    print(f"Loaded {len(age_map)} samples  "
          f"(age range: {min(vals):.2f} to {max(vals):.1f} yrs)")
    return age_map


# ─────────────────────────────────────────────
# 2. SELECT TOP CpG SITES (distance-filtered)
# ─────────────────────────────────────────────
def load_top_cpgs(path, top_n=TOP_N_CPGS, min_dist=MIN_DIST):
    df = pd.read_csv(path, sep=r"\s+", header=None,
                     names=["coord", "correlation"])
    split       = df["coord"].str.rsplit(":", n=1, expand=True)
    df["chrom"] = split[0]
    df["pos"]   = split[1].astype(int)

    # Focused single-site mode
    if FOCUS_SITE is not None:
        focus_chrom, focus_pos = FOCUS_SITE
        row = df[(df["chrom"] == focus_chrom) & (df["pos"] == focus_pos)]
        if len(row) == 0:
            # Site not in correlations file — create a dummy entry
            selected_df = pd.DataFrame([{
                "coord":       f"{focus_chrom}:{focus_pos}",
                "correlation": 0.0,
                "chrom":       focus_chrom,
                "pos":         focus_pos
            }])
        else:
            selected_df = row.reset_index(drop=True)
        print(f"\nFocused single-site mode: {focus_chrom}:{focus_pos}")
        if len(row) > 0:
            print(f"  Spearman r = {selected_df['correlation'].iloc[0]:.4f}")
        loci = set(zip(selected_df["chrom"], selected_df["pos"]))
        selected_df.to_csv(os.path.join(OUTPUT_DIR, "top_cpg_sites.csv"),
                           index=False)
        return loci, selected_df

    selected      = []
    kept_by_chrom = {}

    for _, row in df.iterrows():
        if len(selected) >= top_n:
            break
        chrom, pos = row["chrom"], row["pos"]
        too_close = any(
            abs(pos - p) < min_dist
            for p in kept_by_chrom.get(chrom, [])
        )
        if not too_close:
            selected.append(row)
            kept_by_chrom.setdefault(chrom, []).append(pos)

    selected_df = pd.DataFrame(selected).reset_index(drop=True)
    loci        = set(zip(selected_df["chrom"], selected_df["pos"]))

    print(f"\nTop {top_n} CpG sites (min distance {min_dist} bp):")
    for _, row in selected_df.iterrows():
        print(f"  {row['coord']:30s}  r = {row['correlation']:.4f}")

    selected_df.to_csv(os.path.join(OUTPUT_DIR, "top_cpg_sites.csv"), index=False)
    return loci, selected_df


# ─────────────────────────────────────────────
# 3. LOAD KMER DATA
# ─────────────────────────────────────────────
def load_kmer_data(kmer_file, loci, age_map):
    print(f"\nReading {kmer_file} ...")
    loci_set = set(loci)
    chunks   = []

    for chunk in pd.read_csv(kmer_file, sep=r"\s+", chunksize=500_000):
        chunk.columns = [c.strip().lower() for c in chunk.columns]

        # Handle multi-offset strand-aware format
        if "cpg_pos" in chunk.columns:
            chunk = chunk.rename(columns={"cpg_pos": "pos"})
            if "kmer_start" in chunk.columns:
                chunk = chunk.drop(columns=["kmer_start"])
            # Keep strand and offset columns if present

        chunk["pos"] = chunk["pos"].astype(int)
        mask         = [coord in loci_set
                        for coord in zip(chunk["chrom"], chunk["pos"])]
        filtered     = chunk[mask]
        if len(filtered):
            chunks.append(filtered)

    if not chunks:
        raise ValueError("No kmer rows matched selected loci.")

    df = pd.concat(chunks, ignore_index=True)
    print(f"  Retained {len(df):,} kmer rows across {df['sample'].nunique()} samples")

    prop_col = next((c for c in df.columns if "prop" in c), "proportion")

    # Filter non-DT samples
    df = df[df["sample"].str.startswith("DT3")]
    df = df[df["sample"].isin(age_map)]

    # Total coverage filter
    rows_per_sample = df.groupby("sample").size()
    valid           = rows_per_sample[rows_per_sample >= MIN_ROWS_TOTAL].index
    df              = df[df["sample"].isin(valid)]

    # Per-site coverage filter
    rows_per_site  = df.groupby(["sample", "chrom", "pos"]).size()
    samples_failing = set()
    for (sample, chrom, pos), count in rows_per_site.items():
        if count < MIN_ROWS_PER_SITE:
            samples_failing.add(sample)

    if samples_failing:
        print(f"  Dropping {len(samples_failing)} samples with "
              f"< {MIN_ROWS_PER_SITE} rows at one or more sites")
    df = df[~df["sample"].isin(samples_failing)]

    print(f"  {df['sample'].nunique()} samples retained")
    return df, prop_col


# ─────────────────────────────────────────────
# 4. BUILD RAW KMER FEATURE MATRIX
#
# Each unique (chrom, pos, kmer) triplet becomes
# one feature column. Value = proportion of reads
# showing that kmer at that site for that sample.
# Missing kmers are filled with 0 (not observed).
# ─────────────────────────────────────────────
def build_kmer_feature_matrix(df, prop_col, age_map):
    """
    Build enhanced feature matrix with 4 feature types:
      1. Raw k-mer proportions
      2. Log-transformed proportions: log(p + eps)
      3. Shannon entropy per (sample, site, strand, offset)
      4. Weighted sum of log frequencies: sum(p * log(p))
    """
    EPS = 1e-8
    print("\nBuilding enhanced feature matrix...")

    df = df.copy()
    df = df[df["sample"].isin(age_map)]

    # Build group key and feature name
    if "strand" in df.columns and "offset" in df.columns:
        df["group_key"]    = (df["chrom"] + ":" + df["pos"].astype(str) + ":" +
                              df["strand"] + ":" + df["offset"].astype(str))
        df["feature_name"] = df["group_key"] + ":" + df["kmer"]
    elif "strand" in df.columns:
        df["group_key"]    = df["chrom"] + ":" + df["pos"].astype(str) + ":" + df["strand"]
        df["feature_name"] = df["group_key"] + ":" + df["kmer"]
    else:
        df["group_key"]    = df["chrom"] + ":" + df["pos"].astype(str)
        df["feature_name"] = df["group_key"] + ":" + df["kmer"]

    # ── A. Raw proportions ────────────────────────────────────
    pivot_raw = df.pivot_table(
        index="sample", columns="feature_name",
        values=prop_col, aggfunc="mean", fill_value=0.0
    )
    pivot_raw = pivot_raw[pivot_raw.index.isin(age_map)]

    # ── B. Log-transformed proportions ───────────────────────
    log_vals = np.log(pivot_raw.values + EPS)
    log_cols  = [f"log:{c}" for c in pivot_raw.columns]
    log_df    = pd.DataFrame(log_vals, index=pivot_raw.index, columns=log_cols)

    # ── C. Shannon entropy per (sample, group_key) ────────────
    ent_records = []
    for (sample, gkey), grp in df.groupby(["sample", "group_key"]):
        props = grp[prop_col].values
        props = props / (props.sum() + EPS)
        h     = float(scipy_entropy(props, base=2))
        ent_records.append({"sample": sample, "group_key": gkey, "val": h})

    ent_df   = pd.DataFrame(ent_records)
    ent_wide = ent_df.pivot_table(index="sample", columns="group_key", values="val")
    ent_wide.columns = [f"entropy:{c}" for c in ent_wide.columns]

    # ── D. Weighted sum of log frequencies ───────────────────
    # sum(p_i * log(p_i + eps)) — measures distribution compactness
    wlog_records = []
    for (sample, gkey), grp in df.groupby(["sample", "group_key"]):
        props = grp[prop_col].values
        props = props / (props.sum() + EPS)
        wls   = float(np.sum(props * np.log(props + EPS)))
        wlog_records.append({"sample": sample, "group_key": gkey, "val": wls})

    wlog_df   = pd.DataFrame(wlog_records)
    wlog_wide = wlog_df.pivot_table(index="sample", columns="group_key", values="val")
    wlog_wide.columns = [f"wlogsum:{c}" for c in wlog_wide.columns]

    # ── Combine all feature types ─────────────────────────────
    # Cast to float32 before concat to halve memory usage (~629MB → ~315MB)
    pivot_raw = pivot_raw.astype(np.float32)
    log_df    = log_df.astype(np.float32)
    ent_wide  = ent_wide.astype(np.float32)
    wlog_wide = wlog_wide.astype(np.float32)
    combined  = pd.concat([pivot_raw, log_df, ent_wide, wlog_wide], axis=1)
    combined = combined[combined.index.isin(age_map)]
    combined = combined.fillna(combined.median())

    X             = combined.values.astype(np.float32)
    y             = np.array([age_map[s] for s in combined.index], dtype=np.float32)
    feature_names = list(combined.columns)
    samples       = list(combined.index)

    print(f"  Raw proportions : {len(pivot_raw.columns):>6}")
    print(f"  Log proportions : {len(log_cols):>6}")
    print(f"  Entropy         : {len(ent_wide.columns):>6}")
    print(f"  Weighted log sum: {len(wlog_wide.columns):>6}")
    print(f"  Total features  : {X.shape[1]:>6}  x  {X.shape[0]} samples")

    # ── Variance filter ───────────────────────────────────────
    # Drop near-constant features before fitting — major speedup for Lasso CV
    selector      = VarianceThreshold(threshold=VAR_THRESHOLD)
    X             = selector.fit_transform(X)
    feature_names = [feature_names[i] for i in selector.get_support(indices=True)]
    print(f"  After var filter: {X.shape[1]:>6}  x  {X.shape[0]} samples  "
          f"(threshold={VAR_THRESHOLD})")

    return X, y, samples, feature_names


# ─────────────────────────────────────────────
# 5. LOGO-CV — LASSO
# ─────────────────────────────────────────────
def run_logo_lasso(X, y, samples, feature_names):
    print("\n" + "="*60)
    print("  LOGO-CV  —  Lasso (raw k-mer features)")
    print("="*60)

    groups  = np.array([get_dog_id(s) for s in samples])
    n_dogs  = len(set(groups))
    print(f"  {len(samples)} samples from {n_dogs} unique dogs\n")

    logo            = LeaveOneGroupOut()
    all_true        = []
    all_pred        = []
    per_dog_results = []
    all_coefs       = []
    all_alphas      = []

    for train_idx, test_idx in logo.split(X, y, groups=groups):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        # Scale features
        scaler = StandardScaler()
        X_tr   = scaler.fit_transform(X_tr).astype(np.float32)
        X_te   = scaler.transform(X_te).astype(np.float32)

        # Lasso with cross-validated alpha — n_jobs uses all requested CPUs
        model = LassoCV(
            alphas=ALPHAS,
            cv=min(CV_FOLDS, len(y_tr) - 1),
            max_iter=10000,
            n_jobs=-1,
            random_state=SEED
        )
        model.fit(X_tr, np.log1p(y_tr))
        preds = np.clip(np.expm1(model.predict(X_te)), 0, None)

        all_coefs.append(model.coef_)
        all_alphas.append(model.alpha_)

        dog    = list(set(groups[test_idx]))[0]
        t_mean = float(np.mean(y_te))
        p_mean = float(np.mean(preds))
        error  = p_mean - t_mean

        per_dog_results.append({
            "dog_id":    dog,
            "true_age":  t_mean,
            "pred_age":  p_mean,
            "error":     error,
            "abs_error": abs(error),
            "n_reps":    len(test_idx),
            "alpha":     model.alpha_
        })

        all_true.extend(y_te.tolist())
        all_pred.extend(preds.tolist())

        print(f"  {dog:35s}  true={t_mean:5.2f}  pred={p_mean:5.2f}  "
              f"err={error:+.2f}  alpha={model.alpha_:.4f}")

    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    mae      = mean_absolute_error(all_true, all_pred)
    corr     = np.corrcoef(all_true, all_pred)[0, 1]
    bias     = (all_pred - all_true).mean()

    print(f"\n  Lasso LOGO-CV  |  MAE = {mae:.3f} yrs  |  "
          f"r = {corr:.3f}  |  bias = {bias:.3f}")
    print(f"  Median alpha selected: {np.median(all_alphas):.4f}")

    # Average coefficients across folds
    mean_coefs = np.mean(all_coefs, axis=0)
    n_nonzero  = np.mean([np.sum(c != 0) for c in all_coefs])
    print(f"  Avg non-zero features per fold: {n_nonzero:.1f} / {len(feature_names)}")

    # Save feature importances
    coef_df = pd.DataFrame({
        "feature":   feature_names,
        "mean_coef": mean_coefs,
        "abs_coef":  np.abs(mean_coefs)
    }).sort_values("abs_coef", ascending=False)
    coef_df.to_csv(
        os.path.join(OUTPUT_DIR, "lasso_kmer_coefficients.csv"), index=False
    )

    # Print top selected kmers
    top = coef_df[coef_df["abs_coef"] > 0].head(20)
    if len(top):
        print(f"\n  Top selected k-mers (non-zero coef):")
        for _, row in top.iterrows():
            print(f"    {row['feature']:55s}  coef={row['mean_coef']:+.4f}")

    pd.DataFrame(per_dog_results).to_csv(
        os.path.join(OUTPUT_DIR, "lasso_per_dog.csv"), index=False
    )
    _plot_predictions(all_true, all_pred, mae, corr, bias,
                      title="LOGO-CV Lasso — Raw K-mer Features",
                      label="lasso", n_samples=len(samples))

    # Plot coefficient heatmap
    _plot_coef_heatmap(coef_df, label="lasso")

    return all_true, all_pred, mae, corr


# ─────────────────────────────────────────────
# 6. LOGO-CV — RANDOM FOREST
# ─────────────────────────────────────────────
def run_logo_random_forest(X, y, samples, feature_names):
    print("\n" + "="*60)
    print("  LOGO-CV  —  Random Forest")
    print("="*60)

    groups  = np.array([get_dog_id(s) for s in samples])
    n_dogs  = len(set(groups))
    print(f"  {len(samples)} samples from {n_dogs} unique dogs\n")

    logo            = LeaveOneGroupOut()
    all_true        = []
    all_pred        = []
    per_dog_results = []
    all_importances = []

    for train_idx, test_idx in logo.split(X, y, groups=groups):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        # No scaling needed for Random Forest
        model = RandomForestRegressor(
            n_estimators=200,
            max_features="sqrt",
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=SEED
        )
        model.fit(X_tr, np.log1p(y_tr))
        preds = np.clip(np.expm1(model.predict(X_te)), 0, None)

        all_importances.append(model.feature_importances_)

        dog    = list(set(groups[test_idx]))[0]
        t_mean = float(np.mean(y_te))
        p_mean = float(np.mean(preds))
        error  = p_mean - t_mean

        per_dog_results.append({
            "dog_id":    dog,
            "true_age":  t_mean,
            "pred_age":  p_mean,
            "error":     error,
            "abs_error": abs(error),
            "n_reps":    len(test_idx)
        })

        all_true.extend(y_te.tolist())
        all_pred.extend(preds.tolist())

        print(f"  {dog:35s}  true={t_mean:5.2f}  pred={p_mean:5.2f}  "
              f"err={error:+.2f}")

    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    mae      = mean_absolute_error(all_true, all_pred)
    corr     = np.corrcoef(all_true, all_pred)[0, 1]
    bias     = (all_pred - all_true).mean()

    print(f"\n  Random Forest  |  MAE = {mae:.3f} yrs  |  "
          f"r = {corr:.3f}  |  bias = {bias:.3f}")
    print("="*60)

    # Feature importances
    mean_imp = np.mean(all_importances, axis=0)
    imp_df   = pd.DataFrame({
        "feature":    feature_names,
        "importance": mean_imp
    }).sort_values("importance", ascending=False)

    imp_df.to_csv(
        os.path.join(OUTPUT_DIR, "rf_feature_importances.csv"), index=False
    )

    print(f"\n  Top 10 features by importance:")
    for _, row in imp_df.head(10).iterrows():
        print(f"    {row['feature']:55s}  {row['importance']:.4f}")

    pd.DataFrame(per_dog_results).to_csv(
        os.path.join(OUTPUT_DIR, "rf_per_dog.csv"), index=False
    )
    _plot_predictions(all_true, all_pred, mae, corr, bias,
                      title="LOGO-CV Random Forest — Enhanced Features",
                      label="rf", n_samples=len(samples))

    # Plot top feature importances
    top = imp_df.head(30)
    fig, ax = plt.subplots(figsize=(10, max(6, len(top) * 0.3)))
    ax.barh(range(len(top)), top["importance"], color="steelblue")
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"], fontsize=7, fontfamily="monospace")
    ax.set_xlabel("Mean Feature Importance")
    ax.set_title("Top Features — Random Forest")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "rf_importances.png"),
                dpi=150, bbox_inches="tight")
    plt.close()

    return all_true, all_pred, mae, corr


# ─────────────────────────────────────────────
# 7. LOGO-CV — ELASTICNET (comparison)
# ─────────────────────────────────────────────
def run_logo_elasticnet(X, y, samples, feature_names):
    print("\n" + "="*60)
    print("  LOGO-CV  —  ElasticNet (raw k-mer features)")
    print("="*60)

    groups  = np.array([get_dog_id(s) for s in samples])
    n_dogs  = len(set(groups))
    print(f"  {len(samples)} samples from {n_dogs} unique dogs\n")

    logo            = LeaveOneGroupOut()
    all_true        = []
    all_pred        = []
    per_dog_results = []
    all_coefs       = []

    for train_idx, test_idx in logo.split(X, y, groups=groups):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        scaler = StandardScaler()
        X_tr   = scaler.fit_transform(X_tr).astype(np.float32)
        X_te   = scaler.transform(X_te).astype(np.float32)

        # ElasticNet with cross-validated alpha — n_jobs uses all requested CPUs
        model = ElasticNetCV(
            alphas=ALPHAS,
            l1_ratio=[0.5, 0.7, 0.9, 0.95],
            cv=min(CV_FOLDS, len(y_tr) - 1),
            max_iter=10000,
            n_jobs=-1,
            random_state=SEED
        )
        model.fit(X_tr, np.log1p(y_tr))
        preds = np.clip(np.expm1(model.predict(X_te)), 0, None)

        all_coefs.append(model.coef_)

        dog    = list(set(groups[test_idx]))[0]
        t_mean = float(np.mean(y_te))
        p_mean = float(np.mean(preds))
        error  = p_mean - t_mean

        per_dog_results.append({
            "dog_id":    dog,
            "true_age":  t_mean,
            "pred_age":  p_mean,
            "error":     error,
            "abs_error": abs(error),
            "n_reps":    len(test_idx)
        })

        all_true.extend(y_te.tolist())
        all_pred.extend(preds.tolist())

        print(f"  {dog:35s}  true={t_mean:5.2f}  pred={p_mean:5.2f}  "
              f"err={error:+.2f}")

    all_true = np.array(all_true)
    all_pred = np.array(all_pred)
    mae      = mean_absolute_error(all_true, all_pred)
    corr     = np.corrcoef(all_true, all_pred)[0, 1]
    bias     = (all_pred - all_true).mean()

    print(f"\n  ElasticNet LOGO-CV  |  MAE = {mae:.3f} yrs  |  "
          f"r = {corr:.3f}  |  bias = {bias:.3f}")

    mean_coefs = np.mean(all_coefs, axis=0)
    coef_df = pd.DataFrame({
        "feature":   feature_names,
        "mean_coef": mean_coefs,
        "abs_coef":  np.abs(mean_coefs)
    }).sort_values("abs_coef", ascending=False)
    coef_df.to_csv(
        os.path.join(OUTPUT_DIR, "elasticnet_kmer_coefficients.csv"), index=False
    )

    pd.DataFrame(per_dog_results).to_csv(
        os.path.join(OUTPUT_DIR, "elasticnet_per_dog.csv"), index=False
    )
    _plot_predictions(all_true, all_pred, mae, corr, bias,
                      title="LOGO-CV ElasticNet — Raw K-mer Features",
                      label="elasticnet", n_samples=len(samples))

    return all_true, all_pred, mae, corr


# ─────────────────────────────────────────────
# 7. HEATMAPS — k-mer proportions vs age
#    Separate heatmaps for F and R strands
#    One heatmap per (site, strand, offset) combination
# ─────────────────────────────────────────────
def _make_one_heatmap(pivot_top, sample_ages, title, path, top_kmers):
    """Draw and save a single k-mer heatmap."""
    if pivot_top.empty or pivot_top.shape[1] < 3:
        return

    ages_ordered = np.array([sample_ages[s] for s in pivot_top.columns])
    kmer_corrs   = pivot_top.apply(
        lambda row: np.corrcoef(row.values, ages_ordered)[0, 1]
        if len(ages_ordered) > 2 else 0, axis=1
    )
    pivot_top = pivot_top.loc[kmer_corrs.sort_values(ascending=False).index]

    fig, ax = plt.subplots(
        figsize=(max(12, pivot_top.shape[1] * 0.15),
                 max(6, len(pivot_top) * 0.3))
    )
    vmax = pivot_top.values.max()
    im   = ax.imshow(pivot_top.values, aspect="auto", cmap="RdYlBu_r",
                     vmin=0, vmax=vmax if vmax > 0 else 1.0)
    age_labels = [f"{sample_ages[s]:.1f}" for s in pivot_top.columns]
    ax.set_xticks(range(len(age_labels)))
    ax.set_xticklabels(age_labels, rotation=90, fontsize=5)
    ax.set_xlabel("Sample Age (years) →", fontsize=9)
    kmer_labels = [k[:20] + ".." if len(k) > 20 else k
                   for k in pivot_top.index]
    ax.set_yticks(range(len(kmer_labels)))
    ax.set_yticklabels(kmer_labels, fontsize=6, fontfamily="monospace")
    plt.colorbar(im, ax=ax, label="K-mer Proportion", shrink=0.6)
    ax.set_title(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_kmer_heatmaps(df, prop_col, age_map, loci, top_kmers=30):
    print(f"\nGenerating k-mer heatmaps (F and R separated)...")
    heatmap_dir = os.path.join(OUTPUT_DIR, "heatmaps")
    os.makedirs(heatmap_dir, exist_ok=True)

    has_strand = "strand" in df.columns
    has_offset = "offset" in df.columns

    for chrom, pos in loci:
        locus   = f"{chrom}:{pos}"
        site_df = df[(df["chrom"] == chrom) & (df["pos"] == pos)].copy()
        if site_df.empty:
            continue

        # Determine grouping: strand only, or strand+offset
        if has_strand and has_offset:
            groups = site_df.groupby(["strand", "offset"])
            group_keys = [(s, o) for (s, o) in groups.groups.keys()]
        elif has_strand:
            groups     = site_df.groupby(["strand"])
            group_keys = [(s, 0) for s in groups.groups.keys()]
        else:
            groups     = [("F", 0, site_df)]
            group_keys = [("F", 0)]

        for key in sorted(group_keys):
            strand, offset = key
            if has_strand and has_offset:
                grp = site_df[(site_df["strand"] == strand) &
                              (site_df["offset"] == offset)]
            elif has_strand:
                grp = site_df[site_df["strand"] == strand]
            else:
                grp = site_df

            if grp.empty:
                continue

            # Pivot: rows=kmers, cols=samples
            pivot = grp.pivot_table(
                index="kmer", columns="sample",
                values=prop_col, fill_value=0.0
            )

            sample_ages  = {s: age_map[s] for s in pivot.columns
                            if s in age_map}
            ordered_samp = sorted(sample_ages.keys(),
                                  key=lambda s: sample_ages[s])
            pivot        = pivot[[s for s in ordered_samp
                                  if s in pivot.columns]]
            if pivot.empty or pivot.shape[1] < 3:
                continue

            # Select top kmers by variance
            kmer_var     = pivot.var(axis=1)
            top_kmer_idx = kmer_var.nlargest(top_kmers).index
            pivot_top    = pivot.loc[top_kmer_idx]

            offset_str = f"offset={offset:+d}" if has_offset else ""
            title = (f"K-mer Proportions vs Age\n"
                     f"{locus}  strand={strand}  {offset_str}\n"
                     f"(top {top_kmers} by variance, ordered by age corr)")

            safe_locus = locus.replace(":", "_")
            fname = f"heatmap_{safe_locus}_{strand}_offset{offset}.png"
            path  = os.path.join(heatmap_dir, fname)

            _make_one_heatmap(pivot_top, sample_ages, title, path, top_kmers)
            print(f"  Saved: {path}")


# ─────────────────────────────────────────────
# 8. COEFFICIENT HEATMAP
# Shows which k-mers at which sites were selected
# ─────────────────────────────────────────────
def _plot_coef_heatmap(coef_df, label):
    top = coef_df[coef_df["abs_coef"] > 0].head(40)
    if len(top) == 0:
        return

    fig, ax = plt.subplots(figsize=(10, max(6, len(top) * 0.3)))
    colors  = ["red" if c < 0 else "steelblue" for c in top["mean_coef"]]
    ax.barh(range(len(top)), top["mean_coef"], color=colors)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"], fontsize=7, fontfamily="monospace")
    ax.axvline(0, color="k", linewidth=0.8)
    ax.set_xlabel("Mean Coefficient (log age scale)")
    ax.set_title(f"Top Selected K-mers — {label.upper()}\n"
                 f"(blue = positive → older, red = negative → younger)")
    ax.invert_yaxis()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"coef_heatmap_{label}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Coefficient plot saved: {path}")


# ─────────────────────────────────────────────
# SHARED PLOT UTILITY
# ─────────────────────────────────────────────
def _plot_predictions(true, pred, mae, corr, bias, title, label, n_samples):
    errors     = pred - true
    abs_errors = np.abs(errors)
    sd         = errors.std()
    n_label    = f"n={n_samples} samples"

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(f"{title}\nMAE={mae:.2f} yrs,  r={corr:.3f},  "
                 f"bias={bias:.2f} yrs,  {n_label}",
                 fontsize=12, fontweight="bold")

    ax = axes[0, 0]
    sc = ax.scatter(true, pred, alpha=0.7, edgecolors="k", linewidths=0.4,
                    c=abs_errors, cmap="RdYlGn_r")
    fig.colorbar(sc, ax=ax, label="Abs error (yrs)")
    mn, mx = min(true.min(), pred.min()), max(true.max(), pred.max())
    ax.plot([mn, mx], [mn, mx], "r--", linewidth=1, label="Perfect prediction")
    ax.set_xlabel("Chronological Age (years)")
    ax.set_ylabel("Predicted Age (years)")
    ax.set_title("Predicted vs True Age")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.scatter(true, errors, alpha=0.7, edgecolors="k", linewidths=0.4)
    ax.axhline(0,    color="r",      linestyle="--", linewidth=1)
    ax.axhline(mae,  color="orange", linestyle=":",  linewidth=1,
               label=f"+MAE ({mae:.2f})")
    ax.axhline(-mae, color="orange", linestyle=":",  linewidth=1,
               label=f"-MAE ({mae:.2f})")
    ax.axhline(bias + 1.96*sd, color="gray", linestyle=":", linewidth=0.8)
    ax.axhline(bias - 1.96*sd, color="gray", linestyle=":", linewidth=0.8,
               label="±1.96 SD")
    ax.set_xlabel("Chronological Age (years)")
    ax.set_ylabel("Error (pred − true, years)")
    ax.set_title("Residuals vs Age")
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    ax.hist(errors, bins=20, edgecolor="k", color="steelblue", alpha=0.8)
    ax.axvline(0,    color="r",      linestyle="--", label="Zero error")
    ax.axvline(bias, color="orange", linestyle="--",
               label=f"Bias ({bias:.2f} yrs)")
    ax.set_xlabel("Error (pred − true, years)")
    ax.set_ylabel("Count")
    ax.set_title(f"Error Distribution  (bias={bias:.2f}, SD={sd:.2f})")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    thresholds = np.linspace(0, max(abs_errors) + 0.5, 300)
    cumulative = [np.mean(abs_errors <= t) * 100 for t in thresholds]
    ax.plot(thresholds, cumulative, color="steelblue", linewidth=2)
    for t in [1, 2, 3]:
        pct = np.mean(abs_errors <= t) * 100
        ax.axvline(t, color="gray", linestyle=":", linewidth=0.8)
        ax.text(t + 0.05, max(pct - 8, 5), f"{pct:.0f}%\n≤{t} yr",
                fontsize=8, color="dimgray")
    ax.set_xlabel("Absolute Error Threshold (years)")
    ax.set_ylabel("% Within Threshold")
    ax.set_title("Cumulative Error Curve")
    ax.set_ylim(0, 105)

    plt.tight_layout()
    outpath = os.path.join(OUTPUT_DIR, f"summary_{label}.png")
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    print(f"  Summary plot saved: {outpath}")
    plt.close(fig)

    pd.DataFrame({
        "true_age":  true,
        "pred_age":  pred,
        "error":     errors,
        "abs_error": abs_errors
    }).to_csv(os.path.join(OUTPUT_DIR, f"predictions_{label}.csv"), index=False)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    global KMER_FILE, OUTPUT_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--kmer_file",   type=str,
                        default="../methylation/combined_kmer_props_k11.tsv")
    parser.add_argument("--kmer_size",   type=int, default=31)
    parser.add_argument("--output_dir",  type=str, default=None)
    parser.add_argument("--focus_site",  type=str, default=None,
                        help="Focus on one site e.g. chr25:26871191")
    args = parser.parse_args()

    # Set focus site if provided
    global FOCUS_SITE
    if args.focus_site:
        chrom, pos    = args.focus_site.rsplit(":", 1)
        FOCUS_SITE    = (chrom, int(pos))
        print(f"  Focus site  : {args.focus_site}")

    KMER_FILE = args.kmer_file

    if args.output_dir:
        OUTPUT_DIR = args.output_dir
    else:
        from datetime import datetime
        job_id     = os.environ.get("JOB_ID", "local")
        timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
        OUTPUT_DIR = f"runs/run_{timestamp}_k{args.kmer_size}_job{job_id}"

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    import shutil
    shutil.copy(__file__, os.path.join(OUTPUT_DIR, "multivariate_age_snapshot.py"))

    print(f"\n=== Canine Epigenetic Clock — Raw K-mer Features, Lasso ===")
    print(f"  K-mer size  : {args.kmer_size}")
    print(f"  Kmer file   : {KMER_FILE}")
    print(f"  Output dir  : {OUTPUT_DIR}\n")

    age_map          = load_ages(ORDERED_AGE)
    loci, cpg_df     = load_top_cpgs(CORR_FILE)
    df, prop_col     = load_kmer_data(KMER_FILE, loci, age_map)

    # Build raw k-mer feature matrix
    X, y, samples, feature_names = build_kmer_feature_matrix(df, prop_col, age_map)

    # Save feature matrix
    feat_df = pd.DataFrame(X, index=samples, columns=feature_names)
    feat_df["age"] = [age_map[s] for s in samples]
    feat_df.to_csv(os.path.join(OUTPUT_DIR, "feature_matrix.csv"))

    # Run Lasso (primary)
    l_true, l_pred, l_mae, l_corr = run_logo_lasso(
        X, y, samples, feature_names
    )

    # Run ElasticNet (comparison)
    e_true, e_pred, e_mae, e_corr = run_logo_elasticnet(
        X, y, samples, feature_names
    )

    # Heatmaps
    plot_kmer_heatmaps(df, prop_col, age_map, loci)

    # Final summary
    print("\n" + "="*60)
    print("  FINAL COMPARISON  (both LOGO-CV, raw k-mer features)")
    print("="*60)
    print(f"  Lasso       |  MAE = {l_mae:.3f} yrs  |  r = {l_corr:.3f}")
    print(f"  ElasticNet  |  MAE = {e_mae:.3f} yrs  |  r = {e_corr:.3f}")
    winner = "Lasso" if l_mae < e_mae else "ElasticNet"
    print(f"\n  Better model: {winner}")
    print("="*60)

    print(f"\nOutputs saved to: {OUTPUT_DIR}/")
    print("  summary_lasso.png               — Lasso 4-panel summary")
    print("  summary_elasticnet.png          — ElasticNet 4-panel summary")
    print("  lasso_kmer_coefficients.csv     — which k-mers Lasso selected")
    print("  elasticnet_kmer_coefficients.csv")
    print("  coef_heatmap_lasso.png          — coefficient bar chart")
    print("  lasso_per_dog.csv               — per-dog predictions")
    print("  heatmaps/                       — per-site k-mer heatmaps")
    print("  top_cpg_sites.csv")
    print("\nDone.\n")


if __name__ == "__main__":
    main()

