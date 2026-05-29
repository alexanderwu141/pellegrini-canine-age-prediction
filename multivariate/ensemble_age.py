# -*- coding: utf-8 -*-
"""
Hierarchical Ensemble Epigenetic Age Clock — Canine Bisulfite Sequencing
PI-specified design:

  Level 1 (base models):
    For each (locus, strand, offset):
      Features = k-mer proportions (linear OR log) + Shannon entropy (1 value)
      Model    = Random Forest regressor
      CV       = Leave-One-Dog-Out (LOGO-CV)
      Output   = out-of-fold age predictions per sample

  Level 2 (meta-learner):
    Features = stacked out-of-fold predictions from all offset-level RFs
    Model    = Random Forest meta-learner
    CV       = LOGO-CV (same folds as level 1)
    Output   = final locus-level age prediction

  Comparison:
    Run entire pipeline twice — once with linear proportions, once with log
    Report per-offset MAE/r and locus-level MAE/r for both

Usage:
  python ensemble_age.py \\
      --kmer_file ../methylation/combined_kmer_props_chr25.tsv \\
      --focus_site chr25:26871191

Input files:
  combined_kmer_props_chr25.tsv  : sample chrom cpg_pos kmer_start strand offset kmer count proportion
  sorted_correlations.tsv        : chr25:26871191  0.8042  (no header, pre-sorted)
  ordered_age.tsv                : sample_id  age  (tab-separated, no header)
"""

import os
import re
import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from scipy.stats import entropy as scipy_entropy
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
ORDERED_AGE     = "../methylation/ordered_age.tsv"
CORR_FILE       = "../methylation/sorted_correlations.tsv"

SEED            = 42
MIN_SAMPLES_PER_OFFSET = 30    # skip offset if fewer samples have data
MIN_COVERAGE           = 5     # min kmer rows per sample per offset

# RF hyperparameters (same for base models and meta-learner)
RF_PARAMS = dict(
    n_estimators    = 200,
    max_features    = "sqrt",
    min_samples_leaf= 3,
    n_jobs          = -1,
    random_state    = SEED
)

EPS = 1e-8

np.random.seed(SEED)


# ─────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────
def get_dog_id(sample_id):
    return re.sub(r'R\d+$', '', sample_id)


def load_ages(path):
    df = pd.read_csv(path, sep="\t", header=None, names=["sample", "age"])
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df.dropna()
    age_map = dict(zip(df["sample"], df["age"]))
    vals = list(age_map.values())
    print(f"Loaded {len(age_map)} samples  "
          f"(age range: {min(vals):.2f} to {max(vals):.1f} yrs)")
    return age_map


def load_kmer_data(kmer_file, chrom, pos, age_map):
    """Load and filter kmer rows for a single locus."""
    print(f"\nReading {kmer_file} ...")
    chunks = []
    for chunk in pd.read_csv(kmer_file, sep=r"\s+", chunksize=500_000):
        chunk.columns = [c.strip().lower() for c in chunk.columns]
        if "cpg_pos" in chunk.columns:
            chunk = chunk.rename(columns={"cpg_pos": "pos"})
        if "kmer_start" in chunk.columns:
            chunk = chunk.drop(columns=["kmer_start"])
        chunk["pos"] = chunk["pos"].astype(int)
        mask = (chunk["chrom"] == chrom) & (chunk["pos"] == pos)
        filtered = chunk[mask]
        if len(filtered):
            chunks.append(filtered)

    if not chunks:
        raise ValueError(f"No kmer rows found for {chrom}:{pos}")

    df = pd.concat(chunks, ignore_index=True)
    df = df[df["sample"].str.startswith("DT")]
    df = df[df["sample"].isin(age_map)]
    print(f"  Retained {len(df):,} rows across {df['sample'].nunique()} samples")
    return df


# ─────────────────────────────────────────────
# FEATURE BUILDER — one offset at a time
# ─────────────────────────────────────────────
def build_offset_features(grp_df, prop_col, age_map, use_log):
    """
    Build feature matrix for one (strand, offset) group.

    Features per sample:
      - k-mer proportions (linear or log) — one column per unique k-mer
      - Shannon entropy of the k-mer distribution (1 column)

    Returns X, y, samples or None if too few samples.
    """
    # Pivot: rows=samples, cols=kmers
    pivot = grp_df.pivot_table(
        index="sample", columns="kmer",
        values=prop_col, aggfunc="mean", fill_value=0.0
    )
    pivot = pivot[pivot.index.isin(age_map)]

    if len(pivot) < MIN_SAMPLES_PER_OFFSET:
        return None, None, None

    # Shannon entropy per sample
    raw_vals = pivot.values  # shape (n_samples, n_kmers)
    # Normalize rows to sum to 1 (they should already, but just in case)
    row_sums = raw_vals.sum(axis=1, keepdims=True) + EPS
    p        = raw_vals / row_sums
    entropy  = -np.sum(p * np.log2(p + EPS), axis=1, keepdims=True)  # (n_samples, 1)

    # Linear or log proportions
    if use_log:
        prop_matrix = np.log(raw_vals + EPS)
    else:
        prop_matrix = raw_vals

    # Combine: [proportions | entropy]
    X = np.hstack([prop_matrix, entropy]).astype(np.float32)

    samples = list(pivot.index)
    y       = np.array([age_map[s] for s in samples], dtype=np.float32)

    return X, y, samples


# ─────────────────────────────────────────────
# LOGO-CV FOR ONE OFFSET — returns OOF predictions
# ─────────────────────────────────────────────
def run_offset_logo_cv(X, y, samples):
    """
    Run LOGO-CV for one offset-level RF.
    Returns out-of-fold predictions aligned to samples list.
    """
    groups   = np.array([get_dog_id(s) for s in samples])
    logo     = LeaveOneGroupOut()
    oof_pred = np.full(len(y), np.nan, dtype=np.float32)

    for train_idx, test_idx in logo.split(X, y, groups=groups):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr       = y[train_idx]

        model = RandomForestRegressor(**RF_PARAMS)
        model.fit(X_tr, np.log1p(y_tr))
        preds = np.clip(np.expm1(model.predict(X_te)), 0, None)
        oof_pred[test_idx] = preds

    return oof_pred


# ─────────────────────────────────────────────
# RUN FULL PIPELINE FOR ONE PROP TYPE
# ─────────────────────────────────────────────
def run_pipeline(df, prop_col, age_map, locus_label, use_log, output_dir):
    """
    Run the full hierarchical pipeline for one proportion type (linear or log).
    Returns locus-level LOGO-CV predictions.
    """
    label = "log" if use_log else "linear"
    print(f"\n{'='*60}")
    print(f"  PIPELINE: {label} proportions  |  {locus_label}")
    print(f"{'='*60}")

    # ── Level 1: per-offset RF ────────────────────────────────
    offset_results = []   # list of dicts with offset metadata + OOF preds

    strands = sorted(df["strand"].unique()) if "strand" in df.columns else ["F"]
    offsets = sorted(df["offset"].unique()) if "offset" in df.columns else [0]

    for strand in strands:
        for offset in offsets:
            if "strand" in df.columns and "offset" in df.columns:
                grp_df = df[(df["strand"] == strand) & (df["offset"] == offset)]
            elif "strand" in df.columns:
                grp_df = df[df["strand"] == strand]
            else:
                grp_df = df

            if grp_df.empty:
                continue

            X, y, samples = build_offset_features(grp_df, prop_col, age_map, use_log)
            if X is None:
                print(f"  Skip {strand:1s} offset={offset:+3d}  "
                      f"(fewer than {MIN_SAMPLES_PER_OFFSET} samples)")
                continue

            oof_pred = run_offset_logo_cv(X, y, samples)

            mae  = mean_absolute_error(y, oof_pred)
            corr = np.corrcoef(y, oof_pred)[0, 1] if len(y) > 2 else np.nan

            print(f"  {strand:1s} offset={offset:+3d}  "
                  f"n={len(samples):3d}  MAE={mae:.3f}  r={corr:.3f}  "
                  f"features={X.shape[1]}")

            offset_results.append({
                "strand":   strand,
                "offset":   offset,
                "label":    f"{strand}:{offset:+d}",
                "samples":  samples,
                "y":        y,
                "oof_pred": oof_pred,
                "mae":      mae,
                "corr":     corr,
                "n":        len(samples)
            })

    if not offset_results:
        print("  No offsets passed coverage filter.")
        return None, None, None

    # ── Level 2: meta-learner ─────────────────────────────────
    # Build a common sample index — intersection of samples across all offsets
    sample_sets = [set(r["samples"]) for r in offset_results]
    common_samples = sorted(sample_sets[0].intersection(*sample_sets[1:]))
    print(f"\n  Meta-learner: {len(common_samples)} samples with data "
          f"at all {len(offset_results)} offsets")

    if len(common_samples) < MIN_SAMPLES_PER_OFFSET:
        print("  Too few common samples for meta-learner.")
        return None, None, None

    # Stack OOF predictions as meta-features
    meta_X = np.column_stack([
        np.array([r["oof_pred"][r["samples"].index(s)]
                  for s in common_samples], dtype=np.float32)
        for r in offset_results
    ])  # shape: (n_common_samples, n_offsets)

    meta_y       = np.array([age_map[s] for s in common_samples], dtype=np.float32)
    meta_groups  = np.array([get_dog_id(s) for s in common_samples])
    meta_oof     = np.full(len(meta_y), np.nan, dtype=np.float32)

    logo = LeaveOneGroupOut()
    for train_idx, test_idx in logo.split(meta_X, meta_y, groups=meta_groups):
        X_tr, X_te = meta_X[train_idx], meta_X[test_idx]
        y_tr       = meta_y[train_idx]

        meta_model = RandomForestRegressor(**RF_PARAMS)
        meta_model.fit(X_tr, np.log1p(y_tr))
        preds = np.clip(np.expm1(meta_model.predict(X_te)), 0, None)
        meta_oof[test_idx] = preds

    locus_mae  = mean_absolute_error(meta_y, meta_oof)
    locus_corr = np.corrcoef(meta_y, meta_oof)[0, 1]
    locus_bias = (meta_oof - meta_y).mean()

    print(f"\n  Locus meta-learner ({label})  |  "
          f"MAE={locus_mae:.3f}  r={locus_corr:.3f}  bias={locus_bias:.3f}")

    # ── Save per-offset summary ───────────────────────────────
    offset_summary = pd.DataFrame([{
        "strand": r["strand"],
        "offset": r["offset"],
        "n":      r["n"],
        "mae":    r["mae"],
        "corr":   r["corr"]
    } for r in offset_results])
    offset_summary.to_csv(
        os.path.join(output_dir, f"offset_summary_{label}.csv"), index=False
    )

    # ── Save locus predictions ────────────────────────────────
    pd.DataFrame({
        "sample":   common_samples,
        "true_age": meta_y,
        "pred_age": meta_oof,
        "error":    meta_oof - meta_y,
        "abs_error":np.abs(meta_oof - meta_y)
    }).to_csv(os.path.join(output_dir, f"predictions_locus_{label}.csv"), index=False)

    # ── Plots ─────────────────────────────────────────────────
    _plot_offset_summary(offset_summary, label, locus_label, output_dir)
    _plot_predictions(meta_y, meta_oof, locus_mae, locus_corr, locus_bias,
                      title=f"Locus Meta-learner ({label} props) — {locus_label}",
                      label=f"locus_{label}", n_samples=len(common_samples),
                      output_dir=output_dir)

    return meta_y, meta_oof, offset_results


# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
def _plot_offset_summary(df, label, locus_label, output_dir):
    """Bar chart of per-offset MAE and r, separated by strand."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)
    fig.suptitle(f"Per-Offset Performance ({label} props) — {locus_label}",
                 fontsize=12, fontweight="bold")

    for ax, metric, ylabel in zip(axes, ["mae", "corr"], ["MAE (years)", "Pearson r"]):
        for strand, grp in df.groupby("strand"):
            grp = grp.sort_values("offset")
            ax.plot(grp["offset"], grp[metric], marker="o", label=f"strand={strand}")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Offset")
        ax.legend()
        ax.grid(True, alpha=0.3)
        if metric == "mae":
            ax.set_title("MAE by offset (lower = better)")
        else:
            ax.set_title("Pearson r by offset (higher = better)")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"offset_summary_{label}.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_predictions(true, pred, mae, corr, bias, title, label, n_samples, output_dir):
    errors     = pred - true
    abs_errors = np.abs(errors)
    sd         = errors.std()

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(f"{title}\nMAE={mae:.2f} yrs,  r={corr:.3f},  "
                 f"bias={bias:.2f} yrs,  n={n_samples}",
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
    ax.set_ylabel("Error (pred - true, years)")
    ax.set_title("Residuals vs Age")
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    ax.hist(errors, bins=20, edgecolor="k", color="steelblue", alpha=0.8)
    ax.axvline(0,    color="r",      linestyle="--", label="Zero error")
    ax.axvline(bias, color="orange", linestyle="--",
               label=f"Bias ({bias:.2f} yrs)")
    ax.set_xlabel("Error (pred - true, years)")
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
        ax.text(t + 0.05, max(pct - 8, 5), f"{pct:.0f}%\n<={t} yr",
                fontsize=8, color="dimgray")
    ax.set_xlabel("Absolute Error Threshold (years)")
    ax.set_ylabel("% Within Threshold")
    ax.set_title("Cumulative Error Curve")
    ax.set_ylim(0, 105)

    plt.tight_layout()
    outpath = os.path.join(output_dir, f"summary_{label}.png")
    fig.savefig(outpath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved: {outpath}")


def _plot_comparison(linear_offsets, log_offsets, locus_label, output_dir):
    """Side-by-side MAE and r comparison: linear vs log, per offset."""
    lin_df = pd.DataFrame([{
        "offset": r["offset"], "strand": r["strand"],
        "mae": r["mae"], "corr": r["corr"]
    } for r in linear_offsets])
    log_df = pd.DataFrame([{
        "offset": r["offset"], "strand": r["strand"],
        "mae": r["mae"], "corr": r["corr"]
    } for r in log_offsets])

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f"Linear vs Log Proportions — Per-Offset  |  {locus_label}",
                 fontsize=12, fontweight="bold")

    for strand in sorted(lin_df["strand"].unique()):
        l = lin_df[lin_df["strand"] == strand].sort_values("offset")
        g = log_df[log_df["strand"] == strand].sort_values("offset")
        axes[0].plot(l["offset"], l["mae"], marker="o",
                     label=f"linear {strand}", linestyle="-")
        axes[0].plot(g["offset"], g["mae"], marker="s",
                     label=f"log {strand}", linestyle="--")
        axes[1].plot(l["offset"], l["corr"], marker="o",
                     label=f"linear {strand}", linestyle="-")
        axes[1].plot(g["offset"], g["corr"], marker="s",
                     label=f"log {strand}", linestyle="--")

    axes[0].set_title("MAE by offset (lower = better)")
    axes[0].set_ylabel("MAE (years)")
    axes[0].set_xlabel("Offset")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Pearson r by offset (higher = better)")
    axes[1].set_ylabel("Pearson r")
    axes[1].set_xlabel("Offset")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "comparison_linear_vs_log.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Comparison plot saved.")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kmer_file",  type=str,
                        default="../methylation/combined_kmer_props_chr25.tsv")
    parser.add_argument("--focus_site", type=str, default="chr25:26871191",
                        help="Locus to analyze e.g. chr25:26871191")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    chrom, pos = args.focus_site.rsplit(":", 1)
    pos = int(pos)
    locus_label = f"{chrom}:{pos}"

    if args.output_dir:
        output_dir = args.output_dir
    else:
        from datetime import datetime
        job_id    = os.environ.get("JOB_ID", "local")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"runs/ensemble_{timestamp}_job{job_id}"

    os.makedirs(output_dir, exist_ok=True)

    import shutil
    shutil.copy(__file__, os.path.join(output_dir, "ensemble_age_snapshot.py"))

    print(f"\n=== Hierarchical Ensemble Epigenetic Clock ===")
    print(f"  Locus      : {locus_label}")
    print(f"  Kmer file  : {args.kmer_file}")
    print(f"  Output dir : {output_dir}\n")

    age_map = load_ages(ORDERED_AGE)
    df      = load_kmer_data(args.kmer_file, chrom, pos, age_map)

    prop_col = next((c for c in df.columns if "prop" in c), "proportion")

    # ── Run linear pipeline ───────────────────────────────────
    lin_true, lin_pred, lin_offsets = run_pipeline(
        df, prop_col, age_map, locus_label,
        use_log=False, output_dir=output_dir
    )

    # ── Run log pipeline ──────────────────────────────────────
    log_true, log_pred, log_offsets = run_pipeline(
        df, prop_col, age_map, locus_label,
        use_log=True, output_dir=output_dir
    )

    # ── Comparison plot ───────────────────────────────────────
    if lin_offsets and log_offsets:
        _plot_comparison(lin_offsets, log_offsets, locus_label, output_dir)

    # ── Final summary ─────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  FINAL SUMMARY  |  {locus_label}")
    print(f"{'='*60}")
    if lin_true is not None:
        lin_mae  = mean_absolute_error(lin_true, lin_pred)
        lin_corr = np.corrcoef(lin_true, lin_pred)[0, 1]
        print(f"  Linear props  |  MAE={lin_mae:.3f}  r={lin_corr:.3f}")
    if log_true is not None:
        log_mae  = mean_absolute_error(log_true, log_pred)
        log_corr = np.corrcoef(log_true, log_pred)[0, 1]
        print(f"  Log props     |  MAE={log_mae:.3f}  r={log_corr:.3f}")
    print(f"{'='*60}")
    print(f"\nOutputs saved to: {output_dir}/")
    print("  offset_summary_linear.csv   — per-offset MAE/r (linear)")
    print("  offset_summary_log.csv      — per-offset MAE/r (log)")
    print("  offset_summary_linear.png   — offset performance plot")
    print("  offset_summary_log.png      — offset performance plot")
    print("  summary_locus_linear.png    — locus-level 4-panel summary")
    print("  summary_locus_log.png       — locus-level 4-panel summary")
    print("  predictions_locus_linear.csv")
    print("  predictions_locus_log.csv")
    print("  comparison_linear_vs_log.png")
    print("\nDone.\n")


if __name__ == "__main__":
    main()

