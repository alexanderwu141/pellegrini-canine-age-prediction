# -*- coding: utf-8 -*-
"""
Multi-Locus Hierarchical Ensemble Epigenetic Age Clock
Canine Bisulfite Sequencing — Pellegrini Lab UCLA

Architecture:
  Level 1 — Base models (per offset):
    For each (locus, strand, offset):
      Features = k-mer proportions (linear) + Shannon entropy
      Model    = Random Forest
      CV       = Leave-One-Dog-Out
      Output   = out-of-fold age predictions per sample

  Level 2 — Locus meta-learner:
    For each locus:
      Features = stacked OOF predictions from all offset RFs at that locus
      Model    = Random Forest meta-learner
      CV       = LOGO-CV
      Output   = locus-level OOF age predictions

  Level 3 — Genome meta-learner:
    Features = stacked locus-level OOF predictions from all loci
    Model    = Random Forest meta-learner
    CV       = LOGO-CV
    Output   = final genome-level age prediction

Usage:
  python ensemble_multilocus.py \\
      --kmer_file ../methylation/combined_kmer_props.tsv \\
      --top_n 10

Input files:
  combined_kmer_props.tsv   : sample chrom cpg_pos kmer_start strand offset kmer count proportion
  sorted_correlations.tsv   : chrom:pos  r  (no header, pre-sorted by r)
  ordered_age.tsv           : sample_id  age  (tab-separated, no header)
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
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
ORDERED_AGE  = "../methylation/ordered_age.tsv"
CORR_FILE    = "../methylation/sorted_correlations.tsv"

SEED                   = 42
MIN_SAMPLES_PER_OFFSET = 30   # skip offset if fewer samples
MIN_DIST               = 500  # min bp between selected loci
TOP_N_CPGS             = 10   # default number of loci

RF_PARAMS = dict(
    n_estimators     = 200,
    max_features     = "sqrt",
    min_samples_leaf = 3,
    n_jobs           = -1,
    random_state     = SEED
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


def load_top_loci(corr_file, top_n, min_dist):
    """Select top N loci by Spearman r, distance-filtered."""
    df = pd.read_csv(corr_file, sep=r"\s+", header=None,
                     names=["coord", "correlation"])
    split       = df["coord"].str.rsplit(":", n=1, expand=True)
    df["chrom"] = split[0]
    df["pos"]   = split[1].astype(int)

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
    loci = [(row["chrom"], int(row["pos"])) for _, row in selected_df.iterrows()]

    print(f"\nSelected {len(loci)} loci (min distance {min_dist} bp):")
    for _, row in selected_df.iterrows():
        print(f"  {row['coord']:30s}  r={row['correlation']:.4f}")
    return loci, selected_df


def load_all_loci_data(kmer_file, loci, age_map):
    """Load kmer data for all loci in one pass through the file."""
    loci_set    = set(loci)
    loci_chroms = set(c for c, p in loci_set)
    loci_pos    = set(p for c, p in loci_set)

    print(f"\nReading {kmer_file} ...")
    chunks = []
    for chunk in pd.read_csv(kmer_file, sep=r"\s+", chunksize=500_000):
        chunk.columns = [c.strip().lower() for c in chunk.columns]
        if "cpg_pos" in chunk.columns:
            chunk = chunk.rename(columns={"cpg_pos": "pos"})
        if "kmer_start" in chunk.columns:
            chunk = chunk.drop(columns=["kmer_start"])
        chunk["pos"] = chunk["pos"].astype(int)
        # Fast vectorized mask: pre-filter by sets, then exact pair check
        pre = chunk[chunk["chrom"].isin(loci_chroms) &
                    chunk["pos"].isin(loci_pos)].copy()
        if pre.empty:
            continue
        pre["_key"] = list(zip(pre["chrom"], pre["pos"]))
        filtered = pre[pre["_key"].isin(loci_set)].drop(columns=["_key"])
        if len(filtered):
            chunks.append(filtered)

    if not chunks:
        raise ValueError("No kmer rows found for any selected loci.")

    df = pd.concat(chunks, ignore_index=True)
    df = df[df["sample"].str.startswith("DT")]
    df = df[df["sample"].isin(age_map)]
    print(f"  Retained {len(df):,} rows across {df['sample'].nunique()} samples")
    return df


# ─────────────────────────────────────────────
# LEVEL 1 — per-offset RF
# ─────────────────────────────────────────────
def build_offset_features(grp_df, prop_col, age_map, use_log=False):
    """
    Feature matrix for one (locus, strand, offset) group.
    Features: k-mer proportions (linear) + Shannon entropy (1 value).
    """
    pivot = grp_df.pivot_table(
        index="sample", columns="kmer",
        values=prop_col, aggfunc="mean", fill_value=0.0
    )
    pivot = pivot[pivot.index.isin(age_map)]

    if len(pivot) < MIN_SAMPLES_PER_OFFSET:
        return None, None, None

    raw_vals = pivot.values
    row_sums = raw_vals.sum(axis=1, keepdims=True) + EPS
    p        = raw_vals / row_sums
    entropy  = -np.sum(p * np.log2(p + EPS), axis=1, keepdims=True)

    if use_log:
        prop_matrix = np.log(raw_vals + EPS)
    else:
        prop_matrix = raw_vals

    X       = np.hstack([prop_matrix, entropy]).astype(np.float32)
    samples = list(pivot.index)
    y       = np.array([age_map[s] for s in samples], dtype=np.float32)
    return X, y, samples


def run_offset_logo_cv(X, y, samples):
    """LOGO-CV for one offset RF. Returns OOF predictions."""
    groups   = np.array([get_dog_id(s) for s in samples])
    logo     = LeaveOneGroupOut()
    oof_pred = np.full(len(y), np.nan, dtype=np.float32)

    for train_idx, test_idx in logo.split(X, y, groups=groups):
        model = RandomForestRegressor(**RF_PARAMS)
        model.fit(X[train_idx], np.log1p(y[train_idx]))
        preds = np.clip(np.expm1(model.predict(X[test_idx])), 0, None)
        oof_pred[test_idx] = preds

    return oof_pred


# ─────────────────────────────────────────────
# LEVEL 2 — locus meta-learner
# ─────────────────────────────────────────────
def run_locus_pipeline(locus_df, prop_col, age_map, locus_label,
                       use_log, locus_output_dir):
    """
    Run levels 1+2 for one locus.
    Returns (common_samples, locus_oof_predictions, offset_results).
    """
    os.makedirs(locus_output_dir, exist_ok=True)
    label = "log" if use_log else "linear"

    print(f"\n  {'─'*50}")
    print(f"  Locus: {locus_label}  ({label} props)")
    print(f"  {'─'*50}")

    strands = sorted(locus_df["strand"].unique()) \
        if "strand" in locus_df.columns else ["F"]
    offsets = sorted(locus_df["offset"].unique()) \
        if "offset" in locus_df.columns else [0]

    offset_results = []
    for strand in strands:
        for offset in offsets:
            if "strand" in locus_df.columns and "offset" in locus_df.columns:
                grp = locus_df[(locus_df["strand"] == strand) &
                               (locus_df["offset"] == offset)]
            else:
                grp = locus_df

            if grp.empty:
                continue

            X, y, samples = build_offset_features(grp, prop_col, age_map, use_log)
            if X is None:
                continue

            oof_pred = run_offset_logo_cv(X, y, samples)
            mae  = mean_absolute_error(y, oof_pred)
            corr = np.corrcoef(y, oof_pred)[0, 1] if len(y) > 2 else np.nan

            print(f"    {strand} offset={offset:+3d}  "
                  f"n={len(samples):3d}  MAE={mae:.3f}  r={corr:.3f}")

            offset_results.append({
                "strand":   strand,
                "offset":   offset,
                "samples":  samples,
                "y":        y,
                "oof_pred": oof_pred,
                "mae":      mae,
                "corr":     corr,
                "n":        len(samples)
            })

    if not offset_results:
        print(f"  No offsets passed filter for {locus_label}")
        return None, None, None

    # Save per-offset summary for this locus
    pd.DataFrame([{
        "locus":  locus_label,
        "strand": r["strand"],
        "offset": r["offset"],
        "n":      r["n"],
        "mae":    r["mae"],
        "corr":   r["corr"]
    } for r in offset_results]).to_csv(
        os.path.join(locus_output_dir, f"offset_summary_{label}.csv"), index=False
    )

    # Build common sample set across well-covered offsets only
    # Filters low-coverage offsets (e.g. F-strand at chr21) before intersection
    MIN_OFFSET_SAMPLES = 50
    good_offsets = [r for r in offset_results
                    if len(r["samples"]) >= MIN_OFFSET_SAMPLES]
    if not good_offsets:
        good_offsets = offset_results  # fallback: use all
    sample_sets    = [set(r["samples"]) for r in good_offsets]
    common_samples = sorted(sample_sets[0].intersection(*sample_sets[1:]))

    if len(common_samples) < MIN_SAMPLES_PER_OFFSET:
        print(f"  Too few common samples ({len(common_samples)}) "
              f"for locus meta-learner at {locus_label}")
        return None, None, None

    # Stack offset OOF predictions as meta-features (good_offsets only)
    meta_X = np.column_stack([
        np.array([r["oof_pred"][r["samples"].index(s)]
                  for s in common_samples], dtype=np.float32)
        for r in good_offsets
    ])
    meta_y      = np.array([age_map[s] for s in common_samples], dtype=np.float32)
    meta_groups = np.array([get_dog_id(s) for s in common_samples])
    meta_oof    = np.full(len(meta_y), np.nan, dtype=np.float32)

    # Sample weights: inverse variance across offset predictions
    # Samples where all offsets agree (low variance) get upweighted
    offset_var     = meta_X.var(axis=1) + 1e-8
    sample_weights = 1.0 / offset_var
    sample_weights = sample_weights / sample_weights.sum() * len(sample_weights)

    logo            = LeaveOneGroupOut()
    all_importances = []
    for train_idx, test_idx in logo.split(meta_X, meta_y, groups=meta_groups):
        model = RandomForestRegressor(**RF_PARAMS)
        model.fit(
            meta_X[train_idx],
            np.log1p(meta_y[train_idx]),
            sample_weight=sample_weights[train_idx]
        )
        preds = np.clip(np.expm1(model.predict(meta_X[test_idx])), 0, None)
        meta_oof[test_idx] = preds
        all_importances.append(model.feature_importances_)

    locus_mae  = mean_absolute_error(meta_y, meta_oof)
    locus_corr = np.corrcoef(meta_y, meta_oof)[0, 1]
    locus_bias = (meta_oof - meta_y).mean()

    print(f"\n  Locus meta-learner: MAE={locus_mae:.3f}  "
          f"r={locus_corr:.3f}  bias={locus_bias:.3f}  "
          f"n={len(common_samples)}")

    # Save offset feature importances
    mean_imp     = np.mean(all_importances, axis=0)
    offset_names = [f"{r['strand']}:{r['offset']:+d}" for r in good_offsets]
    imp_df = pd.DataFrame({
        "offset_label": offset_names,
        "strand":       [r["strand"] for r in good_offsets],
        "offset":       [r["offset"] for r in good_offsets],
        "importance":   mean_imp,
        "offset_mae":   [r["mae"]  for r in good_offsets],
        "offset_corr":  [r["corr"] for r in good_offsets],
    }).sort_values("importance", ascending=False)
    imp_df.to_csv(
        os.path.join(locus_output_dir, f"offset_importances_{label}.csv"), index=False
    )
    print(f"  Top 5 offsets by importance:")
    for _, row in imp_df.head(5).iterrows():
        print(f"    {row['offset_label']:8s}  importance={row['importance']:.4f}  "
              f"MAE={row['offset_mae']:.3f}  r={row['offset_corr']:.3f}")

    # Plot offset importances
    _plot_importances(
        imp_df["offset_label"].tolist(),
        imp_df["importance"].tolist(),
        title=f"Offset Importances — {locus_label}",
        xlabel="Mean RF Feature Importance",
        path=os.path.join(locus_output_dir, f"offset_importances_{label}.png")
    )

    # Save locus predictions
    pd.DataFrame({
        "sample":   common_samples,
        "true_age": meta_y,
        "pred_age": meta_oof,
        "error":    meta_oof - meta_y,
        "abs_error":np.abs(meta_oof - meta_y)
    }).to_csv(
        os.path.join(locus_output_dir, f"predictions_{label}.csv"), index=False
    )

    # Save offset summary plot
    _plot_offset_summary(offset_results, label, locus_label, locus_output_dir)

    # Save locus 4-panel summary plot
    _plot_predictions(
        meta_y, meta_oof, locus_mae, locus_corr, locus_bias,
        title=f"Locus Meta-learner ({label}) — {locus_label}",
        label=f"{label}",
        n_samples=len(common_samples),
        output_dir=locus_output_dir
    )

    return common_samples, meta_oof, offset_results


# ─────────────────────────────────────────────
# LEVEL 3 — genome meta-learner
# ─────────────────────────────────────────────
def run_genome_meta_learner(locus_results, age_map, label, output_dir):
    """
    Level 3: stack locus OOF predictions and train genome meta-learner.
    locus_results: list of (locus_label, common_samples, locus_oof) tuples
    """
    print(f"\n{'='*60}")
    print(f"  GENOME META-LEARNER ({label} props)")
    print(f"{'='*60}")

    # Union of samples across all loci — missing locus predictions filled with
    # that locus mean (standard practice for ensemble with incomplete coverage)
    valid_results = [(r[0], r[1], r[2]) for r in locus_results if r[1] is not None]
    if not valid_results:
        print("  No loci available for genome meta-learner.")
        return None, None

    # Build index maps once per locus for O(1) sample lookup
    index_maps = [{s: i for i, s in enumerate(r[1])} for r in valid_results]

    # Union of all samples that appear in at least one locus
    all_samples = sorted(set(s for r in valid_results for s in r[1])
                         & set(age_map.keys()))
    print(f"  Samples in at least one locus : {len(all_samples)}")

    if len(all_samples) < MIN_SAMPLES_PER_OFFSET:
        print("  Too few samples for genome meta-learner.")
        return None, None

    # Stack locus OOF predictions — fill missing with locus mean
    cols = []
    for r, idx_map in zip(valid_results, index_maps):
        locus_mean = float(np.mean(r[2]))
        col = np.array(
            [r[2][idx_map[s]] if s in idx_map else locus_mean
             for s in all_samples],
            dtype=np.float32
        )
        cols.append(col)
    genome_X = np.column_stack(cols)

    common_samples = all_samples
    genome_y      = np.array([age_map[s] for s in common_samples], dtype=np.float32)
    genome_groups = np.array([get_dog_id(s) for s in common_samples])
    genome_oof    = np.full(len(genome_y), np.nan, dtype=np.float32)

    # Sample weights: inverse variance across locus predictions
    # Samples where all loci agree (low variance) get upweighted
    locus_var            = genome_X.var(axis=1) + 1e-8
    genome_weights       = 1.0 / locus_var
    genome_weights       = genome_weights / genome_weights.sum() * len(genome_weights)

    logo                 = LeaveOneGroupOut()
    genome_importances   = []
    for train_idx, test_idx in logo.split(genome_X, genome_y, groups=genome_groups):
        model = RandomForestRegressor(**RF_PARAMS)
        model.fit(
            genome_X[train_idx],
            np.log1p(genome_y[train_idx]),
            sample_weight=genome_weights[train_idx]
        )
        preds = np.clip(np.expm1(model.predict(genome_X[test_idx])), 0, None)
        genome_oof[test_idx] = preds
        genome_importances.append(model.feature_importances_)

    genome_mae  = mean_absolute_error(genome_y, genome_oof)
    genome_corr = np.corrcoef(genome_y, genome_oof)[0, 1]
    genome_bias = (genome_oof - genome_y).mean()

    print(f"\n  Genome meta-learner: MAE={genome_mae:.3f}  "
          f"r={genome_corr:.3f}  bias={genome_bias:.3f}  "
          f"n={len(common_samples)}")

    # Save locus importances
    locus_labels = [r[0] for r in valid_results]
    locus_imp_df = pd.DataFrame({
        "locus":      locus_labels,
        "importance": np.mean(genome_importances, axis=0)
    }).sort_values("importance", ascending=False)
    locus_imp_df.to_csv(
        os.path.join(output_dir, f"locus_importances_{label}.csv"), index=False
    )
    print(f"\n  Locus importances (genome meta-learner):")
    for _, row in locus_imp_df.iterrows():
        print(f"    {row['locus']:30s}  importance={row['importance']:.4f}")
    _plot_importances(
        locus_imp_df["locus"].tolist(),
        locus_imp_df["importance"].tolist(),
        title=f"Locus Importances — Genome Meta-learner ({label})",
        xlabel="Mean RF Feature Importance",
        path=os.path.join(output_dir, f"locus_importances_{label}.png")
    )

    # Save genome predictions
    pred_path = os.path.join(output_dir, f"predictions_genome_{label}.csv")
    try:
        pd.DataFrame({
            "sample":   common_samples,
            "true_age": genome_y,
            "pred_age": genome_oof,
            "error":    genome_oof - genome_y,
            "abs_error":np.abs(genome_oof - genome_y)
        }).to_csv(pred_path, index=False)
        print(f"  Saved: {pred_path}")
    except Exception as e:
        print(f"  ERROR saving predictions: {e}")

    try:
        _plot_predictions(
            genome_y, genome_oof, genome_mae, genome_corr, genome_bias,
            title=f"Genome Meta-learner ({label} props) — {len(valid_results)} loci",
            label=f"genome_{label}",
            n_samples=len(common_samples),
            output_dir=output_dir
        )
    except Exception as e:
        print(f"  ERROR saving genome plot: {e}")

    return genome_y, genome_oof


# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
def _plot_importances(labels, importances, title, xlabel, path):
    """Horizontal bar chart of feature importances."""
    fig, ax = plt.subplots(figsize=(9, max(4, len(labels) * 0.35)))
    y = range(len(labels))
    ax.barh(y, importances, color="steelblue", edgecolor="k", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8, fontfamily="monospace")
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_offset_summary(offset_results, label, locus_label, output_dir):
    df = pd.DataFrame([{
        "strand": r["strand"], "offset": r["offset"],
        "mae": r["mae"], "corr": r["corr"]
    } for r in offset_results])

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)
    fig.suptitle(f"Per-Offset Performance ({label}) — {locus_label}",
                 fontsize=11, fontweight="bold")

    for ax, metric, ylabel in zip(axes, ["mae", "corr"],
                                  ["MAE (years)", "Pearson r"]):
        for strand, grp in df.groupby("strand"):
            grp = grp.sort_values("offset")
            ax.plot(grp["offset"], grp[metric], marker="o", label=f"{strand}")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Offset")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"offset_summary_{label}.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


def _plot_predictions(true, pred, mae, corr, bias, title, label,
                      n_samples, output_dir):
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
               label="+-1.96 SD")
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
    fig.savefig(os.path.join(output_dir, f"summary_{label}.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved: summary_{label}.png")


def _plot_locus_comparison(locus_summary, label, output_dir):
    """Bar chart comparing MAE and r across loci."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Per-Locus Performance ({label} props)",
                 fontsize=12, fontweight="bold")

    loci  = locus_summary["locus"]
    x     = range(len(loci))

    axes[0].bar(x, locus_summary["mae"], color="steelblue", edgecolor="k")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(loci, rotation=45, ha="right", fontsize=8)
    axes[0].set_ylabel("MAE (years)")
    axes[0].set_title("MAE per locus (lower = better)")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, locus_summary["corr"], color="darkorange", edgecolor="k")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(loci, rotation=45, ha="right", fontsize=8)
    axes[1].set_ylabel("Pearson r")
    axes[1].set_title("Pearson r per locus (higher = better)")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"locus_comparison_{label}.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Locus comparison plot saved.")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kmer_file",  type=str,
                        default="../methylation/combined_kmer_props.tsv")
    parser.add_argument("--top_n",      type=int, default=TOP_N_CPGS)
    parser.add_argument("--use_log",    action="store_true",
                        help="Use log proportions instead of linear")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    if args.output_dir:
        output_dir = args.output_dir
    else:
        from datetime import datetime
        job_id    = os.environ.get("JOB_ID", "local")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"runs/ensemble_multilocus_{timestamp}_job{job_id}"

    os.makedirs(output_dir, exist_ok=True)

    import shutil
    shutil.copy(__file__, os.path.join(output_dir, "ensemble_multilocus_snapshot.py"))

    label = "log" if args.use_log else "linear"

    print(f"\n=== Multi-Locus Hierarchical Ensemble Clock ===")
    print(f"  Kmer file  : {args.kmer_file}")
    print(f"  Top N loci : {args.top_n}")
    print(f"  Props      : {label}")
    print(f"  Output dir : {output_dir}\n")

    age_map         = load_ages(ORDERED_AGE)
    loci, loci_df   = load_top_loci(CORR_FILE, args.top_n, MIN_DIST)
    loci_df.to_csv(os.path.join(output_dir, "selected_loci.csv"), index=False)

    # Load all loci data in one pass
    all_df   = load_all_loci_data(args.kmer_file, loci, age_map)
    prop_col = next((c for c in all_df.columns if "prop" in c), "proportion")

    # ── Level 1 + 2: per locus ────────────────────────────────
    locus_results  = []   # (locus_label, common_samples, locus_oof)
    locus_summary  = []

    for chrom, pos in loci:
        locus_label    = f"{chrom}:{pos}"
        locus_df       = all_df[(all_df["chrom"] == chrom) &
                                (all_df["pos"] == pos)].copy()

        if locus_df.empty:
            print(f"  No data for {locus_label}, skipping.")
            continue

        locus_out = os.path.join(output_dir, locus_label.replace(":", "_"))

        common_samples, locus_oof, offset_results = run_locus_pipeline(
            locus_df, prop_col, age_map, locus_label,
            use_log=args.use_log, locus_output_dir=locus_out
        )

        if common_samples is None:
            continue

        locus_results.append((locus_label, common_samples, locus_oof))

        locus_y   = np.array([age_map[s] for s in common_samples])
        locus_mae = mean_absolute_error(locus_y, locus_oof)
        locus_corr= np.corrcoef(locus_y, locus_oof)[0, 1]
        locus_summary.append({
            "locus": locus_label,
            "n":     len(common_samples),
            "mae":   locus_mae,
            "corr":  locus_corr
        })

    # Save locus summary
    locus_summary_df = pd.DataFrame(locus_summary)
    locus_summary_df.to_csv(
        os.path.join(output_dir, f"locus_summary_{label}.csv"), index=False
    )
    _plot_locus_comparison(locus_summary_df, label, output_dir)

    # ── Level 3: genome meta-learner ─────────────────────────
    genome_true, genome_pred = run_genome_meta_learner(
        locus_results, age_map, label, output_dir
    )

    # ── Final summary ─────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  FINAL SUMMARY  ({label} props, {len(locus_results)} loci)")
    print(f"{'='*60}")
    print(f"\n  Per-locus results:")
    for row in locus_summary:
        print(f"    {row['locus']:30s}  MAE={row['mae']:.3f}  r={row['corr']:.3f}")
    if genome_true is not None:
        g_mae  = mean_absolute_error(genome_true, genome_pred)
        g_corr = np.corrcoef(genome_true, genome_pred)[0, 1]
        print(f"\n  Genome meta-learner: MAE={g_mae:.3f}  r={g_corr:.3f}")
    print(f"{'='*60}")
    print(f"\nOutputs saved to: {output_dir}/")
    print(f"  selected_loci.csv")
    print(f"  locus_summary_{label}.csv")
    print(f"  locus_comparison_{label}.png")
    print(f"  predictions_genome_{label}.csv")
    print(f"  summary_genome_{label}.png")
    print(f"  <locus>/ — per-locus subfolder with offset summaries and plots")
    print("\nDone.\n")


if __name__ == "__main__":
    main()

