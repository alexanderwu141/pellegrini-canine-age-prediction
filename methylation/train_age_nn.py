"""
Epigenetic Age Prediction — MAgeNet-style Pipeline
Adapted for canine bisulfite sequencing data (CGmap / kmer proportions)

Input files (edit paths in CONFIG):
  combined_kmer_props.tsv    : sample  chrom  pos  kmer  count  proportion
  sorted_correlations.tsv    : chr21:49133870  0.875878   (no header)
  ages.txt                   : one age per line, no header, no sample IDs
  matrix_samples_clean.txt   : one sample ID per line, same order as ages.txt

Reference:
  Nudel et al. "Time is encoded by methylation changes at clustered CpG sites"
"""

import os
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import ElasticNet
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG — edit these paths
# ─────────────────────────────────────────────
KMER_FILE       = "combined_kmer_props.tsv"
CORR_FILE       = "sorted_correlations.tsv"
AGES_FILE       = "ages.txt"
SAMPLES_FILE    = "matrix_samples_clean.txt"

TOP_N_LOCI      = 500
MIN_CORR        = 0.2
MIN_PROP_THRESH = 1e-4

HIDDEN_SIZES    = [256, 256, 128, 64]
DROPOUT         = 0.4
LEARNING_RATE   = 1e-3
BATCH_SIZE      = 16
EPOCHS          = 200
PATIENCE        = 30
SEED            = 42

OUTPUT_DIR      = "nn_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)


# ─────────────────────────────────────────────
# 1. LOAD AGES
# ages.txt: one age per line, no header, no IDs
# matrix_samples_clean.txt: one sample ID per line, same order
# ─────────────────────────────────────────────
def load_ages(ages_path, samples_path):
    ages    = pd.read_csv(ages_path,    header=None, names=["age"])["age"].tolist()
    samples = pd.read_csv(samples_path, header=None, names=["sample"])["sample"].tolist()

    if len(ages) != len(samples):
        raise ValueError(
            f"Mismatch: {len(ages)} ages in {ages_path} but "
            f"{len(samples)} samples in {samples_path}. "
            "Files must be the same length and in the same order."
        )

    age_map = {s: float(a) for s, a in zip(samples, ages)}
    vals = list(age_map.values())
    print(f"Loaded {len(age_map)} samples  "
          f"(age range: {min(vals):.1f} to {max(vals):.1f} yrs)")
    return age_map


# ─────────────────────────────────────────────
# 2. SELECT TOP AGE-CORRELATED LOCI
# sorted_correlations.tsv: chr21:49133870  0.875878  (no header)
# ─────────────────────────────────────────────
def load_top_loci(path, top_n=TOP_N_LOCI, min_corr=MIN_CORR):
    df = pd.read_csv(path, sep=r"\s+", header=None, names=["coord", "correlation"])
    df["abs_corr"] = df["correlation"].abs()
    df = df[df["abs_corr"] >= min_corr].nlargest(top_n, "abs_corr")

    split       = df["coord"].str.rsplit(":", n=1, expand=True)
    df["chrom"] = split[0]
    df["pos"]   = split[1].astype(int)

    loci = set(zip(df["chrom"], df["pos"]))
    print(f"Selected {len(loci)} loci  (|r| >= {min_corr}, top {top_n} requested)")
    return loci


# ─────────────────────────────────────────────
# 3. BUILD FEATURE MATRIX FROM KMER PROPORTIONS
# ─────────────────────────────────────────────
def build_feature_matrix(kmer_file, loci_set, age_map):
    print(f"\nReading {kmer_file} ...")
    print("(Streaming large file — may take 1-2 minutes)")

    chunks = []
    for chunk in pd.read_csv(kmer_file, sep=r"\s+", chunksize=500_000):
        chunk.columns = [c.strip().lower() for c in chunk.columns]
        chunk["pos"] = chunk["pos"].astype(int)
        mask = [coord in loci_set for coord in zip(chunk["chrom"], chunk["pos"])]
        filtered = chunk[mask]
        if len(filtered):
            chunks.append(filtered)

    if not chunks:
        raise ValueError(
            "No kmer rows matched the selected loci.\n"
            "Check chromosome naming matches between files (e.g. 'chr21' vs '21')."
        )

    df = pd.concat(chunks, ignore_index=True)
    print(f"  Retained {len(df):,} kmer rows across {df['sample'].nunique()} samples")

    prop_col = next((c for c in df.columns if "prop" in c), "proportion")
    df = df[df[prop_col] >= MIN_PROP_THRESH]
    df = df[df["sample"].isin(age_map)]

    n_samples = df["sample"].nunique()
    print(f"  Samples with both kmer data and age label: {n_samples}")

    if n_samples == 0:
        raise ValueError(
            "No samples overlap between kmer file and age map.\n"
            "Check sample IDs match between matrix_samples_clean.txt "
            "and combined_kmer_props.tsv."
        )

    df["feature"] = df["chrom"] + ":" + df["pos"].astype(str) + ":" + df["kmer"]

    pivot = df.pivot_table(
        index="sample",
        columns="feature",
        values=prop_col,
        aggfunc="mean",
        fill_value=0.0
    )

    X             = pivot.values.astype(np.float32)
    y             = np.array([age_map[s] for s in pivot.index], dtype=np.float32)
    feature_names = list(pivot.columns)
    samples       = list(pivot.index)

    print(f"\nFeature matrix: {X.shape[0]} samples x {X.shape[1]} features")
    return X, y, samples, feature_names


# ─────────────────────────────────────────────
# 4. GROUP-AWARE SPLIT
# Strips R0/R1/R2 suffix to get dog ID, then
# ensures all replicates of a dog go entirely
# into train, val, or test — never split across.
# ─────────────────────────────────────────────
def group_aware_split(X, y, samples):
    def get_dog_id(sample_id):
        return re.sub(r'R\d+$', '', sample_id)

    groups = np.array([get_dog_id(s) for s in samples])
    n_dogs = len(set(groups))
    print(f"\n{len(samples)} samples from {n_dogs} unique dogs")

    # First split: hold out 15% of dogs as test
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    temp_idx, test_idx = next(gss.split(X, y, groups=groups))

    # Second split: hold out 18% of remaining dogs as val
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.18, random_state=SEED)
    train_idx, val_idx = next(gss2.split(
        X[temp_idx], y[temp_idx], groups=groups[temp_idx]
    ))
    train_idx = temp_idx[train_idx]
    val_idx   = temp_idx[val_idx]

    print(f"Split:  {len(train_idx)} train  /  {len(val_idx)} val  /  {len(test_idx)} test")
    print(f"        ({len(set(groups[train_idx]))} / "
          f"{len(set(groups[val_idx]))} / "
          f"{len(set(groups[test_idx]))}) unique dogs")

    return (X[train_idx], y[train_idx],
            X[val_idx],   y[val_idx],
            X[test_idx],  y[test_idx])


# ─────────────────────────────────────────────
# 5. NEURAL NETWORK
# ─────────────────────────────────────────────
class AgeNet(nn.Module):
    def __init__(self, input_dim, hidden_sizes, dropout):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_sizes:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_model(X_train, y_train, X_val, y_val, input_dim):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nTraining on: {device}")

    model     = AgeNet(input_dim, HIDDEN_SIZES, DROPOUT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.99))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    criterion = nn.MSELoss()

    train_ds = TensorDataset(
        torch.tensor(X_train, device=device),
        torch.tensor(y_train, device=device)
    )
    loader  = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    X_val_t = torch.tensor(X_val, device=device)

    best_val_mae   = float("inf")
    best_weights   = None
    patience_count = 0
    history        = {"train_loss": [], "val_mae": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(xb)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t).cpu().numpy()
        val_mae = mean_absolute_error(y_val, val_pred)
        scheduler.step(val_mae)

        history["train_loss"].append(total_loss / len(train_ds))
        history["val_mae"].append(val_mae)

        if val_mae < best_val_mae:
            best_val_mae   = val_mae
            best_weights   = {k: v.clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1

        if epoch % 20 == 0:
            print(f"  Epoch {epoch:4d}  train_loss={total_loss/len(train_ds):.4f}  "
                  f"val_MAE={val_mae:.3f} yrs")

        if patience_count >= PATIENCE:
            print(f"  Early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_weights)
    print(f"  Best val MAE: {best_val_mae:.3f} yrs")
    return model, history


# ─────────────────────────────────────────────
# 6. EVALUATION & PLOTS
# ─────────────────────────────────────────────
def evaluate_and_plot(model, X_test, y_test, history, label="test"):
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_test, device=device)).cpu().numpy()

    mae  = mean_absolute_error(y_test, preds)
    corr = np.corrcoef(y_test, preds)[0, 1]
    print(f"\n{'='*45}")
    print(f"  {label.upper()} set  |  MAE = {mae:.3f} yrs  |  r = {corr:.3f}")
    print(f"{'='*45}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax = axes[0]
    ax.scatter(y_test, preds, alpha=0.7, edgecolors="k", linewidths=0.5)
    mn = min(y_test.min(), preds.min())
    mx = max(y_test.max(), preds.max())
    ax.plot([mn, mx], [mn, mx], "r--", label="Perfect prediction")
    ax.set_xlabel("Chronological Age (years)")
    ax.set_ylabel("Predicted Age (years)")
    ax.set_title(f"AgeNet  {label} set\nMAE={mae:.2f} yrs,  r={corr:.3f}")
    ax.legend()

    ax = axes[1]
    ax.plot(history["val_mae"], label="Validation MAE", color="steelblue")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE (years)")
    ax.set_title("Training Curve")
    ax.legend()

    plt.tight_layout()
    outpath = os.path.join(OUTPUT_DIR, f"age_prediction_{label}.png")
    plt.savefig(outpath, dpi=150)
    print(f"  Plot saved: {outpath}")
    plt.close()

    pred_df = pd.DataFrame({
        "true_age": y_test,
        "pred_age": preds,
        "error":    preds - y_test
    })
    pred_df.to_csv(os.path.join(OUTPUT_DIR, f"predictions_{label}.csv"), index=False)
    return mae, corr


# ─────────────────────────────────────────────
# 7. ELASTICNET BASELINE
# ─────────────────────────────────────────────
def run_baseline(X_train, y_train, X_test, y_test):
    clf   = ElasticNet(max_iter=10000, random_state=SEED)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    corr  = np.corrcoef(y_test, preds)[0, 1]
    print(f"\n  ElasticNet baseline  |  MAE = {mae:.3f} yrs  |  r = {corr:.3f}")
    return mae


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n=== Epigenetic Age Prediction Pipeline (canine) ===\n")

    age_map  = load_ages(AGES_FILE, SAMPLES_FILE)
    loci_set = load_top_loci(CORR_FILE, top_n=TOP_N_LOCI, min_corr=MIN_CORR)
    X, y, samples, feature_names = build_feature_matrix(KMER_FILE, loci_set, age_map)

    X_train, y_train, X_val, y_val, X_test, y_test = group_aware_split(X, y, samples)

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val   = scaler.transform(X_val).astype(np.float32)
    X_test  = scaler.transform(X_test).astype(np.float32)

    run_baseline(X_train, y_train, X_test, y_test)

    print(f"\nAgeNet architecture: {HIDDEN_SIZES}  dropout={DROPOUT}")
    model, history = train_model(X_train, y_train, X_val, y_val, X_train.shape[1])

    evaluate_and_plot(model, X_test, y_test, history, label="test")

    model_path = os.path.join(OUTPUT_DIR, "agenet_model.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "scaler_mean":      scaler.mean_,
        "scaler_scale":     scaler.scale_,
        "feature_names":    feature_names,
        "hidden_sizes":     HIDDEN_SIZES,
        "dropout":          DROPOUT,
    }, model_path)
    print(f"\nModel saved: {model_path}")
    print("Done.\n")


if __name__ == "__main__":
    main()

