#!/usr/bin/env python3
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

MATRIX  = "/u/project/pellegrini_archive/data/TBS2/dataForMattS/Dog/Matrices/MethMatrixCG-Canine170_20-100.csv.gz"
AGES    = "/u/project/pellegrini/alexwu/test-rubbi/methylation/rubbi_ages.tsv"
OUT     = "/u/project/pellegrini/alexwu/test-rubbi/methylation/sorted_correlations_rubbi.tsv"
MIN_SAMPLES = 30

print("Loading ages...")
age_df = pd.read_csv(AGES, sep="\t", header=None, names=["sample_id", "age"])
age_map = dict(zip(age_df["sample_id"], age_df["age"]))
print(f"  {len(age_map)} samples with ages")

print("Loading methylation matrix...")
mat = pd.read_csv(MATRIX, index_col=0)
print(f"  {mat.shape[0]} samples x {mat.shape[1]} probes")

samples_with_age = [s for s in mat.index if s in age_map]
mat = mat.loc[samples_with_age]
ages = np.array([age_map[s] for s in mat.index])
print(f"  {len(samples_with_age)} samples matched to ages")

print("Computing Spearman correlations...")
results = []
for i, col in enumerate(mat.columns):
    vals = mat[col].values.astype(float)
    mask = ~np.isnan(vals)
    if mask.sum() < MIN_SAMPLES:
        continue
    r, _ = spearmanr(ages[mask], vals[mask])
    coord = col.replace("_", ":", 1)
    results.append((coord, r))
    if (i + 1) % 1000 == 0:
        print(f"  {i+1:,} / {mat.shape[1]:,} probes processed...")

print(f"  {len(results):,} probes with >= {MIN_SAMPLES} samples")
corr_df = pd.DataFrame(results, columns=["coord", "correlation"])
sorted_df = corr_df.reindex(corr_df["correlation"].abs().sort_values(ascending=False).index)
sorted_df.to_csv(OUT, sep="\t", header=False, index=False)
print(f"Saved: {OUT}")
print("Done.")
