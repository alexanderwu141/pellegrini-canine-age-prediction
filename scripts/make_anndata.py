import pandas as pd
import anndata as ad

files = [
    "DTH10-kmers10.tsv",
    "DTH11-kmers10.tsv",
    "DTH12-kmers10.tsv"
]

dfs = []
sample_names = []

for f in files:
    name = f.replace("-kmers10.tsv", "")
    sample_names.append(name)
    
    df = pd.read_csv(f, sep="\t", header=None, names=["pos", "kmer", "count"])
    df["feature"] = df["pos"].astype(str) + "_" + df["kmer"]
    df = df.set_index("feature")[["count"]]
    df.columns = [name]
    dfs.append(df)

# Merge all samples
combined = pd.concat(dfs, axis=1).fillna(0)

# Transpose → samples x features
X = combined.T

# Create AnnData
adata = ad.AnnData(X)

# Save
adata.write("kmers_k10.h5ad")

print("Saved kmers_k10.h5ad")

