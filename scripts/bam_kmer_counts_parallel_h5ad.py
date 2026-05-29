# -*- coding: utf-8 -*-
#!/usr/bin/env python3

"""
bam_kmer_counts_parallel_h5ad.py

Parallel BAM k-mer counter that outputs sparse AnnData (H5AD).
Designed for large BAM files on HPC clusters.
"""

import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from scipy import sparse
import pandas as pd
import anndata as ad

try:
    import pysam
except ImportError:
    sys.exit("ERROR: pysam is required. pip install pysam")


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _get_query_to_ref(read):
    query_to_ref = []
    ref_pos = read.reference_start

    for op, length in read.cigartuples:
        if op in (0, 7, 8):
            for _ in range(length):
                query_to_ref.append(ref_pos)
                ref_pos += 1
        elif op in (1, 4):
            query_to_ref.extend([None] * length)
        elif op in (2, 3):
            ref_pos += length

    return query_to_ref


def _extract_kmers(read, k):
    seq = read.query_sequence
    q2r = _get_query_to_ref(read)
    n = len(seq)

    for i in range(n - k + 1):
        ref_positions = q2r[i:i+k]

        if any(p is None for p in ref_positions):
            continue

        if ref_positions[-1] - ref_positions[0] != k - 1:
            continue

        yield ref_positions[0], seq[i:i+k]


# ─────────────────────────────────────────────
# Worker
# ─────────────────────────────────────────────

def _process_chrom_worker(args):

    bam_path, chrom, k = args

    counts = defaultdict(lambda: defaultdict(int))
    n_reads = 0

    with pysam.AlignmentFile(bam_path, "rb") as bam:

        for read in bam.fetch(chrom):

            if read.is_unmapped:
                continue

            if read.cigartuples is None:
                continue

            for pos, kmer in _extract_kmers(read, k):
                counts[pos][kmer] += 1

            n_reads += 1

    features = []
    values = []

    for pos in counts:

        for kmer, count in counts[pos].items():

            feature = "{}:{}:{}".format(chrom, pos+1, kmer)

            features.append(feature)
            values.append(count)

    return features, values


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def run(bam, k, output, n_cores):

    start_time = time.time()

    with pysam.AlignmentFile(bam, "rb") as b:
        chroms = [sq["SN"] for sq in b.header.to_dict()["SQ"]]

    args = [(bam, c, k) for c in chroms]

    with Pool(n_cores) as pool:
        results = pool.map(_process_chrom_worker, args)

    feature_list = []
    value_list = []

    for features, values in results:
        feature_list.extend(features)
        value_list.extend(values)

    # Build sparse matrix
    rows = np.zeros(len(value_list))
    cols = np.arange(len(value_list))

    X = sparse.csr_matrix((value_list, (rows, cols)))

    # Metadata
    sample = os.path.basename(bam).replace(".bam", "")

    obs = pd.DataFrame(index=[sample])
    var = pd.DataFrame(index=feature_list)

    adata = ad.AnnData(X=X, obs=obs, var=var)

    adata.write(output)

    elapsed = time.time() - start_time
    print(f"\nFinished in {elapsed/60:.1f} minutes")
    print(f"Output: {output}")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":

    if len(sys.argv) < 5:
        print("Usage: python bam_kmer_counts_parallel_h5ad.py <bam> <k> <output.h5ad> <cores>")
        sys.exit(1)

    run(
        bam=sys.argv[1],
        k=int(sys.argv[2]),
        output=sys.argv[3],
        n_cores=int(sys.argv[4]),
    )
