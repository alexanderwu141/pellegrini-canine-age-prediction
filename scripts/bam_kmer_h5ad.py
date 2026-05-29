#!/usr/bin/env python3

import sys

if sys.version_info < (3,8):
    raise RuntimeError("Python 3.8+ required")

try:
    import pysam
    import anndata
    import scipy
except ImportError as e:
    raise ImportError(
        "Required packages missing. Install with:\n"
        "pip install --user pysam anndata scipy"
    ) from e

import argparse
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import pysam
import scipy.sparse as sp
import anndata as ad


def process_read_chunk(args):
    reads, k, chrom = args

    counts = defaultdict(int)

    for read in reads:

        if read.is_unmapped:
            continue

        seq = read.query_sequence
        start = read.reference_start

        if seq is None:
            continue

        for i in range(len(seq) - k + 1):

            kmer = seq[i:i+k]
            pos = start + i

            feature = f"{chrom}:{pos}:{kmer}"

            counts[feature] += 1

    return counts


def merge_counts(dicts):

    merged = defaultdict(int)

    for d in dicts:
        for k, v in d.items():
            merged[k] += v

    return merged


def extract_kmers_parallel(bam_path, k, threads):

    bam = pysam.AlignmentFile(bam_path, "rb")

    reads = list(bam.fetch())
    chrom = bam.get_reference_name(reads[0].reference_id) if reads else "NA"

    chunk_size = max(1, len(reads) // threads)

    chunks = [
        reads[i:i + chunk_size]
        for i in range(0, len(reads), chunk_size)
    ]

    args = [(chunk, k, chrom) for chunk in chunks]

    with Pool(threads) as pool:
        results = pool.map(process_read_chunk, args)

    bam.close()

    return merge_counts(results)


def counts_to_h5ad(feature_counts, sample):

    features = list(feature_counts.keys())
    counts = list(feature_counts.values())

    X = sp.csr_matrix([counts])

    adata = ad.AnnData(X)

    adata.obs_names = [sample]
    adata.var_names = features

    return adata


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--bam", required=True)
    parser.add_argument("--k", type=int, default=31)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--outdir", default="h5ad")

    args = parser.parse_args()

    bam_path = args.bam
    k = args.k
    threads = args.threads
    outdir = args.outdir

    sample = os.path.basename(bam_path).replace(".bam", "")

    os.makedirs(outdir, exist_ok=True)

    print(f"Starting {sample}")
    print(f"BAM: {bam_path}")
    print(f"k={k}")
    print(f"threads={threads}")

    try:

        counts = extract_kmers_parallel(bam_path, k, threads)

        adata = counts_to_h5ad(counts, sample)

        outfile = os.path.join(outdir, f"{sample}.h5ad")

        adata.write_h5ad(outfile)

        print(f"Finished {sample}")
        print(f"Output: {outfile}")

    except Exception as e:

        print("ERROR occurred", file=sys.stderr)
        print(str(e), file=sys.stderr)

        raise


if __name__ == "__main__":
    main()
