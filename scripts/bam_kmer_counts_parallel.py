# -*- coding: utf-8 -*-
#!/usr/bin/env python3
"""
bam_kmer_counts_parallel.py

Parallel, memory-safe streaming BAM k-mer counter.
Processes chromosomes in parallel (one per worker).
Uses two-level dictionary: counts[pos][kmer] for better memory locality.

Designed for large BAM files on HPC clusters.
"""

import csv
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool, cpu_count

try:
    import pysam
except ImportError:
    sys.exit("ERROR: pysam is required. pip install pysam")


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _get_query_to_ref(read):
    query_to_ref = []
    ref_pos = read.reference_start

    for op, length in read.cigartuples:
        if op in (0, 7, 8):  # M, =, X
            for _ in range(length):
                query_to_ref.append(ref_pos)
                ref_pos += 1
        elif op in (1, 4):  # I, S
            query_to_ref.extend([None] * length)
        elif op in (2, 3):  # D, N
            ref_pos += length

    return query_to_ref


def _extract_kmers(read, k):
    seq = read.query_sequence
    q2r = _get_query_to_ref(read)
    n = len(seq)

    for i in range(n - k + 1):
        ref_positions = q2r[i:i + k]
        if any(p is None for p in ref_positions):
            continue
        if ref_positions[-1] - ref_positions[0] != k - 1:
            continue
        yield ref_positions[0], seq[i:i + k]


# ─────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────

def _checkpoint_dir(output):
    return os.path.splitext(output)[0] + "_checkpoints"

def _chrom_tsv(chrom, checkpoint_dir):
    return os.path.join(checkpoint_dir, f"{chrom}.tsv")

def _completed_chroms(checkpoint_dir):
    if not os.path.exists(checkpoint_dir):
        return set()
    return {
        os.path.splitext(f)[0]
        for f in os.listdir(checkpoint_dir)
        if f.endswith(".tsv")
    }


# ─────────────────────────────────────────────────────────────
# Worker (parallel per chromosome)
# ─────────────────────────────────────────────────────────────

def _process_chrom_worker(args):
    (
        bam_path, chrom, k, out_tsv,
        skip_secondary, skip_supplementary,
        skip_duplicates, min_count
    ) = args

    start_time = time.time()
    counts = defaultdict(lambda: defaultdict(int))
    n_reads = 0

    with pysam.AlignmentFile(bam_path, "rb") as bam:
        for read in bam.fetch(chrom):
            if read.is_unmapped: continue
            if skip_secondary and read.is_secondary: continue
            if skip_supplementary and read.is_supplementary: continue
            if skip_duplicates and read.is_duplicate: continue
            if read.cigartuples is None: continue

            for pos, kmer in _extract_kmers(read, k):
                counts[pos][kmer] += 1

            n_reads += 1

    # Write to disk
    with open(out_tsv, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")

        for pos in sorted(counts.keys()):
            for kmer, count in counts[pos].items():
                if count >= min_count:
                    writer.writerow((pos + 1, kmer, count))

    del counts  # free memory immediately

    elapsed = time.time() - start_time
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)

    print(f"{chrom}: {n_reads:,} reads processed | {mins}m {secs:02d}s")

    return chrom


# ─────────────────────────────────────────────────────────────
# Merge results
# ─────────────────────────────────────────────────────────────

def _merge(all_chroms, checkpoint_dir, output):
    print("\nMerging chromosome files...")
    with open(output, "w", newline="") as out_f:
        writer = csv.writer(out_f, delimiter="\t")
        writer.writerow(["chrom", "pos", "kmer", "count"])

        for chrom in all_chroms:
            tsv = _chrom_tsv(chrom, checkpoint_dir)
            if not os.path.exists(tsv):
                continue

            with open(tsv, "r") as in_f:
                for line in in_f:
                    pos, kmer, count = line.strip().split("\t")
                    writer.writerow([chrom, pos, kmer, count])

    print(f"Final output written to: {output}")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def run(bam, k, output,
        min_count=1,
        skip_secondary=True,
        skip_supplementary=True,
        skip_duplicates=False,
        n_cores=1):

    ckpt_dir = _checkpoint_dir(output)
    os.makedirs(ckpt_dir, exist_ok=True)

    already_done = _completed_chroms(ckpt_dir)

    with pysam.AlignmentFile(bam, "rb") as b:
        all_chroms = [sq["SN"] for sq in b.header.to_dict()["SQ"]]

    todo = [c for c in all_chroms if c not in already_done]

    print(f"BAM          : {bam}")
    print(f"k            : {k}")
    print(f"cores        : {n_cores}")
    print(f"remaining    : {len(todo)}")
    print(f"checkpoints  : {ckpt_dir}")
    print()

    args_list = [
        (
            bam, chrom, k,
            _chrom_tsv(chrom, ckpt_dir),
            skip_secondary, skip_supplementary,
            skip_duplicates, min_count
        )
        for chrom in todo
    ]

    with Pool(processes=n_cores) as pool:
        pool.map(_process_chrom_worker, args_list)

    _merge(all_chroms, ckpt_dir, output)


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Usage: python bam_kmer_counts_parallel.py <bam> <k> <output.tsv> <cores> [min_count]")
        sys.exit(1)

    run(
        bam=sys.argv[1],
        k=int(sys.argv[2]),
        output=sys.argv[3],
        n_cores=int(sys.argv[4]),
        min_count=int(sys.argv[5]) if len(sys.argv) > 5 else 1,
    )

