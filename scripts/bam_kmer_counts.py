#!/usr/bin/env python3
"""
bam_kmer_counts.py — memory-safe streaming version with checkpointing
Processes one chromosome at a time and writes results to disk immediately.
Designed for large BAM files on machines with limited RAM.
"""

import csv
import os
import sys
import time
from collections import defaultdict

try:
    import pysam
except ImportError:
    sys.exit("ERROR: pysam is required.  pip install pysam")


# ─────────────────────────────────────────────────────────────────────────────
# CIGAR / k-mer helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_query_to_ref(read):
    query_to_ref = []
    ref_pos = read.reference_start
    for op, length in read.cigartuples:
        if op in (0, 7, 8):        # M, =, X
            for _ in range(length):
                query_to_ref.append(ref_pos)
                ref_pos += 1
        elif op in (1, 4):         # I, S
            for _ in range(length):
                query_to_ref.append(None)
        elif op in (2, 3):         # D, N
            ref_pos += length
    return query_to_ref


def _extract_kmers(read, k):
    seq   = read.query_sequence
    q2r   = _get_query_to_ref(read)
    n     = len(seq)
    for i in range(n - k + 1):
        ref_positions = q2r[i:i + k]
        if any(p is None for p in ref_positions):
            continue
        if ref_positions[-1] - ref_positions[0] != k - 1:
            continue
        yield ref_positions[0], seq[i:i + k]


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# Process one chromosome — stream to disk
# ─────────────────────────────────────────────────────────────────────────────

def _process_chrom(bam_path, chrom, k, out_tsv,
                   skip_secondary, skip_supplementary, skip_duplicates,
                   min_count, start_time, chrom_idx, total_chroms):
    """
    Count k-mers for one chromosome, then immediately write to a TSV file.
    Memory used = only the counts for this one chromosome at a time.
    """
    counts  = defaultdict(int)
    n_reads = 0
    t_chrom = time.time()

    with pysam.AlignmentFile(bam_path, "rb") as bam:
        for read in bam.fetch(chrom):
            if read.is_unmapped:                               continue
            if skip_secondary    and read.is_secondary:        continue
            if skip_supplementary and read.is_supplementary:   continue
            if skip_duplicates   and read.is_duplicate:        continue
            if read.cigartuples is None:                       continue

            for pos, kmer in _extract_kmers(read, k):
                counts[(pos, kmer)] += 1
            n_reads += 1

            # Print progress every 100k reads
            if n_reads % 100_000 == 0:
                elapsed = time.time() - start_time
                mins    = int(elapsed // 60)
                secs    = int(elapsed % 60)
                print(
                    f"\r  [{chrom_idx}/{total_chroms}] {chrom} — "
                    f"{n_reads:,} reads | "
                    f"total elapsed: {mins}m {secs:02d}s      ",
                    end="", flush=True
                )

    # Write this chromosome's results immediately to disk
    rows = [
        (pos + 1, kmer, count)               # 1-based pos
        for (pos, kmer), count in counts.items()
        if count >= min_count
    ]
    rows.sort()

    with open(out_tsv, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerows(rows)

    # Free memory immediately
    del counts

    chrom_mins = int((time.time() - t_chrom) // 60)
    chrom_secs = int((time.time() - t_chrom) % 60)
    print(
        f"\r  [{chrom_idx}/{total_chroms}] {chrom} — "
        f"{n_reads:,} reads | "
        f"{len(rows):,} kmers written | "
        f"chrom time: {chrom_mins}m {chrom_secs:02d}s ✓      "
    )

    return len(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Merge all chromosome TSVs into final output
# ─────────────────────────────────────────────────────────────────────────────

def _merge(all_chroms, checkpoint_dir, output):
    print("\nMerging chromosome files into final TSV...")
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


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

def run(bam, k, output,
        min_count=1,
        skip_secondary=True,
        skip_supplementary=True,
        skip_duplicates=False):
    """
    Memory-safe streaming version. Processes one chromosome at a time
    and writes results to disk immediately — safe for large BAMs on 8GB RAM.

    Checkpointing: each chromosome is saved as its own TSV in
    output_checkpoints/. If interrupted, re-running skips finished chroms.

    Parameters
    ----------
    bam                : path to BAM file (must be indexed with .bai)
    k                  : k-mer size (int)
    output             : path for final output TSV file
    min_count          : only write k-mers with count >= this (default 1)
    skip_secondary     : skip secondary alignments (default True)
    skip_supplementary : skip supplementary alignments (default True)
    skip_duplicates    : skip duplicate-flagged reads (default False)

    Example
    -------
    from bam_kmer_counts import run
    run("input.bam", k=31, output="output.tsv")
    """
    ckpt_dir     = _checkpoint_dir(output)
    already_done = _completed_chroms(ckpt_dir)
    os.makedirs(ckpt_dir, exist_ok=True)

    with pysam.AlignmentFile(bam, "rb") as b:
        all_chroms = [sq["SN"] for sq in b.header.to_dict()["SQ"]]

    todo = [c for c in all_chroms if c not in already_done]

    print(f"BAM          : {bam}")
    print(f"k            : {k}")
    print(f"total chroms : {len(all_chroms)}")
    print(f"already done : {len(already_done)}  ← skipping these")
    print(f"remaining    : {len(todo)}")
    print(f"min_count    : {min_count}")
    print(f"checkpoints  : {ckpt_dir}")
    print(f"output       : {output}")
    print()

    start_time   = time.time()
    total_chroms = len(all_chroms)

    for i, chrom in enumerate(todo, start=len(already_done) + 1):
        out_tsv = _chrom_tsv(chrom, ckpt_dir)
        _process_chrom(
            bam, chrom, k, out_tsv,
            skip_secondary, skip_supplementary, skip_duplicates,
            min_count, start_time, i, total_chroms
        )

    # Merge all chromosome TSVs into one final file
    _merge(all_chroms, ckpt_dir, output)

    elapsed = time.time() - start_time
    print(f"\nTotal time: {int(elapsed//60)}m {int(elapsed%60):02d}s")
    print(f"Checkpoints kept in: {ckpt_dir}")
    print("(You can delete the checkpoints folder once you're happy with the output)")


# ─────────────────────────────────────────────────────────────────────────────
# Command line
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python bam_kmer_counts.py <bam> <k> <output.tsv> [min_count]")
        sys.exit(1)
    run(
        bam       = sys.argv[1],
        k         = int(sys.argv[2]),
        output    = sys.argv[3],
        min_count = int(sys.argv[4]) if len(sys.argv) > 4 else 1,
    )
