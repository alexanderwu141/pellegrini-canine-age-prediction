#!/usr/bin/env python3
"""
bam_target_cpg_kmers.py — Extract centered k-mers at multiple offsets

For each target CpG position, extracts k-mers at multiple offsets around
the target CpG. At offset=0 the target CpG is at the center (index k//2).
At offset=+1 the window shifts right by one base, at offset=-1 it shifts
left, etc.

This allows capturing:
  - The target CpG methylation state (offset=0)
  - Neighboring CpG methylation states (offset ±1, ±2, etc.)
  - Different sequence contexts around the locus

Both forward (F) and reverse (R) strand reads are extracted separately.

Forward strand: C at center = methylated, T = unmethylated
Reverse strand: G at center = methylated, A = unmethylated

Output TSV columns:
  chrom  cpg_pos  kmer_start  strand  offset  kmer  count

Usage:
  python bam_target_cpg_kmers.py <bam> <sorted_correlations.tsv> <k> <top_n> <output.tsv> [min_offset] [max_offset]
  
  min_offset: minimum offset (default -2)
  max_offset: maximum offset (default +2)
"""

import sys
import pysam
import csv
import time
from collections import defaultdict


def load_cpgs(cpg_file, top_n):
    """
    Load top N CpG sites from sorted_correlations.tsv.
    Format: chr21:49133870  0.875878  (no header)
    Returns list of (chrom, pos_0based) tuples.
    """
    cpgs = []
    with open(cpg_file) as f:
        for i, line in enumerate(f):
            if i >= top_n:
                break
            chrom_pos = line.strip().split()[0]
            chrom, pos = chrom_pos.split(":")
            cpgs.append((chrom, int(pos) - 1))   # convert to 0-based
    return cpgs


def extract_kmer_at_offset(read, k, target_pos_0based, offset):
    """
    Extract one k-mer per read at a given offset from the target CpG.

    offset=0:  CpG at center (index k//2) — target CpG methylation
    offset=+1: window shifted right by 1 — position k//2-1 is now CpG
    offset=-1: window shifted left by 1  — position k//2+1 is now CpG

    Returns:
      (kmer_start_genomic_pos, kmer_sequence, strand) or None
    """
    if read.query_sequence is None:
        return None
    if read.cigartuples is None:
        return None

    seq           = read.query_sequence
    ref_positions = read.get_reference_positions(full_length=True)

    cpg_offset = k // 2   # center index within kmer

    # Find query index where reference position matches target
    target_query_indices = [
        i for i, rp in enumerate(ref_positions)
        if rp == target_pos_0based
    ]

    if not target_query_indices:
        return None

    cpg_query_idx = target_query_indices[0]

    # Shift the window by offset
    # offset=0:  window starts at cpg_query_idx - cpg_offset
    # offset=+1: window starts at cpg_query_idx - cpg_offset + 1
    # offset=-1: window starts at cpg_query_idx - cpg_offset - 1
    kmer_start_query = cpg_query_idx - cpg_offset + offset
    kmer_end_query   = kmer_start_query + k

    # Check window is within read bounds
    if kmer_start_query < 0 or kmer_end_query > len(seq):
        return None

    # Check all positions in window have valid reference positions
    window_ref_pos = ref_positions[kmer_start_query:kmer_end_query]
    if any(rp is None for rp in window_ref_pos):
        return None

    # Check window is contiguous on the reference (no indels within)
    if window_ref_pos[-1] - window_ref_pos[0] != k - 1:
        return None

    kmer              = seq[kmer_start_query:kmer_end_query]
    kmer_start_genome = window_ref_pos[0] + 1   # convert back to 1-based
    strand            = "R" if read.is_reverse else "F"

    return kmer_start_genome, kmer, strand


def process_bam(bam_path, cpgs, k, output, min_offset=-2, max_offset=2):
    """
    For each target CpG site and each offset in [min_offset, max_offset],
    iterate over reads covering that site and extract the k-mer.
    """
    bam           = pysam.AlignmentFile(bam_path, "rb")
    offsets       = list(range(min_offset, max_offset + 1))
    # key: (chrom, cpg_pos_1based, kmer_start, strand, offset, kmer) -> count
    counts        = defaultdict(int)
    total_reads   = 0
    strand_counts = defaultdict(lambda: {"F": 0, "R": 0})
    start_time    = time.time()

    for chrom, pos_0based in cpgs:
        cpg_pos_1based = pos_0based + 1

        if chrom not in bam.references:
            print(f"  WARNING: {chrom} not in BAM references — skipping")
            continue

        for read in bam.fetch(chrom, pos_0based, pos_0based + 1):
            if read.is_unmapped:
                continue
            if read.is_secondary or read.is_supplementary:
                continue

            strand = "R" if read.is_reverse else "F"
            strand_counts[(chrom, cpg_pos_1based)][strand] += 1

            for offset in offsets:
                result = extract_kmer_at_offset(read, k, pos_0based, offset)
                if result is None:
                    continue
                kmer_start, kmer, strand = result
                counts[(chrom, cpg_pos_1based, kmer_start,
                        strand, offset, kmer)] += 1

            total_reads += 1

    bam.close()

    # Print strand coverage summary
    print(f"  Strand coverage per site:")
    for (chrom, pos), sc in sorted(strand_counts.items()):
        print(f"    {chrom}:{pos:>12}  F={sc['F']:>5}  R={sc['R']:>5}")

    # Write output
    with open(output, "w") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["chrom", "cpg_pos", "kmer_start",
                         "strand", "offset", "kmer", "count"])

        for (chrom, cpg_pos, kmer_start,
             strand, offset, kmer), count in sorted(counts.items()):
            writer.writerow([chrom, cpg_pos, kmer_start,
                             strand, offset, kmer, count])

    elapsed = round(time.time() - start_time, 2)
    print(f"  Reads processed : {total_reads:,}")
    print(f"  Offsets         : {min_offset} to {max_offset} "
          f"({len(offsets)} positions per read)")
    print(f"  Output          : {output}")
    print(f"  Runtime         : {elapsed}s")


def main():
    if len(sys.argv) < 6:
        print("\nUsage:")
        print("  python bam_target_cpg_kmers.py "
              "<bam> <sorted_correlations.tsv> <k> <top_n> <output.tsv> "
              "[min_offset] [max_offset]\n")
        print("  min_offset : leftmost offset (default -2)")
        print("  max_offset : rightmost offset (default +2)")
        print("\nOutput columns: chrom cpg_pos kmer_start strand offset kmer count")
        print("  offset=0  : target CpG at center (index k//2)")
        print("  offset=+1 : window shifted right by 1 base")
        print("  offset=-1 : window shifted left by 1 base")
        sys.exit(1)

    bam        = sys.argv[1]
    cpg_file   = sys.argv[2]
    k          = int(sys.argv[3])
    top_n      = int(sys.argv[4])
    output     = sys.argv[5]
    min_offset = int(sys.argv[6]) if len(sys.argv) > 6 else -2
    max_offset = int(sys.argv[7]) if len(sys.argv) > 7 else 2

    print(f"BAM        : {bam}")
    print(f"k          : {k}  (CpG at center index {k//2} for offset=0)")
    print(f"Top N      : {top_n} CpG sites")
    print(f"Offsets    : {min_offset} to {max_offset}")
    print(f"Strands    : both (F and R tagged separately)")

    cpgs = load_cpgs(cpg_file, top_n)
    print(f"Loaded {len(cpgs)} CpG sites")

    process_bam(bam, cpgs, k, output, min_offset, max_offset)


if __name__ == "__main__":
    main()

