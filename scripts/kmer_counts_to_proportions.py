#!/usr/bin/env python3
"""
kmer_counts_to_proportions.py — Normalize kmer counts to proportions

Handles multi-offset strand-aware format:
  Input:  chrom  cpg_pos  kmer_start  strand  offset  kmer  count
  Output: chrom  cpg_pos  kmer_start  strand  offset  kmer  count  proportion

Proportions are normalized within each (cpg_pos, strand, offset) group so
each strand at each offset position sums to 1.0 independently.

Usage:
  python kmer_counts_to_proportions.py input.tsv output.tsv
"""

import sys
from collections import defaultdict

if len(sys.argv) != 3:
    print("Usage: python kmer_counts_to_proportions.py input.tsv output.tsv")
    sys.exit(1)

input_file  = sys.argv[1]
output_file = sys.argv[2]

data   = []
totals = defaultdict(int)

with open(input_file) as f:
    header = f.readline().strip().split("\t")

    if "offset" in header:
        # New multi-offset strand-aware format
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 7:
                continue
            chrom, cpg_pos, kmer_start, strand, offset, kmer, count = parts
            count = int(count)
            # Normalize within each (cpg_pos, strand, offset) group
            key = (chrom, cpg_pos, strand, offset)
            totals[key] += count
            data.append((chrom, cpg_pos, kmer_start,
                         strand, offset, kmer, count))

        with open(output_file, "w") as out:
            out.write("chrom\tcpg_pos\tkmer_start\tstrand\toffset\t"
                      "kmer\tcount\tproportion\n")
            for chrom, cpg_pos, kmer_start, strand, offset, kmer, count in data:
                key  = (chrom, cpg_pos, strand, offset)
                prop = count / totals[key] if totals[key] > 0 else 0.0
                out.write(f"{chrom}\t{cpg_pos}\t{kmer_start}\t{strand}\t"
                          f"{offset}\t{kmer}\t{count}\t{prop}\n")

    elif "strand" in header:
        # Strand-aware format without offset
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 6:
                continue
            chrom, cpg_pos, kmer_start, strand, kmer, count = parts
            count = int(count)
            key = (chrom, cpg_pos, strand)
            totals[key] += count
            data.append((chrom, cpg_pos, kmer_start, strand, kmer, count))

        with open(output_file, "w") as out:
            out.write("chrom\tcpg_pos\tkmer_start\tstrand\tkmer\t"
                      "count\tproportion\n")
            for chrom, cpg_pos, kmer_start, strand, kmer, count in data:
                key  = (chrom, cpg_pos, strand)
                prop = count / totals[key] if totals[key] > 0 else 0.0
                out.write(f"{chrom}\t{cpg_pos}\t{kmer_start}\t{strand}\t"
                          f"{kmer}\t{count}\t{prop}\n")

    else:
        # Old format fallback (chrom, pos, kmer, count)
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 4:
                continue
            chrom, pos, kmer, count = parts[:4]
            count = int(count)
            key = (chrom, pos)
            totals[key] += count
            data.append((chrom, pos, kmer, count))

        with open(output_file, "w") as out:
            out.write("chrom\tpos\tkmer\tcount\tproportion\n")
            for chrom, pos, kmer, count in data:
                key  = (chrom, pos)
                prop = count / totals[key]
                out.write(f"{chrom}\t{pos}\t{kmer}\t{count}\t{prop}\n")

print(f"Written: {output_file}")

