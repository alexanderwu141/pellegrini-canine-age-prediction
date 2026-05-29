#!/usr/bin/env python3

import pysam
import sys
import csv
from collections import defaultdict


def load_top_cpgs(cpg_file, top_n):

    cpgs = []

    with open(cpg_file) as f:
        for i, line in enumerate(f):

            if i >= top_n:
                break

            chrom_pos = line.strip().split()[0]
            chrom, pos = chrom_pos.split(":")

            cpgs.append((chrom, int(pos) - 1))

    return cpgs


def extract_kmers(read, k, target_pos):

    seq = read.query_sequence
    ref_positions = read.get_reference_positions()

    for i in range(len(seq) - k + 1):

        window = ref_positions[i:i+k]

        if None in window:
            continue

        if target_pos in window:
            yield seq[i:i+k]


def run(bam_path, cpg_file, k, top_n, output):

    print("Loading CpGs...")

    cpgs = load_top_cpgs(cpg_file, top_n)

    print(f"Using {len(cpgs)} CpG sites")

    bam = pysam.AlignmentFile(bam_path, "rb")

    counts = defaultdict(lambda: defaultdict(int))

    for chrom, pos in cpgs:

        print(f"Processing {chrom}:{pos+1}")

        start = max(0, pos - k)
        end = pos + k

        for read in bam.fetch(chrom, start, end):

            if read.is_unmapped:
                continue

            for kmer in extract_kmers(read, k, pos):
                counts[(chrom, pos)][kmer] += 1


    with open(output, "w") as f:

        writer = csv.writer(f, delimiter="\t")

        writer.writerow(["chrom", "pos", "kmer", "count"])

        for (chrom, pos), kmers in counts.items():

            for kmer, count in kmers.items():

                writer.writerow([chrom, pos + 1, kmer, count])


def main():

    if len(sys.argv) != 6:

        print("Usage:")
        print("python bam_kmers_top_cpgs.py <bam> <cpg_file> <k> <top_n> <output.tsv>")
        sys.exit(1)

    bam = sys.argv[1]
    cpg_file = sys.argv[2]
    k = int(sys.argv[3])
    top_n = int(sys.argv[4])
    output = sys.argv[5]

    run(bam, cpg_file, k, top_n, output)


if __name__ == "__main__":
    main()
