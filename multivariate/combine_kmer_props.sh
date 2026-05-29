#!/usr/bin/env python3
"""
combine_kmer_props.py — Combine per-sample kmer proportion files

Handles the ID mismatch between BAM filenames and ordered_age.tsv:
  - BAM: DT31240411301066        (no replicate suffix)
  - Age: DT31240411301066R0,     (has replicate suffixes)
         DT31240411301066R1

Matching logic:
  1. Exact match: kmer file ID matches age file ID directly
     e.g. DT31240411301081R0 -> DT31240411301081R0
  2. Base match: kmer file has no replicate suffix but age file does
     e.g. DT31240411301066 -> DT31240411301066R0, DT31240411301066R1
     Only duplicates to replicates that do NOT have their own kmer file.
     This prevents R2 from getting artificial duplicated data when only
     R0 and R1 BAM files exist.

Usage:
  python combine_kmer_props.py --k 11 --out ../methylation/combined_kmer_props_k11.tsv
  python combine_kmer_props.py --k 31 --out ../methylation/combined_kmer_props.tsv
"""

import os
import re
import argparse
import pandas as pd
from collections import defaultdict


def get_base_id(sample_id):
    """Strip R0/R1/R2 suffix to get base dog ID."""
    return re.sub(r'R\d+$', '', sample_id)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k",        type=int, required=True,
                        help="K-mer size (11, 21, or 31)")
    parser.add_argument("--runs_dir", type=str,
                        default="/u/project/pellegrini/alexwu/runs",
                        help="Directory containing per-sample kmer prop files")
    parser.add_argument("--age_file", type=str,
                        default="/u/project/pellegrini/alexwu/methylation/ordered_age.tsv",
                        help="ordered_age.tsv with sample IDs and ages")
    parser.add_argument("--out",      type=str, required=True,
                        help="Output combined TSV file path")
    args = parser.parse_args()

    k = args.k

    # Set up paths based on k size
    if k == 31:
        prop_dir = args.runs_dir
        suffix   = "_kmer_props.tsv"
    else:
        prop_dir = os.path.join(args.runs_dir, f"k{k}_props")
        suffix   = f"_kmer_props_k{k}.tsv"

    # Load all sample IDs from ordered_age.tsv
    age_df      = pd.read_csv(args.age_file, sep="\t", header=None,
                              names=["sample", "age"])
    age_samples = set(age_df["sample"])

    # Build mapping: base_id -> list of replicate sample IDs in age file
    base_to_replicates = defaultdict(list)
    for s in age_df["sample"]:
        base_to_replicates[get_base_id(s)].append(s)

    # Find all prop files — keyed by sample ID (filename without suffix)
    prop_files = {}
    for f in os.listdir(prop_dir):
        if f.endswith(suffix):
            sample_id = f.replace(suffix, "")
            prop_files[sample_id] = os.path.join(prop_dir, f)

    print(f"Found {len(prop_files)} prop files for k={k}")
    print(f"Age file has {len(age_samples)} samples")

    # Process each prop file
    all_chunks  = []
    n_exact     = 0
    n_expanded  = 0
    n_skipped   = 0

    for bam_id, fpath in sorted(prop_files.items()):
        base = get_base_id(bam_id)

        if bam_id in age_samples:
            # Case 1: exact match — this sample ID exists directly in age file
            target_ids = [bam_id]
            n_exact += 1

        elif base in base_to_replicates:
            # Case 2: base match — BAM has no replicate suffix but age file does
            # Only assign to replicates that do NOT have their own kmer file
            # This prevents R2 from getting duplicated R0/R1 data when
            # only R0 and R1 BAMs exist
            candidates = base_to_replicates[base]
            target_ids = [
                r for r in candidates
                if r not in prop_files
            ]

            if not target_ids:
                # All replicates have their own kmer files — skip
                n_skipped += 1
                continue

            n_expanded += 1
            print(f"  Expanding {bam_id} -> {target_ids}")

        else:
            # No match in age file
            n_skipped += 1
            continue

        # Read the prop file
        try:
            df = pd.read_csv(fpath, sep="\t")
        except Exception as e:
            print(f"  WARNING: could not read {fpath}: {e}")
            n_skipped += 1
            continue

        # Write rows for each target replicate ID
        for tid in target_ids:
            chunk = df.copy()
            chunk.insert(0, "sample", tid)
            all_chunks.append(chunk)

    print(f"\n  Exact matches  : {n_exact}")
    print(f"  Base expanded  : {n_expanded}")
    print(f"  Skipped        : {n_skipped}")

    if not all_chunks:
        print("ERROR: no data to combine")
        return

    combined = pd.concat(all_chunks, ignore_index=True)
    combined.to_csv(args.out, sep="\t", index=False)

    n_unique = combined["sample"].nunique()
    print(f"\nOutput  : {args.out}")
    print(f"Lines   : {len(combined):,}")
    print(f"Samples : {n_unique}")
    print(f"Header  : {list(combined.columns)}")

    # Report any age-file samples that got no kmer data
    covered   = set(combined["sample"].unique())
    missing   = age_samples - covered
    if missing:
        print(f"\nSamples in age file with no kmer data ({len(missing)}):")
        for s in sorted(missing)[:20]:
            print(f"  {s}")
        if len(missing) > 20:
            print(f"  ... and {len(missing)-20} more")


if __name__ == "__main__":
    main()

