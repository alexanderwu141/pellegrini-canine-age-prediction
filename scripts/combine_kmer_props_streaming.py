#!/usr/bin/env python3
"""
combine_kmer_props_streaming.py — Line-by-line streaming version.
Reads each prop file one line at a time to avoid memory errors.
"""

import os
import re
import argparse
from collections import defaultdict

def get_base_id(sample_id):
    return re.sub(r'R\d+$', '', sample_id)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", type=str, required=True)
    parser.add_argument("--age_file", type=str, required=True)
    parser.add_argument("--out",      type=str, required=True)
    args = parser.parse_args()

    suffix = "_kmer_props.tsv"

    # Load ages
    age_samples = set()
    base_to_replicates = defaultdict(list)
    with open(args.age_file) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                s = parts[0]
                age_samples.add(s)
                base_to_replicates[get_base_id(s)].append(s)

    # Find prop files
    prop_files = {}
    for f in os.listdir(args.runs_dir):
        if f.endswith(suffix):
            sample_id = f.replace(suffix, "")
            prop_files[sample_id] = os.path.join(args.runs_dir, f)

    print(f"Found {len(prop_files)} prop files")
    print(f"Age file has {len(age_samples)} samples")

    n_exact = 0
    n_expanded = 0
    n_skipped = 0
    first_write = True

    with open(args.out, "w") as out_f:
        for i, (bam_id, fpath) in enumerate(sorted(prop_files.items())):
            base = get_base_id(bam_id)

            if bam_id in age_samples:
                target_ids = [bam_id]
                n_exact += 1
            elif base in base_to_replicates:
                candidates = base_to_replicates[base]
                target_ids = [r for r in candidates if r not in prop_files]
                if not target_ids:
                    n_skipped += 1
                    continue
                n_expanded += 1
                print(f"  Expanding {bam_id} -> {target_ids}")
            else:
                n_skipped += 1
                continue

            # Stream line by line
            try:
                with open(fpath) as in_f:
                    header = in_f.readline().strip()
                    if first_write:
                        out_f.write("sample\t" + header + "\n")
                        first_write = False
                    for line in in_f:
                        line = line.strip()
                        if not line:
                            continue
                        for tid in target_ids:
                            out_f.write(tid + "\t" + line + "\n")
            except Exception as e:
                print(f"  WARNING: could not read {fpath}: {e}")
                n_skipped += 1
                continue

            if (i + 1) % 10 == 0:
                print(f"  Processed {i+1}/{len(prop_files)} files...")

    print(f"\n  Exact matches  : {n_exact}")
    print(f"  Base expanded  : {n_expanded}")
    print(f"  Skipped        : {n_skipped}")
    print(f"\nOutput: {args.out}")
    print("Done.")

if __name__ == "__main__":
    main()
