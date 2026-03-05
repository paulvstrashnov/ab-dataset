#!/usr/bin/env python3
"""Integrity check: verify every CSV entry has a corresponding PDB file on disk."""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd


def check_dataset(data_dir: str) -> bool:
    """Return True if all CSV entries have corresponding files; False otherwise."""
    data_dir = os.path.abspath(data_dir)
    sabdab_csv = os.path.join(data_dir, "sabdab_splits.csv")
    oas_csv = os.path.join(data_dir, "oas_splits.csv")

    ok = True

    # --- SAbDab ---
    sabdab_df = pd.read_csv(sabdab_csv)
    sabdab_dir = os.path.join(data_dir, "sabdab")

    # Files present on disk
    disk_sabdab = {
        e.name[:-4]  # strip .pdb
        for e in os.scandir(sabdab_dir)
        if e.is_file() and e.name.endswith(".pdb")
    }
    csv_sabdab = set(sabdab_df["pdbid"].unique())

    missing_sabdab = sorted(csv_sabdab - disk_sabdab)
    extra_sabdab = disk_sabdab - csv_sabdab

    if missing_sabdab:
        ok = False
        n = len(missing_sabdab)
        print(f"[ERROR] SAbDab: {n} files in CSV but missing on disk:")
        for pid in missing_sabdab:
            print(f"  sabdab/{pid}.pdb")
    else:
        print(f"[OK]    SAbDab: all {len(csv_sabdab)} CSV pdbids present on disk")

    print(f"        SAbDab extra (on disk, not in CSV): {len(extra_sabdab)}")

    # Per-split counts
    for split, grp in sabdab_df.groupby("split"):
        print(f"        SAbDab split={split}: {len(grp)} entries")

    # --- OAS ---
    oas_df = pd.read_csv(oas_csv)
    oas_dir = os.path.join(data_dir, "OAS_models", "structures")

    disk_oas = {
        e.name[:-4]
        for e in os.scandir(oas_dir)
        if e.is_file() and e.name.endswith(".pdb")
    }
    csv_oas = set(oas_df["oas_id"].unique())

    missing_oas = sorted(csv_oas - disk_oas)
    extra_oas = disk_oas - csv_oas

    if missing_oas:
        ok = False
        print(f"[ERROR] OAS: {len(missing_oas)} files in CSV but missing on disk:")
        for oid in missing_oas:
            print(f"  OAS_models/structures/{oid}.pdb")
    else:
        print(f"[OK]    OAS: all {len(csv_oas)} CSV oas_ids present on disk")

    print(f"        OAS extra (on disk, not in CSV): {len(extra_oas)}")

    for split, grp in oas_df.groupby("split"):
        print(f"        OAS split={split}: {len(grp)} entries")

    return ok


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check dataset integrity: verify every CSV entry has a PDB file."
    )
    parser.add_argument(
        "--data-dir",
        default="/home/paulvs/Downloads/ab_dataset",
        help="Root of the raw dataset (default: %(default)s)",
    )
    args = parser.parse_args()

    ok = check_dataset(args.data_dir)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
