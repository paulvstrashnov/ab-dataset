#!/usr/bin/env python3
"""Organize dataset: QC → copy → metadata.csv.

Pass 1: backbone completeness check (parallel) on every CSV entry.
Pass 2: copy QC-passing files, extract sequences, write metadata.csv.

Logs to both stdout and <output-dir>/organize.log.
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

# Project root on sys.path so ab_dataset package is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ab_dataset.parser import (  # noqa: E402
    AA_1LETTER,
    check_backbone_completeness,
    parse_pdb,
)

QC_FAIL_THRESHOLD = 0.01  # stop if > 1% of dataset fails
LOG_INTERVAL = 5_000       # log progress every N files


def _setup_logging(log_path: str) -> logging.Logger:
    log = logging.getLogger("organize")
    log.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-7s  %(message)s",
                            datefmt="%H:%M:%S")
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(fmt)
    log.addHandler(ch)
    log.addHandler(fh)
    return log


def _qc_worker(args: tuple[str, str, str]) -> tuple[str, list[str]]:
    """Worker: return (pdb_path, defects). Runs in a subprocess."""
    pdb_path, heavy_chain, light_chain = args
    defects = check_backbone_completeness(pdb_path, heavy_chain, light_chain)
    return pdb_path, defects


def _load_stereo_errors(oas_models_dir: str) -> set[str]:
    path = os.path.join(oas_models_dir, "stereochemical_errors.txt")
    bad: set[str] = set()
    if not os.path.exists(path):
        return bad
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("structures/"):
                bad.add(os.path.basename(line).replace(".pdb", ""))
    return bad


def _extract_seq(pdb_path: str, heavy_chain: str, light_chain: str) -> tuple[str, str]:
    result = parse_pdb(pdb_path, heavy_chain, light_chain)
    seq = result["seq"]
    chain_ids = result["chain_ids"]
    heavy_seq = "".join(
        AA_1LETTER[i] if i < 20 else "X" for i, c in zip(seq, chain_ids) if c == 0
    )
    light_seq = "".join(
        AA_1LETTER[i] if i < 20 else "X" for i, c in zip(seq, chain_ids) if c == 1
    )
    return heavy_seq, light_seq


def main() -> None:
    parser = argparse.ArgumentParser(description="QC → copy → metadata.csv pipeline.")
    parser.add_argument(
        "--data-dir",
        default="/home/paulvs/Downloads/ab_dataset",
        help="Raw dataset root (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir", default="data",
        help="Output directory (default: %(default)s)",
    )
    parser.add_argument(
        "--workers", type=int, default=multiprocessing.cpu_count(),
        help="Parallel QC workers (default: %(default)s = all CPUs)",
    )
    args = parser.parse_args()

    data_dir = os.path.abspath(args.data_dir)
    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "pdbs", "sabdab"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "pdbs", "oas"), exist_ok=True)

    log = _setup_logging(os.path.join(out_dir, "organize.log"))

    sabdab_csv = os.path.join(data_dir, "sabdab_splits.csv")
    oas_csv = os.path.join(data_dir, "oas_splits.csv")
    sabdab_dir = os.path.join(data_dir, "sabdab")
    oas_dir = os.path.join(data_dir, "OAS_models", "structures")
    oas_models_dir = os.path.join(data_dir, "OAS_models")

    sabdab_df = pd.read_csv(sabdab_csv)
    oas_df = pd.read_csv(oas_csv)

    stereo_bad = _load_stereo_errors(oas_models_dir)
    log.info(f"Stereo errors loaded: {len(stereo_bad)} known bad OAS ids")

    # Build work list: (source, id, fabid, cluster_id, split, pdb_path)
    work: list[tuple[str, str, str, str, str, str]] = []
    for pdbid, fabid, cluster_id, split in zip(
        sabdab_df["pdbid"], sabdab_df["fabid"],
        sabdab_df["cluster_ids"], sabdab_df["split"],
    ):
        pdb_path = os.path.join(sabdab_dir, f"{pdbid}.pdb")
        work.append(("sabdab", str(pdbid), str(fabid),
                     str(cluster_id), str(split), pdb_path))
    for oas_id, cluster_id, split in zip(
        oas_df["oas_id"], oas_df["cluster_ids"], oas_df["split"],
    ):
        pdb_path = os.path.join(oas_dir, f"{oas_id}.pdb")
        work.append(("oas", str(oas_id), "HL",
                     str(cluster_id), str(split), pdb_path))

    total = len(work)
    n_sab, n_oas = len(sabdab_df), len(oas_df)
    log.info(f"Work list: {total} entries  ({n_sab} SAbDab + {n_oas} OAS)")

    # -----------------------------------------------------------------------
    # Pass 1: QC — parallel backbone completeness
    # -----------------------------------------------------------------------
    log.info(f"=== Pass 1: backbone QC  (workers={args.workers}) ===")

    # pdb_path → (source, entry_id, fabid) lookup for post-processing
    path_to_meta: dict[str, tuple[str, str, str]] = {
        row[5]: (row[0], row[1], row[2]) for row in work
    }

    qc_args = [(row[5], row[2][0], row[2][1]) for row in work]
    failures: list[tuple[str, str, str, list[str]]] = []

    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(_qc_worker, a): a for a in qc_args}
        for fut in as_completed(futures):
            pdb_path, defects = fut.result()
            source, entry_id, fabid = path_to_meta[pdb_path]

            if source == "oas" and entry_id in stereo_bad:
                defects.append("known_stereochemical_error")
            if defects:
                failures.append((source, entry_id, fabid, defects))

            done += 1
            if done % LOG_INTERVAL == 0 or done == total:
                elapsed = time.time() - t0
                rate = done / elapsed
                eta = (total - done) / rate if rate > 0 else 0
                log.info(
                    f"QC {done}/{total}  ({done/total:.1%})  "
                    f"failures={len(failures)}  "
                    f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s"
                )

    n_failed = len(failures)
    fail_rate = n_failed / total
    log.info(f"QC done: {total} checked, {n_failed} failed ({fail_rate:.3%})")

    qc_report_path = os.path.join(out_dir, "qc_report.txt")
    with open(qc_report_path, "w") as fh:
        fh.write("# Backbone completeness QC report\n")
        fh.write(f"# Total checked: {total}\n")
        fh.write(f"# Failed: {n_failed}\n")
        fh.write("--- FAILED ---\n")
        for src, eid, fab, defects in failures:
            fh.write(f"{src}/{eid}.pdb  {fab}  {'; '.join(defects)}\n")
    log.info(f"QC report → {qc_report_path}")

    if fail_rate > QC_FAIL_THRESHOLD:
        log.error(
            f"Failure rate {fail_rate:.2%} > threshold {QC_FAIL_THRESHOLD:.2%}. "
            "Investigate qc_report.txt before proceeding."
        )
        sys.exit(1)

    failed_ids = {(src, eid) for src, eid, _, _ in failures}

    # -----------------------------------------------------------------------
    # Load OAS sequence annotations for cross-check
    # OAS_paired_all.csv: ID = 4-char oas_id, full_seq = "heavy/light"
    # -----------------------------------------------------------------------
    oas_paired_csv = os.path.join(oas_models_dir, "OAS_paired_all.csv")
    oas_seqs: dict[str, tuple[str, str]] = {}
    if os.path.exists(oas_paired_csv):
        log.info("Loading OAS sequence annotations (ID + full_seq only)...")
        oas_ann = pd.read_csv(oas_paired_csv, usecols=["ID", "full_seq"])
        split_seqs = oas_ann["full_seq"].str.split("/", n=1, expand=True)
        oas_ann = oas_ann.assign(heavy_ref=split_seqs[0], light_ref=split_seqs[1])
        oas_seqs = dict(zip(
            oas_ann["ID"],
            zip(oas_ann["heavy_ref"], oas_ann["light_ref"]),
        ))
        log.info(f"OAS sequences loaded: {len(oas_seqs)}")

    # -----------------------------------------------------------------------
    # Pass 2: copy + sequence extraction
    # -----------------------------------------------------------------------
    log.info("=== Pass 2: copy + sequence extraction ===")

    mismatch_path = os.path.join(out_dir, "oas_sequence_mismatches.txt")
    mismatches: list[str] = []
    rows: list[dict] = []

    pass2_total = total - len(failed_ids)
    done2 = 0
    t1 = time.time()

    for source, entry_id, fabid, cluster_id, split, src_path in work:
        if (source, entry_id) in failed_ids:
            continue

        heavy_chain = fabid[0]
        light_chain = fabid[1]

        sub = "sabdab" if source == "sabdab" else "oas"
        dst_path = os.path.join(out_dir, "pdbs", sub, f"{entry_id}.pdb")
        shutil.copy2(src_path, dst_path)

        try:
            heavy_seq, light_seq = _extract_seq(src_path, heavy_chain, light_chain)
        except Exception as exc:
            log.warning(f"seq extraction failed {source}/{entry_id}: {exc}")
            heavy_seq, light_seq = "", ""

        if source == "oas" and entry_id in oas_seqs:
            ref_h, ref_l = oas_seqs[entry_id]
            if heavy_seq != ref_h or light_seq != ref_l:
                mismatches.append(
                    f"{entry_id}\t"
                    f"heavy_extracted={heavy_seq}\theavy_ref={ref_h}\t"
                    f"light_extracted={light_seq}\tlight_ref={ref_l}"
                )

        rel_path = os.path.relpath(dst_path)
        rows.append({
            "source": source, "id": entry_id, "fabid": fabid,
            "heavy_chain": heavy_chain, "light_chain": light_chain,
            "cluster_id": cluster_id, "split": split,
            "pdb_path": rel_path, "heavy_seq": heavy_seq, "light_seq": light_seq,
        })

        done2 += 1
        if done2 % LOG_INTERVAL == 0 or done2 == pass2_total:
            elapsed = time.time() - t1
            rate = done2 / elapsed
            eta = (pass2_total - done2) / rate if rate > 0 else 0
            log.info(
                f"Copy {done2}/{pass2_total}  ({done2/pass2_total:.1%})  "
                f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s"
            )

    meta_df = pd.DataFrame(rows)
    meta_path = os.path.join(out_dir, "metadata.csv")
    meta_df.to_csv(meta_path, index=False)
    log.info(f"metadata.csv → {meta_path}  ({len(meta_df)} entries)")

    if mismatches:
        with open(mismatch_path, "w") as fh:
            fh.write("oas_id\theavy_extracted\theavy_ref\tlight_extracted\tlight_ref\n")
            fh.write("\n".join(mismatches) + "\n")
        log.info(f"OAS seq mismatches: {len(mismatches)} → {mismatch_path}")
    else:
        log.info("OAS sequence cross-check: no mismatches")

    total_elapsed = time.time() - t0
    log.info(f"Done. Total time: {total_elapsed/60:.1f} min")


if __name__ == "__main__":
    main()
