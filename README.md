# AbMPNN Dataset

Replication of the dataset from the AbMPNN paper. Combines experimental antibody structures from [SAbDab](https://opig.stats.ox.ac.uk/webapps/newsabdab/sabdab/) with modeled structures from [OAS](https://opig.stats.ox.ac.uk/webapps/oas/). Designed for backbone→sequence training tasks.

| Source | QC-passing | Train   | Valid  | Test   |
|--------|-----------:|--------:|-------:|-------:|
| SAbDab | 3,391      | —       | —      | —      |
| OAS    | 147,917    | —       | —      | —      |
| Total  | 151,308    | 121,058 | 15,212 | 15,038 |

SAbDab had 336 backbone QC failures; OAS had 2. Raw split CSVs cover 3,727 SAbDab and 147,919 OAS entries respectively.

---

## Setup

```bash
conda env create -f environment.yml
conda activate ab_dataset
```

---

## Data

Raw data lives at `/home/paulvs/Downloads/ab_dataset/` (not committed):

```
ab_dataset/
├── sabdab/                         # 10,516 PDB files
├── OAS_models/
│   ├── structures/                 # 148,832 PDB files
│   ├── OAS_paired_all.csv          # full OAS sequence annotations
│   ├── QC.py
│   └── stereochemical_errors.txt
├── sabdab_splits.csv               # pdbid, fabid, cluster_ids, split
└── oas_splits.csv                  # oas_id, cluster_ids, split
```

Running `scripts/organize.py` produces `data/`:

```
data/
├── pdbs/
│   ├── sabdab/     # copied QC-passing SAbDab PDBs
│   └── oas/        # copied QC-passing OAS PDBs
├── metadata.csv                    # one row per QC-passing entry
├── qc_report.txt                   # backbone completeness failures
└── oas_sequence_mismatches.txt     # OAS extracted vs annotated seq diffs
```

`metadata.csv` columns: `source, id, fabid, heavy_chain, light_chain, cluster_id, split, pdb_path, heavy_seq, light_seq`

---

## Scripts

| Script | Description |
|--------|-------------|
| `scripts/check_dataset.py` | Verify every CSV entry has a PDB file on disk; report extra files and per-split counts |
| `scripts/organize.py` | QC backbone completeness → copy passing files → extract sequences → write `data/metadata.csv` |
| `scripts/upload.sh` | Upload `data/` to a configured rclone remote |
| `scripts/download.sh` | Download `data/` from a configured rclone remote |

```bash
# Integrity check
python scripts/check_dataset.py --data-dir /path/to/raw/ab_dataset

# Full organize pipeline (slow — processes ~150k structures)
python scripts/organize.py --data-dir /path/to/raw/ab_dataset --output-dir data/
```

---

## Dataset API

`AntibodyDataset` always extracts only the variable domain (IMGT positions 1–128),
which automatically excludes constant domains from SAbDab Fab structures and is
a no-op for OAS modeled structures (which are VH/VL-only with positions ≤ 120).

Two loading modes are available via the `mode` parameter:

| `mode` | description |
|--------|-------------|
| `"single"` (default) | one chain per sample — 2× dataset size; batch items have `chain_type` (0=heavy, 1=light) |
| `"paired"` | both chains per structure; batch items have `chain_ids` (0=heavy, 1=light) |

**Single-chain mode** (default) — one chain per sample:

```python
from torch.utils.data import DataLoader
from ab_dataset import AntibodyDataset, collate_fn

train_ds = AntibodyDataset("data/metadata.csv", split="train")  # mode="single" default
loader = DataLoader(train_ds, batch_size=32, collate_fn=collate_fn, shuffle=True)

for batch in loader:
    coords     = batch["coords"]      # FloatTensor [B, L, 4, 3]  — N/CA/C/O
    seq        = batch["seq"]         # LongTensor  [B, L]         — AA 0–20, pad=-1
    chain_type = batch["chain_type"]  # LongTensor  [B]            — 0=heavy, 1=light
    coord_mask = batch["coord_mask"]  # BoolTensor  [B, L]         — True=valid
```

**Paired mode** — both chains per structure:

```python
train_ds = AntibodyDataset("data/metadata.csv", split="train", mode="paired")
# len(train_ds) == number of structures in split
```

`collate_fn` handles both modes and pads variable-length sequences within a batch.

---

## Transfer

Requires `aws` CLI configured with credentials for `s3.cloud.ru`.

```bash
./scripts/upload.sh    # tar | zstd -T0 | aws s3 cp → s3://dima-project/ab_dataset/data.tar.zst
./scripts/download.sh  # aws s3 cp | zstd -d | tar -x → data/
```

---

## QC

`scripts/organize.py` runs two passes:

1. **Backbone completeness** — every residue in the heavy and light chains must have all four backbone atoms (N, CA, C, O). Failures are written to `data/qc_report.txt`.
2. **Stereochemical cross-reference** — OAS entries listed in `OAS_models/stereochemical_errors.txt` are flagged automatically.

If the failure rate exceeds 1% of the dataset, the pipeline stops and reports the rate before copying any files. Only QC-passing entries appear in `metadata.csv`, guaranteeing zero NaN backbone coordinates at training time.
