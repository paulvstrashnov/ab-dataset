"""Tests for parser.py, dataset.py, and collate_fn."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
import torch

from ab_dataset.dataset import AntibodyDataset, collate_fn
from ab_dataset.parser import parse_pdb

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _write_minimal_pdb(path: str, chain_h: str = "H", chain_l: str = "L") -> None:
    """Write a minimal PDB: 2 ALA residues × 4 backbone atoms × 2 chains."""
    lines = []
    n = 1
    for chain in [chain_h, chain_l]:
        for resnum in [1, 2]:
            for atom in ["N", "CA", "C", "O"]:
                lines.append(
                    f"ATOM  {n:5d}  {atom:<3s} ALA {chain}{resnum:4d}    "
                    f"   1.000   2.000   3.000  1.00  0.00           {atom[0]}"
                )
                n += 1
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\nEND\n")


@pytest.fixture
def fake_pdb_metadata(tmp_path):
    """Metadata.csv backed by minimal synthetic PDB files (no raw data needed)."""
    pdb1 = str(tmp_path / "ab1.pdb")
    pdb2 = str(tmp_path / "ab2.pdb")
    _write_minimal_pdb(pdb1)
    _write_minimal_pdb(pdb2)

    rows = [
        {
            "source": "sabdab", "id": "ab1", "fabid": "HL",
            "heavy_chain": "H", "light_chain": "L",
            "cluster_id": 1, "split": "train",
            "pdb_path": pdb1, "heavy_seq": "AA", "light_seq": "AA",
        },
        {
            "source": "sabdab", "id": "ab2", "fabid": "HL",
            "heavy_chain": "H", "light_chain": "L",
            "cluster_id": 2, "split": "train",
            "pdb_path": pdb2, "heavy_seq": "AA", "light_seq": "AA",
        },
    ]
    csv_path = str(tmp_path / "metadata.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path

RAW_SABDAB = "/home/paulvs/Downloads/ab_dataset/sabdab/7yxu.pdb"
RAW_OAS = "/home/paulvs/Downloads/ab_dataset/OAS_models/structures/tmee.pdb"

SABDAB_HEAVY = "H"
SABDAB_LIGHT = "L"
OAS_HEAVY = "H"
OAS_LIGHT = "L"


# ---------------------------------------------------------------------------
# parser.py
# ---------------------------------------------------------------------------


def _write_imgt_pdb(path: str) -> None:
    """Write a PDB with 5 residues at IMGT positions 1-5 and 1 at position 135."""
    lines = []
    n = 1
    for chain, residues in [("H", [1, 2, 3, 4, 5, 135]), ("L", [1, 2, 3, 4, 5, 135])]:
        for resnum in residues:
            for atom in ["N", "CA", "C", "O"]:
                lines.append(
                    f"ATOM  {n:5d}  {atom:<3s} ALA {chain}{resnum:4d}    "
                    f"   1.000   2.000   3.000  1.00  0.00           {atom[0]}"
                )
                n += 1
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\nEND\n")


def test_imgt_vdomain_filter(tmp_path):
    """parse_pdb must exclude residues with IMGT position > 128 (constant domain)."""
    pdb = str(tmp_path / "imgt.pdb")
    _write_imgt_pdb(pdb)
    result = parse_pdb(pdb, "H", "L")
    # 5 variable residues × 2 chains = 10 total; residue 135 excluded
    assert result["coords"].shape[0] == 10
    assert result["seq"].shape[0] == 10

@pytest.mark.skipif(
    not os.path.exists(RAW_SABDAB),
    reason="Raw SAbDab data not available",
)
def test_parse_pdb_sabdab_shapes():
    result = parse_pdb(RAW_SABDAB, SABDAB_HEAVY, SABDAB_LIGHT)
    L = result["coords"].shape[0]
    assert result["coords"].shape == (L, 4, 3), "coords must be [L, 4, 3]"
    assert result["seq"].shape == (L,), "seq must be [L]"
    assert result["chain_ids"].shape == (L,), "chain_ids must be [L]"


@pytest.mark.skipif(
    not os.path.exists(RAW_SABDAB),
    reason="Raw SAbDab data not available",
)
def test_parse_pdb_sabdab_no_nans():
    result = parse_pdb(RAW_SABDAB, SABDAB_HEAVY, SABDAB_LIGHT)
    assert not np.any(np.isnan(result["coords"])), "NaN in SAbDab coords"


@pytest.mark.skipif(
    not os.path.exists(RAW_SABDAB),
    reason="Raw SAbDab data not available",
)
def test_parse_pdb_sabdab_aa_range():
    result = parse_pdb(RAW_SABDAB, SABDAB_HEAVY, SABDAB_LIGHT)
    assert np.all(result["seq"] >= 0), "AA index < 0"
    assert np.all(result["seq"] <= 20), "AA index > 20"


@pytest.mark.skipif(
    not os.path.exists(RAW_SABDAB),
    reason="Raw SAbDab data not available",
)
def test_parse_pdb_sabdab_chain_ids():
    result = parse_pdb(RAW_SABDAB, SABDAB_HEAVY, SABDAB_LIGHT)
    chain_ids = result["chain_ids"]
    assert set(chain_ids.tolist()).issubset({0, 1}), "chain_ids must be 0 or 1"
    assert 0 in chain_ids, "missing heavy chain (0)"
    assert 1 in chain_ids, "missing light chain (1)"


@pytest.mark.skipif(
    not os.path.exists(RAW_OAS),
    reason="Raw OAS data not available",
)
def test_parse_pdb_oas_no_nans():
    result = parse_pdb(RAW_OAS, OAS_HEAVY, OAS_LIGHT)
    assert not np.any(np.isnan(result["coords"])), "NaN in OAS coords"


@pytest.mark.skipif(
    not os.path.exists(RAW_OAS),
    reason="Raw OAS data not available",
)
def test_parse_pdb_oas_shapes():
    result = parse_pdb(RAW_OAS, OAS_HEAVY, OAS_LIGHT)
    L = result["coords"].shape[0]
    assert result["coords"].shape == (L, 4, 3)
    assert result["seq"].shape == (L,)
    assert result["chain_ids"].shape == (L,)


# ---------------------------------------------------------------------------
# AntibodyDataset  (requires metadata.csv + copied PDB files)
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_metadata(tmp_path):
    """Fake metadata.csv pointing at real PDB files (if available)."""
    rows = []
    if os.path.exists(RAW_SABDAB):
        rows.append({
            "source": "sabdab", "id": "7yxu", "fabid": "HL",
            "heavy_chain": "H", "light_chain": "L",
            "cluster_id": 1, "split": "test",
            "pdb_path": RAW_SABDAB,
            "heavy_seq": "EV", "light_seq": "DI",
        })
    if os.path.exists(RAW_OAS):
        rows.append({
            "source": "oas", "id": "tmee", "fabid": "HL",
            "heavy_chain": "H", "light_chain": "L",
            "cluster_id": 2, "split": "train",
            "pdb_path": RAW_OAS,
            "heavy_seq": "QV", "light_seq": "EI",
        })
    if not rows:
        pytest.skip("No raw PDB files available")

    csv_path = str(tmp_path / "metadata.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def test_dataset_len(mock_metadata):
    ds = AntibodyDataset(mock_metadata, split="test")
    # Only 7yxu is in test split; default mode="single" → 2 samples (H + L)
    assert len(ds) == 2


def test_dataset_getitem_keys(mock_metadata):
    ds = AntibodyDataset(mock_metadata, split="test")
    item = ds[0]
    assert "coords" in item
    assert "seq" in item
    assert "chain_type" in item  # single mode
    assert "chain_ids" not in item
    assert "source" in item
    assert "id" in item


def test_dataset_getitem_no_nans(mock_metadata):
    ds = AntibodyDataset(mock_metadata, split="test")
    item = ds[0]
    assert not torch.isnan(item["coords"]).any()


def test_dataset_getitem_shapes(mock_metadata):
    ds = AntibodyDataset(mock_metadata, split="test")
    item = ds[0]
    L = item["coords"].shape[0]
    assert item["coords"].shape == (L, 4, 3)
    assert item["seq"].shape == (L,)
    assert L > 0


# ---------------------------------------------------------------------------
# collate_fn
# ---------------------------------------------------------------------------

def _make_item(L: int) -> dict:
    return {
        "coords": torch.randn(L, 4, 3),
        "seq": torch.randint(0, 20, (L,)),
        "chain_ids": torch.zeros(L, dtype=torch.long),
        "source": "sabdab",
        "id": "fake",
    }


def test_collate_fn_shapes():
    batch = [_make_item(5), _make_item(8), _make_item(3)]
    out = collate_fn(batch)
    assert out["coords"].shape == (3, 8, 4, 3)
    assert out["seq"].shape == (3, 8)
    assert out["chain_ids"].shape == (3, 8)
    assert out["coord_mask"].shape == (3, 8)


def test_collate_fn_coord_mask():
    batch = [_make_item(5), _make_item(8)]
    out = collate_fn(batch)
    assert out["coord_mask"][0, :5].all(), "valid positions should be True"
    assert not out["coord_mask"][0, 5:].any(), "padded positions should be False"
    assert out["coord_mask"][1, :8].all()


def test_collate_fn_seq_padding():
    batch = [_make_item(4), _make_item(7)]
    out = collate_fn(batch)
    assert (out["seq"][0, 4:] == -1).all(), "seq padding must be -1"
    assert (out["chain_ids"][0, 4:] == -1).all(), "chain_ids padding must be -1"


def test_collate_fn_coord_padding():
    batch = [_make_item(3), _make_item(6)]
    out = collate_fn(batch)
    assert (out["coords"][0, 3:] == 0.0).all(), "coord padding must be 0.0"


# ---------------------------------------------------------------------------
# AntibodyDataset — single-chain mode
# ---------------------------------------------------------------------------


def test_single_dataset_len(fake_pdb_metadata):
    ds = AntibodyDataset(fake_pdb_metadata, split="train", mode="single")
    assert len(ds) == 4  # 2 structures × 2 chains


def test_single_dataset_alternates_chains(fake_pdb_metadata):
    ds = AntibodyDataset(fake_pdb_metadata, split="train", mode="single")
    assert ds[0]["chain_type"] == 0  # heavy
    assert ds[1]["chain_type"] == 1  # light
    assert ds[2]["chain_type"] == 0  # heavy (second structure)
    assert ds[3]["chain_type"] == 1  # light (second structure)


def test_single_dataset_keys(fake_pdb_metadata):
    ds = AntibodyDataset(fake_pdb_metadata, split="train", mode="single")
    item = ds[0]
    assert "coords" in item
    assert "seq" in item
    assert "chain_type" in item
    assert "chain_ids" not in item


def test_single_dataset_no_nans(fake_pdb_metadata):
    ds = AntibodyDataset(fake_pdb_metadata, split="train", mode="single")
    for idx in range(len(ds)):
        assert not torch.isnan(ds[idx]["coords"]).any()


def test_single_dataset_shapes(fake_pdb_metadata):
    ds = AntibodyDataset(fake_pdb_metadata, split="train", mode="single")
    item = ds[0]
    L = item["coords"].shape[0]
    assert item["coords"].shape == (L, 4, 3)
    assert item["seq"].shape == (L,)
    assert L > 0


def _make_single_item(L: int, chain_type: int) -> dict:
    return {
        "coords": torch.randn(L, 4, 3),
        "seq": torch.randint(0, 20, (L,)),
        "chain_type": chain_type,
        "source": "sabdab",
        "id": "fake",
    }


def test_collate_fn_single_shapes():
    batch = [_make_single_item(5, 0), _make_single_item(8, 1), _make_single_item(3, 0)]
    out = collate_fn(batch)
    assert out["coords"].shape == (3, 8, 4, 3)
    assert out["seq"].shape == (3, 8)
    assert out["coord_mask"].shape == (3, 8)
    assert out["chain_type"].shape == (3,)
    assert out["chain_type"].tolist() == [0, 1, 0]


def test_collate_fn_single_no_chain_ids():
    batch = [_make_single_item(4, 0), _make_single_item(6, 1)]
    out = collate_fn(batch)
    assert "chain_ids" not in out


