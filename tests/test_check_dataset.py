"""Tests for scripts/check_dataset.py."""
from __future__ import annotations

import os
import sys

import pandas as pd
import pytest

# Make the scripts directory importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from check_dataset import check_dataset  # noqa: E402


def _write_fake_pdb(path: str) -> None:
    """Write a minimal valid-looking PDB file."""
    with open(path, "w") as fh:
        fh.write("REMARK fake\nEND\n")


@pytest.fixture
def fake_data_dir(tmp_path):
    """Create a minimal fake dataset directory."""
    sabdab_dir = tmp_path / "sabdab"
    sabdab_dir.mkdir()
    oas_dir = tmp_path / "OAS_models" / "structures"
    oas_dir.mkdir(parents=True)

    # Write PDB files
    _write_fake_pdb(str(sabdab_dir / "aaaa.pdb"))
    _write_fake_pdb(str(sabdab_dir / "bbbb.pdb"))
    _write_fake_pdb(str(sabdab_dir / "extra.pdb"))  # extra: not in CSV

    _write_fake_pdb(str(oas_dir / "o001.pdb"))
    _write_fake_pdb(str(oas_dir / "o002.pdb"))
    _write_fake_pdb(str(oas_dir / "xtra.pdb"))  # extra: not in CSV

    # Write CSVs
    sabdab_csv = pd.DataFrame({
        "pdbid": ["aaaa", "bbbb"],
        "fabid": ["HL", "HL"],
        "cluster_ids": [1, 2],
        "split": ["train", "test"],
    })
    sabdab_csv.to_csv(str(tmp_path / "sabdab_splits.csv"), index=False)

    oas_csv = pd.DataFrame({
        "oas_id": ["o001", "o002"],
        "cluster_ids": [10, 20],
        "split": ["train", "val"],
    })
    oas_csv.to_csv(str(tmp_path / "oas_splits.csv"), index=False)

    return tmp_path


def test_all_present_returns_true(fake_data_dir, capsys):
    result = check_dataset(str(fake_data_dir))
    assert result is True


def test_reports_extra_files(fake_data_dir, capsys):
    check_dataset(str(fake_data_dir))
    captured = capsys.readouterr()
    assert "extra" in captured.out.lower()
    # One extra sabdab file, one extra oas file
    assert "1" in captured.out


def test_missing_file_returns_false(fake_data_dir, capsys):
    # Remove a file that the CSV expects
    os.remove(str(fake_data_dir / "sabdab" / "aaaa.pdb"))
    result = check_dataset(str(fake_data_dir))
    assert result is False


def test_missing_file_reports_name(fake_data_dir, capsys):
    os.remove(str(fake_data_dir / "sabdab" / "aaaa.pdb"))
    check_dataset(str(fake_data_dir))
    captured = capsys.readouterr()
    assert "aaaa" in captured.out


def test_per_split_counts(fake_data_dir, capsys):
    check_dataset(str(fake_data_dir))
    captured = capsys.readouterr()
    assert "train" in captured.out
    assert "test" in captured.out
    assert "val" in captured.out
