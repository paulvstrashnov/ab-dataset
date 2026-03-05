"""Tests for scripts/organize.py helpers and the full pipeline."""
from __future__ import annotations

import os
import subprocess
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from organize import _extract_seq, _load_stereo_errors, _qc_worker  # noqa: E402

RAW_SABDAB = "/home/paulvs/Downloads/ab_dataset/sabdab/7yxu.pdb"
RAW_OAS = "/home/paulvs/Downloads/ab_dataset/OAS_models/structures/tmee.pdb"

PYTHON = sys.executable
ORGANIZE_SCRIPT = os.path.join(
    os.path.dirname(__file__), "..", "scripts", "organize.py"
)


# ---------------------------------------------------------------------------
# _load_stereo_errors
# ---------------------------------------------------------------------------


def test_load_stereo_errors_empty(tmp_path):
    result = _load_stereo_errors(str(tmp_path))
    assert result == set()


def test_load_stereo_errors_parses(tmp_path):
    txt = tmp_path / "stereochemical_errors.txt"
    txt.write_text(
        "structures/abcd.pdb\n"
        "{'bad_bonds': [], 'cis_isomers': [], 'd_stereoisomers': [], 'clashes': []}\n"
        "structures/efgh.pdb\n"
        "{'bad_bonds': [('H', '1', '2', 1.4)]}\n"
    )
    result = _load_stereo_errors(str(tmp_path))
    assert result == {"abcd", "efgh"}


# ---------------------------------------------------------------------------
# _qc_worker
# ---------------------------------------------------------------------------


def _write_complete_pdb(path: str, chain_h: str = "H", chain_l: str = "L") -> None:
    """Write a minimal PDB with N/CA/C/O for 2 residues on each chain."""
    lines = []
    atom_n = 1
    for chain in [chain_h, chain_l]:
        for resn, resnum in [("ALA", 1), ("GLY", 2)]:
            for atom in ["N", "CA", "C", "O"]:
                lines.append(
                    f"ATOM  {atom_n:5d}  {atom:<3s} {resn} {chain}{resnum:4d}    "
                    f"   1.000   2.000   3.000  1.00  0.00           {atom[0]}"
                )
                atom_n += 1
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\nEND\n")


def _atom_line(serial: int, atom: str, resn: str, chain: str, resnum: int,
               x: float, y: float, z: float) -> str:
    elem = atom[0]
    return (
        f"ATOM  {serial:5d}  {atom:<3s} {resn} {chain}{resnum:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {elem}"
    )


def _write_incomplete_pdb(path: str) -> None:
    """Write a PDB missing the O atom from chain H residue 1."""
    lines = [
        _atom_line(1, "N",  "ALA", "H", 1, 1.0, 2.0, 3.0),
        _atom_line(2, "CA", "ALA", "H", 1, 2.0, 3.0, 4.0),
        _atom_line(3, "C",  "ALA", "H", 1, 3.0, 4.0, 5.0),
        # O atom intentionally missing from H chain
        _atom_line(4, "N",  "ALA", "L", 1, 1.0, 2.0, 3.0),
        _atom_line(5, "CA", "ALA", "L", 1, 2.0, 3.0, 4.0),
        _atom_line(6, "C",  "ALA", "L", 1, 3.0, 4.0, 5.0),
        _atom_line(7, "O",  "ALA", "L", 1, 4.0, 5.0, 6.0),
        "END",
    ]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def test_qc_worker_clean(tmp_path):
    pdb = str(tmp_path / "clean.pdb")
    _write_complete_pdb(pdb)
    _, defects = _qc_worker((pdb, "H", "L"))
    assert defects == []


def test_qc_worker_missing_atom(tmp_path):
    pdb = str(tmp_path / "bad.pdb")
    _write_incomplete_pdb(pdb)
    _, defects = _qc_worker((pdb, "H", "L"))
    assert any("missing" in d for d in defects)


def test_qc_worker_missing_chain(tmp_path):
    pdb = str(tmp_path / "nochain.pdb")
    _write_complete_pdb(pdb, chain_h="H", chain_l="L")
    _, defects = _qc_worker((pdb, "H", "K"))  # K chain doesn't exist
    assert any("missing_chain" in d for d in defects)


# ---------------------------------------------------------------------------
# _extract_seq
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not os.path.exists(RAW_SABDAB), reason="raw data not available")
def test_extract_seq_sabdab_lengths():
    heavy, light = _extract_seq(RAW_SABDAB, "H", "L")
    assert len(heavy) > 0
    assert len(light) > 0


@pytest.mark.skipif(not os.path.exists(RAW_SABDAB), reason="raw data not available")
def test_extract_seq_sabdab_alphabet():
    heavy, light = _extract_seq(RAW_SABDAB, "H", "L")
    valid = set("ACDEFGHIKLMNPQRSTVWYX")
    assert all(c in valid for c in heavy + light)


@pytest.mark.skipif(not os.path.exists(RAW_OAS), reason="raw data not available")
def test_extract_seq_oas():
    heavy, light = _extract_seq(RAW_OAS, "H", "L")
    assert len(heavy) > 0 and len(light) > 0


# ---------------------------------------------------------------------------
# Full pipeline smoke test (small fake dataset)
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_pipeline(tmp_path):
    """Build a minimal fake data-dir + run organize.py against it."""
    # Source dirs
    sabdab_src = tmp_path / "src" / "sabdab"
    oas_src = tmp_path / "src" / "OAS_models" / "structures"
    sabdab_src.mkdir(parents=True)
    oas_src.mkdir(parents=True)

    # Two SAbDab entries
    _write_complete_pdb(str(sabdab_src / "aaaa.pdb"))
    _write_complete_pdb(str(sabdab_src / "bbbb.pdb"))

    # Two OAS entries
    _write_complete_pdb(str(oas_src / "o001.pdb"))
    _write_complete_pdb(str(oas_src / "o002.pdb"))

    # CSVs
    pd.DataFrame({
        "pdbid": ["aaaa", "bbbb"],
        "fabid": ["HL", "HL"],
        "cluster_ids": [1, 2],
        "split": ["train", "test"],
    }).to_csv(str(tmp_path / "src" / "sabdab_splits.csv"), index=False)

    pd.DataFrame({
        "oas_id": ["o001", "o002"],
        "cluster_ids": [10, 20],
        "split": ["train", "valid"],
    }).to_csv(str(tmp_path / "src" / "oas_splits.csv"), index=False)

    out_dir = str(tmp_path / "out")
    result = subprocess.run(
        [PYTHON, ORGANIZE_SCRIPT,
         "--data-dir", str(tmp_path / "src"),
         "--output-dir", out_dir,
         "--workers", "1"],
        capture_output=True, text=True,
    )
    return out_dir, result


def test_pipeline_exits_ok(fake_pipeline):
    out_dir, result = fake_pipeline
    assert result.returncode == 0, result.stdout + result.stderr


def test_pipeline_metadata_written(fake_pipeline):
    out_dir, result = fake_pipeline
    meta = pd.read_csv(os.path.join(out_dir, "metadata.csv"))
    assert len(meta) == 4  # 2 sabdab + 2 oas


def test_pipeline_pdbs_copied(fake_pipeline):
    out_dir, result = fake_pipeline
    assert os.path.exists(os.path.join(out_dir, "pdbs", "sabdab", "aaaa.pdb"))
    assert os.path.exists(os.path.join(out_dir, "pdbs", "oas", "o001.pdb"))


def test_pipeline_qc_report_written(fake_pipeline):
    out_dir, result = fake_pipeline
    assert os.path.exists(os.path.join(out_dir, "qc_report.txt"))


def test_pipeline_log_written(fake_pipeline):
    out_dir, result = fake_pipeline
    log_path = os.path.join(out_dir, "organize.log")
    assert os.path.exists(log_path)
    content = open(log_path).read()
    assert "Done" in content


def test_pipeline_excludes_qc_failures(tmp_path):
    """An entry with a missing backbone atom must appear in qc_report as a failure.

    We use a large dataset (many good + 1 bad) so the failure rate stays under
    the 1% threshold and the pipeline completes, allowing us to check metadata.
    """
    sabdab_src = tmp_path / "src" / "sabdab"
    oas_src = tmp_path / "src" / "OAS_models" / "structures"
    sabdab_src.mkdir(parents=True)
    oas_src.mkdir(parents=True)

    # 4 good + 1 bad → 20% failure rate among 5 entries, still above threshold.
    # Instead: put 1 bad out of 101 total → 0.99% < 1% threshold.
    ids = [f"s{i:03d}" for i in range(100)]
    for eid in ids:
        _write_complete_pdb(str(sabdab_src / f"{eid}.pdb"))
    _write_incomplete_pdb(str(sabdab_src / "baad.pdb"))  # 1 bad out of 101
    all_ids = ids + ["baad"]

    pd.DataFrame({
        "pdbid": all_ids,
        "fabid": ["HL"] * len(all_ids),
        "cluster_ids": list(range(len(all_ids))),
        "split": ["train"] * len(all_ids),
    }).to_csv(str(tmp_path / "src" / "sabdab_splits.csv"), index=False)
    pd.DataFrame(columns=["oas_id", "cluster_ids", "split"]).to_csv(
        str(tmp_path / "src" / "oas_splits.csv"), index=False
    )

    out_dir = str(tmp_path / "out")
    subprocess.run(
        [PYTHON, ORGANIZE_SCRIPT,
         "--data-dir", str(tmp_path / "src"),
         "--output-dir", out_dir,
         "--workers", "1"],
        capture_output=True, text=True, check=True,
    )
    meta = pd.read_csv(os.path.join(out_dir, "metadata.csv"))
    assert "baad" not in list(meta["id"]), "bad entry must be excluded from metadata"
    assert len(meta) == 100, "only the 100 good entries should appear"
    qc = open(os.path.join(out_dir, "qc_report.txt")).read()
    assert "baad" in qc, "bad entry must appear in qc_report.txt"
