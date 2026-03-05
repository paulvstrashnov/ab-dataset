"""PDB parsing utilities for antibody structures."""
from __future__ import annotations

import numpy as np
from Bio.PDB import PDBParser

BACKBONE_ATOMS = ("N", "CA", "C", "O")

AA_1LETTER = "ACDEFGHIKLMNPQRSTVWY"
AA_3TO1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}
AA_INDEX = {aa: i for i, aa in enumerate(AA_1LETTER)}


def _get_chain(model, chain_id: str):
    """Return chain by ID, or None if absent."""
    for chain in model.get_chains():
        if chain.id == chain_id:
            return chain
    return None


def _residues(chain):
    """Yield ATOM residues in the variable domain (IMGT positions 1–128)."""
    for res in chain.get_residues():
        if res.id[0] == " " and 1 <= res.id[1] <= 128:
            yield res


def check_backbone_completeness(
    pdb_path: str, heavy_chain: str, light_chain: str
) -> list[str]:
    """Return list of defect descriptions. Empty = clean.

    Checks that every residue in heavy_chain and light_chain has all four
    backbone atoms: N, CA, C, O.
    """
    parser = PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("ab", pdb_path)
    except Exception as exc:
        return [f"parse_error: {exc}"]

    model = next(structure.get_models())
    defects = []

    for chain_label, chain_id in (("H", heavy_chain), ("L", light_chain)):
        chain = _get_chain(model, chain_id)
        if chain is None:
            defects.append(f"missing_chain:{chain_id}")
            continue
        for res in _residues(chain):
            res_atoms = {a.name for a in res.get_atoms()}
            missing = [a for a in BACKBONE_ATOMS if a not in res_atoms]
            if missing:
                ins = res.id[2].strip()
                defects.append(
                    f"chain={chain_id} res={res.id[1]}{ins} missing={missing}"
                )

    return defects


def parse_pdb(pdb_path: str, heavy_chain: str, light_chain: str) -> dict:
    """Parse a QC-passing antibody PDB.

    Returns:
        coords:    np.ndarray [L, 4, 3]  — N, CA, C, O per residue, no NaNs
        seq:       np.ndarray [L]        — AA indices 0–19; unknown → 20
        chain_ids: np.ndarray [L]        — 0=heavy, 1=light
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("ab", pdb_path)
    model = next(structure.get_models())

    all_coords = []
    all_seq = []
    all_chain_ids = []

    for chain_idx, chain_id in enumerate((heavy_chain, light_chain)):
        chain = _get_chain(model, chain_id)
        if chain is None:
            raise ValueError(f"Chain {chain_id!r} not found in {pdb_path}")
        for res in _residues(chain):
            res_atoms = {a.name: a for a in res.get_atoms()}
            row = []
            for atom_name in BACKBONE_ATOMS:
                if atom_name not in res_atoms:
                    raise ValueError(
                        f"Missing {atom_name} in chain {chain_id} "
                        f"res {res.id[1]} of {pdb_path}"
                    )
                row.append(res_atoms[atom_name].coord)
            all_coords.append(row)

            resname = res.resname.strip()
            one_letter = AA_3TO1.get(resname, "X")
            all_seq.append(AA_INDEX.get(one_letter, 20))
            all_chain_ids.append(chain_idx)

    coords = np.array(all_coords, dtype=np.float32)     # [L, 4, 3]
    seq = np.array(all_seq, dtype=np.int64)              # [L]
    chain_ids = np.array(all_chain_ids, dtype=np.int64)  # [L]

    if np.any(np.isnan(coords)):
        raise ValueError(f"NaN coordinates found in {pdb_path}")

    return {"coords": coords, "seq": seq, "chain_ids": chain_ids}
