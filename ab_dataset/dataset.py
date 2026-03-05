"""PyTorch Dataset for antibody backbone→sequence training."""
from __future__ import annotations

import os

import pandas as pd
import torch

from ab_dataset.parser import parse_pdb


class AntibodyDataset:
    """Load antibody structures from metadata.csv for a given split.

    Implements the map-style dataset protocol (__len__ + __getitem__) expected
    by torch.utils.data.DataLoader. Inheriting from Dataset[dict] is avoided
    because torch.utils.data.Dataset uses a covariant TypeVar return type that
    cannot be overridden with a concrete type without violating LSP.

    Args:
        metadata_csv: Path to metadata.csv produced by scripts/organize.py.
        split: One of "train", "valid", or "test".
        data_dir: Working directory; pdb_path values in metadata.csv are
                  resolved relative to this directory.
        mode: "single" (default) returns one chain per sample (dataset is 2×
              larger) with a scalar chain_type (0=heavy, 1=light); "paired"
              returns both chains per structure with chain_ids.
    """

    def __init__(
        self,
        metadata_csv: str,
        split: str,
        data_dir: str = ".",
        mode: str = "single",
    ) -> None:
        if mode not in {"paired", "single"}:
            raise ValueError(f"mode must be 'paired' or 'single', got {mode!r}")
        df = pd.read_csv(metadata_csv)
        self._df = df[df["split"] == split].reset_index(drop=True)
        self._data_dir = data_dir
        self._mode = mode

    def __len__(self) -> int:
        n = len(self._df)
        return 2 * n if self._mode == "single" else n

    def __getitem__(self, idx: int) -> dict:
        if self._mode == "paired":
            row = self._df.iloc[idx]
            pdb_path = os.path.join(self._data_dir, row["pdb_path"])
            parsed = parse_pdb(pdb_path, row["heavy_chain"], row["light_chain"])

            coords = torch.from_numpy(parsed["coords"])
            seq = torch.from_numpy(parsed["seq"])
            chain_ids = torch.from_numpy(parsed["chain_ids"])

            assert not torch.isnan(coords).any(), f"NaN coords in {pdb_path}"

            return {
                "coords": coords,
                "seq": seq,
                "chain_ids": chain_ids,
                "source": str(row["source"]),
                "id": str(row["id"]),
            }

        # single mode: each chain is a separate sample
        row_idx = idx // 2
        chain_type = idx % 2  # 0=heavy, 1=light
        row = self._df.iloc[row_idx]
        pdb_path = os.path.join(self._data_dir, row["pdb_path"])
        parsed = parse_pdb(pdb_path, row["heavy_chain"], row["light_chain"])

        mask = parsed["chain_ids"] == chain_type
        coords = torch.from_numpy(parsed["coords"][mask])  # [L_c, 4, 3]
        seq = torch.from_numpy(parsed["seq"][mask])        # [L_c]

        assert not torch.isnan(coords).any(), f"NaN coords in {pdb_path}"

        return {
            "coords": coords,
            "seq": seq,
            "chain_type": chain_type,  # int: 0=heavy, 1=light
            "source": str(row["source"]),
            "id": str(row["id"]),
        }


def collate_fn(batch: list[dict]) -> dict:
    """Pad variable-length sequences to the max length in the batch.

    Handles both paired mode (batch items have "chain_ids") and single-chain
    mode (batch items have "chain_type").

    Padding:
        coords     — padded with 0.0; coord_mask is True for valid positions
        seq        — padded with -1  (cross-entropy ignore_index)
        chain_ids  — padded with -1  (paired mode only)
    """
    max_len = max(item["coords"].shape[0] for item in batch)
    B = len(batch)

    coords_out = torch.zeros(B, max_len, 4, 3, dtype=torch.float32)
    seq_out = torch.full((B, max_len), -1, dtype=torch.long)
    coord_mask = torch.zeros(B, max_len, dtype=torch.bool)

    is_paired = "chain_ids" in batch[0]
    chain_ids_out = (
        torch.full((B, max_len), -1, dtype=torch.long) if is_paired else None
    )
    chain_types: list[int] = []

    sources: list[str] = []
    ids: list[str] = []

    for i, item in enumerate(batch):
        L = item["coords"].shape[0]
        coords_out[i, :L] = item["coords"]
        seq_out[i, :L] = item["seq"]
        coord_mask[i, :L] = True
        if is_paired and chain_ids_out is not None:
            chain_ids_out[i, :L] = item["chain_ids"]
        else:
            chain_types.append(item["chain_type"])
        sources.append(item["source"])
        ids.append(item["id"])

    out: dict = {
        "coords": coords_out,
        "seq": seq_out,
        "coord_mask": coord_mask,
        "source": sources,
        "id": ids,
    }
    if is_paired:
        out["chain_ids"] = chain_ids_out
    else:
        out["chain_type"] = torch.tensor(chain_types, dtype=torch.long)
    return out
