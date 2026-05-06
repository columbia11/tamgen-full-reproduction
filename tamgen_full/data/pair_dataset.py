import json
from pathlib import Path
from typing import List
import numpy as np
import torch
from torch.utils.data import Dataset
from tamgen_full.vocab import SmilesVocab

AMINO_ACIDS = [
    "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
    "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL",
]
AA_TO_ID = {aa: i for i, aa in enumerate(AMINO_ACIDS)}


class PocketLigandDataset(Dataset):
    def __init__(self, jsonl_path: str, vocab: SmilesVocab, max_pocket_len: int = 64, max_smiles_len: int = 128):
        self.items: List[dict] = [json.loads(x) for x in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if x.strip()]
        self.vocab = vocab
        self.max_pocket_len = max_pocket_len
        self.max_smiles_len = max_smiles_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        residues = item["residues"][: self.max_pocket_len]
        coords = np.asarray(item["coords"][: self.max_pocket_len], dtype=np.float32)
        aa_ids = [AA_TO_ID.get(r, 0) for r in residues]
        smiles = self.vocab.encode(item["smiles"])[: self.max_smiles_len]
        seed = item.get("seed_smiles")
        seed_ids = self.vocab.encode(seed)[: self.max_smiles_len] if seed else None
        return {
            "aa_ids": torch.tensor(aa_ids, dtype=torch.long),
            "coords": torch.tensor(coords, dtype=torch.float32),
            "smiles_in": torch.tensor(smiles[:-1], dtype=torch.long),
            "smiles_out": torch.tensor(smiles[1:], dtype=torch.long),
            "seed_ids": torch.tensor(seed_ids, dtype=torch.long) if seed_ids is not None else None,
        }


def collate_pairs(batch, pad_id: int):
    bs = len(batch)
    max_pocket = max(x["aa_ids"].size(0) for x in batch)
    max_smiles = max(x["smiles_in"].size(0) for x in batch)
    max_seed = max((x["seed_ids"].size(0) for x in batch if x["seed_ids"] is not None), default=1)
    aa = torch.zeros((bs, max_pocket), dtype=torch.long)
    coords = torch.zeros((bs, max_pocket, 3), dtype=torch.float32)
    pocket_mask = torch.zeros((bs, max_pocket), dtype=torch.bool)
    sinp = torch.full((bs, max_smiles), pad_id, dtype=torch.long)
    sout = torch.full((bs, max_smiles), pad_id, dtype=torch.long)
    seed = torch.full((bs, max_seed), pad_id, dtype=torch.long)
    seed_mask = torch.zeros((bs, max_seed), dtype=torch.bool)
    has_seed = torch.zeros((bs,), dtype=torch.bool)
    for i, item in enumerate(batch):
        n = item["aa_ids"].size(0)
        aa[i, :n] = item["aa_ids"]
        coords[i, :n] = item["coords"]
        pocket_mask[i, :n] = True
        m = item["smiles_in"].size(0)
        sinp[i, :m] = item["smiles_in"]
        sout[i, :m] = item["smiles_out"]
        if item["seed_ids"] is not None:
            s = item["seed_ids"].size(0)
            seed[i, :s] = item["seed_ids"]
            seed_mask[i, :s] = True
            has_seed[i] = True
    return {
        "aa_ids": aa,
        "coords": coords,
        "pocket_mask": pocket_mask,
        "smiles_in": sinp,
        "smiles_out": sout,
        "seed_ids": seed,
        "seed_mask": seed_mask,
        "has_seed": has_seed,
    }
