from pathlib import Path
from typing import List
import torch
from torch.utils.data import Dataset
from tamgen_full.vocab import SmilesVocab


class SmilesDataset(Dataset):
    def __init__(self, txt_path: str, vocab: SmilesVocab, max_len: int = 128):
        self.lines: List[str] = [x.strip() for x in Path(txt_path).read_text(encoding="utf-8").splitlines() if x.strip()]
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.lines)

    def __getitem__(self, idx):
        ids = self.vocab.encode(self.lines[idx])[: self.max_len]
        x = ids[:-1]
        y = ids[1:]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def collate_smiles(batch, pad_id: int):
    xs, ys = zip(*batch)
    max_len = max(x.size(0) for x in xs)
    bx = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
    by = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        bx[i, : x.size(0)] = x
        by[i, : y.size(0)] = y
    return bx, by
