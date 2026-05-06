from dataclasses import dataclass


BASE_TOKENS = list("#%()+-./0123456789=@ABCFHILNOPRSTVXZ[\\]acegilnoprstuy")
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]


@dataclass
class SmilesVocab:
    stoi: dict
    itos: list
    pad_id: int
    bos_id: int
    eos_id: int
    unk_id: int

    @classmethod
    def build_default(cls):
        itos = SPECIAL + sorted(set(BASE_TOKENS))
        stoi = {t: i for i, t in enumerate(itos)}
        return cls(stoi, itos, stoi["<pad>"], stoi["<bos>"], stoi["<eos>"], stoi["<unk>"])

    def encode(self, smiles: str, add_bos: bool = True, add_eos: bool = True):
        ids = []
        if add_bos:
            ids.append(self.bos_id)
        for ch in smiles:
            ids.append(self.stoi.get(ch, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids):
        out = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id):
                continue
            out.append(self.itos[idx] if 0 <= idx < len(self.itos) else "?")
        return "".join(out)
