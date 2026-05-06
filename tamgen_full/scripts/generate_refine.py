import argparse, json
import torch
from tamgen_full.vocab import SmilesVocab
from tamgen_full.config import ModelConfig
from tamgen_full.models.tamgen import TamGenModel
from tamgen_full.data.pair_dataset import AA_TO_ID


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--pocket-json", required=True)
    ap.add_argument("--seed-smiles", required=True)
    ap.add_argument("--num-samples", type=int, default=8)
    args = ap.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    vocab = SmilesVocab.build_default()
    cfg = ModelConfig(vocab_size=len(vocab.itos), **{k:v for k,v in ckpt.get("config",{}).items() if k != "vocab_size"})
    model = TamGenModel(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    pocket = json.loads(open(args.pocket_json, encoding="utf-8").read())
    aa = torch.tensor([[AA_TO_ID.get(x, 0) for x in pocket["residues"]]], dtype=torch.long)
    coords = torch.tensor([pocket["coords"]], dtype=torch.float32)
    mask = torch.ones((1, aa.size(1)), dtype=torch.bool)
    seed = torch.tensor([vocab.encode(args.seed_smiles)], dtype=torch.long)
    seed_mask = torch.ones_like(seed, dtype=torch.bool)
    with torch.no_grad():
        ids = model.sample(aa, coords, mask, vocab.bos_id, vocab.eos_id, vocab.pad_id, seed_ids=seed, seed_mask=seed_mask, max_len=96, num_samples=args.num_samples)
    smiles = [vocab.decode(x.tolist()) for x in ids]
    result = {"mode": "refine", "seed_smiles": args.seed_smiles, "smiles": smiles}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
