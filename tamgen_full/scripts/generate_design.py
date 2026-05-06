import argparse, json
import torch
from tamgen_full.vocab import SmilesVocab
from tamgen_full.config import ModelConfig
from tamgen_full.models.tamgen import TamGenModel
from tamgen_full.data.pair_dataset import AA_TO_ID
from tamgen_full.utils.io import save_json
from tamgen_full.utils.smiles_utils import clean_smiles_list

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--pocket-json", required=True)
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
    with torch.no_grad():
        ids = model.sample(aa, coords, mask, vocab.bos_id, vocab.eos_id, args.num_samples)
        smiles = [vocab.decode(x.tolist()) for x in ids]

    cleaned = clean_smiles_list(smiles)

    result = {
        "mode": "design",
        "raw_count": cleaned["raw_count"],
        "valid_count": cleaned["valid_count"],
        "unique_count": cleaned["unique_count"],
        "valid_ratio": cleaned["valid_ratio"],
        "unique_ratio": cleaned["unique_ratio"],
        "smiles": cleaned["smiles"],
        "invalid_samples": cleaned["invalid_samples"],
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
    save_json(result, "runs/finetune_tiny/design_samples.json")    
if __name__ == "__main__":
    main()
