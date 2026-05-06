import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tamgen_full.vocab import SmilesVocab
from tamgen_full.config import ModelConfig
from tamgen_full.data.pair_dataset import PocketLigandDataset, collate_pairs
from tamgen_full.models.tamgen import TamGenModel
from tamgen_full.utils.train_utils import device_auto


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--pretrained", default=None)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    vocab = SmilesVocab.build_default()
    train_ds = PocketLigandDataset(args.train_jsonl, vocab)
    val_ds = PocketLigandDataset(args.val_jsonl, vocab)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate_pairs(b, vocab.pad_id))
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=lambda b: collate_pairs(b, vocab.pad_id))

    cfg = ModelConfig(vocab_size=len(vocab.itos))
    model = TamGenModel(cfg)
    if args.pretrained:
        ckpt = torch.load(args.pretrained, map_location="cpu")
        model.decoder.load_state_dict(ckpt["decoder"], strict=False)
    device = device_auto()
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best = 1e9

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr = 0.0
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            o = model(batch, pad_id=vocab.pad_id)
            opt.zero_grad()
            o["loss"].backward()
            opt.step()
            tr += o["loss"].item()
        tr /= max(1, len(train_dl))

        model.eval()
        va = 0.0
        with torch.no_grad():
            for batch in val_dl:
                batch = {k: v.to(device) for k, v in batch.items()}
                o = model(batch, pad_id=vocab.pad_id)
                va += o["loss"].item()
        va /= max(1, len(val_dl))
        print({"epoch": epoch, "train_loss": tr, "val_loss": va})
        if va < best:
            best = va
            torch.save({"model": model.state_dict(), "config": cfg.__dict__, "vocab": vocab.itos}, out / "best_model.pt")
            print(f"saved: {out / 'best_model.pt'}")


if __name__ == "__main__":
    main()
