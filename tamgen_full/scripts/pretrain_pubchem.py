import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from tamgen_full.vocab import SmilesVocab
from tamgen_full.data.smiles_dataset import SmilesDataset, collate_smiles
from tamgen_full.models.compound_decoder import CompoundDecoder
from tamgen_full.utils.train_utils import device_auto


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-txt", required=True)
    ap.add_argument("--val-txt", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=96)
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    vocab = SmilesVocab.build_default()
    train_ds = SmilesDataset(args.train_txt, vocab, max_len=args.max_len)
    val_ds = SmilesDataset(args.val_txt, vocab, max_len=args.max_len)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: collate_smiles(b, vocab.pad_id))
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=lambda b: collate_smiles(b, vocab.pad_id))
    device = device_auto()
    model = CompoundDecoder(vocab_size=len(vocab.itos), dim=256, layers=6, num_heads=8, max_len=args.max_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = 1e9

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr = 0.0
        for x, y in tqdm(train_dl, desc=f"train {epoch}"):
            x, y = x.to(device), y.to(device)
            mem = torch.zeros((x.size(0), 1, 256), device=device)
            logits = model(x, mem)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=vocab.pad_id)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr += loss.item()
        tr /= max(1, len(train_dl))

        model.eval()
        va = 0.0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                mem = torch.zeros((x.size(0), 1, 256), device=device)
                logits = model(x, mem)
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=vocab.pad_id)
                va += loss.item()
        va /= max(1, len(val_dl))
        print({"epoch": epoch, "train_loss": tr, "val_loss": va})
        if va < best:
            best = va
            torch.save({"decoder": model.state_dict(), "vocab": vocab.itos}, out / "best_decoder.pt")
            print(f"saved: {out / 'best_decoder.pt'}")


if __name__ == "__main__":
    main()
