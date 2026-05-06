import argparse
from pathlib import Path
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["no_pretrain", "no_dist_attn", "no_coord_aug"], required=True)
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    print({"ablation": args.mode, "note": "请在 finetune_pairs.py / config.py 中按 mode 关闭相应组件后再训练。"})


if __name__ == "__main__":
    main()
