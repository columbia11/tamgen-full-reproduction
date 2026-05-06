import argparse, json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()
    pocket = {
        "pdb_id": "5DZK",
        "note": "示例 pocket。真实论文流程需根据结构文件和 cutoff tau 从受体-配体复合物中提取。",
        "residues": ["SER", "GLY", "ILE", "MET", "PHE", "GLU", "ASN", "HIS", "LEU"],
        "coords": [[0.0,0.0,0.0],[1.0,0.2,0.1],[1.7,0.5,-0.2],[2.2,1.0,0.3],[2.7,1.2,0.8],[3.3,1.5,1.0],[3.8,1.9,1.3],[4.1,2.2,1.8],[4.5,2.5,2.0]],
    }
    Path(args.output_json).write_text(json.dumps(pocket, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {args.output_json}")


if __name__ == "__main__":
    main()
