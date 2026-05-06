import argparse, json
from tamgen_full.utils.metrics import evaluate_smiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generated-json", required=True)
    args = ap.parse_args()
    data = json.loads(open(args.generated_json, encoding="utf-8").read())
    report = evaluate_smiles(data["smiles"])
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
