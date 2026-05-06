import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles-json", required=True)
    ap.add_argument("--receptor-pdbqt", required=False)
    args = ap.parse_args()
    print({
        "status": "placeholder",
        "message": "论文 docking 使用 Open Babel + AutoDock Tools + AutoDock Vina。该脚本预留为后续本地接入。"
    })


if __name__ == "__main__":
    main()
