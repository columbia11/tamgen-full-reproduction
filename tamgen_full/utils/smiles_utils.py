from rdkit import Chem


def clean_smiles_list(smiles_list, min_len=5, max_len=120):
    raw_count = len(smiles_list)

    filtered = []
    invalid = []

    for s in smiles_list:
        if not isinstance(s, str):
            invalid.append({"smiles": str(s), "reason": "not_string"})
            continue

        s = s.strip()

        if not s:
            invalid.append({"smiles": s, "reason": "empty"})
            continue

        if "<unk>" in s:
            invalid.append({"smiles": s, "reason": "contains_unk"})
            continue

        if len(s) < min_len:
            invalid.append({"smiles": s, "reason": "too_short"})
            continue

        if len(s) > max_len:
            invalid.append({"smiles": s, "reason": "too_long"})
            continue

        mol = Chem.MolFromSmiles(s)
        if mol is None:
            invalid.append({"smiles": s, "reason": "rdkit_parse_failed"})
            continue

        canon = Chem.MolToSmiles(mol, canonical=True)
        filtered.append(canon)

    unique_smiles = list(dict.fromkeys(filtered))

    result = {
        "raw_count": raw_count,
        "valid_count": len(filtered),
        "unique_count": len(unique_smiles),
        "valid_ratio": len(filtered) / raw_count if raw_count > 0 else 0.0,
        "unique_ratio": len(unique_smiles) / raw_count if raw_count > 0 else 0.0,
        "smiles": unique_smiles,
        "invalid_samples": invalid[:20],
    }
    return result