from collections import Counter
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from tamgen_full.chemistry import is_valid_smiles, canonicalize, simple_props


def evaluate_smiles(smiles_list):
    valid = [s for s in smiles_list if is_valid_smiles(s)]
    cano = [canonicalize(s) for s in valid]
    uniq = list(dict.fromkeys([s for s in cano if s is not None]))
    fps = []
    for s in uniq:
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, 1024))
    diversity = None
    if len(fps) > 1:
        sims = []
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                sims.append(DataStructs.TanimotoSimilarity(fps[i], fps[j]))
        diversity = 1.0 - sum(sims) / len(sims)
    props = [simple_props(s) for s in uniq[: min(50, len(uniq))]]
    props = [p for p in props if p]
    avg = {}
    if props:
        for k in props[0].keys():
            avg[k] = sum(p[k] for p in props) / len(props)
    return {
        "count": len(smiles_list),
        "valid": len(valid),
        "valid_ratio": len(valid) / max(1, len(smiles_list)),
        "unique": len(uniq),
        "unique_ratio": len(uniq) / max(1, len(valid)),
        "diversity": diversity,
        "avg_props": avg,
        "examples": uniq[:10],
    }
