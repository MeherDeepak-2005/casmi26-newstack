"""Structure features for spec2mol_r: binary fingerprints (Morgan r2/r3 + MACCS) and scaled descriptors."""

import numpy as np

NB_MORGAN_R2 = 2048
NB_MORGAN_R3 = 1024
NB_MACCS = 167
NB = NB_MORGAN_R2 + NB_MORGAN_R3 + NB_MACCS
NDESC = 24


def structure_features(smiles):
    """Return (fp[NB] uint8, desc[NDESC] float32) or None for invalid SMILES."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import (
            Descriptors,
            GraphDescriptors,
            MACCSkeys,
            rdFingerprintGenerator,
            rdMolDescriptors,
        )

        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        gen2 = structure_features.__dict__.setdefault(
            "gen2", rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NB_MORGAN_R2)
        )
        gen3 = structure_features.__dict__.setdefault(
            "gen3", rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=NB_MORGAN_R3)
        )
        a2 = gen2.GetFingerprintAsNumPy(mol).astype(np.uint8)
        a3 = gen3.GetFingerprintAsNumPy(mol).astype(np.uint8)
        b = np.zeros(NB_MACCS, np.uint8)
        for i in MACCSkeys.GenMACCSKeys(mol).GetOnBits():
            b[i] = 1
        fp = np.concatenate([a2, a3, b])

        c2 = gen2.GetCountFingerprint(mol).GetNonzeroElements()
        total_bits = sum(c2.values())
        uniq_bits = len(c2)
        el = {sym: 0 for sym in ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I")}
        for at in mol.GetAtoms():
            sym = at.GetSymbol()
            if sym in el:
                el[sym] += 1

        desc = np.array(
            [
                Descriptors.ExactMolWt(mol) / 1000.0,
                mol.GetNumHeavyAtoms() / 60.0,
                el["C"] / 50.0,
                el["N"] / 10.0,
                el["O"] / 15.0,
                el["S"] / 4.0,
                el["P"] / 4.0,
                (el["F"] + el["Cl"] + el["Br"] + el["I"]) / 6.0,
                el["Cl"] / 4.0,
                el["Br"] / 4.0,
                rdMolDescriptors.CalcNumRings(mol) / 8.0,
                rdMolDescriptors.CalcNumAromaticRings(mol) / 6.0,
                rdMolDescriptors.CalcNumAliphaticRings(mol) / 6.0,
                rdMolDescriptors.CalcNumHeterocycles(mol) / 6.0,
                rdMolDescriptors.CalcNumHBD(mol) / 10.0,
                rdMolDescriptors.CalcNumHBA(mol) / 15.0,
                rdMolDescriptors.CalcNumRotatableBonds(mol) / 15.0,
                rdMolDescriptors.CalcFractionCSP3(mol),
                Descriptors.TPSA(mol) / 250.0,
                np.clip((Descriptors.MolLogP(mol) + 5.0) / 15.0, 0.0, 1.5),
                GraphDescriptors.BertzCT(mol) / 2000.0,
                total_bits / 150.0,
                uniq_bits / 100.0,
                (total_bits / max(1, uniq_bits) - 1.0) / 2.0,
            ],
            dtype=np.float32,
        )
        if not np.all(np.isfinite(desc)):
            return None
        return fp, desc
    except Exception:
        return None


def structure_fp(smiles):
    """Return binary fingerprint fp[NB] uint8 (compatibility helper)."""
    res = structure_features(smiles)
    return res[0] if res is not None else None
