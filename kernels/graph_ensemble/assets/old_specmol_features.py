"""Structure features for spec2mol_r: Morgan r2 2048 + MACCS 167 bits (stereo removed)."""
import numpy as np
NB = 2048 + 167
def structure_fp(smiles):
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
        RDLogger.DisableLog('rdApp.*')
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        gen = structure_fp.__dict__.setdefault('gen', rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048))
        a = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
        b = np.zeros(167, np.uint8)
        for i in MACCSkeys.GenMACCSKeys(mol).GetOnBits():
            b[i] = 1
        return np.concatenate([a, b])
    except Exception:
        return None
