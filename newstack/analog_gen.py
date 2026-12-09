"""Generate structural analogs of a known molecule that match a target neutral mass.

Edits are common natural-product biotransformations (hydroxylation, methylation, glycosylation,
acylation, reduction, ...) applied at every chemically valid site. Used to propose candidates
for test molecules that are not in any database (novelty class 3).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog("rdApp.*")

MAX_PRODUCTS_PER_STEP = 400


@dataclass(frozen=True)
class AddEdit:
    """Attach `frag` (atom 0 bonds to the parent) to a parent atom matching `site` that carries an H."""
    name: str
    frag: str
    site: str  # SMARTS for the parent atom (single atom)


@dataclass(frozen=True)
class RemoveEdit:
    """Delete atoms of `smarts` except atom 0 (the parent anchor); anchor gets the H back."""
    name: str
    smarts: str


HEXOSE = "C1OC(CO)C(O)C(O)C1O"
PENTOSE = "C1OCC(O)C(O)C1O"
DEOXYHEX = "C1OC(C)C(O)C(O)C1O"
GLCA = "C1OC(C(=O)O)C(O)C(O)C1O"

OH_SITE = "[OX2H1]"
CH_SITE = "[#6;!H0]"
NH_SITE = "[NX3;!H0]"

ADD_EDITS = [
    AddEdit("+OH", "O", "[#6;!H0;!$([#6]=O);!$([#6]O)]"),
    AddEdit("+Me(O)", "C", OH_SITE),
    AddEdit("+Me(N)", "C", NH_SITE),
    AddEdit("+Me(c)", "C", "[c;H1]"),
    AddEdit("+OMe", "OC", "[c;H1]"),
    AddEdit("+Me(C)", "C", "[CX4;!H0]"),
    AddEdit("+Hex", HEXOSE, OH_SITE),
    AddEdit("+Pen", PENTOSE, OH_SITE),
    AddEdit("+dHex", DEOXYHEX, OH_SITE),
    AddEdit("+GlcA", GLCA, OH_SITE),
    AddEdit("+C-Hex", HEXOSE, "[c;H1]"),
    AddEdit("+Ac", "C(C)=O", OH_SITE),
    AddEdit("+Mal", "C(=O)CC(=O)O", OH_SITE),
    AddEdit("+Coum", "C(=O)C=Cc1ccc(O)cc1", OH_SITE),
    AddEdit("+Caff", "C(=O)C=Cc1ccc(O)c(O)c1", OH_SITE),
    AddEdit("+Fer", "C(=O)C=Cc1ccc(O)c(OC)c1", OH_SITE),
    AddEdit("+Gall", "C(=O)c1cc(O)c(O)c(O)c1", OH_SITE),
    AddEdit("+Prenyl", "CC=C(C)C", "[c;H1]"),
    AddEdit("+O-Prenyl", "CC=C(C)C", OH_SITE),
    AddEdit("+SO3", "S(=O)(=O)O", OH_SITE),
]

REMOVE_EDITS = [
    RemoveEdit("-OH", "[#6][OX2H1]"),
    RemoveEdit("-Me(O)", "[OX2][CH3]"),
    RemoveEdit("-Me(N)", "[NX3][CH3]"),
    RemoveEdit("-Me(c)", "c[CH3]"),
    RemoveEdit("-OMe", "[#6][OX2][CH3]"),
    RemoveEdit("-Me(C)", "[CX4][CH3]"),
    RemoveEdit("-Hex", "[OX2,c]-[CH1;R1]1O[CH1;R1]([CH2][OH])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),
    RemoveEdit("-Pen", "[OX2]-[CH1;R1]1O[CH2;R1][CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),
    RemoveEdit("-dHex", "[OX2]-[CH1;R1]1O[CH1;R1]([CH3])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),
    RemoveEdit("-GlcA", "[OX2]-[CH1;R1]1O[CH1;R1](C(=O)[OH])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),
    RemoveEdit("-Ac", "[OX2][CX3](=O)[CH3]"),
    RemoveEdit("-Mal", "[OX2][CX3](=O)[CH2][CX3](=O)[OH]"),
    RemoveEdit("-Coum", "[OX2][CX3](=O)C=Cc1ccc([OH])cc1"),
    RemoveEdit("-Caff", "[OX2][CX3](=O)C=Cc1ccc([OH])c([OH])c1"),
    RemoveEdit("-Fer", "[OX2][CX3](=O)C=Cc1ccc([OH])c(O[CH3])c1"),
    RemoveEdit("-Gall", "[OX2][CX3](=O)c1cc([OH])c([OH])c([OH])c1"),
    RemoveEdit("-Prenyl", "[c,O][CH2][CH]=C([CH3])[CH3]"),
    RemoveEdit("-SO3", "[OX2]S(=O)(=O)[OH]"),
]

REMOVE_PATTERNS = {e.name: Chem.MolFromSmarts(e.smarts) for e in REMOVE_EDITS}
SITE_PATTERNS = {e.name: Chem.MolFromSmarts(e.site) for e in ADD_EDITS}
FRAG_MOLS = {e.name: Chem.MolFromSmiles(e.frag) for e in ADD_EDITS}
BOND_EDITS = ["+H2", "-H2", "+H2O", "-H2O"]
SPECIAL_EDITS = {"+H2(CO)", "-H2(CO)", "+CH2(ch)", "-CH2(ch)"}
# groups that may move to another site (same-mass positional isomers): path (+X, -X)
MOVABLE = {"OH", "Me(O)", "Me(c)", "Me(C)", "OMe", "Hex", "Pen", "dHex", "GlcA", "Ac", "Mal", "Coum", "Caff", "Fer", "Gall",
           "Prenyl", "SO3"}


def _mass(smi: str) -> float:
    return ExactMolWt(Chem.MolFromSmiles(smi))


EDIT_MASS = {e.name: _mass(e.frag) - 2 * 1.007825032 for e in ADD_EDITS}
EDIT_MASS.update({e.name: -EDIT_MASS["+" + e.name[1:]] if "+" + e.name[1:] in EDIT_MASS else None
                  for e in REMOVE_EDITS})
EDIT_MASS["-Me(c)"] = -EDIT_MASS["+Me(c)"]
EDIT_MASS["-Prenyl"] = -EDIT_MASS["+Prenyl"]
EDIT_MASS["-Me(C)"] = -EDIT_MASS["+Me(C)"]
EDIT_MASS.update({"+H2": 2.015650064, "-H2": -2.015650064, "+H2O": 18.010564684, "-H2O": -18.010564684,
                  "+H2(CO)": 2.015650064, "-H2(CO)": -2.015650064, "+CH2(ch)": 14.015650064,
                  "-CH2(ch)": -14.015650064})
ALL_EDITS = list(EDIT_MASS)


def _finish(rw: Chem.RWMol) -> str | None:
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        smi = Chem.MolToSmiles(m)
        return smi if "." not in smi else None
    except Exception:
        return None


def _apply_add(mol: Chem.Mol, edit: AddEdit) -> set[str]:
    out = set()
    frag = FRAG_MOLS[edit.name]
    for (a,) in mol.GetSubstructMatches(SITE_PATTERNS[edit.name], uniquify=True, maxMatches=200):
        combo = Chem.RWMol(Chem.CombineMols(mol, frag))
        anchor = combo.GetAtomWithIdx(a)
        anchor.SetNoImplicit(False)
        if anchor.GetNumExplicitHs() > 0:
            anchor.SetNumExplicitHs(anchor.GetNumExplicitHs() - 1)
        combo.AddBond(a, mol.GetNumAtoms(), Chem.BondType.SINGLE)
        smi = _finish(combo)
        if smi:
            out.add(smi)
    return out


def _apply_remove(mol: Chem.Mol, name: str) -> set[str]:
    out = set()
    for match in mol.GetSubstructMatches(REMOVE_PATTERNS[name], uniquify=True, maxMatches=200):
        rw = Chem.RWMol(mol)
        anchor = rw.GetAtomWithIdx(match[0])
        if anchor.GetIsAromatic() and anchor.GetSymbol() == "N":
            anchor.SetNumExplicitHs(anchor.GetNumExplicitHs() + 1)
        for idx in sorted(match[1:], reverse=True):
            rw.RemoveAtom(idx)
        smi = _finish(rw)
        if smi:
            out.add(smi)
    return out


def _apply_bond(mol: Chem.Mol, name: str) -> set[str]:
    out = set()
    for b in mol.GetBonds():
        a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
        if b.GetIsAromatic() or a1.GetSymbol() != "C" or a2.GetSymbol() != "C":
            continue
        bt = b.GetBondType()
        if name == "+H2" and bt == Chem.BondType.DOUBLE:
            rw = Chem.RWMol(mol)
            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
        elif name == "-H2" and bt == Chem.BondType.SINGLE and a1.GetTotalNumHs() and a2.GetTotalNumHs():
            rw = Chem.RWMol(mol)
            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
        elif name == "+H2O" and bt == Chem.BondType.DOUBLE:
            rw = Chem.RWMol(mol)
            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
            o = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(a1.GetIdx(), o, Chem.BondType.SINGLE)
        elif name == "-H2O" and bt == Chem.BondType.SINGLE and a2.GetTotalNumHs():
            oh = [n for n in a1.GetNeighbors() if n.GetSymbol() == "O" and n.GetTotalNumHs() == 1]
            if not oh:
                continue
            rw = Chem.RWMol(mol)
            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
            rw.RemoveAtom(oh[0].GetIdx())
        else:
            continue
        for a in rw.GetAtoms():
            a.SetNoImplicit(False)
            a.SetNumExplicitHs(0) if not a.GetIsAromatic() else None
        smi = _finish(rw)
        if smi:
            out.add(smi)
    return out


ADD_BY_NAME = {e.name: e for e in ADD_EDITS}


def _apply_special(mol: Chem.Mol, name: str) -> set[str]:
    """Carbonyl reduction/oxidation and CH2 insertion/deletion in acyclic carbon chains."""
    out = set()
    if name in ("+H2(CO)", "-H2(CO)"):
        for b in mol.GetBonds():
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if a1.GetSymbol() == "O":
                a1, a2 = a2, a1
            if a1.GetSymbol() != "C" or a2.GetSymbol() != "O" or b.GetIsAromatic():
                continue
            if name == "+H2(CO)" and b.GetBondType() == Chem.BondType.DOUBLE and a2.GetDegree() == 1                     and not any(n.GetSymbol() in "ON" and n.GetIdx() != a2.GetIdx() for n in a1.GetNeighbors()):
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
            elif name == "-H2(CO)" and b.GetBondType() == Chem.BondType.SINGLE and a2.GetTotalNumHs() == 1                     and a2.GetDegree() == 1 and a1.GetTotalNumHs() >= 1 and not a1.GetIsAromatic():
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
            else:
                continue
            for a in (rw.GetAtomWithIdx(a1.GetIdx()), rw.GetAtomWithIdx(a2.GetIdx())):
                a.SetNoImplicit(False)
                a.SetNumExplicitHs(0)
            smi = _finish(rw)
            if smi:
                out.add(smi)
    elif name == "+CH2(ch)":
        for b in mol.GetBonds():
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing() or a1.GetSymbol() != "C"                     or a2.GetSymbol() != "C" or a1.GetIsAromatic() or a2.GetIsAromatic():
                continue
            rw = Chem.RWMol(mol)
            rw.RemoveBond(a1.GetIdx(), a2.GetIdx())
            c = rw.AddAtom(Chem.Atom(6))
            rw.AddBond(a1.GetIdx(), c, Chem.BondType.SINGLE)
            rw.AddBond(c, a2.GetIdx(), Chem.BondType.SINGLE)
            smi = _finish(rw)
            if smi:
                out.add(smi)
    elif name == "-CH2(ch)":
        for a in mol.GetAtoms():
            if a.GetSymbol() != "C" or a.IsInRing() or a.GetDegree() != 2 or a.GetTotalNumHs() != 2:
                continue
            n1, n2 = [n.GetIdx() for n in a.GetNeighbors()]
            if any(mol.GetAtomWithIdx(n).GetSymbol() != "C" for n in (n1, n2)):
                continue
            rw = Chem.RWMol(mol)
            rw.AddBond(n1, n2, Chem.BondType.SINGLE)
            rw.RemoveAtom(a.GetIdx())
            smi = _finish(rw)
            if smi:
                out.add(smi)
    return out


def apply_edit(smi: str, name: str) -> set[str]:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return set()
    if name in ADD_BY_NAME:
        res = _apply_add(mol, ADD_BY_NAME[name])
    elif name in REMOVE_PATTERNS:
        res = _apply_remove(mol, name)
    elif name in SPECIAL_EDITS:
        res = _apply_special(mol, name)
    else:
        res = _apply_bond(mol, name)
    if len(res) > MAX_PRODUCTS_PER_STEP:
        res = set(sorted(res)[:MAX_PRODUCTS_PER_STEP])
    return res


def edit_paths(delta: float, tol: float, max_steps: int = 2) -> list[tuple[str, ...]]:
    """Edit sequences whose summed mass equals `delta` within `tol` (order-free, no self-inverse pairs)."""
    paths = []
    for k in range(1, max_steps + 1):
        for combo in itertools.combinations_with_replacement(ALL_EDITS, k):
            if abs(sum(EDIT_MASS[c] for c in combo) - delta) <= tol:
                names = {c[1:] for c in combo}
                inverse = [n for n in names if "+" + n in combo and "-" + n in combo]
                if inverse and not (k == 2 and inverse[0] in MOVABLE):
                    continue
                paths.append(combo)
    return paths


def generate(smi: str, path: tuple[str, ...]) -> set[str]:
    cur = {smi}
    for name in path:
        nxt = set()
        for s in cur:
            nxt |= apply_edit(s, name)
        cur = nxt
        if not cur:
            break
    return cur


def all_deltas(max_steps: int = 2) -> list[float]:
    vals = []
    for k in range(1, max_steps + 1):
        for combo in itertools.combinations_with_replacement(ALL_EDITS, k):
            vals.append(sum(EDIT_MASS[c] for c in combo))
    return sorted(set(round(v, 5) for v in vals))
