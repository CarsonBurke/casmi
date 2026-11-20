"""SMILES tokens for the generator, with each token's heavy-atom element counts for formula-constrained decoding.

Structures are written stereo-free (the metric key ignores stereochemistry) and, in training, as random SMILES
(`random_smiles`), so the generator learns the molecule rather than one canonical spelling. A token is a
bracket atom, a two-letter organic-subset atom (Cl, Br), a single character, or a two-digit ring closure
(%nn). The vocabulary is the corpus's tokens; structures with any other token are left out of training.

Decoding is constrained by the formula's heavy atoms: an atom token is allowed only while the elements it adds
remain, and the end token only when none remain (`Vocab.atoms`). Hydrogens are implicit in SMILES, so the
formula's H is checked on the finished structure.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rdkit import Chem

from casmi.chem import ELEMENT_INDEX, ELEMENTS, parse_formula

TOKEN = re.compile(r"(\[[^\]]+\]|Br|Cl|%\d{2}|[A-Za-z]|\d|[=#\-+\\/():.~@*$])")
PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"
SPECIALS = (PAD, BOS, EOS)
HEAVY = tuple(e for e in ELEMENTS if e != "H")  # the elements decoding counts
HEAVY_INDEX = {e: i for i, e in enumerate(HEAVY)}
_BRACKET_ELEMENT = re.compile(r"^\[(?:\d+)?([A-Z][a-z]?|[cnospb]|se|as)")
_AROMATIC = {"c": "C", "n": "N", "o": "O", "s": "S", "p": "P", "b": "B", "se": "Se", "as": "As"}


def tokenize(smiles: str) -> list[str]:
    tokens = TOKEN.findall(smiles)
    assert "".join(tokens) == smiles, f"untokenizable SMILES {smiles!r}"
    return tokens


def token_element(token: str) -> str | None:
    """The element a token places (None for bonds, branches, ring closures and specials)."""
    if token.startswith("["):
        m = _BRACKET_ELEMENT.match(token)
        if m is None:
            return None
        e = m.group(1)
        return _AROMATIC.get(e, e)
    if token in ("Cl", "Br") or (len(token) == 1 and token.isupper()):
        return token
    return _AROMATIC.get(token)


def stereo_free(mol: Chem.Mol) -> Chem.Mol:
    """The molecule without stereochemistry. RemoveStereochemistry keeps the directions of bonds beside a double
    bond it cannot place (one drawn exocyclic to an aromatic ring, `C=c1s/c(=c2/...`), which then print as / and \\;
    those are cleared too."""
    mol = Chem.Mol(mol)
    Chem.RemoveStereochemistry(mol)
    for bond in mol.GetBonds():
        bond.SetBondDir(Chem.BondDir.NONE)
    return mol


def canonical_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToSmiles(stereo_free(mol))


def random_smiles(mol: Chem.Mol, rng: np.random.Generator) -> str:
    """Random traversal controlled entirely by the checkpointed/per-step NumPy RNG."""
    order = rng.permutation(mol.GetNumAtoms()).tolist()
    shuffled = Chem.RenumberAtoms(stereo_free(mol), order)
    return Chem.MolToSmiles(shuffled, canonical=False, doRandom=False, isomericSmiles=False)


def heavy_counts(formula: str) -> np.ndarray:
    """The formula's heavy-atom counts in HEAVY order; elements outside HEAVY raise KeyError."""
    v = np.zeros(len(HEAVY), np.int16)
    for e, n in parse_formula(formula).items():
        if e != "H":
            v[HEAVY_INDEX[e]] += n
    return v


@dataclass(frozen=True)
class Vocab:
    tokens: tuple[str, ...]

    @classmethod
    def build(cls, tokens: set[str]) -> Vocab:
        return cls(SPECIALS + tuple(sorted(tokens - set(SPECIALS))))

    @property
    def index(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self.tokens)}

    @property
    def pad(self) -> int:
        return self.tokens.index(PAD)

    @property
    def bos(self) -> int:
        return self.tokens.index(BOS)

    @property
    def eos(self) -> int:
        return self.tokens.index(EOS)

    def atoms(self) -> np.ndarray:
        """(tokens, len(HEAVY)) int16: the heavy atoms each token places (one row of zeros for non-atoms)."""
        a = np.zeros((len(self.tokens), len(HEAVY)), np.int16)
        for i, t in enumerate(self.tokens):
            e = token_element(t)
            if e is not None and e != "H":
                a[i, HEAVY_INDEX[e]] = 1
        return a

    def encode(self, smiles: str) -> np.ndarray | None:
        """BOS, the tokens, EOS as int16 ids; None when a token is outside the vocabulary."""
        idx = self.index
        try:
            return np.array([self.bos, *(idx[t] for t in tokenize(smiles)), self.eos], np.int16)
        except KeyError:
            return None

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            t = self.tokens[int(i)]
            if t == EOS:
                break
            if t not in SPECIALS:
                out.append(t)
        return "".join(out)


assert set(ELEMENT_INDEX) >= set(HEAVY)
