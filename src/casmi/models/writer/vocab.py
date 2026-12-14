from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from rdkit import Chem

from casmi.core.chem import ELEMENT_INDEX, ELEMENTS, parse_formula

TOKEN = re.compile(r"(\[[^\]]+\]|Br|Cl|%\d{2}|[A-Za-z]|\d|[=#\-+\\/():.~@*$])")
PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"
SPECIALS = (PAD, BOS, EOS)
HEAVY = tuple(e for e in ELEMENTS if e != "H")
HEAVY_INDEX = {e: i for i, e in enumerate(HEAVY)}
_BRACKET_ELEMENT = re.compile(r"^\[(?:\d+)?([A-Z][a-z]?|[cnospb]|se|as)")
_AROMATIC = {"c": "C", "n": "N", "o": "O", "s": "S", "p": "P", "b": "B", "se": "Se", "as": "As"}

DEFAULT_TOKENS: tuple[str, ...] = (
    "<pad>", "<bos>", "<eos>", "#", "%10", "%11", "%12", "(", ")", "-",
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "=",
    "Br", "C", "Cl", "F", "I", "N", "O", "P", "S",
    "[C-]", "[CH2-]", "[CH]", "[C]", "[N+]", "[N-]", "[NH+]", "[NH2+]", "[NH3+]",
    "[N]", "[O-]", "[O]", "[P+]", "[S+]", "[S-]", "[c-]", "[n+]", "[nH]",
    "c", "n", "o", "p", "s",
)


def tokenize(smiles: str) -> list[str]:
    tokens = TOKEN.findall(smiles)
    if "".join(tokens) != smiles:
        raise ValueError(f"untokenizable SMILES {smiles!r}")
    return tokens


def token_element(token: str) -> str | None:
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
    mol = Chem.Mol(mol)
    Chem.RemoveStereochemistry(mol)
    for bond in mol.GetBonds():
        bond.SetBondDir(Chem.BondDir.NONE)
    return mol


def canonical_smiles(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToSmiles(stereo_free(mol))


def random_smiles(mol: Chem.Mol, rng: np.random.Generator) -> str:
    order = rng.permutation(mol.GetNumAtoms()).tolist()
    shuffled = Chem.RenumberAtoms(stereo_free(mol), order)
    return Chem.MolToSmiles(shuffled, canonical=False, doRandom=False, isomericSmiles=False)


def heavy_counts(formula: str) -> np.ndarray:
    v = np.zeros(len(HEAVY), np.int16)
    for e, n in parse_formula(formula).items():
        if e != "H":
            v[HEAVY_INDEX[e]] += n
    return v


def formula_heavy_and_h(formula: str) -> tuple[np.ndarray, int]:
    counts = parse_formula(formula)
    v = np.zeros(len(HEAVY), np.int16)
    h = 0
    for e, n in counts.items():
        if e == "H":
            h += n
        else:
            v[HEAVY_INDEX[e]] += n
    return v, h


@lru_cache(maxsize=16)
def _token_index(tokens: tuple[str, ...]) -> dict[str, int]:
    return {t: i for i, t in enumerate(tokens)}


@dataclass(frozen=True)
class Vocab:
    tokens: tuple[str, ...]

    @classmethod
    def default(cls) -> Vocab:
        return cls(DEFAULT_TOKENS)

    @classmethod
    def build(cls, tokens: set[str]) -> Vocab:
        return cls(SPECIALS + tuple(sorted(tokens - set(SPECIALS))))

    @property
    def index(self) -> dict[str, int]:
        return _token_index(self.tokens)

    @property
    def pad(self) -> int:
        return self.index[PAD]

    @property
    def bos(self) -> int:
        return self.index[BOS]

    @property
    def eos(self) -> int:
        return self.index[EOS]

    def __len__(self) -> int:
        return len(self.tokens)

    def atoms(self) -> np.ndarray:
        a = np.zeros((len(self.tokens), len(HEAVY)), np.int16)
        for i, t in enumerate(self.tokens):
            e = token_element(t)
            if e is not None and e != "H" and e in HEAVY_INDEX:
                a[i, HEAVY_INDEX[e]] = 1
        return a

    def encode(self, smiles: str) -> np.ndarray | None:
        idx = self.index
        try:
            toks = tokenize(smiles)
            return np.array([self.bos, *(idx[t] for t in toks), self.eos], np.int16)
        except (KeyError, ValueError):
            return None

    def decode(self, ids) -> str:
        out: list[str] = []
        eos = self.eos
        for i in ids:
            ii = int(i)
            if ii == eos:
                break
            t = self.tokens[ii]
            if t not in SPECIALS:
                out.append(t)
        return "".join(out)


assert set(ELEMENT_INDEX) >= set(HEAVY)
