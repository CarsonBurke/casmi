"""Resolve rollout spellings through the shared chemical identity and Morgan caches."""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from casmi.aligned.specrefine.objective import exact_rewards, group_rewards
from casmi.chem import (
    KEY,
    MORGAN_BITS,
    MORGAN_RADIUS,
    MetricKeys,
    formula_vector,
    metric_key_mol,
    morgan_cache,
    pack_morgan,
    parse_formula,
)
from casmi.denovo.tokens import Vocab


@cache
def quiet_rdkit():
    RDLogger.DisableLog("rdApp.*")


@cache
def generator():
    return rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)


def describe(smiles: str, key: bytes | None, bits: np.ndarray | None, dense: bool = True):
    quiet_rdkit()
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or not mol.GetNumAtoms():
        return None, b"", np.zeros(MORGAN_BITS // 64, np.uint64) if dense else None
    try:
        formula = formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(mol)))
    except (KeyError, ValueError):
        formula = np.zeros(0, np.int16)
    if dense and bits is None:
        fp = generator().GetFingerprintAsNumPy(mol)
        bits = np.packbits(fp).view(np.uint64)
    if key is None:
        key = (metric_key_mol(mol) or "").encode("ascii")
    return formula, key, bits


def describe_many(rows):
    return [describe(*row) for row in rows]


class RewardPool:
    def __init__(self, workers: int, vocab: Vocab, *, reward: str = "v1"):
        self.vocab = vocab
        self.keys = MetricKeys()
        self.dense = reward == "v1"
        self.exact_terms = {"exact_bonus": 1.0, "duplicate_penalty": -0.25} if reward == "v3" else {}
        self.morgan = morgan_cache() if self.dense else None
        self.workers = ProcessPoolExecutor(workers, mp.get_context("forkserver"))
        self.coordinator = ThreadPoolExecutor(1)
        self.resolved = {}
        self.new_keys = {}
        self.new_morgan = {}

    def _resolve(self, spellings):
        missing = list(dict.fromkeys(s for s in spellings if s not in self.resolved))
        if missing:
            series = pl.Series("smiles", missing)
            keys = dict(self.keys.held(series).iter_rows())
            fps = {}
            if self.morgan is not None:
                found = self.morgan.found(series)
                idx, _, off = self.morgan.arrays()
                fps = dict(zip(found["smiles"], pack_morgan(idx, off, found["row"].to_numpy()), strict=True))
            jobs = [(s, keys.get(s), fps.get(s), self.dense) for s in missing]
            jobs = [jobs[i:i + 4] for i in range(0, len(jobs), 4)]
            for s, row in zip(missing, (r for chunk in self.workers.map(describe_many, jobs) for r in chunk), strict=True):
                self.resolved[s] = row
                if row[0] is not None:
                    if s not in keys:
                        self.new_keys[s] = row[1]
                    if self.dense and s not in fps:
                        self.new_morgan[s] = row[2]
        return [self.resolved[s] for s in spellings]

    def _compute(self, generated, done, truths, formulas):
        prompts, draws, length = generated.shape
        completions = [self.vocab.decode(seq) if complete else ""
                       for seq, complete in zip(generated.reshape(-1, length), done.ravel(), strict=True)]
        labels = [self.vocab.decode(seq) for seq in truths]
        structures = self._resolve(labels + completions)
        reward = np.empty((prompts, draws), np.float32)
        stats = np.empty((prompts, 3), np.float32)
        for i, (target_formula, (_, target_key, target_fp)) in enumerate(zip(formulas, structures[:prompts], strict=True)):
            start = prompts + i * draws
            formula, keys, fp = zip(*structures[start:start + draws], strict=True)
            valid = np.array([f is not None for f in formula])
            match = np.array([np.array_equal(f, target_formula) for f in formula])
            keys = np.asarray(keys, dtype=KEY)
            if self.dense:
                reward[i] = group_rewards(keys, np.stack(fp), valid, match, target_key, target_fp)
            else:
                reward[i] = exact_rewards(keys, valid, match, target_key, **self.exact_terms)
            stats[i] = match.mean(), len(set(keys) - {b""}), (keys == target_key).any()
        return reward, stats

    def submit(self, generated, done, truths, formulas):
        return self.coordinator.submit(self._compute, generated, done, truths, formulas)

    def flush(self):
        if self.new_keys:
            self.keys.add(list(self.new_keys), {"key": np.asarray(list(self.new_keys.values()), dtype=KEY)})
            self.new_keys.clear()
        if self.new_morgan:
            packed = np.stack(list(self.new_morgan.values())).view(np.uint8)
            row, idx = np.nonzero(np.unpackbits(packed, axis=1))
            self.morgan.add(list(self.new_morgan), {"idx": idx.astype(np.uint16)},
                            {"off": np.bincount(row, minlength=len(packed))})
            self.new_morgan.clear()

    def close(self):
        self.coordinator.shutdown()
        self.workers.shutdown()
