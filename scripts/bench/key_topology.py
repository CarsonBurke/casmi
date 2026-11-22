"""Qualify topology-pruned RDKit key generation on the frozen missing-key sample.

Only immutable atom elements and graph edges enter the rule screen. The
original native rules run in their original relative order, with the
original score and limits. This keeps the native result even at the
tautomer and transform limits. The upstream rule source is pinned byte
for byte to the RDKit release used by the competition metric.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import polars as pl
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from casmi import receipt, usage
from casmi.chem import metric_key

RULE_SHA256 = "72cfe428c2c46c60e02b611e5b1e4dd8f17e817aa5c9109daedd4cae5d33ac07"
RDKIT_VERSION = "2026.03.3"
FIELDS = ("name", "smarts", "bonds", "charges")


def rules_from_release(source: Path) -> list[dict[str, str]]:
    if rdkit.__version__ != RDKIT_VERSION or receipt.file_digest(source)["sha256"] != RULE_SHA256:
        raise ValueError("requires the pinned RDKit 2026.03.3 default tautomer rules")
    tuples = re.findall(r"std::make_tuple\((.*?)\)(?=,\s*std::make_tuple|};)", source.read_text(), re.S)
    entries = [
        ["".join(re.findall(r'"([^"]*)"', token))
         for token in re.findall(r'std::string\(((?:\s*"[^"]*"\s*)+)\)', item)]
        for item in tuples
    ]
    if len(entries) != 37 or any(len(rule) != len(FIELDS) for rule in entries):
        raise ValueError("the rule source does not match the pinned tuple format")
    return [dict(zip(FIELDS, rule, strict=True)) for rule in entries]


def element_filter(atom: Chem.Atom) -> set[int] | None:
    """Conservatively project an atom's Boolean query tree onto elemental constraints."""
    lines = atom.DescribeQuery().splitlines()

    def project(i: int) -> tuple[set[int] | None, int]:
        entry = lines[i]
        depth = len(entry) - len(entry.lstrip())
        name = entry.strip()
        children = []
        i += 1
        while i < len(lines) and len(lines[i]) - len(lines[i].lstrip()) > depth:
            child, i = project(i)
            children.append(child)
        known = re.fullmatch(r"Atom(?:Type|AtomicNum) (\d+) = val", name)
        if known:
            # RDKit aromatic AtomType encodes 1000 plus the atomic number.
            return {int(known[1]) % 1000}, i
        restricted = [child for child in children if child is not None]
        if name == "AtomAnd" and restricted:
            return set.intersection(*restricted), i
        if name == "AtomOr" and restricted and len(restricted) == len(children):
            return set.union(*restricted), i
        return None, i

    return project(0)[0]


def relax(smarts: str) -> str:
    query = Chem.RWMol(Chem.MolFromSmarts(smarts))
    for i in range(query.GetNumAtoms()):
        allowed = element_filter(query.GetAtomWithIdx(i))
        atom = "[" + ",".join(f"#{z}" for z in sorted(allowed)) + "]" if allowed else "*"
        query.ReplaceAtom(i, Chem.AtomFromSmarts(atom))
    for i in range(query.GetNumBonds()):
        query.ReplaceBond(i, Chem.BondFromSmarts("~"))
    return Chem.MolToSmarts(query)


class TopologyKeys:
    def __init__(self, rules: list[dict[str, str]]):
        masks = {}
        for i, rule in enumerate(rules):
            query = relax(rule["smarts"])
            masks[query] = masks.get(query, 0) | (1 << i)
        self.screens = [(Chem.MolFromSmarts(query), mask) for query, mask in masks.items()]

        @lru_cache(maxsize=512)
        def enumerator(mask: int) -> rdMolStandardize.TautomerEnumerator:
            params = rdMolStandardize.CleanupParameters()
            transforms = [rule for i, rule in enumerate(rules) if mask & (1 << i)]
            rdMolStandardize.UpdateParamsFromJSON(params, json.dumps({"tautomerTransformData": transforms}))
            return rdMolStandardize.TautomerEnumerator(params)

        self.enumerator = enumerator

    def key_and_mask(self, smiles: str) -> tuple[str | None, int]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, 0
        Chem.RemoveStereochemistry(mol)
        mask = sum(bits for query, bits in self.screens if mol.HasSubstructMatch(query))
        try:
            canonical = self.enumerator(mask).Canonicalize(mol) if mask else mol
            return Chem.MolToInchiKey(canonical)[:14] or None, mask
        except (RuntimeError, ValueError):
            return None, mask


_worker_keys: TopologyKeys | None = None


def initialize(rules: list[dict[str, str]] | None) -> None:
    global _worker_keys
    RDLogger.DisableLog("rdApp.*")
    _worker_keys = TopologyKeys(rules) if rules else None


def measure(task: tuple[int, list[tuple[str, str]]]) -> tuple[int, int, Counter, list, dict]:
    start, rows = task
    start_time = time.process_time_ns()
    masks, errors = Counter(), []
    for i, (smiles, expected) in enumerate(rows, start=start):
        actual, mask = _worker_keys.key_and_mask(smiles) if _worker_keys else (metric_key(smiles), 0)
        masks[mask] += 1
        if actual != expected:
            errors.append((i, smiles, expected, actual))
    return len(rows), time.process_time_ns() - start_time, masks, errors, usage.process()


def verify(base: Path, source: Path | None, workers: int, block: int) -> dict:
    rules = rules_from_release(source) if source else None
    data = pl.read_parquet(base, columns=["smiles", "key"])
    if data.is_empty():
        raise ValueError("the baseline sample is empty")
    tasks = ((i, data.slice(i, block).rows()) for i in range(0, len(data), block))
    n, key_ns = 0, 0
    masks, failed, meter = Counter(), [], usage.Workers()
    started = time.monotonic()
    with mp.get_context("forkserver").Pool(workers, initializer=initialize, initargs=(rules,)) as pool:
        for count, ns, seen, errors, work in pool.imap_unordered(measure, tasks):
            n += count
            key_ns += ns
            masks.update(seen)
            failed.extend(errors)
            meter.add(work)
    return {
        "keys": n, "key_cpu_s": key_ns / 1e9, "wall_s": time.monotonic() - started,
        "matches": n - len(failed), "mismatch_examples": sorted(failed)[:20],
        "active_rules_mean": sum(mask.bit_count() * count for mask, count in masks.items()) / n if source else None,
        "worker_usage": meter.report(), "workers": workers, "task_rows": block,
        "preload": os.environ.get("LD_PRELOAD"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--rules", type=Path, help="pinned upstream C++ rules; omit to price the native path")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--block", type=int, default=32)
    a = p.parse_args()
    if not (1 <= a.workers <= 8 and a.block > 0):
        p.error("use 1–8 workers and positive task rows")
    with usage.Scope(whole=True) as scope:
        result = verify(a.baseline, a.rules, a.workers, a.block)
        result.update(usage=scope.report(), process=usage.process())
    inputs = {"baseline": a.baseline}
    if a.rules:
        inputs["rdkit_rules"] = a.rules
    result["input"] = receipt.receipt(inputs, {"mode": "topology" if a.rules else "native"})
    receipt.write(a.out, result)
    print(json.dumps({k: v for k, v in result.items() if k != "input"}, indent=2))
    if result["matches"] != result["keys"]:
        raise SystemExit("key disagreement with the pinned baseline")


if __name__ == "__main__":
    main()
