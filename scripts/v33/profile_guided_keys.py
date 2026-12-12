"""Check for exact duplicate graph serializations in the guided key path."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from rdkit import Chem

from casmi.usage import process
from casmi.v32 import c3
from scripts.v33.profile_guided_pack import _guided
from scripts.v33.profile_regio import _samples


def _sample_mols(seeds):
    mols = []
    for mol in _guided(seeds):
        try:
            Chem.SanitizeMol(mol)
        except (Chem.rdchem.MolSanitizeException, RuntimeError, ValueError):
            continue
        mols.append(mol)
        if len(mols) == c3.DEFAULT_GUIDED_MAX_CANDIDATES:
            break
    return mols


def _key(mol):
    return c3._fast_guided_metric_key(
        mol, "", c3.metric_key, use_fast_mk=True, seen_mk=set(), mk_to_c3_row={}, seed_mks=set()
    )


def _paired(samples):
    digest = hashlib.sha256()
    _key(Chem.MolFromSmiles("c1ccccc1"))
    totals = {arm: {"cpu": 0.0, "wall": 0.0} for arm in "AB"}
    ratios = []
    for idx, seeds in samples.items():
        mols = _sample_mols(seeds)
        ref = None
        cpu = {"A": 0.0, "B": 0.0}
        for arm in "ABBA":
            # Disabling only the equality shortcut reproduces the old two-call path.
            with patch.object(c3, "_guided_graph_bytes", lambda _: None) if arm == "A" else nullcontext():
                wall = time.perf_counter()
                t = time.process_time()
                result = [_key(mol) for mol in mols]
                elapsed = time.process_time() - t
                totals[arm]["wall"] += time.perf_counter() - wall
                totals[arm]["cpu"] += elapsed
                cpu[arm] += elapsed
            if ref is None:
                ref = result
                for key in result:
                    digest.update(json.dumps(key).encode())
            elif result != ref:
                raise AssertionError(f"Different key or skip decision on bag {idx}")
        ratios.append(cpu["A"] / cpu["B"])
    print(
        json.dumps(
            {
                "seconds": totals,
                "digest": digest.hexdigest(),
                "speedup": totals["A"]["cpu"] / totals["B"]["cpu"],
                "minimum": min(ratios),
                "median": statistics.median(ratios),
                "resources": process(),
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--characterize", action="store_true")
    args = parser.parse_args()
    samples = _samples(args.root)
    if not args.characterize:
        _paired(samples)
        return
    digest = hashlib.sha256()
    raw_key = Chem.MolToInchiKey
    counts = Counter()
    calls = []
    tt = 0.0

    def capture(mol):
        nonlocal tt
        t = time.process_time()
        key = raw_key(mol)
        tt += time.process_time() - t
        calls.append((mol.ToBinary(), mol.ToBinary(Chem.PropertyPickleOptions.AllProps), key))
        return key

    with (
        patch.object(Chem, "MolToInchiKey", capture),
        patch.object(c3, "_guided_graph_bytes", lambda _: None),
    ):
        for seeds in samples.values():
            for mol in _sample_mols(seeds):
                calls.clear()
                digest.update(json.dumps(_key(mol)).encode())
                counts["products"] += 1
                counts["calls"] += len(calls)
                if len(calls) == 2:
                    (first, full_first, k1), (second, full_second, k2) = calls
                    counts["second"] += 1
                    counts["same_key"] += int(k1 == k2)
                    counts["same_allprops"] += int(full_first == full_second)
                    counts["same_default"] += int(first == second)
                    if (first == second or full_first == full_second) and k1 != k2:
                        raise AssertionError("Serialization collision")
    print(
        json.dumps(
            {
                "counts": counts,
                "inchi_cpu": tt,
                "digest": digest.hexdigest(),
                "resources": process(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
