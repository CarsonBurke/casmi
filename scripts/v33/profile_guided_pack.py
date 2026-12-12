"""ABCCBA CPU profile of bit-exact guided Morgan packing on fold-1 proxy seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.DataStructs import BitVectToBinaryText

from casmi.usage import process
from casmi.v32 import c3
from scripts.v33.profile_regio import _samples


def _old(mols):
    gen = c3._guided_rdkit_helpers()["morgan_gen"]
    bits = np.zeros((len(mols), 2048), dtype=np.uint8)
    for i, mol in enumerate(mols):
        if mol is not None:
            bits[i] = gen.GetFingerprintAsNumPy(mol)
    return np.ascontiguousarray(np.packbits(bits, axis=1, bitorder="big"), dtype=np.uint8)


def _bulk(mols):
    vecs = c3._guided_rdkit_helpers()["morgan_gen"].GetFingerprints(mols, numThreads=1)
    return _binary(vecs)


def _binary(vecs):
    packed = b"".join(map(BitVectToBinaryText, vecs)).translate(c3._REVERSE_BITS)
    return np.frombuffer(packed, dtype=np.uint8).reshape(-1, 256)


def _guided(seeds):
    pool = {}
    for seed in seeds:
        mol = Chem.MolFromSmiles(seed)
        Chem.RemoveStereochemistry(mol)
        seed_sf = Chem.MolToSmiles(mol, isomericSmiles=False)
        ranks = Chem.CanonicalRankAtoms(mol, breakTies=False)
        mega = mol.GetNumHeavyAtoms() >= c3._GUIDED_MEGA_HEAVY_ATOMS
        for edit in c3.GUIDED_EDITS:
            for smi, product, _ in c3._guided_apply_edit_mol(mol, edit, ranks, is_mega=mega):
                if smi and smi != seed_sf:
                    pool.setdefault(smi, product)
    return list(pool.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    samples = _samples(parser.parse_args().root)
    variants = {"A": _old, "B": c3._pack_fp2048_mols_u8, "C": _bulk}
    for fn in variants.values():
        fn([Chem.MolFromSmiles("COc1ccc(C)cc1O")])
    totals = {arm: {"cpu": 0.0, "wall": 0.0} for arm in variants}
    digest = hashlib.sha256()
    counts = []
    prep = 0.0
    convert_only = 0.0
    ratios = []
    for idx, seeds in samples.items():
        t = time.process_time()
        mols = _guided(seeds)
        prep += time.process_time() - t
        counts.append(len(mols))
        ref = None
        bag_cpu = dict.fromkeys(variants, 0.0)
        for arm in "ABCCBA":
            wall = time.perf_counter()
            cpu = time.process_time()
            result = variants[arm](mols)
            elapsed = time.process_time() - cpu
            totals[arm]["wall"] += time.perf_counter() - wall
            totals[arm]["cpu"] += elapsed
            bag_cpu[arm] += elapsed
            if result.dtype != np.uint8 or not result.flags.c_contiguous:
                raise AssertionError("Invalid layout")
            if ref is None:
                ref = result
                digest.update(ref)
            elif not np.array_equal(result, ref):
                raise AssertionError(f"Different packed bits for bag {idx}, arm {arm}")
        vecs = c3._guided_rdkit_helpers()["morgan_gen"].GetFingerprints(mols, numThreads=1)
        t = time.process_time()
        converted = _binary(vecs)
        convert_only += time.process_time() - t
        if not np.array_equal(converted, ref):
            raise AssertionError("Invalid conversion")
        ratios.append(bag_cpu["A"] / bag_cpu["B"])
    print(
        json.dumps(
            {
                "products": sum(counts),
                "largest_pool": max(counts),
                "prep_cpu": prep,
                "convert_only_one_pass_cpu": convert_only,
                "ordered_sha256": digest.hexdigest(),
                "seconds": totals,
                "speedup": totals["A"]["cpu"] / totals["B"]["cpu"],
                "median_speedup": statistics.median(ratios),
                "minimum_speedup": min(ratios),
                "resources": process(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
