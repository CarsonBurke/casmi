"""Raw-draw budgets and paired promotion read for SpecRefine."""

from __future__ import annotations

import numpy as np


def round_robin(slices, width, budget):
    """Order slice-major draws so each prefix samples every chosen route."""
    order = (np.asarray(slices)[None, :] * width + np.arange(width)[:, None]).ravel()
    if not 0 < budget <= len(order):
        raise ValueError("draw budget is outside the planned routes")
    return order[:budget]


def prefix_metrics(keys, formula_ok, truth, budgets):
    """Completed wrong-formula draws count toward the budget and against validity."""
    out = {}
    for budget in budgets:
        k = keys[:, :budget]
        valid = formula_ok[:, :budget]
        out[f"recall_{budget}"] = ((k == truth[:, None]) & (k != "")).any(1)
        out[f"unique_{budget}"] = np.array([len(set(row) - {""}) for row in k])
        out[f"unique_formula_{budget}"] = np.array([len(set(row[good]) - {""}) for row, good in zip(k, valid, strict=True)])
        out[f"formula_valid_{budget}"] = valid.sum(1) / budget
    return out


def paired_difference(control, treatment, rng, replicates=2000):
    control = np.asarray(control, dtype=np.float64)
    treatment = np.asarray(treatment, dtype=np.float64)
    delta = treatment - control
    samples = rng.integers(len(delta), size=(replicates, len(delta)))
    interval = np.quantile(delta[samples].mean(1), [0.025, 0.975]).tolist()
    return {"control": float(np.mean(control)), "treatment": float(np.mean(treatment)),
            "delta": float(delta.mean()), "paired_95_ci": interval}


def _describe_draws(rows):
    """Parse once per spelling, reusing any stored exact-input metric key."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    from casmi.chem import metric_key_mol

    RDLogger.DisableLog("rdApp.*")
    out = []
    for smiles, key in rows:
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None or not mol.GetNumAtoms():
            out.append(("", "", ""))
            continue
        formula = CalcMolFormula(mol)
        if key is None:
            key = (metric_key_mol(mol) or "").encode("ascii")
        Chem.RemoveStereochemistry(mol)
        out.append((key.decode("ascii"), Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False), formula))
    return out


def resolve_draws(tokens, ids, workers):
    """Return a compact ledger and draw-to-row map using exact metric keys on emitted SMILES."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    import polars as pl

    from casmi.chem import KEY, MetricKeys

    flat = np.ascontiguousarray(ids.reshape(-1, ids.shape[-1]))
    token_rows = flat.view(np.dtype((np.void, flat.shape[-1] * flat.dtype.itemsize)))
    _, first, inv = np.unique(token_rows, return_index=True, return_inverse=True)
    spellings = [tokens.decode(row) for row in flat[first]]
    distinct = list(dict.fromkeys(spellings))
    store = MetricKeys()
    known = dict(store.held(pl.Series("smiles", distinct)).iter_rows())
    jobs = [(s, known.get(s)) for s in distinct]
    chunks = [jobs[i:i + 32] for i in range(0, len(jobs), 32)]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as pool:
            resolved = [r for chunk in pool.map(_describe_draws, chunks) for r in chunk]
    else:
        resolved = _describe_draws(jobs)
    records = dict(zip(distinct, resolved, strict=True))
    new = [s for s in distinct if s not in known and records[s][1]]
    if new:
        store.add(new, {"key": np.asarray([records[s][0] for s in new], dtype=KEY)})
    return inv.reshape(ids.shape[:-1]), [records[s] for s in spellings]
