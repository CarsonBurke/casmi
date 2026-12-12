"""Bind extra proposal observations to the exact canonical training and development rows.

Run once via cpujob as python -m scripts.posterior.prepare_groups ROOT. The GPU
trainer reads only the resulting pinned tensors, never the exclusion registry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import ELEMENT_INDEX, ELEMENTS, hill
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.molstore import mol_cache
from casmi.usage import process
from scripts.posterior import prepare as prep
from scripts.posterior.protocol import TENSORS, verify_inputs

# Only pre-IsoRefine observations. c3_n_support and c3_gen_score can include
# downstream decoder draws. Neither enters this representation.
SUPPORT = (
    "in_analog_delta_m",
    "in_move_regio",
    "in_brics",
    "in_beam2step",
    "in_guided",
    "c3_seed_sim",
    "c3_op_prior",
    "c3_brics_synthon_freq",
    "c3_brics_core_retention",
)


def recover_formulas(rows: pl.DataFrame) -> pl.DataFrame:
    """Use cached atom counts where the library injected a drawing without its formula."""
    missing = rows.filter(pl.col("formula").fill_null("") == "")["smiles"].unique()
    if not len(missing):
        return rows
    store = mol_cache()
    found = store.found(missing).sort("row")
    require(len(found) == len(missing), "missing formula and no cached drawing")
    cols = store.columns()
    ids = found["row"].to_numpy()
    start, end = cols["atom_off"][ids], cols["atom_off"][ids + 1]
    require(np.all(end > start), "empty cached graph")
    # Undo charge shift. Refuse clipped atom fields if exact H is unavailable.
    sizes = end - start
    owner = np.repeat(np.arange(len(found)), sizes)
    position = np.arange(len(owner)) - (np.cumsum(sizes) - sizes)[owner]
    loc = start[owner] + position
    atom = cols["atom_feat"][loc]
    charge = atom[:, 3] - 2
    require((abs(charge) < 2).all(), "charge may be clipped")
    counts = np.zeros((len(ids), len(ELEMENTS) + 1), dtype=np.int16)
    np.add.at(counts, (owner, atom[:, 0]), 1)
    hydrogen = cols["hydrogens"][loc] if "hydrogens" in cols else atom[:, 2]
    require("hydrogens" in cols or (hydrogen < 4).all(), "H count may be clipped")
    np.add.at(counts[:, ELEMENT_INDEX["H"]], owner, hydrogen)
    np.add.at(counts[:, -1], owner, charge)
    unique, inverse = np.unique(counts, axis=0, return_inverse=True)
    formulas = []
    for row in unique:
        charge = int(row[-1])
        suffix = ("+" if charge > 0 else "-") if charge else ""
        if abs(charge) > 1:
            suffix += str(abs(charge))
        formulas.append(hill(dict(zip(ELEMENTS, row[:-1], strict=True))) + suffix)
    found = found.with_columns(recovered=pl.Series(formulas).gather(inverse))
    return (
        rows.join(found.select("smiles", "recovered"), on="smiles", how="left", maintain_order="left")
        .with_columns(
            formula=pl.when(pl.col("formula").fill_null("") == "").then("recovered").otherwise("formula")
        )
        .drop("recovered")
    )


def observations(rows: pl.DataFrame, original: dict[str, np.ndarray]) -> tuple[dict, dict]:
    """Common formula statistics and a compact, arbitrary ID per source/formula pair.

    Only the equality relation of IDs is used. Unavailable formulas are
    singleton unknown alternatives and do not pool with each other.
    """
    valid = original["valid"]
    x = original["x"][valid][:, :3]
    generated = original["gen"][valid]
    n, width = valid.shape
    require(width < 32767 and len(x) == rows.height, "wrong candidate count")
    require(not rows.select(prep.KEY).is_duplicated().any(), "duplicate source slots")
    require(not any(rows.select(prep.KEY).null_count().row(0)), "null source slot")
    q = np.nonzero(valid)[0]
    require(np.array_equal(q, rows["query_id"].rle_id().to_numpy()), "incorrect query grouping")
    formula = rows["formula"].fill_null("")
    missing = (formula == "").to_numpy()
    f = formula.rank(method="dense").to_numpy().astype(np.int64)
    f[missing] = -1 - np.arange(missing.sum())
    # All groups are local to their question. IDs carry no chemical metadata.
    code = pl.DataFrame({"q": q, "f": f, "g": generated}).select(
        union=pl.struct("q", "f").rank(method="dense"),
        local=pl.struct("g", "f").rank(method="dense").over("q"),
    )
    group = code["union"].to_numpy().astype(np.int64) - 1
    local = code["local"].to_numpy().astype(np.int64) - 1
    require(local.min() >= 0 and local.max() < width, "invalid local group")
    count = np.bincount(group)
    maxima = np.full((len(count), 3), -np.inf, dtype=np.float32)
    np.maximum.at(maxima, group, x)
    avg = np.stack([np.bincount(group, a) / count for a in x.T], axis=1)
    # Effective numbers of tied leaders for E and retrieval. A weak tail
    # contributes less than another candidate on equal evidence.
    relative = np.exp((x - maxima[group])[:, (0, 2)])
    support = np.stack([np.log(np.bincount(group, a)) for a in relative.T], axis=1)
    summary = np.concatenate((maxima, avg, support), axis=1)
    require(np.isfinite(summary).all(), "invalid formula summary")
    signals = rows.select(SUPPORT).to_numpy().astype(np.float32)
    require(np.isfinite(signals).all(), "invalid generation support")
    require(np.isin(signals[:, :5], (0, 1)).all(), "wrong proposal indicators")
    signals[~generated] = 0
    signals[:, 5:] = np.arcsinh(signals[:, 5:])
    extras = np.zeros((n, width, 8 + len(SUPPORT)), dtype=np.float32)
    extras[valid] = np.column_stack((summary[group], signals))
    ids = np.zeros((n, width), dtype=np.int16)
    ids[valid] = local
    return {"group": ids, "extra": extras}, {
        "n_questions": n,
        "n_slots": len(q),
        "n_formulas": len(count),
        "n_unknown": int(missing.sum()),
        "n_generated": int(generated.sum()),
        "n_support": dict(zip(SUPPORT, (signals != 0).sum(axis=0).tolist(), strict=True)),
    }


def audit_support(tensors: dict, extras: np.ndarray) -> dict:
    """Train-only conditional truth-vs-rival AUROC and same-bag permuted controls."""
    target = tensors["target"]
    active = tensors["valid"] & tensors["gen"]
    bag, col = np.nonzero(active & (np.arange(active.shape[1]) == target[:, None]))
    keep = active[bag].sum(axis=-1) > 1
    bag, col = bag[keep], col[keep]
    require(len(bag), "no generated train positives with rivals")
    rng = np.random.default_rng(20261211)
    signal = extras[bag, :, 8:]
    alive = active[bag]
    # Per-proposal tie-aware ranks imply exact P(win) for any chosen
    # pseudo-positive. Sample the latter uniformly *within the same bag*.
    from scipy.stats import rankdata

    rank = rankdata(np.where(alive[..., None], signal, np.nan), axis=1, nan_policy="omit")
    auc = (rank - 1) / (alive.sum(axis=1) - 1)[:, None, None]
    pos = auc[np.arange(len(bag)), col]
    permutation = np.array([rng.choice(np.flatnonzero(a), 128) for a in alive])
    null = auc[np.arange(len(bag))[:, None], permutation].mean((0, 1))
    require(np.isfinite(pos).all() and np.all(np.abs(null - 0.5) <= 0.02), "support shuffle drift")
    return {
        "generated_positives_with_rivals": len(bag),
        "within_generated_auc": dict(zip(SUPPORT, pos.mean(0).tolist(), strict=True)),
        "permuted_positive_auc": dict(zip(SUPPORT, null.tolist(), strict=True)),
    }


def prepare_split(root: Path, source: Path, split: str):
    training = split == prep.TRAIN
    file = "train.npz" if training else "test.npz"
    if training:
        audit = {}
        panel = pl.read_parquet(source / prep.PANEL, columns=["truth_key", "truth_ik14", "family", "smiles"])
        base = prep.train_rows(source, panel, audit)
        require(audit == prep.TRAIN_COUNTS, "training exclusions changed")
    else:
        ledger = pl.read_parquet(checked(root / "rows.parquet", TENSORS["rows.parquet"]))
        reps = ledger.filter(pl.col("slot") == pl.col("representative"))
        base = reps.select(prep.KEY).join(
            prep.candidates(source, split), on=prep.KEY, how="left", validate="1:1", maintain_order="left"
        )
    restored = prep.tensors(base)
    with np.load(checked(root / file, TENSORS[file]), allow_pickle=False) as z:
        for key, a in restored.items():
            require(np.array_equal(a, z[key]), f"different {split} order, masks or {key}")
        if not training:
            require(np.array_equal(z["slots"][z["valid"]], reps["slot"].to_numpy()), "different slots")
    source_rows = pl.read_parquet(
        source / prep.SPLIT / split / "assembled_candidates.parquet",
        columns=[*prep.KEY, "formula", *SUPPORT],
    )
    rows = base.select(*prep.KEY, "smiles").join(
        source_rows, on=prep.KEY, how="left", validate="1:1", maintain_order="left"
    )
    del base, source_rows
    extras, report = observations(recover_formulas(rows), restored)
    report["recovered_formulas"] = int((rows["formula"].fill_null("") == "").sum())
    if training:
        report.update(audit_support(restored, extras["extra"]))
    return extras, report


def prepare(root: Path, source: Path = Path("data/tmp")):
    _, receipt = verify_inputs(root)
    out = root / "group_inputs"
    require(not out.exists(), "output already exists")
    for name, sha in prep.INPUTS.items():
        checked(source / name, sha)
    train, train_audit = prepare_split(root, source, prep.TRAIN)
    test, test_audit = prepare_split(root, source, prep.TEST)
    out.mkdir()
    for name, arrays in (("train", train), ("test", test)):
        np.savez(out / f"{name}.npz", **arrays)
    report = {
        "receipt": receipt,
        "source_sha256": prep.digest(Path(__file__)),
        "outputs": {name: prep.digest(out / name) for name in ("train.npz", "test.npz")},
        "train": train_audit,
        "test": test_audit,
        "usage": process(),
    }
    (out / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)
