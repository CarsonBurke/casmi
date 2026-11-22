"""S2-ft leak check (leak control 3 of the ABLATIONS design), independent of the trainer's own guards: for each arm's
config, what `populations` trains, and what its negative-exclusion manifest leaves unmasked.

Per arm (control, f0..f4 boosted at 8 per batch, r1-f0..r1-f4 unboosted; arms fk and r1-fk hold npchem's fold k,
the control all 250; r1-fk must differ from fk only in the boost, its run directory and its step count):
  A. of the 250 np-examples' held spectra (every spectrum of a held-out structure; a C1 query's query spectra and
     mirrors), the arm trains exactly those of its released structures, and each released structure trains;
  B. no training spectrum is a held structure's held spectrum, or a spectrum of another structure whose metric key
     is a held-out one's (a held C1 structure's other spectra train: C1 by design, as for f844f216);
  C. no training spectrum of another structure copies a read spectrum (a query spectrum of the held fold): same
     mode, precursor within 10 ppm and entropy similarity >= MIRROR_SIM (the same measurement deposited under another
     structure). Copies of the held structures' other (public) spectra are counted, not failed: they train a held
     truth's spectrum toward another structure, mostly one of its shortlist rivals (`leak_c_detail.py`, control: 1,556
     pairs, 0 of a query spectrum, 1,449 a rival). That works against the read, alike in every arm and in f844f216.
     Removing them would edit training by the held truths, itself a leak;
  D. no row of any negative table whose metric key is one of the 250 truths' (both keys of npchem's hold) or one of
     their shortlist rows' (metric key and ik14, recomputed here from the roster) is unmasked, for training or
     selection;
  E. validation and npx hold no released structure; the release is recorded in the split binding;
  F. the trainer's startup binding from its initialiser (f844f216, `started_binding`) passes: the arm's manifest
     contains the initialiser's, so the run records the initialiser's negatives under its manifest, and the release
     is the only other difference.
Plus: released structures whose key is a held query's shortlist rival (boosted positives; npchem drops the
like); and, informational, training structures whose metric key is a held-fold shortlist rival (in-batch negatives and
positives, the same in every arm, f844f216 included).
usage: leak_check.py CONFIG_DIR OUT_JSON"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.eval.candidates import metric_keys
from casmi.eval.library import MIRROR_SIM, _pair_sims
from casmi.inverse.train import (LIB_INDEX, ROOT, kept_from, populations, run_config, started_binding,
                                 trained_libraries)
from casmi.receipt import file_digest
from casmi.spectra import SpectrumStore

ARMS = ["control", *(f"f{k}" for k in range(5)), *(f"r1-f{k}" for k in range(5))]
# the fields an r1 arm may differ in from its fold's r8 arm: the boost, its run, and its step count (equal steps)
R1_FIELDS = {"release_per_batch", "run_dir", "epochs", "eval_every_epochs"}
STEP_FIELDS = ("epochs", "eval_every_epochs")
FOLDS = ROOT / "data/e2s/npft/v1/folds.parquet"


def held_spectra(splits: Path, spectra: SpectrumStore, mols: np.ndarray) -> np.ndarray:
    """The split's held spectra of the structures `mols`: all of a held-out one's, the excluded ones of the rest."""
    held_out = np.load(splits / "train_excluded_mols.npy")
    excluded = np.zeros(len(spectra), bool)
    excluded[np.load(splits / "train_excluded_spectra.npy")] = True
    of = np.isin(spectra.mol_id, mols)
    return np.flatnonzero(of & (np.isin(spectra.mol_id, held_out) | excluded))


def copies(spectra: SpectrumStore, held: np.ndarray, train: np.ndarray) -> list[list[int]]:
    """(held, training) spectrum pairs of different structures that are the same measurement."""
    meta = spectra.meta.with_row_index("idx").select("idx", "mol_id", "mode", "precursor_mz")
    # buckets as wide as 10 ppm of the largest held precursor: a pair within 10 ppm sits in the same or adjacent ones
    bucket = float(meta[held]["precursor_mz"].max()) * 1e-5
    q = meta[held].with_columns(bucket=(pl.col("precursor_mz") / bucket).floor().cast(pl.Int64))
    t = meta.filter(pl.Series(train)).with_columns(bucket=(pl.col("precursor_mz") / bucket).floor().cast(pl.Int64))
    q = q.with_columns(bucket=pl.int_ranges(pl.col("bucket") - 1, pl.col("bucket") + 2)).explode("bucket")
    pairs = (q.join(t, on=["bucket", "mode"], suffix="_t")
             .filter((pl.col("mol_id") != pl.col("mol_id_t"))
                     & ((pl.col("precursor_mz") - pl.col("precursor_mz_t")).abs() <= pl.col("precursor_mz") * 1e-5))
             .unique(["idx", "idx_t"]))
    if not pairs.height:
        return []
    mz, intensity = np.asarray(spectra.mz), np.asarray(spectra.intensity)
    full, _ = _pair_sims(pairs["idx"].to_numpy().astype(np.int64), pairs["idx_t"].to_numpy().astype(np.int64),
                         mz, intensity, spectra.peak_off, spectra.precursor_mz,
                         mz, intensity, spectra.peak_off, spectra.precursor_mz)
    hit = pairs.filter(pl.Series(full >= MIRROR_SIM))
    return hit.select("idx", "idx_t").rows()


def unmasked(manifest: dict, keys: pl.Series) -> dict:
    """Per negative table and mask, the rows keyed in `keys` the manifest leaves unmasked (verified masks)."""
    out = {}
    for name, source in manifest["sources"].items():
        table = Path(source["table"]["path"])
        tkey = pl.read_parquet(ROOT / table, columns=["key"])["key"]
        hit = tkey.is_in(keys.implode()).to_numpy()
        for field in ("corrected_exclusion_mask", "selection_exclusion_mask"):
            record = source[field]
            assert file_digest(ROOT / record["path"])["sha256"] == record["sha256"], record["path"]
            mask = np.load(ROOT / record["path"])
            assert mask.dtype == np.bool_ and mask.shape == (len(tkey),)
            out[f"{name}/{field}"] = {"keyed": int(hit.sum()), "unmasked": int((hit & ~mask).sum())}
    return out


if __name__ == "__main__":
    config_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    spectra = SpectrumStore()
    folds = pl.read_parquet(FOLDS, columns=["mol_id", "metric_key", "fold"])
    np250 = folds["mol_id"].to_numpy().astype(np.int64)
    structures = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
    keyed = structures.join(metric_keys(structures["smiles"].to_list(), 8), on="smiles", how="left")
    assert (keyed["mol_id"].to_numpy() == np.arange(keyed.height)).all()
    mol_key = keyed["key"]
    assert (mol_key.gather(np250).to_numpy() == folds["metric_key"].to_numpy()).all(), "fold keys differ from ours"
    roster = pl.read_parquet(ROOT / "data/tmp/inverse2_20261121/shortlist/roster.parquet",
                             columns=["qid", "ik14", "smiles"])
    qids = (pl.read_parquet(ROOT / "data/splits/queries.parquet", columns=["key"]).with_row_index("qid")
            .join(pl.read_parquet(FOLDS, columns=["key", "fold"]), on="key"))
    # every shortlist key of the 250, recomputed here from the roster (not read from the masks' own key list)
    roster250 = roster.filter(pl.col("qid").is_in(qids["qid"].cast(pl.UInt32).implode()))
    assert roster250["qid"].n_unique() == 250
    shortlist_keys = pl.concat([metric_keys(roster250["smiles"].to_list(), 8)["key"].drop_nulls(), roster250["ik14"]])
    query_spectra = (pl.read_parquet(ROOT / "data/splits/queries.parquet", columns=["key", "spectra"])
                     .join(pl.read_parquet(FOLDS, columns=["key", "fold"]), on="key"))

    def fold_query_spectra(held: pl.DataFrame) -> np.ndarray:
        """The spectra a read of these held structures' folds scores: their queries' own."""
        return (query_spectra.filter(pl.col("fold").is_in(held["fold"].unique().implode()))["spectra"]
                .explode().to_numpy().astype(np.int64))

    report, failures, initials = {}, [], {}
    configs = {arm: json.loads((config_dir / f"{arm}.json").read_text()) for arm in ARMS}
    for k in range(5):
        r8, r1 = configs[f"f{k}"], configs[f"r1-f{k}"]
        differ = {f for f in r8.keys() | r1.keys() if r8.get(f) != r1.get(f)}
        if not differ <= R1_FIELDS or r8["release_per_batch"] != 8 or r1["release_per_batch"] != 0:
            failures.append(f"r1-f{k}: differs from f{k} in {sorted(differ)}")
    for arm in ARMS:
        cfg, _ = run_config(["--config", str(config_dir / f"{arm}.json")])
        splits = ROOT / cfg.splits
        fold = arm.removeprefix("r1-")
        held_fold = folds if arm == "control" else folds.filter(pl.col("fold") == int(fold[1:]))
        released_expected = np.setdiff1d(np250, held_fold["mol_id"].to_numpy())
        mols, pop = populations(cfg, spectra)
        train = pop.train
        r = {"train_spectra": int(train.sum()), "train_structures": len(pop.groups),
             "config": {k: v for k, v in configs[arm].items() if k not in STEP_FIELDS}}
        # A
        held_all = held_spectra(splits, spectra, np250)
        trained_held = held_all[train[held_all]]
        trained_owners = np.unique(spectra.mol_id[trained_held])
        r["A"] = {"held_spectra_of_250": len(held_all), "trained": len(trained_held),
                  "trained_structures": len(trained_owners), "released": len(pop.released)}
        if not np.array_equal(trained_owners, released_expected) or not np.array_equal(pop.released, released_expected):
            failures.append(f"{arm} A: trains the held spectra of {len(trained_owners)} structures, "
                            f"releases {len(pop.released)}, expected {len(released_expected)}")
        if not np.isin(released_expected, np.array(sorted(pop.groups))).all():
            failures.append(f"{arm} A: a released structure has no training spectrum")
        # B
        hf = held_fold["mol_id"].to_numpy().astype(np.int64)
        held_f = held_spectra(splits, spectra, hf)
        held_out_keys = mol_key.gather(hf[np.isin(hf, np.load(splits / "train_excluded_mols.npy"))])
        same_key = np.flatnonzero(train & mol_key.gather(spectra.mol_id).is_in(held_out_keys.implode()).to_numpy()
                                  & ~np.isin(spectra.mol_id, hf))
        r["B"] = {"held_fold_held_spectra": len(held_f), "trained": int(train[held_f].sum()),
                  "other_structures_same_key": len(same_key),
                  "held_c1_unheld_spectra_trained": int((train & np.isin(spectra.mol_id, hf)).sum())}
        if train[held_f].any() or len(same_key):
            failures.append(f"{arm} B: {int(train[held_f].sum())} held spectra and {len(same_key)} spectra of "
                            f"same-key structures train")
        # C
        hits = copies(spectra, held_f, train)
        read = set(fold_query_spectra(held_fold).tolist())
        of_read = [h for h in hits if h[0] in read]
        r["C"] = {"copies_of_read_spectra": len(of_read), "copies_of_other_held_spectra": len(hits) - len(of_read),
                  "examples": (of_read or hits)[:10]}
        if of_read:
            failures.append(f"{arm} C: {len(of_read)} training spectra copy a read (query) spectrum")
        # D
        manifest = json.loads((ROOT / cfg.negative_exclusions).read_text())
        hold = pl.read_parquet(ROOT / "data/e2s/npft/v1/hold.parquet", columns=["key", "metric_key"])
        keys = pl.concat([shortlist_keys, folds["metric_key"], hold["key"], hold["metric_key"]]).unique()
        r["D"] = unmasked(manifest, keys)
        if any(v["unmasked"] for v in r["D"].values()):
            failures.append(f"{arm} D: unmasked rows " + str({k: v for k, v in r["D"].items() if v["unmasked"]}))
        # E
        bad_val = int(np.isin(spectra.mol_id[pop.val], pop.released).sum())
        bad_npx = int(np.isin(spectra.mol_id[pop.npx], pop.released).sum()) if len(pop.npx) else 0
        binding = kept_from(cfg, selection=False)
        released_keys = sorted(set(mol_key.gather(released_expected).to_list()))
        r["E"] = {"val_released": bad_val, "npx_released": bad_npx,
                  "binding_released": len(binding.get("released", [])),
                  "binding_negatives": binding["negatives"][:8]}
        if bad_val or bad_npx or binding.get("released", []) != released_keys:
            failures.append(f"{arm} E: val {bad_val}, npx {bad_npx}, binding released "
                            f"{len(binding.get('released', []))} of {len(released_keys)} keys")
        # F: the startup binding, as `main` computes it before any weights load
        if cfg.init_model not in initials:
            initials[cfg.init_model] = torch.load(ROOT / cfg.init_model, map_location="cpu", weights_only=False)
        initial = initials[cfg.init_model]
        try:
            started, negatives_from = started_binding(cfg, cfg.init_model, initial, kept_from(cfg))
            r["F"] = {"negatives": started["negatives"][:8], "negatives_manifest": negatives_from,
                      "released": len(started.get("released", []))}
        except ValueError as e:
            r["F"] = {"refused": str(e)}
            failures.append(f"{arm} F: startup refuses: {e}")
        # informational: held-fold shortlist rivals that train as structures (every arm alike)
        fold_qids = qids.filter(pl.col("fold").is_in(held_fold["fold"].unique().implode()))["qid"].cast(pl.UInt32)
        rivals = metric_keys(roster.filter(pl.col("qid").is_in(fold_qids.implode()))["smiles"].to_list(), 8)["key"]
        trained_mols = np.array(sorted(pop.groups), np.int64)
        rival_keys = rivals.drop_nulls().implode()
        r["info_rival_structures_trained"] = int(mol_key.gather(trained_mols).is_in(rival_keys).sum())
        # released structures that are a held query's shortlist rival train boosted (npchem drops such np rows)
        released_rivals = released_expected[mol_key.gather(released_expected).is_in(rival_keys).to_numpy()]
        r["released_rivals"] = released_rivals.tolist()
        # the np-examples library trains only through released structures, so it stays unseen (read as test spectra)
        seen = np.unique(trained_libraries(spectra, pop))
        r["np_examples_lib_seen"] = bool(LIB_INDEX["enveda-np-examples"] in seen)
        if r["np_examples_lib_seen"]:
            failures.append(f"{arm}: the np-examples library is seen, so its spectra train under its own embedding")
        report[arm] = r
        print(arm, json.dumps(r), flush=True)
    report["failures"] = failures
    out_path.write_text(json.dumps(report, indent=1))
    print("FAILURES" if failures else "PASS", *failures, sep="\n", flush=True)
    print(usage.process(), flush=True)
    sys.exit(1 if failures else 0)
