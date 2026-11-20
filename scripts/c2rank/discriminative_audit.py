"""Audit the actual c2 fit and control acquisitions, candidate identities and embargoes."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.chem import hill, parse_formula
from casmi.denovo.tokens import Vocab, heavy_counts
from casmi.receipt import file_digest

from scripts.c2rank.discriminative import ORIGIN, PACK, ROOT

SPLIT = Path("data/tmp/hardneg_20261120/c2/draw_split")
REG = Path("data/tmp/hardneg_20261120/own/registry_v2")
EVAL = Path("data/eval_lists/v1/queries.parquet")
LIB = Path("data/library")
S2 = Path("data/e2s/ksel/s2.parquet")
MEMBERS = Path("data/e2s/kgroups/members.parquet")
NOVEL = Path("data/aligned/holdouts/novel_z.parquet")
ORIGIN_SHA = "b8aab786911d20930f236941958a4992419df46c017e1fb8c333fdb831e65450"
FIT_SHA = "6fee49363bfd483e0ce991fc818663e8eb85f49b0f350b2cc44b70ad134edfc0"


def check(path, expected):
    actual = file_digest(path)
    if actual != expected:
        raise ValueError(f"Digest mismatch for {path}")
    return actual


def sign_output(seal_dir, name):
    seal = json.loads((seal_dir / "split.json").read_text())
    path = seal_dir / f"{name}.parquet"
    check(path, seal["outputs"][name])
    return pl.read_parquet(path)


def values(frame, name):
    return set(frame[name].drop_nulls())


def scans(frame, *columns):
    return np.unique(np.concatenate([frame[c].explode().drop_nulls().to_numpy() for c in columns]))


def acquisitions(bags, table, molecules):
    rows = bags.select("mol", "spectra", "pack_rows").explode("spectra", "pack_rows")
    idx = rows["pack_rows"].to_numpy()
    np.testing.assert_array_equal(table["spec_id"].to_numpy()[idx], rows["spectra"])
    np.testing.assert_array_equal(table["mol"].to_numpy()[idx], rows["mol"])
    np.testing.assert_array_equal(molecules["key"].to_numpy()[bags["mol"].to_numpy()], bags["truth_key"])
    assert (table["role"].to_numpy()[idx] & 1).all()
    assert molecules["train"].to_numpy()[bags["mol"].to_numpy()].all()
    return scans(bags, "spectra")


def audit_drawings(root, fit, pairs, paths):
    bags = fit.select("bag", "bag_id", "formula", "truth_key", "truth_smiles")
    aligned = pairs.join(bags, on=["bag", "bag_id"], validate="m:1")
    assert len(aligned) == len(pairs)
    truth = aligned.filter(pl.col("origin") == "truth")
    assert len(truth) == len(bags) == truth["bag"].n_unique()
    assert truth["truth_smiles"].equals(truth["scored_smiles"])
    assert truth["truth_key"].equals(truth["metric_key"])
    assert not pairs.select("bag", "metric_key").is_duplicated().any()
    assert (pairs.filter(pl.col("origin") != "truth").group_by("bag", "origin").len()["len"] <= 16).all()
    key = ["bag_id", "metric_key", "issued_smiles", "source_rank", "origin", "formula"]
    candidates = [pl.scan_parquet(Path(path)).select("bag_id", "metric_key", issued_smiles="smiles",
                  source_rank="native_rank" if Path(path).name == "pool.parquet" else "rank",
                  origin="source", formula="candidate_formula")
                  for path in paths if Path(path).name in ("pool.parquet", "negatives.parquet")]
    rivals = aligned.filter(pl.col("origin") != "truth").select(key)
    signed = pl.concat(candidates, how="vertical_relaxed").collect().cast(rivals.schema)
    assert rivals.join(signed, on=key, how="anti", nulls_equal=True).is_empty()

    vocab = Vocab(tuple(json.loads((root / "vocab.json").read_text())["tokens"]))
    atoms = vocab.atoms()
    offsets = np.load(root / "sp_off.npy", mmap_mode="r")
    tokens = np.load(root / "sp_tok.npy", mmap_mode="r")
    names = aligned.select("spelling", "scored_smiles", "formula").unique()
    assert names["spelling"].n_unique() == names.height == len(offsets) - 1
    expected = {f: heavy_counts(f) for f in names["formula"].unique()}
    for pointer, name, formula in names.iter_rows():
        seq = tokens[offsets[pointer]:offsets[pointer + 1]]
        assert seq[0] == vocab.bos and seq[-1] == vocab.eos and vocab.decode(seq) == name
        np.testing.assert_array_equal(atoms[seq].sum(axis=0), expected[formula], err_msg=name)
    return {"rows": len(pairs), "physical_spellings": len(names),
            "target_tokens": int((np.diff(offsets)[pairs["spelling"].to_numpy()] - 1).sum())}


def audit(verify_drawings=False):
    root = ROOT / "fit_v1"
    binding_path = root / "binding.json"
    assert file_digest(binding_path)["sha256"] == FIT_SHA
    assert file_digest(ORIGIN)["sha256"] == ORIGIN_SHA
    binding = json.loads(binding_path.read_text())
    for name, sig in binding["files"].items():
        check(root / name, sig)
    for name, sig in binding["inputs"].items():
        check(Path(name), sig)

    fit = pl.read_parquet(root / "bags.parquet")
    pairs = pl.read_parquet(root / "pairs.parquet")
    signed = sign_output(SPLIT / "expansion", "first1024")
    control = sign_output(SPLIT / "controls", "control64")
    allowed = sign_output(SPLIT, "allowed_bags")
    excluded = sign_output(SPLIT, "exclusions")
    protected_keys = sign_output(SPLIT, "protected_keys")
    protected_formulas = sign_output(SPLIT / "c2rank", "protected_formulas")
    payload = ["bag_id", "mol", "mol_id", "truth_key", "formula", "hill_formula", "pack_rows", "spectra"]
    assert fit.select(payload).equals(signed.select(payload))
    drawings = audit_drawings(root, fit, pairs, binding["inputs"]) if verify_drawings else None
    bags = pl.concat([fit.select(payload), control.select(payload)])
    assert not bags.join(allowed.select(payload), on=payload, how="anti").height
    assert not values(bags, "bag_id") & values(excluded, "bag_id")

    eval_ = pl.read_parquet(EVAL)
    eval_scans = scans(eval_, "spectra", "q_spectra")
    hold = json.loads((SPLIT / "c2rank/holdout_check.json").read_text())
    for path in (EVAL, S2, MEMBERS, NOVEL, PACK / "molecules.parquet"):
        check(path, hold["sources"][str(path)])
    s2_ids = pl.read_parquet(S2, columns=["mol_id", "group"])
    s2 = (pl.scan_parquet(MEMBERS).select("mol_id", "group", "formula", "spectra")
          .join(s2_ids.lazy(), on=["mol_id", "group"], how="semi").collect())
    assert len(s2) == len(s2_ids)
    assert not values(bags, "mol_id") & values(s2, "mol_id")
    novel = pl.read_parquet(NOVEL).filter(pl.col("kind").is_in(["structure", "twin", "prior_variant"]))
    parent_keys = pl.read_parquet(REG / "excluded_keys.parquet", columns=["metric_key"])
    embargo_keys = (values(protected_keys, "key") | values(eval_, "key") | values(novel, "key")
                    | values(parent_keys, "metric_key"))
    assert not (values(pairs, "metric_key") | values(bags, "truth_key")) & embargo_keys
    assert not values(pairs, "metric_key") & values(control, "truth_key")
    embargo_formula = values(protected_formulas, "hill_formula")
    embargo_formula |= {hill(parse_formula(f)) for f in values(s2, "formula")
                        | values(eval_, "formula") | values(eval_, "w1_formula")}
    assert not values(bags, "hill_formula") & embargo_formula
    assert not values(fit, "hill_formula") & values(control, "hill_formula")

    spectrum_table = pl.read_parquet(PACK / "spectra.parquet", columns=["spec_id", "mol", "role"])
    molecules = pl.read_parquet(PACK / "molecules.parquet", columns=["key", "train"])
    fit_scans = acquisitions(fit, spectrum_table, molecules)
    control_scans = acquisitions(control, spectrum_table, molecules)
    train_scans = spectrum_table.filter(pl.col("role") & 1 != 0)["spec_id"].to_numpy()
    assert not np.intersect1d(fit_scans, control_scans).size
    assert not np.intersect1d(eval_scans, np.union1d(fit_scans, control_scans)).size

    base = json.loads((SPLIT / "split.json").read_text())
    mirror_path, = [Path(name) for name in base["inputs"] if name.endswith("/group.npy")]
    gnps_path, = [Path(name) for name in base["inputs"] if name.endswith("/panel/withheld.json")]
    parent_scans_path = REG / "excluded_spectra.parquet"
    lib_meta_path = LIB / "spectra_store/meta.parquet"
    lib_structures_path = LIB / "structures.parquet"
    mirror_files = [mirror_path.with_name(f"{col}.npy")
                    for col in ("n", "dmz", "icos", "dprec", "same_mode", "a", "b")]
    for path in (mirror_path, *mirror_files, gnps_path, parent_scans_path, lib_meta_path, lib_structures_path):
        check(path, base["inputs"][str(path)])
    group = np.load(mirror_path, mmap_mode="r")
    gnps = json.loads(gnps_path.read_text())[str(LIB.resolve())]["rows"]
    lib = pl.read_parquet(lib_structures_path, columns=["key", "mol_id"])
    meta = pl.read_parquet(lib_meta_path, columns=["mol_id"])["mol_id"].to_numpy()
    ids = lib.filter(pl.col("key").is_in(protected_keys["key"].implode()))["mol_id"].to_numpy()
    held = np.unique(np.concatenate([np.flatnonzero(np.isin(meta, ids)), gnps, eval_scans, scans(s2, "spectra")]))
    assert len(held) == base["held_union_direct_scans"] and len(group) == len(meta)
    forbidden = np.isin(group, np.unique(group[held]))
    assert forbidden.sum() == base["held_rich_copy_union"]
    edge = {p.stem: np.load(p, mmap_mode="r") for p in mirror_files}
    direct = ((edge["n"] < 4) & (edge["n"] >= 1) & (edge["dmz"] <= .001)
              & (edge["icos"] >= .99) & (edge["dprec"] <= 1.5) & edge["same_mode"])
    a, b = edge["a"][direct], edge["b"][direct]
    sparse = np.union1d(a[forbidden[b]], b[forbidden[a]])
    assert len(sparse) == base["held_sparse_neighbors"]
    old = pl.read_parquet(parent_scans_path, columns=["spectrum_row"])["spectrum_row"].to_numpy()
    selected = np.union1d(fit_scans, control_scans)
    assert not forbidden[selected].any() and not np.intersect1d(selected, np.union1d(sparse, old)).size
    assert not np.intersect1d(group[fit_scans], group[control_scans]).size
    assert not ((np.isin(a, fit_scans) & np.isin(b, control_scans)) |
                (np.isin(b, fit_scans) & np.isin(a, control_scans))).any()

    return {"fit_sha256": FIT_SHA, "checkpoint_sha256": ORIGIN_SHA,
            "fit_bags": len(fit), "control_bags": len(control), "fit_candidates": len(pairs),
            "fit_scans": len(fit_scans), "control_scans": len(control_scans),
            "s2_group_members": len(s2), "protected_direct_scans": len(held),
            "protected_mirror_scans": int(forbidden.sum()), "protected_sparse_neighbors": len(sparse),
            "eval_exact_train_key_overlap": len(values(eval_, "key") & values(molecules.filter("train"), "key")),
            "eval_exact_train_q_scan_overlap": len(np.intersect1d(scans(eval_, "q_spectra"), train_scans)),
            "fit_sources": fit.group_by("e180").len().sort("e180").to_dicts(),
            "fit_control_mirror_overlap": 0, "protected_key_formula_scan_overlap": 0, "drawings": drawings}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-drawings", action="store_true")
    verify = ap.parse_args().verify_drawings
    with usage.Scope() as scope:
        result = audit(verify)
    result["usage"] = scope.report()
    with (ROOT / ("drawing_audit.json" if verify else "embargo_audit.json")).open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result))
