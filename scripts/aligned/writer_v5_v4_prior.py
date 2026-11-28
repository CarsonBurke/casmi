"""Admit uncached prior rows with a complete nonmatching heavy-formula certificate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.pack import WriterPack, key_ids
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, keys_sharing, parse_formula
from casmi.compile_cache import grant
from casmi.inverse.annotate import formula_counts
from scripts.aligned.writer_v5_v4_roles import (
    NORMALIZED,
    OUTER,
    PRIOR,
    SOURCE,
    V4,
    _bind,
    _set_mask,
    open_roles,
)

WHOLE = Path("data/bench/series-guard/wfsr-tuebingen-v2")
CORRECTED = Path("data/tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
LIBRARY = Path("data/library/structures.parquet")
H1 = Path("data/splits/panel_policy_fresh.parquet")
H1_SHA = "ee50321daddbc123fa9a99c7e1a47b5a8e11b40e936087aa26a1248cddc36537"
LIBRARY_SHA = "81317333293defcc5b77b5bfa216d565394b6f968599ee0c15926570d24c2181"


def _formulas(forbidden, inputs):
    """Use complete V4 identity witnesses, including the source-wide WFSR/Tübingen formula set."""
    # The denovo row's InChIKey14 as drawn can witness atom counts for that heavy-atom hash
    # even if tautomer canonicalization would return a different hash for the same drawing.
    tables = (
        (CORRECTED, ("key", "metric_key"), "formula"),
        (PRIOR, ("ik14",), "formula"),
        (LIBRARY, ("key",), "formula"),
        (OUTER, ("truth_key",), "truth_formula"),
        (H1, ("key", "strict_family"), "formula"),
    )
    uncovered = set(forbidden.astype(str).tolist())
    formulas, coverage = set(), {}
    inputs[H1] = _bind(H1, H1_SHA)
    inputs[LIBRARY] = _bind(LIBRARY, LIBRARY_SHA)
    for path, fields, field in tables:
        _bind(path, inputs[path])
        hits = set()
        for key in fields:
            rows = (pl.scan_parquet(path).filter(pl.col(key).is_in(pl.Series(list(uncovered)).implode()))
                    .select(key, field).unique().collect(engine="streaming").drop_nulls(field))
            hits.update(rows[key].to_list())
            formulas.update(rows[field].to_list())
        uncovered -= hits
        coverage[str(path)] = len(hits)
    manifest_path = WHOLE / "manifest.json"
    v4_path = V4 / "manifest.json"
    _bind(v4_path, inputs[v4_path])
    v4 = json.loads(v4_path.read_text())["inputs"]
    manifest_key = str(manifest_path.relative_to("data"))
    inputs[manifest_path] = _bind(manifest_path, v4[manifest_key])
    whole = json.loads(manifest_path.read_text())
    keys_path, formulas_path = WHOLE / "held-keys.parquet", WHOLE / "identity-formulas.parquet"
    for path in (keys_path, formulas_path):
        inputs[path] = _bind(path, v4[str(path.relative_to("data"))])
        _bind(path, whole["outputs"][path.name])
    whole_keys = pl.read_parquet(keys_path)["key"].to_list()
    if (not uncovered.issubset(whole_keys) or len(whole_keys) != whole["counts"]["target_keys"]
            or whole["formula_table_use"] != "identity lookup only"):
        raise ValueError(f"the writer prior lacks formula witnesses for {len(uncovered - set(whole_keys))} embargoed keys")
    formulas.update(pl.read_parquet(formulas_path)["formula"].to_list())
    coverage[str(keys_path)] = len(uncovered)
    if sum(coverage.values()) != len(forbidden):
        raise ValueError("the prior certificate does not cover every forbidden key exactly once")
    return sorted(formulas), coverage


def _compound_vectors(values):
    values = np.ascontiguousarray(values.copy())
    values[:, ELEMENT_INDEX["H"]] = 0
    return values.view(np.dtype(f"V{values.shape[1] * values.dtype.itemsize}")).ravel()


def _formula_mask(index, formulas, formula_ids):
    # All prior rows have a supported tokenizer formula or are explicitly vetoed. A witnessed
    # formula with unsupported elements cannot equal the heavy composition of a supported row.
    raw = {formula: parse_formula(formula) for formula in formulas}
    supported = [formula for formula, counts in raw.items() if counts and counts.keys() <= ELEMENT_INDEX.keys()]
    counts = formula_counts(supported)
    if not len(counts) or not counts.any(axis=1).all():
        raise ValueError("blocked formula witnesses could not be losslessly projected")
    hit = _set_mask(_compound_vectors(index), _compound_vectors(counts.astype(index.dtype)))
    unknown = (formula_ids < 0) | (formula_ids >= len(index))
    safe_formula = ~unknown & ~hit[formula_ids.clip(0, len(index) - 1)]
    return safe_formula, {"blocked_heavy_formulas": int(hit.sum()), "unsupported_witness_formulas": len(raw) - len(supported),
                          "compared_prior_formula_groups": len(index), "safe_formula_rows": int(safe_formula.sum())}


def _expanded_mask(narrow, base, forbidden, formulas):
    pack = WriterPack(narrow / "pack")
    base_pack = WriterPack(base)
    if len(pack.prior_held) != len(base_pack.prior_held):
        raise ValueError("old and clean writer prior address different native rows")
    template = narrow / "normalized_prior.npy"
    if template.is_file():
        known = np.load(template, mmap_mode="r", allow_pickle=False)
    else:
        known = np.load(NORMALIZED, mmap_mode="r", allow_pickle=False)
        eligible = ~pl.read_parquet(PRIOR, columns=["excluded"])["excluded"].to_numpy()
        known = known[eligible]
    n = len(known)
    index = np.load(pack.path / "f_formula.npy", mmap_mode="r", allow_pickle=False)
    f = np.load(pack.path / "prior_f.npy", mmap_mode="r", allow_pickle=False)
    drawn = np.load(pack.path / "prior_key.npy", mmap_mode="r", allow_pickle=False)
    if (n != pack.build["prior"]["corpus_rows"] or
            not np.array_equal(f.shape, drawn.shape) or len(f) != len(pack.prior_held)):
        raise ValueError("prior ordinals disagree across the formula and identity stores")
    comp_ok, counts = _formula_mask(index, formulas, f)
    blocked = key_ids(pl.Series(forbidden.astype(str).tolist()))
    added = pl.read_parquet(pack.path / "prior_added.parquet", columns=["key"])["key"]
    if (len(added) != len(f) - n or not np.array_equal(key_ids(added), drawn[n:])):
        raise ValueError("legacy catalogue prior tail is not in signed row order")
    # Reopen only previously unresolved base compositions. Any old or measured/key veto still applies.
    reopen = np.zeros(len(f), dtype=bool)
    reopen[:n] = comp_ok[:n] & (known == b"")
    reopen &= ~base_pack.prior_held & ~_set_mask(drawn, blocked)
    veto = np.array(pack.prior_held, copy=True)
    veto &= ~reopen
    counts |= {"reopened_rows": int(reopen.sum()), "released_prior_rows": int((~veto).sum())}
    return veto, counts


def _witness_drawings(forbidden, inputs):
    paths = [
        (CORRECTED, ("key", "metric_key"), "smiles"),
        (PRIOR, ("ik14",), "smiles"),
        (LIBRARY, ("key",), "smiles"),
        (OUTER, ("truth_key",), "truth_smiles"),
        (H1, ("key", "strict_family"), "drawing"),
    ]
    whole_manifest = json.loads((WHOLE / "manifest.json").read_text())
    old = WHOLE / "source-v1-manifest.json"
    inputs[old] = _bind(old, whole_manifest["source_v1"])
    ledger = WHOLE / "source-ledger.parquet"
    inputs[ledger] = _bind(ledger, json.loads(old.read_text())["outputs"][ledger.name])
    paths.append((ledger, ("key",), "normalized_smiles"))
    uncovered = set(forbidden.astype(str).tolist())
    witnesses, coverage = [], {}
    for path, fields, spelling in paths:
        _bind(path, inputs[path])
        hits = set()
        for key in fields:
            rows = (pl.scan_parquet(path).filter(pl.col(key).is_in(pl.Series(list(uncovered)).implode()))
                    .select(key, spelling).unique().collect(engine="streaming").drop_nulls(spelling)
                    .filter(pl.col(spelling).str.len_bytes() > 0))
            hits.update(rows[key].to_list())
            witnesses.append(rows[spelling].alias("smiles"))
        uncovered -= hits
        coverage[str(path)] = len(hits)
    if uncovered:
        raise ValueError(f"blocked drawings unresolved for {len(uncovered)} keys")
    return pl.concat(witnesses).unique(), coverage


def _recover_np(narrow, base, forbidden, inputs, band):
    pack, old = WriterPack(narrow / "pack"), WriterPack(base)
    idx = np.arange(len(pack.prior_held), dtype=np.int64)
    max_base = pack.build["prior"]["corpus_rows"]
    in_doubt = np.flatnonzero((idx < max_base) & pack.prior_np & ~old.prior_held & pack.prior_held)
    heavy = pack.prior_formula[in_doubt].astype(np.float64) @ ELEMENT_MASSES >= 450
    rows = in_doubt[heavy if band == "heavy" else ~heavy]
    drawn = np.load(pack.path / "prior_key.npy", mmap_mode="r", allow_pickle=False)
    blocked = key_ids(pl.Series(forbidden.astype(str).tolist()))
    rows = rows[~_set_mask(drawn[rows], blocked)]
    included = ~pl.read_parquet(PRIOR, columns=["excluded"])["excluded"].to_numpy()
    if int(included.sum()) != max_base or not len(rows):
        raise ValueError("the native prior is empty or no longer addressed by the source ordinals")
    raw_rows = np.flatnonzero(included)[rows]
    source = (
        pl.scan_parquet(PRIOR).with_row_index("ordinal")
        .filter(pl.col("ordinal").is_in(pl.Series(raw_rows, dtype=pl.UInt32).implode()))
        .select("ordinal", "smiles").collect(engine="streaming")
    )
    if not np.array_equal(source["ordinal"].to_numpy(), raw_rows) or source["smiles"].null_count():
        raise ValueError("the NP targets no longer address the original prior")
    witnesses, coverage = _witness_drawings(forbidden, inputs)
    print(json.dumps({f"{band}_probe_rows": len(rows), "blocked_drawings": len(witnesses)}), flush=True)
    keys = keys_sharing(source["smiles"], witnesses, grant())
    safe = ~_set_mask(keys, forbidden)
    new = np.array(pack.prior_held, copy=True)
    new[rows[safe]] = False
    counts = {
        f"{band}_np_rows_checked": len(rows), f"{band}_np_rows_reopened": int(safe.sum()),
        f"{band}_np_aliases_vetoed": int((~safe).sum()), "released_prior_rows": int((~new).sum()),
        f"{band}_probe_resolved_keys": int((keys != b"").sum()),
        f"{band}_probe_blocked_drawings": len(witnesses),
    }
    ledger = pl.DataFrame({"prior_row": rows, "key": keys.tolist(), "admitted": safe})
    return new, counts, coverage, ledger


def extend(narrow: Path, wide: Path, scope, *, recover_np=None) -> dict:
    narrow = narrow.resolve()
    wide.mkdir(parents=True, exist_ok=False)
    (wide / "pack").mkdir()
    original = open_roles(narrow)
    inputs = {Path(k): v for k, v in original["inputs"].items()}
    forbidden = np.load(narrow / "forbidden_keys.npy", allow_pickle=False)
    guard = json.loads((narrow / "pack/fit_guard.json").read_text())
    base = next(p.parent for p in inputs if p.name == "fit_guard.json")
    if base != SOURCE.resolve():
        raise ValueError("wide relaxation requires the original historical prior hard mask")
    if recover_np:
        veto, counts, coverage, ledger = _recover_np(narrow, base, forbidden, inputs, recover_np)
        row_path = wide / f"{recover_np}-prior-certificate.parquet"
        ledger.write_parquet(row_path)
    else:
        formulas, coverage = _formulas(forbidden, inputs)
        veto, counts = _expanded_mask(narrow, base, forbidden, formulas)
        row_path = wide / "blocked-formulas.parquet"
        pl.DataFrame({"formula": formulas}).write_parquet(row_path)
    for path in (narrow / "pack").iterdir():
        if path.name not in ("fit_guard.json", "prior_held.npy"):
            (wide / "pack" / path.name).symlink_to(path.resolve())
    np.save(wide / "pack/prior_held.npy", veto)
    for path in original["outputs"]:
        if path != "pack/fit_guard.json":
            (wide / path).symlink_to((narrow / path).resolve())
    guard["overlays"]["prior_held.npy"] = receipt.file_digest(wide / "pack/prior_held.npy")
    guard["inputs"]["prior_compared_role"] = receipt.file_digest(narrow / "roles.json")
    guard["counts"].update(counts | {"excluded_prior_rows": int(veto.sum())})
    proofs = sorted(d["sha256"] for d in [*guard["overlays"].values(), *inputs.values()])
    guard["cohort_sha256"] = hashlib.sha256("\n".join(proofs).encode()).hexdigest()
    receipt.write(wide / "pack/fit_guard.json", guard)
    outputs = original["outputs"] | {"pack/fit_guard.json": receipt.file_digest(wide / "pack/fit_guard.json"),
                                     row_path.name: receipt.file_digest(row_path)}
    stamp = original | {
        "counts": guard["counts"], "cohort_sha256": guard["cohort_sha256"], "inputs": {str(k): v for k, v in inputs.items()},
        "outputs": outputs, "prior_complement": coverage, "scope": scope.report(),
        "pack": original["pack"] | {"fit_guard.json": receipt.file_identity(wide / "pack/fit_guard.json")},
        "narrow_roles": original.get("narrow_roles", receipt.file_digest(narrow / "roles.json")),
    }
    receipt.write(wide / "roles.json", stamp)
    open_roles(wide)
    return stamp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--narrow", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--recover-np", choices=("heavy", "light"))
    args = ap.parse_args()
    if not os.getenv("MLQ_JOB_ID"):
        ap.error("run the wider prior certificate through cpujob")
    with usage.Scope(whole=True) as scope:
        print(json.dumps(extend(args.narrow, args.out, scope, recover_np=args.recover_np)["counts"],
                         sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
