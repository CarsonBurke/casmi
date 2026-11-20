"""Close the series guard over owners outside isomer admission and revise the weight design."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from numba import set_num_threads

from casmi import receipt, usage
from casmi.aligned.novelty import nearest
from casmi.aligned.pack import ROLE_TRAIN
from casmi.cache import CACHE, FingerprintCache, locked
from casmi.chem import MORGAN_BITS, MORGAN_RADIUS, _morgan_bits_chunk, pack_morgan, tanimoto
from casmi.data import mirrors
from casmi.eval.report import NO_SPECTRA_SHARE, coverage_bin, query_weights
from scripts.bench import series_weights as v1


def remove_signed(ref: pl.DataFrame, kept: np.ndarray, path: Path, digest: dict) -> None:
    veto = pl.read_parquet(v1.signed(path, digest), columns=["spectrum_row", "spec_id", "mol_id"])
    rows, ids = veto["spectrum_row"].to_numpy(), veto.drop("spectrum_row")
    if not ids.equals(ref[rows].cast(ids.schema)):
        raise ValueError(f"reference ordinals disagree with the signed table: {path}")
    kept[rows] = False


def prior_reference(data: Path, prev: dict) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, dict]:
    bench = data / "bench"
    inputs = prev["inputs"]
    manifest = v1.signed(bench / "series-guard/v2/manifest.json", inputs["guard"])
    guard = json.loads(manifest.read_text())
    ref_path = v1.signed(data / "library/spectra_store/meta.parquet", inputs["reference"])
    ref = pl.read_parquet(ref_path, columns=["spec_id", "mol_id"])
    base = np.ones(len(ref), bool)
    remove_signed(ref, base, manifest.parent / "held-reference-scans.parquet",
                  guard["outputs"]["held-reference-scans.parquet"])
    kept = base.copy()
    for path, digest in inputs["processed"].items():
        directory = bench / Path(path).parent.name / Path(path).name
        added = json.loads(v1.signed(directory / "manifest.json", digest).read_text())
        remove_signed(ref, kept, directory / "extra-reference-scans.parquet",
                      added["outputs"]["extra-reference-scans.parquet"])
    if int(kept.sum()) != prev["reference"]["retained_scans"]:
        raise ValueError("v1 retained scan count disagrees with its guard")
    return ref, base, kept, guard


def copy_closure(data: Path, direct: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    mz = data / "library/spectra_store/mz.npy"
    stat = mz.stat()
    names = (mirrors.VERSION, mirrors.TOL_BUILD, mirrors.TOL, mirrors.ICOS, mirrors.N_MIN, mirrors.PREC)
    mirror = "v{}_build{:g}_tol{:g}_icos{:g}_n{}_prec{:g}".format(*names)
    directory = data / "library/mirrors" / mirror / f"{mz.name}.{stat.st_size}.{stat.st_mtime_ns}"
    if Path((directory / "source.txt").read_text()) != mz.resolve():
        raise ValueError("registered copy map indexes a different spectral store")
    names = ("a", "b", "dmz", "icos", "n", "dprec", "same_mode")
    paths = {name: directory / f"{name}.npy" for name in names}
    pairs = {name: np.load(path, mmap_mode="r", allow_pickle=False) for name, path in paths.items()}
    keep = mirrors.is_copy(pairs, n_min=1)
    component = mirrors.groups(len(direct), pairs["a"][keep], pairs["b"][keep])
    closure = np.isin(component, component[direct])
    return closure, component, {"path": str(directory), "n_min": 1,
                                "arrays": {name: receipt.file_digest(path) for name, path in paths.items()}}


def packed_exceptional(
    data: Path, library: pl.DataFrame, owner: np.ndarray, expected: str | None = None,
) -> np.ndarray:
    cache = FingerprintCache(data / "cache" / CACHE.name / f"morgan{MORGAN_RADIUS}-{MORGAN_BITS}",
                             _morgan_bits_chunk, val_dtype=None)
    structures = library[owner].select("smiles")
    if expected is None:
        rows = cache.rows(structures["smiles"], workers=1)
    else:
        found = structures.join(cache.found(structures["smiles"]), on="smiles", how="left",
                                validate="m:1", maintain_order="left")["row"]
        if found.null_count():
            raise ValueError("the v1 exceptional fingerprints are missing from the shared cache")
        rows = found.to_numpy()
    idx, _, off = cache.arrays()
    packed = pack_morgan(idx, off, rows)
    if expected is not None and hashlib.sha256(packed.tobytes()).hexdigest() != expected:
        raise ValueError("the v1 exceptional fingerprints have changed")
    if not np.any(packed, axis=1).all():
        raise ValueError("an exceptional measured owner has no Morgan fingerprint")
    return packed


def similarities(queries: np.ndarray, refs: np.ndarray) -> np.ndarray:
    result = np.empty((len(queries), len(refs)), np.float64)
    for i in range(0, len(queries), 32):
        result[i:i + 32] = tanimoto(queries[i:i + 32], refs)
    return result


def repair_nearest(
    old: np.ndarray, qfp: np.ndarray, fp: np.ndarray, removed: np.ndarray,
    remaining: np.ndarray, lost_nonanchor: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Reuse an old exact maximum wherever removed owners could not have attained it."""
    loss = lost_nonanchor.copy()
    if removed.any():
        np.maximum(loss, similarities(qfp, fp[removed]).max(axis=1), out=loss)
    affected = (loss > 0) & (loss >= old)
    new = old.copy()
    if affected.any():
        new[affected] = nearest(qfp[affected], fp, remaining)
    return new, int(affected.sum())


def weighted(q: pl.DataFrame, arm: str) -> pl.DataFrame:
    weights = query_weights(q.with_columns(pool=pl.lit(arm), cls=pl.lit("C2")), q.select("qid", "truth_pop"),
                            obscurity=1, pools={arm: 1.0}, class_mix={"C2": 1.0})
    return q.join(weights.rename({"w": "weight"}), on="qid", maintain_order="left", validate="1:1")


def sensitivities(q: pl.DataFrame) -> dict:
    weights, cluster = q["weight"].to_numpy(), q["cluster"].to_numpy()
    cells = len(v1.POPULARITY_EDGES) * q["coverage_bin"].to_numpy() + q["popularity_bin"].to_numpy()
    actual = np.bincount(cells, weights=weights, minlength=NO_SPECTRA_SHARE.size)

    def measure(w: np.ndarray) -> dict:
        mass = np.bincount(cells, weights=w / w.sum(), minlength=len(actual))
        return v1.precision(w, cluster) | {"total_variation_from_obscurity_1": float(abs(mass - actual).sum() / 2)}

    return {"mixing_obscurity": {str(a): measure((1 - a) / len(q) + a * weights) for a in (.25, .5, .75)},
            "cap_multiple_of_uniform_before_renormalizing": {
                str(cap): measure(np.minimum(weights, cap / len(q))) for cap in (4, 10)}}


def distribution(values: np.ndarray) -> dict:
    names = ("min", "p10", "p25", "median", "p75", "p90", "max")
    return dict(zip(names, np.quantile(values, (0, .1, .25, .5, .75, .9, 1)).tolist(), strict=True))


def arm_report(q: pl.DataFrame) -> dict:
    return {"all": v1.support(q),
            "np_db": {str(key[0]).lower(): v1.support(rows) for key, rows in q.group_by("np_db")},
            "domain": {key[0]: v1.support(rows) for key, rows in q.group_by("domain")},
            "sensitivity": sensitivities(q),
            "nearest_measured_median": q["nn_measured"].median(),
            "nearest_measured_max": q["nn_measured"].max(),
            "measured_role1": {"direct_held_exposure": int(q["direct_measured_exposure"].sum()),
                               "before_excluding_all_held_keys": distribution(q["nn_measured_before"].to_numpy()),
                               "after_base_v2": distribution(q["nn_measured_base_v2"].to_numpy()),
                               "after_final": distribution(q["nn_measured"].to_numpy())}}


def exact_measured_roles(data: Path, ref: pl.DataFrame, expected: dict) -> tuple[np.ndarray, dict]:
    """Map wpack's corpus physical indices through stable spectrum IDs and check owner parity."""
    pack = data / "aligned/wpack2"
    fit_path = v1.signed(pack / "spectra.parquet", expected)
    molecule_path = pack / "molecules.parquet"
    corpus_path = data / "corpus/spectra_store/meta.parquet"
    fit = pl.read_parquet(fit_path, columns=["spec_id", "mol", "role"]).filter((pl.col("role") & ROLE_TRAIN) > 0)
    molecules = pl.read_parquet(molecule_path, columns=["mol_id"])["mol_id"].to_numpy()
    corpus = pl.read_parquet(corpus_path, columns=["spec_id", "mol_id"])
    scans = corpus[fit["spec_id"].to_numpy()]
    measured_ids, measured_owners = scans["spec_id"].to_numpy(), scans["mol_id"].to_numpy()
    if not np.array_equal(measured_owners, molecules[fit["mol"].to_numpy()]):
        raise ValueError("wpack2 physical spectrum index disagrees with its corpus owner")

    served_ids = ref["spec_id"].to_numpy()
    order = np.argsort(served_ids)
    positions = np.searchsorted(served_ids, measured_ids, sorter=order)
    if (positions >= len(order)).any():
        raise ValueError("a wpack2 corpus spectrum is missing from the serving store")
    served = order[positions]
    ref_owners = ref["mol_id"].to_numpy()
    if (not np.array_equal(served_ids[served], measured_ids)
            or not np.array_equal(ref_owners[served], measured_owners)
            or not np.all(np.diff(served_ids[order]) > 0)):
        raise ValueError("wpack2 stable spectrum IDs and owners disagree with the serving store")
    role = np.zeros(len(ref), bool)
    role[served] = True
    if int(role.sum()) != len(fit):
        raise ValueError("wpack2 training rows did not map one-to-one into the serving store")
    return role, {"fit": expected, "pack_molecules": receipt.file_digest(molecule_path),
                  "corpus_spectrum_meta": receipt.file_digest(corpus_path)}


def v1_role1_counts(data: Path, ref: pl.DataFrame, role1: np.ndarray) -> tuple[dict, dict]:
    directory = data / "bench/series-guard/v1"
    manifest = directory / "manifest.json"
    guard = json.loads(manifest.read_text())
    corpus = pl.read_parquet(v1.signed(directory / "held-corpus.parquet", guard["outputs"]["held-corpus.parquet"]),
                             columns=["mol_id", "scaffold", "panel"])
    kept = np.ones(len(ref), bool)
    remove_signed(ref, kept, directory / "held-reference-scans.parquet", guard["outputs"]["held-reference-scans.parquet"])
    measured = ref.filter(pl.Series(role1)).join(corpus, on="mol_id", how="inner", validate="m:1")
    counts = (measured.group_by("scaffold", "panel").len(name="direct_role1_scans")
              .sort(["direct_role1_scans", "scaffold", "panel"], descending=[True, False, False]))
    total = int((role1 & ~kept).sum())
    return {"direct_role1_scans": len(measured), "total_veto_role1_scans": total,
            "copy_and_processed_role1_scans": total - len(measured),
            "top_direct_scaffolds": counts.head(10).to_dicts()}, receipt.file_digest(manifest)


def owner_mask(n: int, row_owners: np.ndarray, scan_mask: np.ndarray) -> np.ndarray:
    owners = np.zeros(n, bool)
    owners[row_owners[scan_mask]] = True
    return owners


def measured_profiles(
    data: Path, library: pl.DataFrame, anchor: np.ndarray, has_anchor: np.ndarray,
    target: np.ndarray, owner: np.ndarray, role1: np.ndarray, base: np.ndarray, final: np.ndarray,
    exceptional: np.ndarray, exceptional_scores: np.ndarray,
) -> tuple[dict, dict]:
    before = owner_mask(len(library), owner, role1)
    exposed = before[target]
    before[target] = False
    base_owners = owner_mask(len(library), owner, role1 & base)
    final_owners = owner_mask(len(library), owner, role1 & final)
    if base_owners[target].any() or final_owners[target].any():
        raise ValueError("the measurement guard leaves a held owner in role 1")
    qfp = anchor[target]
    missing = np.flatnonzero(before & ~has_anchor)
    add = np.setdiff1d(missing, exceptional, assume_unique=True)
    add_fp = packed_exceptional(data, library, add)
    add_scores = similarities(qfp, add_fp)

    def extra_max(owners: np.ndarray) -> np.ndarray:
        native = exceptional_scores[:, owners[exceptional]].max(axis=1, initial=0)
        return np.maximum(native, add_scores[:, owners[add]].max(axis=1, initial=0))

    before_nn = nearest(qfp, anchor, (before & has_anchor)[:len(anchor)])
    base_anchor = (base_owners & has_anchor)[:len(anchor)]
    final_anchor = (final_owners & has_anchor)[:len(anchor)]
    baseline = nearest(qfp, anchor, base_anchor)
    after, refreshed = repair_nearest(
        baseline, qfp, anchor, base_anchor & ~final_anchor, final_anchor, np.zeros(len(target)),
    )
    cols = {"direct_measured_exposure": exposed,
            "nn_measured_before": np.maximum(before_nn, extra_max(before)),
            "nn_measured_base_v2": np.maximum(baseline, extra_max(base_owners)),
            "nn_measured": np.maximum(after, extra_max(final_owners))}
    if (cols["nn_measured"] > cols["nn_measured_base_v2"]).any():
        raise ValueError("the final role-1 owner population is not a subset of the v2 base population")
    return cols, {"refreshed_measured_anchor_maxima": refreshed, "retained_role1_owners": int(final_owners.sum()),
                  "additional_measured_fingerprints": len(add),
                  "additional_measured_fingerprints_sha256": hashlib.sha256(add_fp.tobytes()).hexdigest()}


def build(data: Path, previous: Path, out: Path) -> dict:
    prior_report = previous / "report.json"
    prev = json.loads(prior_report.read_text())
    q = pl.read_parquet(v1.signed(previous / "per-query.parquet", prev["per_query"]))
    ref, base, kept, guard = prior_reference(data, prev)
    owner = ref["mol_id"].to_numpy()
    library = pl.read_parquet(v1.signed(data / "library/structures.parquet", prev["inputs"]["library_structures"]),
                             columns=["mol_id", "smiles", "key"])
    fp = np.load(v1.signed(data / "e2s/isomers/anchors/fp.npy", prev["inputs"]["fingerprints"]),
                 mmap_mode="r", allow_pickle=False)
    has_anchor = np.zeros(len(library), bool)
    has_anchor[:len(fp)] = np.any(fp, axis=1)
    retained = np.zeros(len(library), bool)
    retained[owner[kept]] = True
    exceptional = np.flatnonzero(retained & ~has_anchor)
    alt = packed_exceptional(data, library, exceptional, prev["reference"]["fallback_fingerprints_sha256"])
    qfp = fp[q["mol_id"].to_numpy()]
    alt_scores = similarities(qfp, alt)
    threshold = guard["rule"]["proximity_threshold"]
    close = alt_scores >= threshold
    alt_max = alt_scores.max(axis=0)
    culprit = exceptional[alt_max >= threshold]
    direct = np.isin(owner, culprit)
    closure, component, copies = copy_closure(data, direct)
    new_kept = kept & ~closure
    novel = kept & closure

    role1, role_binding = exact_measured_roles(data, ref, guard["fit"])
    old_veto, old_guard = v1_role1_counts(data, ref, role1)
    held_corpus_path = data / "bench/series-guard/v2/held-corpus.parquet"
    held_corpus = pl.read_parquet(v1.signed(held_corpus_path, guard["outputs"][held_corpus_path.name]),
                                  columns=["mol_id"])["mol_id"].to_numpy()
    base_veto_count = int((role1 & ~base).sum())
    base_direct_count = int(np.isin(owner[role1], held_corpus).sum())
    out_rows = np.flatnonzero(closure)
    ref[out_rows].with_columns(
        pl.Series("spectrum_row", out_rows, dtype=pl.UInt32),
        pl.Series("direct", direct[out_rows]), pl.Series("already_blocked", ~kept[out_rows]),
        pl.Series("n1_component", component[out_rows], dtype=pl.UInt32),
        pl.Series("wpack_role1", role1[out_rows]),
    ).write_parquet(out / "held-reference-scans.parquet")
    library[culprit].drop("smiles").with_columns(
        pl.Series("has_corpus_row", culprit < len(fp)),
        pl.Series("nearest_held", alt_max[alt_max >= threshold]),
        pl.Series("held_neighbors", close.sum(axis=0)[alt_max >= threshold]),
    ).write_parquet(out / "held-owners.parquet")

    new_retained = np.zeros(len(library), bool)
    new_retained[owner[new_kept]] = True
    alt_retained = new_retained[exceptional]
    before_anchor, after_anchor = (has_anchor[:len(fp)] & m[:len(fp)] for m in (retained, new_retained))
    old_lib = q["nn_lib"].to_numpy()
    lost_extra = alt_scores[:, ~alt_retained].max(axis=1, initial=0)
    nn_lib, library_refreshed = repair_nearest(
        old_lib, qfp, fp, before_anchor & ~after_anchor, after_anchor, lost_extra,
    )
    np.maximum(nn_lib, alt_scores[:, alt_retained].max(axis=1, initial=0), out=nn_lib)
    if (nn_lib > old_lib).any() or (nn_lib >= threshold).any():
        raise ValueError("the overlay did not close the retained serving-library proximity guard")

    profiles, measured_scope = measured_profiles(
        data, library, fp, has_anchor, q["mol_id"].to_numpy(), owner, role1, base, new_kept,
        exceptional, alt_scores,
    )
    if (profiles["nn_measured"] > nn_lib).any():
        raise ValueError("retained measured coverage exceeds the containing serving reference")

    final = q.rename({"nn_lib": "nn_lib_v1", "weight": "weight_v1"}).with_columns(
        pl.Series("nn_lib", nn_lib), *[pl.Series(name, values) for name, values in profiles.items()],
    ).with_columns(coverage_bin(pl.col("nn_lib")).alias("coverage_bin"))
    parts = {arm: weighted(final.filter(pl.col("panel") == arm), arm) for arm in v1.PANELS}
    pl.concat(list(parts.values())).write_parquet(out / "per-query.parquet")
    panels = {arm: arm_report(rows) for arm, rows in parts.items()}
    common = np.logical_and.reduce([np.array(p["all"]["cell_counts"]) > 0 for p in panels.values()])
    return {
        "inputs": {"weights_v1": receipt.file_digest(prior_report), "guard": prev["inputs"]["guard"],
                   "reference": prev["inputs"]["reference"],
                   "original_scaffold_guard": old_guard, "processed": prev["inputs"]["processed"],
                   "mirrors": copies, "role1_mapping": role_binding},
        "design": prev["design"] | {"proximity_threshold": threshold, "sensitivities_are_descriptive": True},
        "role1_collateral": {
            "scope": "wpack2 role-1 corpus ordinals mapped to served stable spectrum IDs and validated owner IDs",
            "original_role1_scans": int(role1.sum()), "original_scaffold_guard": old_veto,
            "base_v2": {"direct_role1_scans": base_direct_count, "total_veto_role1_scans": base_veto_count,
                        "copy_and_known_processed_role1_scans": base_veto_count - base_direct_count},
            "processed_v2_role1_additions": int((role1 & base & ~kept).sum()),
            "exceptional_owner_role1_additions": int((novel & role1).sum()),
            "combined_role1_veto": int((role1 & ~new_kept).sum()),
        },
        "additional": {
            "exceptional_owner_count": len(exceptional), "held_owners": len(culprit),
            "held_owners_with_corpus_row": int((culprit < len(fp)).sum()),
            "held_truth_owner_pairs": int(close.sum()), "held_truths_with_hits": int(np.any(close, axis=1).sum()),
            "full_direct_scans": int(direct.sum()), "full_copy_closure_scans": int(closure.sum()),
            "new_direct_scans": int((kept & direct).sum()), "new_copy_only_scans": int((novel & ~direct).sum()),
            "new_veto_scans": int(novel.sum()), "new_veto_role1_direct": int((kept & direct & role1).sum()),
            "new_veto_role1_copy_only": int((novel & ~direct & role1).sum()),
            "new_veto_role1": int((novel & role1).sum()), "retained_scans": int(new_kept.sum()),
            "retained_owners": int(new_retained.sum()), "retained_role1_scans": int((new_kept & role1).sum()),
            "refreshed_library_maxima": library_refreshed, "changed_library_maxima": int((old_lib != nn_lib).sum()),
        } | measured_scope,
        "common_support": {"occupied_cells": int(common.sum()),
                           "reference_mass": float(NO_SPECTRA_SHARE[common].sum() / NO_SPECTRA_SHARE.sum()),
                           "rows": {arm: int(common[rows["coverage_bin"].to_numpy(),
                                                   rows["popularity_bin"].to_numpy()].sum())
                                    for arm, rows in parts.items()}},
        "panels": panels,
        "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.glob("*.parquet"))},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "previous", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    set_num_threads(4)
    out = args.out.resolve()
    with locked(out.with_name(f".{out.name}.lock")):
        if out.exists():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as name:
            stage = Path(name)
            with usage.Scope(whole=True, interval=0.05) as scope:
                report = build(args.data.resolve(), args.previous.resolve(), stage)
            receipt.write(stage / "report.json", report | {
                "scope": scope.report(), "process": usage.process(),
                "source": receipt.source_digests() | {"scripts.bench.series_weights": receipt.file_digest(
                    Path(v1.__file__))["sha256"]},
                "versions": receipt.versions(("numpy", "polars", "numba", "scipy", "rdkit")),
            })
            stage.rename(out)
    print(out / "report.json")


if __name__ == "__main__":
    main()
