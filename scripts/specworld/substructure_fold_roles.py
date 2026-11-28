"""Build complementary V4 roles over the existing shared spectrum and fingerprint banks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from scripts.frag_physics.roster import Inputs
from scripts.specworld.substructure_nominate import unsealed_path
from scripts.specworld.union_family_routes import FORMAT as ROUTE_FORMAT
from scripts.specworld.union_family_routes import SCAFFOLDS

FORMAT = "casmi.specworld.substructure-family-complement-v1"
INDEX_FORMAT = "casmi.specworld.substructure-rival-families-v1"
BCE_PASSES = 4
V7_PASSES = 6


def family_routes(folder, inputs):
    route = json.loads(inputs.bind(folder / "manifest.json").read_text())
    if route["format"] != ROUTE_FORMAT or any(route["overlap"].values()) or any(route["inherited_v4_overlap"].values()):
        raise ValueError("substructure refits need the signed family- and copy-closed V4 routes")
    keys = pl.read_parquet(inputs.bind(folder / "keys.parquet", route["outputs"]["keys.parquet"]))
    return route, keys


def owner_routes(folder, members):
    inputs = Inputs()
    route, keys = family_routes(folder, inputs)
    roles = members.select("mol_id", "key").join(
        keys, left_on=["mol_id", "key"], right_on=["qid", "metric_key"],
        validate="1:1", how="left", maintain_order="left",
    )
    if len(roles) != len(keys) or roles["fold"].null_count() or set(roles["fold"]) != {0, 1, 2, 3}:
        raise ValueError("the routed key scope does not address all signed resident owners")
    return inputs, route, roles


def attach_scaffolds(used, measured, workers):
    from casmi.cache import CACHE, cached_values
    from scripts.bench.refit_rank_data import structure_chunk

    used = used.join(measured, on="smiles", how="left", validate="m:1", maintain_order="left")
    missing = used.filter(pl.col("scaffold").is_null() & pl.col("smiles").is_not_null())["smiles"].unique()
    schema = {"parsed_scaffold": pl.String, "parsed_hill": pl.String}
    if len(missing):
        resolved = cached_values(CACHE / "murcko_stereo_free_v1", missing.to_list(),
                                 structure_chunk, schema, workers)
        used = used.join(resolved.select("smiles", "parsed_scaffold"), on="smiles", how="left", validate="m:1")
        used = used.with_columns(pl.coalesce("scaffold", "parsed_scaffold")).drop("parsed_scaffold")
    return used


def family_folds(routes):
    key_folds = routes.select("metric_key", key_fold="fold")
    family_folds = routes.filter(pl.col("family").str.starts_with("murcko:")).select(
        scaffold=pl.col("family").str.strip_prefix("murcko:"), family_fold="fold",
    ).unique()
    return key_folds, family_folds


def candidate_scope(drawings, rivals, measured, routes, workers):
    """Bind both the exact metric key and the depicted stereo-free Murcko family."""
    keys = rivals.select("row", "key").unique()
    used = drawings.select("row", smiles="spelling").join(keys, on="row", validate="1:1")
    used = attach_scaffolds(used, measured, workers)
    key_folds, scaffold_folds = family_folds(routes.rename({"key": "metric_key"}))
    scope = (used.join(key_folds, left_on="key", right_on="metric_key", how="left", validate="m:1")
             .join(scaffold_folds, on="scaffold", how="left", validate="m:1"))
    return scope.select("row", "key", "scaffold", "key_fold", "family_fold").sort("row")


def permitted_candidates(scope, held):
    """Missing scaffold evidence cannot authorize a negative."""
    return scope.filter(
        pl.col("scaffold").is_not_null()
        & (pl.col("key_fold").is_null() | (pl.col("key_fold") != held))
        & (pl.col("family_fold").is_null() | (pl.col("family_fold") != held))
    ).select("row")


def remap_bags(compact, active):
    """Map a compact fold's local owner or raw rival IDs onto shared owner indices."""
    remapped = compact.copy()
    live_owner = (compact >= 0) & (compact < len(active))
    raw_rival = compact >= len(active)
    remapped[live_owner] = active[compact[live_owner]]
    # Temporarily keep mined raw ids distinct from resident owner indices.
    remapped[raw_rival] = -2 - (compact[raw_rival] - len(active))
    return remapped


def make_fold_visits(active, views, donors, pmz, strata, keys, formulas, roots, donor_keys, batch, seed):
    """Pair only fit owners in each view, with one safely masked final batch."""
    from scripts.specworld.pack_substructure_v5 import match_pairs

    count = len(active)
    if count < 2 or batch % 2:
        raise ValueError("a fold needs at least two fit owners and an even listwise batch")
    n = len(keys)
    rng = np.random.default_rng(seed)
    local = np.arange(count)
    visits, swaps, audit = [], [], []
    width = math.ceil(count / batch) * batch
    for epoch, (view, context) in enumerate(zip(views, donors, strict=True)):
        primary = view[active, 0]
        order = np.lexsort((pmz[primary], strata[primary]))
        match = match_pairs(order, strata[primary], keys[active], formulas[active],
                            roots[view[active]], roots[context[active]], donor_keys[context[active]])
        pairs = np.flatnonzero(match > local)
        alone = np.flatnonzero(match < 0)
        if len(alone) % 2:
            alone = np.r_[alone, -1]
        paired = np.column_stack((pairs, match[pairs]))
        blocks = np.vstack((paired, alone.reshape(-1, 2)))
        permutation = rng.permutation(len(blocks))
        used = blocks[permutation].ravel()
        valid = used >= 0
        live = used[valid]
        if len(live) != count or len(np.unique(live)) != count:
            raise ValueError("fit fold visit plan lost or repeated an owner")
        tape = np.full(width, -1, np.int32)
        tape[np.flatnonzero(valid)] = active[live] + epoch * n
        swap = np.full(width, -1, np.int16)
        paired_slots = np.flatnonzero(np.repeat(permutation < len(pairs), 2))
        swap[paired_slots] = (paired_slots % batch) ^ 1
        visits.append(tape.reshape(-1, batch))
        swaps.append(swap.reshape(-1, batch))
        audit.append({"epoch": epoch + 1, "visits": count, "swapped": 2 * len(pairs)})
    return np.concatenate(visits), np.concatenate(swaps), audit


def fold_donors(data, views, scan_ids, local_scan, allowed, seed):
    """Choose donors before truncation so held folds cannot take any of the eight slots."""
    active = np.flatnonzero(allowed)
    held = np.flatnonzero(~allowed)
    data.analogs.rng = np.random.default_rng(seed)
    donors = np.zeros((*views.shape[:2], 8), np.int32)
    for k, rows in enumerate(views):
        for start in range(0, len(active), 4096):
            owners = active[start:start + 4096]
            _, raw = data.analogs.choose(owners, scan_ids[rows[owners, 0]], dropout=True, allowed_donors=allowed)
            donors[k, owners] = np.where(raw >= 0, local_scan[raw.clip(min=0)], 0)
    for start in range(0, len(held), 4096):
        owners = held[start:start + 4096]
        _, raw = data.analogs.choose(owners, scan_ids[views[0, owners, 0]], dropout=False, allowed_donors=allowed)
        donors[0, owners] = np.where(raw >= 0, local_scan[raw.clip(min=0)], 0)
    return donors


def build_index(args, dest):
    from casmi.chem import morgan_cache
    from casmi.inverse.fingerprint import fp_cache
    from scripts.neuralms.fitdata import V4_CORPUS, open_signed_fit
    from scripts.specworld.evaluate_stage1 import FormulaCatalogue
    from scripts.specworld.pack_substructure_v5 import mined_drawings, mined_locations
    from scripts.specworld.substructure_data import STRUCTURES

    fit = open_signed_fit()
    inputs, route, roles = owner_routes(args.routes, fit.members)
    pack = inputs.bind(args.pack / "pack.json")
    meta = json.loads(pack.read_text())
    if meta["binding"]["corpus"] != fit.binding["corpus"] or meta["owners"] != len(roles):
        raise ValueError("fold fingerprint and route proofs address different V4 owners")
    source = json.loads(inputs.bind(V4_CORPUS.parent / "rivals/manifest.json", fit.binding["rival_archive"]).read_text())
    scaffolds = inputs.bind(Path("data") / SCAFFOLDS, route["inputs"]["scaffolds"])
    corpus = inputs.bind(STRUCTURES, meta["binding"]["structures"])
    measured = (pl.scan_parquet(corpus).select("mol_id", "smiles").join(
        pl.scan_parquet(scaffolds), on="mol_id", validate="1:1",
    ).select("smiles", "scaffold").unique().collect())
    if measured.select("smiles").is_duplicated().any():
        raise ValueError("a literal corpus drawing has conflicting signed scaffold witnesses")
    store = FormulaCatalogue(inputs).store
    miners = fit.candidates["row"].unique().sort().to_numpy()
    drawings = mined_drawings(miners, source)
    ms, es, catalogue = mined_locations(miners, source, store, drawings=drawings)
    cached = (ms >= 0) | (catalogue >= 0)
    scope = candidate_scope(drawings.filter(cached), fit.candidates, measured, roles, min(4, grant()))
    index = np.searchsorted(miners, scope["row"].to_numpy())
    scope = scope.with_columns(pl.Series("morgan", ms[index]), pl.Series("inverse", es[index]),
                               pl.Series("isomer_row", catalogue[index]))
    scope.write_parquet(dest / "rival-scope.parquet")
    return {
        "format": INDEX_FORMAT, "inputs": inputs.digests, "binding": meta["binding"]["corpus"],
        "rivals": fit.binding["rival_archive"], "route_roles": route["outputs"]["keys.parquet"],
        "isomer_build": store.meta["build"],
        "cache_generations": {name: cache.generation() for name, cache in (("morgan", morgan_cache()), ("inverse", fp_cache()))},
        "outputs": {"rival-scope.parquet": receipt.file_digest(dest / "rival-scope.parquet")},
        "negatives_unresolved": scope["scaffold"].null_count(), "negatives_cached": len(scope),
    }


def build(args, dest):
    from casmi.chem import morgan_cache
    from casmi.inverse.fingerprint import fp_cache
    from scripts.neuralms.fitdata import SEED, open_signed_fit
    from scripts.specworld.evaluate_stage1 import FormulaCatalogue
    from scripts.specworld.pack_substructure_v5 import (
        BATCH,
        K,
        acquisition_data,
        pack_array,
        pack_mined,
        rival_roles,
        write_csr,
    )

    fit = open_signed_fit()
    inputs, route, roles = owner_routes(args.routes, fit.members)
    inputs.bind(args.routes / "routes.parquet", route["outputs"]["routes.parquet"])
    meta = json.loads(inputs.bind(args.pack / "pack.json").read_text())
    archived = json.loads(inputs.bind(args.original_roles / "roles.json").read_text())
    targets = json.loads(inputs.bind(args.targets / "extra.json").read_text())
    if (meta["binding"]["corpus"] != fit.binding["corpus"] or meta["owners"] != len(roles)
            or archived["pack_sha"] != inputs.digests[str((args.pack / "pack.json").resolve())]
            or archived["binding"] != fit.binding["corpus"] or archived["passes"] != V7_PASSES
            or targets["scan_corpus"] != fit.binding["corpus"] or targets["file"] != archived["expanded_sha"]):
        raise ValueError("fold views, fingerprints and route proof address different V4 owners")
    views = np.load(inputs.bind(args.original_roles / "views.npy", archived["files"]["views"]), mmap_mode="r")
    scan_ids, scan_owner = (pack_array(args.pack, name, meta) for name in ("scan_ids", "owner"))
    if (views.shape[:2] != (V7_PASSES, len(roles)) or not (views[..., 0] > 0).all()
            or not np.array_equal(scan_owner[views[..., 0]], np.broadcast_to(np.arange(len(roles)), views.shape[:2]))):
        raise ValueError("signed V7 views do not address every routed owner")
    store = FormulaCatalogue(inputs).store
    index_proof = json.loads(inputs.bind(args.index / "manifest.json").read_text())
    generations = {name: cache.generation() for name, cache in (("morgan", morgan_cache()), ("inverse", fp_cache()))}
    if (index_proof["format"] != INDEX_FORMAT or index_proof["binding"] != fit.binding["corpus"]
            or index_proof["rivals"] != fit.binding["rival_archive"] or index_proof["route_roles"] != route["outputs"]["keys.parquet"]
            or index_proof["isomer_build"] != store.meta["build"] or index_proof["cache_generations"] != generations):
        raise ValueError("rival family index and signed V4 fit inputs disagree")
    name = "rival-scope.parquet"
    scope = pl.read_parquet(inputs.bind(args.index / name, index_proof["outputs"][name]))
    miners = scope["row"].to_numpy()
    ms, es, catalogue = (scope[name].to_numpy() for name in ("morgan", "inverse", "isomer_row"))
    data, local_scan = acquisition_data(fit, meta, scan_ids)
    folds = roles["fold"].to_numpy()
    keys = np.unique(fit.members["key"].to_numpy(), return_inverse=True)[1]
    formulas = np.unique(fit.members["formula"].to_numpy(), return_inverse=True)[1]
    donor_keys = np.r_[-1, keys[scan_owner[1:]]]
    roots = np.r_[-1, data.analogs.roots[scan_ids[1:]]]
    pmz = np.r_[0., fit.raw.precursor_mz[scan_ids[1:]]]
    strata = np.r_[-1, fit.raw.adduct_id[scan_ids[1:]].astype(np.int64) * 256 + fit.raw.domain_id[scan_ids[1:]]]
    reports, all_miners = {}, []
    for held in range(4):
        fold_dir = dest / str(held)
        fold_dir.mkdir()
        allowed = folds != held
        active = np.flatnonzero(allowed)
        adopted = fit.candidates.join(permitted_candidates(scope, held), on="row", how="semi").sort(
            "group", "row", "key", "near",
        )
        for width in (K, 32):
            rows = remap_bags(rival_roles(fit.members[active], adopted, width), active)
            all_miners.append(np.unique(-rows[rows < -1] - 2))
            np.save(fold_dir / f"rival-{width}.npy", rows.astype(np.int32), allow_pickle=False)
        donors = fold_donors(data, views, scan_ids, local_scan, allowed, SEED + 21)
        if np.any((donors != 0) & (folds[scan_owner[donors].clip(min=0)] == held)):
            raise ValueError("a fold donor holds a forbidden physical owner")
        visit, swap, audit = make_fold_visits(
            active, views, donors, pmz, strata, keys, formulas, roots, donor_keys, BATCH, SEED + 5,
        )
        for name, rows in (("owner", active), ("donors", donors), ("visit", visit), ("swap", swap)):
            np.save(fold_dir / f"{name}.npy", rows, allow_pickle=False)
        reports[str(held)] = {"fit": len(active), "held": int((~allowed).sum()), "passes": audit}
    chosen = np.unique(np.concatenate(all_miners))
    positions = np.searchsorted(miners, chosen)
    positive = np.load(inputs.bind(args.pack / "target.npy", meta["files"]["target"]), mmap_mode="r")
    extra = np.load(inputs.bind(args.targets / "extra-targets.npy", targets["file"]), mmap_mode="r")
    maximum = write_csr(positive, extra, pack_mined(ms[positions], es[positions], catalogue[positions], store), dest)
    np.save(dest / "mined-rows.npy", chosen, allow_pickle=False)
    for held in range(4):
        for width in (K, 32):
            path = dest / str(held) / f"rival-{width}.npy"
            compact = np.load(path, mmap_mode="r+")
            mined = compact < -1
            compact[mined] = len(roles) + np.searchsorted(chosen, -compact[mined] - 2)
            compact.flush()
    files = {str(path.relative_to(dest)): receipt.file_digest(path)
             for path in dest.rglob("*") if path.is_file()}
    return {
        "format": FORMAT, "outputs": files, "inputs": inputs.digests, "binding": meta["binding"]["corpus"],
        "pack": inputs.digests[str((args.pack / "pack.json").resolve())], "expanded": targets["file"],
        "views": {"path": str((args.original_roles / "views.npy").resolve()), "digest": archived["files"]["views"]},
        "max_bits": maximum, "folds": reports, "negatives_unresolved": scope["scaffold"].null_count(),
        "negatives_cached": len(scope), "negatives_packed": len(chosen),
    }


def read_fold(folder, held, pack, meta, expanded):
    """Open the matching producer state and verify every role array before device upload."""
    manifest = folder / "manifest.json"
    proof = json.loads(manifest.read_text())
    stamp = receipt.file_digest(manifest)
    if (proof["format"] != FORMAT or proof["binding"] != meta["binding"]["corpus"]
            or proof["pack"] != receipt.file_digest(pack / "pack.json") or proof["expanded"] != expanded["file"]):
        raise ValueError("complement scope does not match the shared V4 resident banks")
    held = str(held)
    if held not in proof["folds"]:
        raise ValueError("no signed producer fold matches the requested complement")
    inputs = Inputs()

    def read(name):
        path = inputs.bind(folder / name, proof["outputs"][name])
        return np.load(path, mmap_mode="c", allow_pickle=False)

    view_path = inputs.bind(Path(proof["views"]["path"]), proof["views"]["digest"])
    views = np.load(view_path, mmap_mode="c", allow_pickle=False)
    active = read(f"{held}/owner.npy")
    if (active.shape != (proof["folds"][held]["fit"],) or (np.diff(active) <= 0).any()
            or active[0] < 0 or active[-1] >= meta["owners"]):
        raise ValueError("wrong owner geometry for the signed complement")
    scope = {"manifest": stamp, "excluded_fold": int(held), "fit_owners": len(active)}
    return scope, active, views, read, proof["max_bits"]


def upload_fold(folder, held, pack, meta, expanded, *, width=None, passes=BCE_PASSES):
    import torch

    scope, active, views, read, max_bits = read_fold(folder, held, pack, meta, expanded)
    held = str(held)

    def upload(data):
        return torch.from_numpy(data).cuda()

    donors = read(f"{held}/donors.npy")
    if len(views) != V7_PASSES or donors.shape != (*views.shape[:2], 8):
        raise ValueError("the signed complement changed acquisition geometry")
    values = {
        "views": upload(views[:passes]), "donors": upload(donors[:passes]),
        "pad_owner": torch.tensor(int(active[0]), dtype=torch.int32, device="cuda"),
    }
    if width is not None:
        from scripts.specworld.pack_substructure_v5 import BATCH

        compact = read(f"{held}/rival-{width}.npy")
        if compact.shape != (len(active), width) or not np.array_equal(compact[:, 0], active):
            raise ValueError("the signed complement changed rival geometry")
        rivals = np.full((meta["owners"], width), -1, np.int32)
        rivals[active] = compact
        visit, swap = (read(f"{held}/{name}.npy") for name in ("visit", "swap"))
        if visit.shape != swap.shape or visit.shape != (V7_PASSES * math.ceil(len(active) / BATCH), BATCH):
            raise ValueError("the signed complement changed visit geometry")
        count = len(visit) // V7_PASSES * passes
        for name, array in (("rival", rivals), ("visit", visit[:count]), ("swap", swap[:count])):
            values[name] = upload(array)
        for name in ("fp_off", "fp_idx"):
            values[name] = upload(read(f"{name}.npy"))
    return scope, active, values, max_bits


def check_roles(args):
    """Audit the finalized arrays before training rather than inferring parity from planned masks."""
    from scripts.specworld.pack_substructure_v5 import BATCH, K, pack_array

    paths = Inputs()
    _, roster = family_routes(args.routes, paths)
    owner_fold = roster.sort("qid")["fold"].to_numpy()
    pack = json.loads(paths.bind(args.pack / "pack.json").read_text())
    targets = json.loads(paths.bind(args.targets / "extra.json").read_text())
    index_proof = json.loads(paths.bind(args.index / "manifest.json").read_text())
    signatures = paths.digests.copy()
    manifest = json.loads(paths.bind(args.role_dir / "manifest.json").read_text())
    if any(manifest["inputs"].get(path) != digest for path, digest in signatures.items()):
        raise ValueError("unexpected provenance for finalized role arrays")
    raw_owner = pack_array(args.pack, "owner", pack)
    scope = pl.read_parquet(paths.bind(
        args.index / "rival-scope.parquet", index_proof["outputs"]["rival-scope.parquet"],
    )).sort("row")
    for name in ("fp_off.npy", "fp_idx.npy", "mined-rows.npy"):
        paths.bind(args.role_dir / name, manifest["outputs"][name])
    offsets = np.load(args.role_dir / "fp_off.npy", mmap_mode="r", allow_pickle=False)
    indices = np.load(args.role_dir / "fp_idx.npy", mmap_mode="r", allow_pickle=False)
    mined = np.load(args.role_dir / "mined-rows.npy", mmap_mode="r", allow_pickle=False)
    widths = np.diff(offsets)
    if (len(widths) != len(owner_fold) + len(mined) or offsets[0] != 0 or offsets[-1] != len(indices)
            or (widths <= 0).any() or widths.max() != manifest["max_bits"] or indices.max() >= 8192):
        raise ValueError("shared V7 fingerprint CSR geometry changed")
    audit = {}
    for held in range(4):
        info, fit, views, read, _ = read_fold(args.role_dir, held, args.pack, pack, targets)
        allowed = owner_fold != held
        if not np.array_equal(fit, np.flatnonzero(allowed)):
            raise ValueError("fit owners differ from the requested complement")
        for part in range(V7_PASSES):
            v = views[part]
            real = (v > 0)
            if not np.array_equal(raw_owner[v[real]], np.nonzero(real)[0]):
                raise ValueError("a query view contains another owner's physical scan")
        donors = read(f"{held}/donors.npy")
        foreign = (donors > 0) & (owner_fold[raw_owner[donors].clip(min=0)] == held)
        if foreign.any():
            raise ValueError("fold donor tape contains held physical scans")
        visits, swaps = (read(f"{held}/{name}.npy") for name in ("visit", "swap"))
        if visits.shape != swaps.shape or visits.shape != (V7_PASSES * math.ceil(len(fit) / BATCH), BATCH):
            raise ValueError("fold visit/swap geometry changed")
        for epoch, (visit, swap) in enumerate(zip(np.split(visits, V7_PASSES), np.split(swaps, V7_PASSES), strict=True)):
            real = visit >= 0
            paired = swap >= 0
            matched = np.take_along_axis(visit, swap.clip(min=0), axis=1)
            reversed_ = np.take_along_axis(swap, swap.clip(min=0), axis=1)
            local = np.broadcast_to(np.arange(BATCH), swap.shape)
            if (not np.array_equal(np.sort(visit[real] - epoch * len(allowed)), fit)
                    or (paired & (~real | (matched < 0) | (matched == visit) | (reversed_ != local))).any()):
                raise ValueError("fold visit or reciprocal matched spectrum plan changed")
        forbidden = ~np.isin(mined, permitted_candidates(scope, held)["row"].to_numpy())
        counts = {}
        for k in (K, 32):
            rival = read(f"{held}/rival-{k}.npy")
            if rival.shape != (len(fit), k) or not np.array_equal(rival[:, 0], fit):
                raise ValueError("fold rival tape does not align to its fit owner")
            native = (rival >= 0) & (rival < len(allowed))
            external = rival >= len(allowed)
            physical = rival[external] - len(allowed)
            if ((rival < -1).any() or not allowed[rival[native]].all()
                    or (physical >= len(mined)).any() or forbidden[physical].any()):
                raise ValueError("a signed rival is outside the fold complement")
            counts[str(k)] = {
                "competitive": int((rival[:, 1] >= 0).sum()), "full": int((rival[:, -1] >= 0).sum()),
                "external_slots": int(external.sum()),
            }
        audit[str(held)] = info | {"checks": counts, "fold_donor_slots": int((donors[:, fit] > 0).sum()),
                                   "probe_donor_slots": int((donors[0, ~allowed] > 0).sum())}
    return {"format": FORMAT, "inputs": paths.digests, "folds": audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    index, roles, audit = stages.add_parser("index"), stages.add_parser("roles"), stages.add_parser("check")
    for stage, names in ((index, ("pack", "routes", "out")),
                         (roles, ("pack", "targets", "original-roles", "routes", "index", "out")),
                         (audit, ("pack", "targets", "routes", "index", "role-dir", "out"))):
        for name in names:
            stage.add_argument("--" + name, type=unsealed_path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as folder:
        dest = Path(folder)
        with usage.Scope() as scope:
            if args.stage == "check":
                report = check_roles(args)
            else:
                report = (build_index if args.stage == "index" else build)(args, dest)
        receipt.write(dest / "manifest.json", report | {"usage": scope.report()})
        dest.rename(args.out)
    print(json.dumps({name: value for name, value in report.items() if name.startswith("negatives_") or name == "folds"}), flush=True)


if __name__ == "__main__":
    main()
