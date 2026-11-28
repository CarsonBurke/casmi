"""Issue blind formula prefixes for the signed V7 V4 recipient acquisitions."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt
from casmi.specworld.data import check_unsealed
from scripts.editsearch.c3_feedback_verify import snapshot
from scripts.editsearch.c3_formula_predict import predict
from scripts.editsearch.c3_macro_inputs import _neutral_masses
from scripts.frag_physics.roster import Inputs
from scripts.specworld.substructure_fold_roles import FORMAT as V7_ROLES
from scripts.specworld.union_family_routes import FORMAT as FAMILY_ROUTES

FORMAT = "casmi-specworld-formula-picker-recipient-roles-v1"
STOCK = Path("data/tmp/c3_formula_fit_20261125")
TEACHERS = Path("data/tmp/ranker_union_20261128/formula-picker")


def recipient_scans(owners, routes, scan_ids, views):
    """Recover exactly the first signed V7 scan bag for every physical owner."""
    owners = owners.select("qid", "fold").sort("qid")
    if (owners["qid"].is_duplicated().any() or views.ndim != 2 or views.shape[0] != len(owners)
            or np.any(views < 0) or np.any(views >= len(scan_ids))):
        raise ValueError("physical recipient observations and owner routes differ")
    indices, slots = np.nonzero(views)
    scans = scan_ids[views[indices, slots]].astype(np.int64, copy=False)
    if (np.any(scans < 0) or np.unique(scans).size != len(scans)
            or len(np.unique(indices)) != len(owners)):
        raise ValueError("every fit recipient needs unique physical acquisitions")
    requests = pl.DataFrame({
        "qid": owners["qid"].to_numpy()[indices], "scan": scans,
        "fold": owners["fold"].to_numpy()[indices],
    })
    actual = routes.select(pl.col("mol_id").alias("qid"), pl.col("scan").cast(pl.Int64),
                           pl.col("fold").cast(requests.schema["fold"]))
    if requests.join(actual, on=["qid", "scan", "fold"], how="anti").height:
        raise ValueError("recipient acquisition does not belong to its signed owner and fold")
    return requests.group_by("qid", "fold", maintain_order=True).agg(spectra=pl.col("scan")).sort("qid")


def prepare(routes: Path, roles: Path, resident: Path, selection: Path, spectra: Path, out: Path) -> dict:
    routes, roles, resident, selection, spectra, out = map(
        check_unsealed, (routes, roles, resident, selection, spectra, out),
    )
    inputs = Inputs()
    route_file = inputs.bind(routes / "manifest.json")
    route = json.loads(route_file.read_text())
    v7 = json.loads(inputs.bind(roles / "manifest.json").read_text())
    pack = json.loads(inputs.bind(resident / "pack.json", v7["pack"]).read_text())
    if (route["format"] != FAMILY_ROUTES or v7["format"] != V7_ROLES
            or v7["inputs"][str(route_file)] != inputs.digests[str(route_file)]
            or any(route["overlap"].values()) or any(route["inherited_v4_overlap"].values())):
        raise ValueError("formula recipients need the exact checked V4 V7 complement roles")
    keys = pl.read_parquet(inputs.bind(routes / "keys.parquet", route["outputs"]["keys.parquet"]),
                           columns=["qid", "fold"])
    scan_routes = pl.read_parquet(inputs.bind(routes / "routes.parquet", route["outputs"]["routes.parquet"]),
                                 columns=["scan", "mol_id", "fold"])
    views = np.load(inputs.bind(Path(v7["views"]["path"]), v7["views"]["digest"]), mmap_mode="r", allow_pickle=False)
    scan_ids = np.load(inputs.bind(resident / "scan_ids.npy", pack["files"]["scan_ids"]), mmap_mode="r",
                       allow_pickle=False)
    scoped = recipient_scans(keys, scan_routes, scan_ids, views[0])
    reserve = json.loads(inputs.bind(selection / "manifest.json").read_text())
    if any(reserve["inputs"]["family_routes"][key] != inputs.digests[str(route_file)][key]
           for key in ("sha256", "bytes")):
        raise ValueError("formula reserve is from a different family route")
    plateau = pl.read_parquet(inputs.bind(selection / "queries.parquet", reserve["outputs"]["queries.parquet"]),
                              columns=["qid", "spectra"])
    if len(plateau) != 134 or plateau["qid"].is_in(scoped["qid"].implode()).any():
        raise ValueError("formula plateau receipts cross the V4 fit owners")

    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
        stage = Path(scratch) / "recipients"
        stage.mkdir()
        files = {}
        for fold in range(5):
            subset = plateau if fold == 4 else scoped.filter(pl.col("fold") == fold).drop("fold")
            path = stage / f"fold{fold}.parquet"
            subset.write_parquet(path)
            files[path.name] = {"digest": receipt.file_digest(path), "owners": len(subset),
                                "scans": int(subset["spectra"].list.len().sum())}
        manifest = {"format": FORMAT, "inputs": inputs.digests, "raw": str(spectra),
                    "physical": snapshot(spectra), "outputs": files}
        receipt.write(stage / "manifest.json", manifest)
        stage.rename(out)
    return manifest


def issue(root: Path, fold: int, teachers: Path, stock: Path, index: Path, out: Path) -> None:
    root, teachers, stock, index, out = map(check_unsealed, (root, teachers, stock, index, out))
    roles = json.loads((root / "manifest.json").read_text())
    if roles["format"] != FORMAT or fold not in range(5):
        raise ValueError("expected an admitted formula recipient fold")
    path = root / f"fold{fold}.parquet"
    raw = check_unsealed(Path(roles["raw"]))
    if receipt.file_digest(path) != roles["outputs"][path.name]["digest"] or snapshot(raw) != roles["physical"]:
        raise ValueError("formula recipients or raw physical spectra changed")
    model = stock / "fit" if fold == 4 else teachers / f"fold{fold}"
    fit = json.loads((model / "manifest.json").read_text())
    if fold != 4 and (fit["config"]["held_fold"] != fold or fit["config"]["initializer"] is not None):
        raise ValueError("formula teacher and recipient fold differ")
    predict(path, raw, model, stock / "features", index, out, prefix=5)


def census(root: Path, index: Path, out: Path) -> dict:
    """Count the native-window work before allocating an entire scorer fold."""
    root, index, out = map(check_unsealed, (root, index, out))
    stamp = json.loads((root / "manifest.json").read_text())
    raw = check_unsealed(Path(stamp["raw"]))
    if stamp["format"] != FORMAT or snapshot(raw) != stamp["physical"]:
        raise ValueError("window census needs the admitted raw measurements")
    mass_file = index / "group_mass.npy"
    masses = np.load(mass_file, mmap_mode="r", allow_pickle=False)
    pieces = []
    for name, binding in stamp["outputs"].items():
        path = root / name
        if receipt.file_digest(path) != binding["digest"]:
            raise ValueError(f"formula recipient file changed: {name}")
        pieces.append(pl.read_parquet(path).with_columns(fold=pl.lit(int(name[4:-8]))))
    queries = pl.concat(pieces)
    observed = _neutral_masses(queries.select("qid", "spectra"), raw / "meta.parquet")
    rows = queries.join(observed, on="qid", how="left", validate="1:1")
    query_mass = rows["query_mass"].to_numpy()
    valid = np.isfinite(query_mass) & (query_mass > 0)
    width = np.zeros(len(rows), dtype=np.int64)
    width[valid] = (np.searchsorted(masses, query_mass[valid] * (1 + 20e-6))
                    - np.searchsorted(masses, query_mass[valid] * (1 - 20e-6)))
    counts = (rows.select("fold", scans=pl.col("spectra").list.len().cast(pl.Int64))
              .with_columns(width=pl.Series(width)).group_by("fold").agg(
                  owners=pl.len(), scans=pl.col("scans").sum(), formulas=pl.col("width").sum(),
                  formula_scan_pairs=(pl.col("scans") * pl.col("width")).sum(),
                  empty=(pl.col("width") == 0).sum(), widest=pl.col("width").max(),
              ).sort("fold").to_dicts())
    report = {"recipient_roles": receipt.file_digest(root / "manifest.json"),
              "native_group_masses": receipt.file_digest(mass_file), "ppm": 20, "counts": counts}
    receipt.write(out, report)
    return report


@njit(cache=True, nogil=True)
def match_recipients(order, strata, mass, groups, family):
    """Pair nearby precursor contexts while keeping copy and family components disjoint."""
    matched = np.full(len(order), -1, dtype=np.int32)
    for position in range(len(order)):
        left = order[position]
        if matched[left] >= 0 or not np.isfinite(mass[left]) or mass[left] <= 0:
            continue
        for other in range(position + 1, min(position + 65, len(order))):
            right = order[other]
            if strata[left] != strata[right] or not np.isfinite(mass[right]) or mass[right] > 1.02 * mass[left]:
                break
            if matched[right] < 0 and groups[left] != groups[right] and family[left] != family[right]:
                matched[left], matched[right] = right, left
                break
    return matched


def partners(root: Path, routes: Path, selection: Path, out: Path) -> dict:
    root, routes, selection, out = map(check_unsealed, (root, routes, selection, out))
    inputs = Inputs()
    manifest = json.loads(inputs.bind(root / "manifest.json").read_text())
    raw = check_unsealed(Path(manifest["raw"]))
    if manifest["format"] != FORMAT or snapshot(raw) != manifest["physical"] or out.exists():
        raise ValueError("wrong-spectrum roles require the admitted raw acquisitions and a new destination")
    roles = []
    for base in (routes, selection):
        path = base / "manifest.json"
        stamp = json.loads(inputs.bind(path, manifest["inputs"][str(path)]).read_text())
        roles.append(pl.read_parquet(inputs.bind(base / "keys.parquet", stamp["outputs"]["keys.parquet"]),
                                     columns=["qid", "fold", "group", "family"]))
    roles = pl.concat(roles)
    measured = (
        pl.scan_parquet(raw / "meta.parquet").with_row_index("acquisition")
        .select(pl.col("acquisition").cast(pl.Int64), "precursor_mz", "adduct", "domain", "high_res").collect()
    )
    blocks = []
    for fold in range(5):
        path = root / f"fold{fold}.parquet"
        block = pl.read_parquet(inputs.bind(path, manifest["outputs"][path.name]["digest"]))
        rows = (block.with_columns(acquisition=pl.col("spectra").list.first(), n_scans=pl.col("spectra").list.len())
                .join(roles.filter(pl.col("fold") == fold), on="qid", how="inner", validate="1:1")
                .join(measured, on="acquisition", how="left", validate="1:1")
                .sort("qid"))
        if len(rows) != len(block):
            raise ValueError("swap context and family roles changed the recipient roster")
        labels = pl.concat_str("adduct", "domain", "high_res", "n_scans", separator="|")
        strata = rows.select(labels.rank("dense")).to_series().to_numpy()
        mass = rows.select(pl.when(labels.is_not_null()).then("precursor_mz").otherwise(float("nan"))).to_series().to_numpy()
        group, family = (rows[name].rank("dense").to_numpy() for name in ("group", "family"))
        qids = rows["qid"].to_numpy()
        valid = match_recipients(np.lexsort((qids, mass, strata)), strata, mass, group, family)
        partners = pl.Series("swap_qid", np.where(valid >= 0, qids[valid.clip(0)], -1)).replace(-1, None)
        blocks.append(rows.select("qid", "fold").with_columns(partners))
    paired = pl.concat(blocks)
    paired.write_parquet(out)
    report = {
        "inputs": inputs.digests, "physical": manifest["physical"], "output": receipt.file_digest(out),
        "scope": "within-fold, exact primary adduct/domain/resolution and scan count, precursor gap <=2%, "
                 "disjoint copy groups and families",
        "counts": paired.group_by("fold").agg(owners=pl.len(), matched=pl.col("swap_qid").is_not_null().sum())
        .sort("fold").to_dicts(),
    }
    receipt.write(out.with_suffix(".json"), report)
    return report


def calibration(reserve: Path, raw: Path, teachers: Path, stock: Path, index: Path, out: Path) -> dict:
    """Issue one label-free reserve formula per fold using one physical feature pass."""
    import lightgbm as lgb
    import numba

    from casmi.chem import ELEMENTS, hill
    from casmi.compile_cache import grant
    from casmi.isoformer.c3_router_formula import CHUNK, _fit_assets, _measure, _predict_part
    from scripts.specworld.substructure_source import NATIVE_SHA
    from scripts.specworld.union_selection_roles import SELECTION_SHA256

    reserve, raw, teachers, stock, index, out = map(check_unsealed, (reserve, raw, teachers, stock, index, out))
    inputs = Inputs()
    sm = inputs.bind(reserve / "selection/manifest.json", SELECTION_SHA256)
    src = json.loads(inputs.bind(reserve / "held-roster/manifest.json", NATIVE_SHA).read_text())
    choice = json.loads(sm.read_text())
    roster = pl.read_parquet(inputs.bind(reserve / "selection/roster.parquet", choice["outputs"]["roster.parquet"]),
                             columns=["qid", "spectra", "lane"]).filter(lane="calibration").drop("lane")
    native = pl.read_parquet(inputs.bind(reserve / "held-roster/bags.parquet", src["outputs"]["bags.parquet"]),
                             columns=["qid", "bag_id", "spectra", "lane", "variant"])
    native = native.filter(lane="calibration", variant="primary").drop("lane", "variant")
    if len(roster) != 358 or not native.select("qid", "spectra").sort("qid").equals(roster.sort("qid")):
        raise ValueError("native source calibration does not use the signed reserve histories")
    if src["inputs"]["selection"] != receipt.file_digest(sm) or out.exists():
        raise ValueError("source calibration needs a bound reserve and a fresh destination")
    before = snapshot(raw)
    available = min(grant(), numba.config.NUMBA_NUM_THREADS, 4)
    numba.set_num_threads(available)
    states = []
    feature_manifest = receipt.file_digest(stock / "features/manifest.json")
    for fold in range(4):
        path = teachers / f"fold{fold}"
        manifest = json.loads(inputs.bind(path / "manifest.json").read_text())
        cfg = manifest["config"]
        if cfg["held_fold"] != fold or cfg["initializer"] is not None or manifest["inputs"]["features"] != feature_manifest:
            raise ValueError("source calibration requires the matching scratch formula head")
        name = cfg["winner"]
        columns = tuple(cfg["fit"][name]["columns"])
        model = inputs.bind(path / f"{name}.txt", manifest["outputs"][f"{name}.txt"])
        if fold == 0:
            head, base_columns, _, masses, vectors = _fit_assets(path, stock / "features", index)
        else:
            head = lgb.Booster(model_file=str(model))
        if columns != base_columns:
            raise ValueError("source calibration posterior fold has a different feature recipe")
        states.append(head)

    work, scans = _measure(roster.with_columns(pl.col("qid").cast(pl.Int64)), raw)
    spectrum = tuple(np.load(raw / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                     for name in ("peak_off", "mz", "intensity"))
    names = lru_cache(32768)(lambda i: hill({e: int(n) for e, n in zip(ELEMENTS, vectors[i], strict=True) if n}))
    results = [[] for _ in states]
    for part in work.iter_slices(CHUNK):
        block = _predict_part(part, scans.join(part.select("qid"), on="qid", how="semi"),
                              spectrum, masses, vectors, names, available)
        if block is None:
            continue
        values = block.select(pl.col(*base_columns).cast(pl.Float32)).to_numpy(order="c")
        for accumulator, model in zip(results, states, strict=True):
            ranks = block.select("qid", "formula", "abs_ppm").with_columns(
                score=pl.Series(model.predict(values, num_threads=available)),
            ).sort(["qid", "score", "abs_ppm", "formula"], descending=[False, True, False, False])
            accumulator.append(ranks.unique("qid", keep="first").select("qid", "formula"))
    if snapshot(raw) != before or any(not rows for rows in results):
        raise ValueError("source calibration lost its fixed physical inputs")
    out.mkdir(parents=True, exist_ok=False)
    summaries = {}
    for fold, rows in enumerate(results):
        first = pl.concat(rows).with_columns(pl.col("qid").cast(native.schema["qid"]))
        output = (native.select("qid", "bag_id").join(first, on="qid", how="left", validate="1:1")
                  .with_columns(rank=pl.lit(1), ok=pl.col("formula").is_not_null()).sort("qid"))
        path = out / f"fold{fold}.parquet"
        output.write_parquet(path)
        summaries[path.name] = {"output": receipt.file_digest(path), "owners": len(output), "issued": output["ok"].sum()}
    report = {"format": "casmi-v7-formula-calibration-nominees-v1", "inputs": inputs.digests,
              "raw": before, "feature_manifest": feature_manifest, "outputs": summaries}
    receipt.write(out / "manifest.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    p = command.add_parser("prepare")
    for name in ("routes", "roles", "resident", "selection", "spectra", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p = command.add_parser("issue")
    for name in ("root", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--fold", type=int, choices=range(5), required=True)
    p.add_argument("--teachers", type=Path, default=TEACHERS)
    p.add_argument("--stock", type=Path, default=STOCK)
    p.add_argument("--index", type=Path, default=Path("data/e2s/isomers"))
    p = command.add_parser("census")
    for name in ("root", "index", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p = command.add_parser("partners")
    for name in ("root", "routes", "selection", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p = command.add_parser("calibration")
    for name in ("reserve", "raw", "teachers", "stock", "index", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = vars(parser.parse_args())
    actions = {"prepare": prepare, "issue": issue, "census": census, "partners": partners, "calibration": calibration}
    result = actions[args.pop("command")](**args)
    if result is not None:
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
