"""Bind fixed native and frontier truth/rival rows for shared-yield replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.kpack import PackedStore, rows_id
from casmi.e2s.ktrain import CostTables
from casmi.isoformer.eval import _pack_read_batches
from casmi.omni import data as odata
from scripts.forward_v3.c3 import checked, read, same_rows
from scripts.frontier_autopsy.sources import forward_fit
from scripts.omni_np.fitrows import CORPUS_KEYS, SCAN_META
from scripts.path_ion_fit.inputs import CANDIDATE, EvalInput, _cells, _stage_panel, open_staged

FORMAT = "shared-yield-pair-stage-v1"
FRONTIER = Path("tmp/codex_frontier_autopsy_20261126/copy-qualified")
FIT = Path("tmp/forward_v31_20261126")
OLD = Path("tmp/forward_v3_20261126")
PARENT = Path("tmp/path_ion_fit_20261126")
PANELS = {"w1": ("w1-disjoint", 57), "np500-table": ("np500-table", 29), "h1-k128": ("h1-k128", 34)}
IDS = ("bag_id", "qid", "row", "ik14")
FRONTIER_LABELS = (
    "close_isomer", "peak_class", "tight_peak_class", "truth_only_tic", "rival_only_tic", "shared_tic",
    "truth_only_bright", "rival_only_bright", "tight_truth_only_bright", "tight_rival_only_bright",
)


def endpoint(rows, role):
    return rows.select("qid", "bag_id", *(pl.col(c).alias(f"{role}_{c}") for c in ("ik14", "row", "key", "formula")))


def fixed_pairs(data, rows, bags, fit, bindings):
    root = data / FIT / "peak-mono-report"
    proof = read(checked(root / "report.json", None, bindings))
    if proof["fit"]["checkpoint"] != fit["binding"]["checkpoint"] or proof["fit"]["step"] != 7308:
        raise ValueError("fixed pairs are not bound to the native v3.1 peak fit")
    endpoints = data / OLD / "admission"
    adm = read(checked(endpoints / "receipt.json", fit["binding"]["endpoint_admission"], bindings))
    flags = pl.read_parquet(checked(endpoints / "endpoint-flags.parquet", adm["outputs"]["endpoint-flags.parquet"],
                                    bindings)).filter(panel="w1")
    pairs = pl.read_parquet(checked(root / "pair_margins.parquet", proof["outputs"]["pair_margins.parquet"],
                                    bindings)).filter(panel="w1")
    ids = ("panel", "bag_id", "qid", "truth_row", "truth_ik14", "rival_row", "rival_ik14", "truth_key", "rival_key",
           "truth_fit_scans", "rival_fit_scans", "both_endpoint_clean")
    same_rows(pairs, flags, ids, "W1 fixed-pair independent endpoint admission")
    if pairs.height != 1548 or not pairs["both_endpoint_clean"].all():
        raise ValueError("the W1 clean fixed-pair denominator changed")
    measured = pairs.select("bag_id", "qid", pl.col("spectra").list.sort())
    native = bags.join(measured.select("bag_id", "qid"), on=["bag_id", "qid"], how="semi").with_columns(
        pl.col("spectra").list.sort())
    same_rows(measured, native, ("bag_id", "qid", "spectra"), "W1 fixed-pair acquisitions")
    pairs = pairs.select("panel", "bag_id", "qid", "truth_row", "truth_ik14", "rival_row", "rival_ik14",
                         "truth_key", "rival_key", pl.col("truth_formula").alias("filed_truth_formula"),
                         pl.col("family_component").cast(pl.String))
    for role in ("truth", "rival"):
        key = ["bag_id", "qid", *(f"{role}_{i}" for i in ("ik14", "row", "key"))]
        pairs = pairs.join(endpoint(rows, role), on=key, how="left", validate="m:1")
    if not pairs["truth_formula"].equals(pairs["filed_truth_formula"], check_names=False) or pairs["rival_formula"].null_count():
        raise ValueError("fixed W1 endpoints disagree with their signed physical drawings")
    return pairs.drop("filed_truth_formula").with_columns(
        cohort=pl.lit("w1_clean"), same_formula=(pl.col("truth_formula") == pl.col("rival_formula")))


def severe_pairs(data, panel, rows, fit, bindings):
    archive, n = PANELS[panel]
    root = data / FRONTIER
    proof = read(checked(root / f"{archive}.json", None, bindings))
    digests = proof["inputs"]["inputs"]
    forward_side = data / FIT / "peak-mono-scores" / f"{panel}.json"
    tape = read(checked(forward_side, fit["panels"][panel], bindings))
    if any(d not in digests for d in (fit["binding"]["checkpoint"], tape["binding"]["stage"], tape["output"])):
        raise ValueError(f"{archive}: frontier receipt does not bind the exact forward lane")
    query_digest, pair_digest = proof["inputs"]["outputs"]
    qs = pl.read_parquet(checked(root / f"{archive}-queries.parquet", query_digest, bindings))
    raw = pl.read_parquet(checked(root / f"{archive}-pairs.parquet", pair_digest, bindings))
    selected = raw.filter(pl.col("shared_miss_5") & (pl.col("engine") == "consensus"))
    severe = qs.filter("shared_miss_5")
    same_rows(selected, severe, ["qid"], f"{archive} consensus severe")
    if len(selected) != n or selected["qid"].n_unique() != n or not (selected["physics_status"] == "ok").all():
        raise ValueError(f"{archive}: registered severe pair roster changed")
    chosen = (selected.select("qid", "truth_key", "truth_formula", "same_formula", *FRONTIER_LABELS,
                              pl.col("winner_key").alias("rival_key"),
                              pl.col("winner_ik14").alias("rival_ik14"),
                              pl.col("winner_formula").alias("rival_formula"),
                              pl.col("n_scans").alias("filed_scans"))
              .join(severe.select("qid", pl.col("family").cast(pl.String).alias("family_component")),
                    on="qid", validate="1:1"))
    chosen = chosen.join(endpoint(rows, "truth"), on=["qid", "truth_key", "truth_formula"],
                         how="left", validate="1:1")
    chosen = chosen.join(endpoint(rows, "rival"), on=["qid", "bag_id", "rival_key", "rival_ik14", "rival_formula"],
                         how="left", validate="1:1")
    if chosen.select("truth_row", "rival_row").null_count().row(0) != (0, 0):
        raise ValueError(f"{archive}: frontier endpoints have no unique signed native drawing")
    if not chosen["same_formula"].equals(chosen.select(pl.col("truth_formula") == pl.col("rival_formula")).to_series(),
                                         check_names=False):
        raise ValueError(f"{archive}: frontier formula relationship changed")
    return chosen.with_columns(panel=pl.lit(panel), cohort=pl.lit("frontier_severe"))


def fit_exposure(data, fit, pairs, bindings):
    """Count appearances of exact metric keys in the signed positive epoch."""
    proof = read(checked(data / OLD / "admission" / "receipt.json", fit["binding"]["endpoint_admission"], bindings))
    pins = proof["inputs"]
    audit = read(checked(data / "tmp/path_ion_full_20261126/audit.json", pins["audit"], bindings))
    epoch = Path(audit["epoch"]["path"]).resolve()
    checked(epoch / "manifest.json", pins["epoch"], bindings)
    roster = np.load(checked(epoch / "roster.npy", pins["physical_roster"], bindings), mmap_mode="r", allow_pickle=False)
    meta = checked(data / SCAN_META, pins["physical_owners"], bindings)
    corpus = checked(data / CORPUS_KEYS, pins["corpus_keys"], bindings)
    scans = roster[:, 1]
    owners = pl.read_parquet(meta, columns=["mol_id"])["mol_id"].to_numpy()[scans]
    active, count = np.unique(owners, return_counts=True)
    if (len(active), len(scans)) != (proof["config"]["fit_owners"], proof["config"]["fit_scans"]):
        raise ValueError("exact fit roster owner or scan count changed")
    keys = pl.read_parquet(corpus, columns=["mol_id", "metric_key"])
    if not np.array_equal(keys["mol_id"].to_numpy(), np.arange(len(keys))):
        raise ValueError("compiled fit owner row numbers no longer bind to the metric key")
    counts = pl.DataFrame({"key": keys["metric_key"].gather(active), "scans": count}).group_by("key").agg(pl.col("scans").sum())
    for role in ("truth", "rival"):
        pairs = pairs.join(counts.rename({"key": f"{role}_key", "scans": f"{role}_fit_scans"}),
                           on=f"{role}_key", how="left", validate="m:1", maintain_order="left")
    pairs = pairs.with_columns(pl.col("truth_fit_scans", "rival_fit_scans").fill_null(0))
    if (pairs["truth_fit_scans"] != 0).any() or pairs.filter((pl.col("cohort") == "w1_clean")
                                                          & (pl.col("rival_fit_scans") != 0)).height:
        raise ValueError("a certified unexposed endpoint intersects the exact positive epoch")
    return pairs.with_columns(both_endpoint_clean=(pl.col("truth_fit_scans") == 0) & (pl.col("rival_fit_scans") == 0))


def pack_lane(panel, stage_path, old, rows, bags, output, bindings):
    """Re-tile only admitted endpoints from the existing native graph/spectrum stores."""
    manifest = read(stage_path / "manifest.json")
    folder = Path(manifest["spectra"]).parent
    for name in ("build.json", "count.json", "edges.npz"):
        p = folder / name
        checked(p, manifest["bindings"][str(p.resolve())], bindings)
    built = read(folder / "build.json")
    count = read(folder / "count.json")
    if (built.get("rows_id") != rows_id(folder / "packed")
            or count["basis"]["build"] != receipt.file_digest(folder / "build.json")["sha256"]
            or tuple(count["basis"]["adducts"]) != old.adducts):
        raise ValueError(f"{panel}: physical pack or carrier vocabulary changed")
    raw_path = folder / "raw_peaks.npy"
    raw = np.load(raw_path, mmap_mode="r", allow_pickle=False) if raw_path.exists() else odata.store_peak_counts(
        old.spectra, Path(built["store"]))
    store = PackedStore(folder / "packed")
    costs = CostTables(store, old.spectra, folder / "edges.npz")
    # Two endpoints normally share a unit. Even where two cohorts use a
    # different rival for the same bag, retain every candidate-scan pair once.
    tiling = manifest["tiling"] | {"cands": 2}
    cells = _cells(rows, bags, old.spectra.kept, costs.frags, tiling["cands"], tiling["eval_pairs"], tiling["max_inst"])
    reader = odata.QueryReadSet(panel, store, old.spectra, cells, cands=tiling["cands"])
    exact = costs.instance_edges(reader.i_mol, reader.i_spec)
    if exact is None:
        raise ValueError(f"{panel}: subset lost a signed physical edge count")
    shapes, bucket = _pack_read_batches(reader, costs, **tiling, edge_counts=exact)
    colls = tuple(odata.QueryReadCollator(store, old.spectra, shape, raw_peaks=raw) for shape in shapes)
    source = EvalInput(panel, rows, bags, reader, shapes, bucket, colls, exact, old.adducts, old.hits, bindings.copy())
    _stage_panel(output, source, tiling)
    return checked(output / "manifest.json", None, bindings)


def prepare(data, out, *, pack=False):
    data, out = data.resolve(), out.resolve()
    fit, sources = forward_fit(data)
    bindings = {}
    for source in sources:
        checked(source, None, bindings)
    lanes, pieces = {}, []
    for panel in PANELS:
        root = data / FIT / "peak-mono-scores"
        proof = read(checked(root / f"{panel}.json", fit["panels"][panel], bindings))
        path = data / PARENT / ("eval" if panel == "w1" else "eval-bounded") / panel
        manifest = checked(path / "manifest.json", proof["binding"]["stage"], bindings)
        old = open_staged(path)
        if (old.panel != panel or manifest.parent != path
                or old.rows.height != proof["rows"] or len(old.cell_index) != proof["instances"]):
            raise ValueError(f"{panel}: original staged native lane changed")
        cohorts = [severe_pairs(data, panel, old.rows, fit, bindings)]
        if panel == "w1":
            cohorts.append(fixed_pairs(data, old.rows, old.bags, fit, bindings))
        cases = pl.concat(cohorts, how="diagonal_relaxed").join(old.bags, on=["bag_id", "qid"], validate="m:1")
        if ("filed_scans" in cases and cases.filter(pl.col("filed_scans").is_not_null()
                                                  & (pl.col("filed_scans") != pl.col("spectra").list.len())).height):
            raise ValueError(f"{panel}: frontier and native physical acquisition counts differ")
        pieces.append(cases.drop("filed_scans"))
        selected = pl.concat([cases.select("bag_id", "qid", *(pl.col(f"{role}_{k}").alias(k) for k in ("row", "ik14")))
                              for role in ("truth", "rival")]).unique()
        rows = old.rows.join(selected, on=list(IDS), how="semi").select(CANDIDATE).sort("bag_id", "rank", "ik14")
        if rows.height != selected.height:
            raise ValueError(f"{panel}: an exact endpoint is outside the physical pack")
        rows = rows.with_row_index("cell_index").with_columns(panel=pl.lit(panel))
        bags = old.bags.join(rows.select("bag_id", "qid"), on=["bag_id", "qid"], how="semi")
        lanes[panel] = path, old, rows, bags
    pairs = fit_exposure(data, fit, pl.concat(pieces, how="diagonal_relaxed"), bindings)
    pairs = pairs.sort("panel", "cohort", "bag_id", "truth_row", "rival_row").with_row_index("pair_id")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    plans = {}
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp:
        path = Path(tmp)
        for panel, (stage_path, old, rows, bags) in lanes.items():
            count = int(rows.join(bags, on=["bag_id", "qid"], validate="m:1")["spectra"].list.len().sum())
            info = {"candidate_rows": rows.height, "physical_instances": count, "bags": bags.height,
                    "scans": bags["spectra"].explode(empty_as_null=False).n_unique()}
            if pack:
                stage = pack_lane(panel, stage_path, old, rows, bags, path / panel, bindings)
                staged = read(stage)
                if staged["counts"]["instances"] != count:
                    raise ValueError(f"{panel}: compact stage dropped physical candidate instances")
                info["stage"] = receipt.file_digest(stage)
                info["tiles"] = staged["counts"]["batches"]
                del bindings[str(stage)]
            plans[panel] = info
        pairs.write_parquet(path / "pairs.parquet")
        counts = (pairs.group_by("panel", "cohort").agg(pl.len(), pl.col("both_endpoint_clean").sum(),
                                                      pl.col("same_formula").sum()).sort("panel", "cohort").to_dicts())
        result = {"format": FORMAT, "inputs": bindings, "pairs": receipt.file_digest(path / "pairs.parquet"),
                  "checkpoint": fit["binding"]["checkpoint"], "plans": plans, "cohorts": counts,
                  "code": receipt.file_digest(Path(__file__))}
        receipt.write(path / "receipt.json", result)
        path.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = prepare(args.data, args.out, pack=args.pack)
    receipt.write(args.out / "receipt.json", result | {"usage": scope.report()})
    print(json.dumps({k: result[k] for k in ("plans", "cohorts")}), flush=True)


if __name__ == "__main__":
    main()
