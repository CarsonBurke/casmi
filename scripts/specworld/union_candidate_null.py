"""Build and read a reusable per-drawing NP500 native likelihood null."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import formula_mass, parse_adduct, parse_formula
from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from casmi.specworld.union_metrics import fixed_score_blend, paired_report, swapguard_report
from scripts.frag_physics.roster import Inputs
from scripts.specworld.assemble_union_held_features import CAP
from scripts.specworld.assemble_union_plateau_features import ROOT, _artifact, _read
from scripts.specworld.read_union_ranker import raw_np500_permutation, shuffled_bag_control
from scripts.specworld.score_union_forward_v4 import (
    PAIRED_REQUEST,
    PAIRED_SCORED,
    PRODUCERS,
    RECIPIENT_SHA,
    SESSION,
)
from scripts.specworld.score_union_physics_v5 import KEY, _ref, _signed
from scripts.specworld.union_native_stock import NP500_ARCHIVE
from scripts.specworld.union_reference_roles import ROUTE

FORMAT = "casmi-union-candidate-null-bank-v1"
SCOPE = "stock_external_np500_candidate_null"
N_NULL = 8
MAX_MASS_FALLBACK = 2.
DRAWINGS = [*KEY, "isomer_row"]
ADDUCT_KEY = ["metric_key", "isomer_row", "formula", "adduct"]


def target_adduct(owners: pl.DataFrame, store: SpectrumStore) -> pl.DataFrame:
    chosen = owners.explode("spectra", empty_as_null=False)
    identities = store.meta["adduct"].gather(chosen["spectra"])
    return (chosen.with_columns(identities).filter(pl.col("adduct").is_not_null())
            .group_by("qid", "adduct").len().sort(["qid", "len", "adduct"], descending=[False, True, False])
            .unique("qid", keep="first"))


def _admitted_rows(data: Path, inputs: Inputs):
    root = data / ROOT
    routed = root / "family-routes"
    route = _read(inputs, routed / "manifest.json", ROUTE)
    if any(route["overlap"].values()) or any(route["inherited_v4_overlap"].values()):
        raise ValueError("native null donors require the same signed V4 copy and family closure")
    scans = pl.read_parquet(_artifact(inputs, routed, route, "routes.parquet"),
                           columns=["scan", "mol_id", "metric_key", "copy_root", "e180_scan"])
    first = _read(inputs, root / "formula-recipients/manifest.json", RECIPIENT_SHA)
    path = check_unsealed(Path(first["raw"]))
    if any(receipt.raw_file_identity(path / name) != stamp for name, stamp in first["physical"].items()):
        raise ValueError("the admitted V4 physical donor source changed")
    store = SpectrumStore(path)
    archive = data / "tmp/omni_np_v4_20261125/corpus"
    audit = _read(inputs, data / "tmp/path_ion_full_20261126/audit.json",
                  "d8a259944a2681eb9e31eeb9c765c6a9b9378c0b899af7db8b6521b45db3f7ec")
    guard = _read(inputs, archive / "manifest.json", audit["fit_binding"]["corpus"])
    members = pl.read_parquet(_artifact(inputs, archive, guard, "members.parquet"), columns=["mol_id", "formula"])
    idcols = store.meta.select("adduct", "lib", "high_res", "precursor_mz")
    positions = scans["scan"].to_numpy()
    if len(scans) != route["counts"]["scans"] or not np.array_equal(store.mol_id[positions], scans["mol_id"].to_numpy()):
        raise ValueError("the exact null donor acquisitions differ from their measured V4 owners")
    arms = (scans.hstack(idcols[positions]).with_columns(
        n_peaks=pl.Series(np.diff(store.peak_off)[positions]),
        min_mz=pl.Series(store.mz[store.peak_off[positions]]),
    ).filter(pl.col("high_res") & ~pl.col("e180_scan") & ~pl.col("lib").eq("unknown")
             & pl.col("adduct").is_not_null() & pl.col("precursor_mz").is_finite() & pl.col("n_peaks").ge(3)
             & pl.col("min_mz").gt(0))
            .join(members.cast({"mol_id": scans.schema["mol_id"]}), on="mol_id", validate="m:1")
            .sort(["mol_id", "adduct", "n_peaks", "scan"], descending=[False, False, True, False])
            .unique(["mol_id", "adduct"], keep="first"))
    return arms, store, first["physical"]


def _choices(offers: pl.DataFrame, donors: pl.DataFrame):
    """Retrieve distinct donor owners in-formula first, then by nearby neutral mass."""
    selected = []
    for (adduct,), candidates in offers.group_by("adduct", maintain_order=True):
        ion = parse_adduct(adduct)
        if ion is None or ion.n_mol != 1:
            continue
        compatible = (donors.filter(pl.col("adduct") == adduct)
                      .with_columns(order=pl.col("mol_id").hash(seed=20261128))
                      .sort("precursor_mz", "order", "scan"))
        if compatible.is_empty():
            continue
        labels = compatible["formula"].to_numpy()
        keys = compatible["metric_key"].to_numpy()
        rows = compatible["scan"].to_numpy()
        copies = compatible["copy_root"].to_numpy()
        precursor = compatible["precursor_mz"].to_numpy().astype(np.float64)
        smallest = compatible["min_mz"].to_numpy()
        rank = compatible["order"].to_numpy()
        same = {}
        for label, index in compatible.with_row_index("position").group_by("formula"):
            same[str(label[0])] = index.sort("order")["position"].to_numpy()
        for (formula,), shortlist in candidates.group_by("formula", maintain_order=True):
            target = ion.ion_mz(formula_mass(parse_formula(formula)))
            if not np.isfinite(target) or target <= 0:
                continue
            maximum = MAX_MASS_FALLBACK / abs(ion.charge)
            left, right = np.searchsorted(precursor, [target - maximum, target + maximum], side="left")
            fallback = np.arange(left, right)
            fallback = fallback[(labels[fallback] != formula) & (smallest[fallback] + target - precursor[fallback] > 0)]
            near = fallback[np.lexsort((rank[fallback], np.abs(precursor[fallback] - target)))]
            direct = same.get(str(formula), np.empty(0, np.int64))
            # Stable selection is shared among candidates of the same measurement geometry.
            bank = []
            used = set()
            for source in np.r_[direct, near]:
                if copies[source] not in used:
                    bank.append(source)
                    used.add(copies[source])
                if len(bank) == N_NULL + 1:
                    break
            for qid, key in shortlist.select("qid", "metric_key").iter_rows():
                kept = [source for source in bank if keys[source] != key][:N_NULL]
                for source in kept:
                    exact = labels[source] == formula
                    delta = 0. if exact else float(target - precursor[source])
                    selected.append((qid, int(rows[source]), delta, exact))
    return pl.DataFrame(selected, schema={"qid": pl.Int64, "source_scan": pl.Int64,
                                         "precursor_shift": pl.Float64, "same_formula": pl.Boolean}, orient="row")


def prepare(data: Path, held: Path, out: Path) -> dict:
    data, held, out = map(check_unsealed, (data, held, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as scratch:
        stage = Path(scratch) / "bank"
        stage.mkdir()
        plan = _read(inputs, held / "slate/manifest.json")
        if plan["panel"] != "np500-k128" or plan["queries"] != 500 or plan["limit"] < CAP:
            raise ValueError("expected exactly the frozen NP500 K128 nomination")
        slate = (pl.read_parquet(_artifact(inputs, held / "slate", plan, "slate.parquet"),
                                 columns=[*DRAWINGS, "formula", "source_rank"])
                 .filter(pl.col("source_rank") <= CAP).drop("source_rank").sort(DRAWINGS))
        observed = pl.read_parquet(_artifact(inputs, held / "slate", plan, "queries.parquet"),
                                   columns=["qid", "spectra"])
        external = check_unsealed(Path(plan["physical_sources"]["raw"]))
        if any(receipt.raw_file_identity(external / file) != proof
               for file, proof in plan["physical_sources"]["raw_stamps"].items()):
            raise ValueError("frozen NP500 acquisition conditions changed")
        adduct = target_adduct(observed, SpectrumStore(external))
        subject = slate.join(adduct.select("qid", "adduct"), on="qid", how="left", validate="m:1")
        target = (subject.select(ADDUCT_KEY).drop_nulls().unique().sort(ADDUCT_KEY)
                  .with_row_index("qid").cast({"qid": pl.Int64}))
        donors, store, physical = _admitted_rows(data, inputs)
        slots = _choices(target, donors)
        if slots.is_empty():
            raise ValueError("no independent, admitted null acquisitions")
        raw = (slots.select("source_scan", "precursor_shift").unique().sort("source_scan", "precursor_shift")
               .with_row_index("null_scan").cast({"null_scan": pl.Int64}))
        view = slots.join(raw, on=["source_scan", "precursor_shift"], validate="m:1")
        queries = view.group_by("qid").agg(spectra=pl.col("null_scan").sort()).sort("qid")
        rows = target.join(queries.select("qid"), on="qid", how="semi").select(DRAWINGS).sort(DRAWINGS)
        lookup = subject.join(target.rename({"qid": "null_qid"}), on=ADDUCT_KEY, how="left", validate="m:1")
        lookup = lookup.with_columns(pl.when(pl.col("null_qid").is_in(queries["qid"].implode()))
                                     .then(pl.col("null_qid")).alias("null_qid")).select(*DRAWINGS, "null_qid").sort(DRAWINGS)
        exports = {"physical.parquet": raw, "queries.parquet": queries, "slate.parquet": rows,
                   "query_owners.parquet": queries.select("qid"), "lookup.parquet": lookup,
                   "donors.parquet": slots.sort("qid", "source_scan")}
        for name, table in exports.items():
            table.write_parquet(stage / name)
        base = held / "native-k128"
        references = _read(inputs, base / "manifest.json")["parts"]
        if len(references) != 1:
            raise ValueError("NP500 null replay requires the same single exact native graph bridge")
        refs = references[0]["requests"]
        manifest = {"format": FORMAT, "inputs": inputs.digests,
                    "physical_source": {"raw": str(store.path.resolve()), "files": physical},
                    "rows": len(rows), "terms": len(slots), "original_draws": len(slate),
                    "same_formula": slots["same_formula"].sum(), "physical_rows": len(raw),
                    "covered_original_draws": lookup["null_qid"].is_not_null().sum(),
                    "outputs": {name: receipt.file_digest(stage / name) for name in exports}, "scope": scope.report()}
        receipt.write(stage / "manifest.json", manifest)
        bank_ref = _ref(stage / "manifest.json", out / "manifest.json")
        for producer in PRODUCERS:
            prior = json.loads(_signed(base, refs[producer]).read_text())
            spec = {**prior, "format": PAIRED_REQUEST, "checkpoint_scope": SCOPE, "candidate_null_bank": bank_ref}
            for name in ("slate", "query_owners"):
                file = f"{name}.parquet"
                spec[name] = _ref(stage / file, out / file)
            req = f"{producer}.json"
            receipt.write(stage / req, spec)
            receipt.write(stage / f"session-{producer}.json", {
                "format": SESSION, "requests": [{"path": req, **receipt.file_digest(stage / req)}],
            })
        stage.rename(out)
    return manifest


def _likelihood(inputs: Inputs, bank: Path, spec: dict, producer: str) -> pl.DataFrame:
    native = bank / f"score-{producer}"
    session = _read(inputs, native / "manifest.json")
    plan_path = bank / f"session-{producer}.json"
    request = check_unsealed(bank / f"{producer}.json")
    law, feature = PRODUCERS[producer]
    if (session["format"] != SESSION or session["producer_fold"] != [producer, 4, False]
            or session["checkpoint_scope"] != SCOPE or len(session["parts"]) != 1
            or session["plan"] != _ref(plan_path)):
        raise ValueError(f"{producer}: expected the exact stock null likelihood session")
    done, = session["parts"]
    score = _read(inputs, _signed(native, done["score"]))
    inputs.bind(plan_path)
    inputs.bind(request)
    scope = _read(inputs, request)
    if (scope["candidate_null_bank"] != _ref(bank / "manifest.json")
            or score["format"] != PAIRED_SCORED or score["checkpoint_scope"] != SCOPE
            or score["matching_law"] != law or done["request"] != _ref(request)
            or score["inputs"]["request"] != receipt.file_digest(request)
            or (score["candidates"], score["physical_pairs"]) != (spec["rows"], spec["terms"])):
        raise ValueError(f"{producer}: scored candidate null does not match the signed bank")
    scores = _signed(Path(done["score"]["path"]).parent, {
        "path": "scores.parquet", **score["outputs"]["scores"],
    })
    inputs.bind(scores, score["outputs"]["scores"])
    return pl.read_parquet(scores, columns=[*DRAWINGS, f"right_{feature}"]).sort(DRAWINGS)


def read(data: Path, held: Path, bank: Path, out: Path) -> dict:
    data, held, bank, out = map(check_unsealed, (data, held, bank, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope:
        manifest = _read(inputs, bank / "manifest.json")
        if manifest["format"] != FORMAT:
            raise ValueError("unknown candidate-null bank")
        lookup = pl.read_parquet(_artifact(inputs, bank, manifest, "lookup.parquet"))
        native = pl.read_parquet(_artifact(inputs, bank, manifest, "slate.parquet")).sort(DRAWINGS)
        spectra = _read(inputs, held / "slate/manifest.json")
        original = pl.read_parquet(_artifact(inputs, held / "slate", spectra, "queries.parquet"))
        query_root = data / ROOT / "formula-picker-panels/truth"
        queries = _read(inputs, query_root / "manifest.json")
        roles = (pl.read_parquet(_artifact(inputs, query_root, queries, "queries.parquet"))
                 .filter(pl.col("panel") == "np500-k128").sort("qid"))
        buffers = {}
        for view, source in (("right", "top3-features"), ("wrong", "raw-fixed-features")):
            root = held / source
            feature = _read(inputs, root / "manifest.json")
            scored = pl.read_parquet(_artifact(inputs, root, feature, "features.parquet")).sort(DRAWINGS)
            if not scored.select(DRAWINGS).equals(lookup.select(DRAWINGS)):
                raise ValueError("candidate null application changed the exact fixed NP500 drawings")
            buffers[view] = scored
        for producer, (_, feature) in PRODUCERS.items():
            null = _likelihood(inputs, bank, manifest, producer)
            if (not null.select(DRAWINGS).equals(native.select(DRAWINGS))
                    or not null[f"right_{feature}"].is_finite().fill_null(False).all()):
                raise ValueError(f"{producer}: missing scored null on an admitted candidate")
            bound = lookup.join(
                null.select("metric_key", "isomer_row", null_qid="qid",
                            **{f"null_{feature}": f"right_{feature}"}),
                on=["null_qid", "metric_key", "isomer_row"], how="left", validate="m:1", maintain_order="left",
            )
            offsets = bound[f"null_{feature}"]
            if not offsets.is_not_null().equals(lookup["null_qid"].is_not_null()):
                raise ValueError("the candidate null is not available on the admitted original drawing")
            for view in buffers:
                buffers[view] = buffers[view].with_columns(offsets)
        report = {}
        for transformation in ("raw", "candidate_null"):
            scores = {}
            for view, values in buffers.items():
                models = {}
                for name, (_, feature) in PRODUCERS.items():
                    part = pl.col(feature)
                    if transformation == "candidate_null":
                        part -= pl.col(f"null_{feature}").fill_null(0.)
                    models[name] = values.select(*KEY, score=part.cast(pl.Float64))
                models["blend"] = fixed_score_blend(*models.values())
                scores[view] = models
            if transformation == "raw":
                control = scores["right"]
            report[transformation] = {}
            for name, own in scores["right"].items():
                permuted, archive = raw_np500_permutation(data / NP500_ARCHIVE, original, own)
                gates = swapguard_report(roles, own, permuted, scores["wrong"][name])
                gates["shuffled"] = shuffled_bag_control(roles, own)[1]
                if transformation == "candidate_null":
                    gates["right_paired"] = paired_report(roles, own, {"raw": control[name]}, cohort="np500", draws=5000)
                report[transformation][name] = gates
        result = {"bank": receipt.file_digest(bank / "manifest.json"), "inputs": inputs.digests,
                  "raw_archive": archive, "report": report, "scope": scope.report()}
        receipt.write(out, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--held", type=Path, required=True)
    parser.add_argument("--bank", type=Path, help="read scored null sessions from this prepared bank")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = read(args.data, args.held, args.bank, args.out) if args.bank else prepare(args.data, args.held, args.out)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
