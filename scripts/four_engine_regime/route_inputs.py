"""Bind C3 routing features to W1 physical candidates and historical fit eligibility."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.forward.refit import require_reference_prefix, signed
from casmi.forward.resident_data import sealed_stamp
from casmi.spectra import SpectrumStore
from scripts.c3_rerank.w1 import LABELS, _archives
from scripts.c3_rerank.widen_report import acquisition_guard
from scripts.editsearch.c3_w1_writer_issue import read, sources
from scripts.frontier_autopsy.exposure import OMNI, OMNI_SHA, V3_COPY, WITNESS, WITNESS_SHA, fit_rows, spectrum_pairs
from scripts.frontier_autopsy.physics import _geometry, _ion_lattice, _read_spectrum, _support
from scripts.frontier_autopsy.sources import forward, forward_fit, pinned, treecross_fit, writer_fit, writer_w1
from scripts.iso_unified.evaluate import apply_2q, read_oof
from scripts.omni_np.reclose_v3 import registered_copy_components
from scripts.subspec.panels import EVAL, ISO, MODEL_ROW, WIDE, Z_SPECTRA, _require_same

N_REQUESTS = 2750
N_STRICT = 2736
N_DISJOINT = 1713
FOUR = ("e2e", "treecross", "forward", "writer")
TREE_VETO = Path("tmp/codex_frontier_autopsy_20261126/treecross-copy-veto.json")
TREE_VETO_SHA = "304fd8d5b5bda4da0186b631306c2c7e1b675473449845d1fc54c3ee7f8e7b75"
OOF = Path("tmp/c3_open_20261126/oof_final/report.json")
OOF_SHA = "0cfd2aa627ebff496fca17e18bc8420ee703bcec031c8355ec2d3010eaf1faf5"


def parent_scope(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, list[Path]]:
    base_paths, _ = sources(data)
    oof = pinned(data / OOF, OOF_SHA)
    root, archive, _, _ = _archives(data)
    labels = signed(data / LABELS, archive["inputs"]["labels"])
    prior = signed(root / "issuance/full-read/blind-per-query.parquet", archive["inputs"]["prior_read"])
    w1 = data / EVAL / "w1/eval.json"
    w1_bags = signed(w1.with_name("bags.parquet"), read(w1)["outputs"]["bags.parquet"])
    official = pl.read_parquet(w1_bags).filter(variant="primary")
    bags = pl.read_parquet(labels).sort("qid")
    _require_same(official, bags, ["bag_id", "qid", "truth_key", "family", "fold_family", "spectra"], "W1 frozen labels")
    if (bags.height != N_REQUESTS or bags["guarded"].sum() != N_STRICT or
            bags.filter(pl.col("guarded") & ~pl.col("any_candidate_identity_donor")).height != N_DISJOINT or
            bags["qid"].n_unique() != N_REQUESTS or bags["bag_id"].n_unique() != N_REQUESTS or
            bags["truth_key"].null_count() or bags["family"].null_count() or bags["fold_family"].null_count() or
            any(bags.group_by(c).agg(pl.col("fold_family").n_unique())["fold_family"].max() != 1
                for c in ("family", "truth_key")) or bags["fold_family"].n_unique() != 5):
        raise ValueError("full W1 query and family fold populations differ from the frozen protocol")
    baseline = pl.read_parquet(prior, columns=["qid", "legacy_2q", "parent_hit"])
    legacy_abs = pl.read_parquet(base_paths["gate_rows"], columns=["qid", "p_absent"])
    bags = (bags.join(baseline, on="qid", how="left", validate="1:1")
            .join(legacy_abs, on="qid", validate="1:1").sort("qid"))
    if bags["p_absent"].is_finite().sum() < 1375 or bags.filter("guarded")["parent_hit"].null_count():
        raise ValueError("legacy routing probabilities or strict parent labels are incomplete")

    row_path = base_paths["rows"]
    raw = pl.read_parquet(row_path, columns=["qid", "ik14", "mkey", "formula"])
    archive_q = pl.read_parquet(base_paths["legacy"], columns=["qid", "ik14", "c2_q"])
    if raw.height != 1_371_319 or not raw.select("qid", "ik14").equals(archive_q.select("qid", "ik14")):
        raise ValueError("W1 Stage 2 and +2q tapes do not share the frozen 1.37M-row order")
    base = read_oof(raw, base_paths["fit"].parent, "e-m1:mk", "stage2")
    shelf = (raw.with_columns(base, archive_q["c2_q"])
             .with_columns(apply_2q(raw.with_columns(base, archive_q["c2_q"]), "stage2", "c2_q", "legacy_2q"))
             .select("qid", "ik14", key=pl.col("mkey").cast(pl.String), stage2="stage2", legacy_2q="legacy_2q")
             .join(bags.select("qid", "bag_id", "truth_key"), on="qid", validate="m:1", maintain_order="left")
             .with_columns(is_true=(pl.col("key") == pl.col("truth_key")).fill_null(False)).drop("truth_key"))
    if shelf.height != raw.height:
        raise ValueError("full parent lost archived candidates")
    found = shelf.group_by("qid").agg(has_parent=pl.col("is_true").any())
    bags = (bags.join(found, on="qid", how="left", validate="1:1", maintain_order="left")
            .with_columns(pl.col("has_parent").fill_null(False)))
    guarded = bags.filter("guarded")
    if (not guarded["parent_hit"].equals(guarded["has_parent"], check_names=False)
            or guarded.filter(~pl.col("has_parent")).height != 531):
        raise ValueError("canonical parent presence must match the frozen 531 strict parent misses")
    return bags.sort("qid"), shelf, [*base_paths.values(), oof, labels, prior, w1, w1_bags]


def tree_veto(data: Path, bags: pl.DataFrame) -> tuple[set[int], list[Path]]:
    """Extend the registered TreeCross-positive copy audit to the complete W1 roster."""
    atlas, meta, admitted, _, paths = fit_rows(data)
    v4 = pinned(data / OMNI / "manifest.json", OMNI_SHA)
    broad_tape = signed(v4.with_name("blocked-copy-scans.npy"), read(v4)["outputs"]["blocked-copy-scans.npy"])
    v3 = data / V3_COPY / "manifest.json"
    copy = signed(v3.with_name("copy-closure.json"), read(v3)["new_acquisition_components"])
    stamp = read(copy)
    library = signed(data / "library/spectra_store/meta.parquet", stamp["inputs"]["data/library/spectra_store/meta.parquet"])
    library_meta = pl.read_parquet(library, columns=["spec_id", "mol_id"])
    require_reference_prefix(meta, library_meta)
    roots, full, active, _, _, graph_sources = registered_copy_components(data)
    bound = {Path(k).resolve(): digest for k, digest in stamp["inputs"].items()}
    for path in graph_sources:
        signed(path, bound[path.resolve()])
    graph_tape = signed(copy.with_name("copy-components.npz"), stamp["components"])
    with np.load(graph_tape, allow_pickle=False) as expected:
        if not np.array_equal(roots[expected["scan"]], expected["root"]):
            raise ValueError("copy roots differ from the registered fit projection")
    broad = np.load(broad_tape, allow_pickle=False)
    if len(roots) != len(library_meta) or len(broad) != 477600 or not np.isin(full["spectrum"].to_numpy(), broad).all():
        raise ValueError("TreeCross full-source audit no longer matches the registered W1 universe")

    q = bags.select("qid", "truth_key")
    training_keys = atlas["metric_key"].gather(meta["mol_id"].to_numpy()[admitted])
    direct = set(q.filter(pl.col("truth_key").is_in(training_keys.unique().implode()))["qid"])
    owners = atlas.filter(pl.col("metric_key").is_in(q["truth_key"].implode())).select("mol_id", truth_key="metric_key")
    eligible_roots = np.unique(roots[admitted])
    owner_scans = np.flatnonzero(np.isin(roots, eligible_roots) &
                                 np.isin(library_meta["mol_id"].to_numpy(), owners["mol_id"].to_numpy()))
    owned = (pl.DataFrame({"spectrum": owner_scans, "mol_id": library_meta["mol_id"].to_numpy()[owner_scans]})
             .join(owners, on="mol_id", validate="m:1").join(q, on="truth_key", validate="m:m"))
    witness = pinned(data / WITNESS, WITNESS_SHA)
    records = pl.read_parquet(witness, columns=["spec", "owner", "truth_scan", "truth", "tkey"])
    spec, truth = records["spec"].to_numpy(), records["truth_scan"].to_numpy()
    if (min(spec.min(), truth.min()) < 0 or max(spec.max(), truth.max()) >= len(library_meta)
            or not np.array_equal(library_meta["mol_id"].to_numpy()[spec], records["owner"].to_numpy())
            or not np.array_equal(library_meta["mol_id"].to_numpy()[truth], records["truth"].to_numpy())):
        raise ValueError("W1 copy witness changed physical addresses")
    observed_witness = records.filter(pl.col("spec").is_in(pl.Series(admitted).implode())).select(
        truth_key="tkey").unique().join(q, on="truth_key")
    veto = (direct | set(owned["qid"]) | set(observed_witness["qid"])
            | set(spectrum_pairs(full, q, roots, admitted)["qid"])
            | set(spectrum_pairs(active, q, roots, admitted)["qid"]))
    proof = pinned(data / TREE_VETO, TREE_VETO_SHA)
    registered = set(read(proof)["config"]["panels"]["w1-disjoint"]["registered_exposure_veto_qids"])
    disjoint = set(bags.filter(pl.col("guarded") & ~pl.col("any_candidate_identity_donor"))["qid"])
    if veto & disjoint != registered:
        raise ValueError("extended copy veto does not reproduce the sealed disjoint audit")
    return veto, [*paths, v4, broad_tape, v3, copy, library, graph_tape, witness, proof, *graph_sources]


def _read_wide(data: Path, bags: pl.DataFrame) -> tuple[pl.DataFrame, Path, dict, list[Path]]:
    root = data / WIDE / "w1-input/input.json"
    wide = read(root)
    if wide["format"] != "iso-rag-input-v1":
        raise ValueError("W1 physics input format changed")
    paths = {role: signed(root.parent / table["path"], table["digest"]) for role, table in wide["tables"].items()
             if role in ("bags", "candidates")}
    scans = pl.read_parquet(paths["bags"]).sort("bag_id")
    _require_same(scans, bags, ["bag_id", "spectra"], "W1 physical spectra")
    cols = [*MODEL_ROW, "key", "formula", "ok", "row"]
    native = pl.read_parquet(paths["candidates"], columns=cols)
    if native.height != 351632 or native.select(MODEL_ROW).is_duplicated().any():
        raise ValueError("W1 native K128 candidate roster changed")
    return native, root, wide, [root, *paths.values()]


def native_scores(data: Path, bags: pl.DataFrame, shelf: pl.DataFrame) -> tuple[pl.DataFrame, dict, list[Path]]:
    # The final tape is also used for the rank-gating line.
    from scripts.four_engine_regime.inputs import treecross_final

    native, wide_path, wide, paths = _read_wide(data, bags)
    panel = SimpleNamespace(name="w1-disjoint", rows=native, shelf=shelf, queries=bags, spectra=data / Z_SPECTRA)
    fw_seal, fw_paths = forward_fit(data)
    fw, fw_tapes = forward(data, panel, fw_seal)
    tc_tapes, tc_paths = treecross_final(data)
    tc = pl.read_parquet(tc_tapes["w1-disjoint"])
    _require_same(tc, native, [*MODEL_ROW, "key", "formula", "ok", "row"], "W1 final TreeCross-v4")
    veto, audit = tree_veto(data, bags)
    tc = tc.select(*MODEL_ROW, treecross=pl.when(~pl.col("qid").is_in(sorted(veto))).then(pl.col("tc_score")))
    ids, tc_fit_paths = treecross_fit(data)
    writer_scope, writer_fit_paths = writer_fit(data, ids)
    writer_veto = set(bags.filter(pl.col("truth_key").is_in(sorted(set.union(*writer_scope.values()))))["qid"])
    writer, _, writer_paths, writer_details = writer_w1(data, panel)
    writer = writer.select("qid", "ik14", writer=pl.when(~pl.col("qid").is_in(sorted(writer_veto))).then("writer"))

    e2e_path = data / ISO / "w1-norag.receipt.json"
    rag = e2e_path.with_name("w1.receipt.json")
    e2e_seal, reference = read(e2e_path), read(rag)
    endpoint = e2e_path.with_name("e2e-v7-summary.json")
    config = e2e_seal["inputs"]
    if (not e2e_seal["config"]["library_ablated"] or config["checkpoint"] != read(endpoint)["checkpoint"]
            or any(config[c] != reference["inputs"][c] for c in ("checkpoint", "bags", "candidates"))
            or any(config[c] != wide["tables"][c]["digest"] for c in ("bags", "candidates"))):
        raise ValueError("E2E v7 no-RAG score does not bind its archived checkpoint and native candidate list")
    e2e_tape = signed(e2e_path.with_name("w1-norag.parquet"), e2e_seal["output"])
    e2e = pl.read_parquet(e2e_tape, columns=[*MODEL_ROW, "score"]).rename({"score": "e2e"})
    _require_same(e2e, native, MODEL_ROW, "W1 E2E v7 no-RAG")
    out = (native.join(fw, on=MODEL_ROW, validate="1:1")
           .join(tc, on=MODEL_ROW, validate="1:1").join(e2e, on=MODEL_ROW, validate="1:1")
           .join(writer, on=["qid", "ik14"], validate="1:1"))
    if len(out) != len(native):
        raise ValueError("four-engine routing unexpectedly removed native candidates")
    packed_paths = _geometry(panel, data)
    paths += [*fw_paths, *fw_tapes, *tc_paths, *tc_fit_paths, *audit, *writer_fit_paths, *writer_paths,
              e2e_path, rag, endpoint, e2e_tape, *packed_paths[2]]
    note = {"treecross_quarantine": sorted(veto), "writer_quarantine": sorted(writer_veto), "writer": writer_details,
            "e2e": "v7 no-RAG", "tc": "v4-dualbi final, positive-eligibility copy veto over all W1"}
    return out, note, list(dict.fromkeys(paths))


def mass_support(data: Path, native: pl.DataFrame, bags: pl.DataFrame) -> tuple[pl.DataFrame, list[Path]]:
    """Read raw-TIC and weighted unexplained mass on Forward-v3.1's blind top drawing."""
    base = data / WIDE / "w1-input/input.json"
    cfg = read(base)
    stores = cfg["stores"]
    graph = base.parent / stores["graph"]["path"]
    pack = PackedStore(graph)
    packed_path = base.parent / stores["packed"]["path"]
    packed = PackedSpectra.load(packed_path)
    raw = SpectrumStore(data / Z_SPECTRA)
    if len(raw) != len(packed.kept):
        raise ValueError("W1 raw spectra and packed acquisition counts differ")
    best = (native.filter(pl.col("forward").is_finite()).sort("qid", "forward", "ik14", descending=[False, True, False])
            .unique("qid", keep="first").select("qid", "row", "ok", "forward_explained")
            .join(bags.select("qid", "spectra"), on="qid", validate="1:1").sort("qid"))
    output = []
    for qid, row, ok, explained, scans in best.iter_rows():
        if not all(0 <= s < len(raw) for s in scans):
            raise ValueError("W1 query uses an out-of-bounds physical scan")
        masses = {}
        unsupported = []
        if ok and 0 <= row < len(pack.status) and pack.status[row] != 2:
            for s in scans:
                measured = _read_spectrum(raw, packed, s)
                if measured is None:
                    continue
                mz, intensities, _ = measured
                ion = int(packed.adduct_id[s])
                if ion not in masses:
                    masses[ion] = _ion_lattice(pack, row, int(packed.charge[s]), float(packed.carrier_mass[s]),
                                              int(packed.carrier_h[s]))
                support = _support(masses[ion], mz, float(packed.precursor_mz[s]), MATCH_PPM, MATCH_ABS)
                unsupported.append(float(intensities[~support].sum() / intensities.sum()))
        output.append((qid, 1. - explained if explained is not None else None,
                       float(np.mean(unsupported)) if unsupported else None))
    frame = pl.DataFrame(output, schema=[("qid", pl.UInt32), ("model_unexplained", pl.Float64),
                                        ("raw_tic_unexplained", pl.Float64)], orient="row")
    proof = pinned(data / "tmp/codex_frontier_autopsy_20261126/copy-qualified/w1-disjoint.json",
                   "236f2a4d38a9df074dfed5f9d0106aa7017e46dfb78cf1e3dead1f7351cf71ac")
    arrays = read(proof)["config"]["physics_audit"]["array_binding"]
    if any(sealed_stamp(graph / name) != arrays[name]
           for name in ("formula_off.npy", "formulas.npy", "formula_mass.npy", "status.npy")):
        raise ValueError("two-cut product lattice has changed since the signed W1 physics read")
    return frame, [proof]


def route_guard(data: Path, bags: pl.DataFrame) -> tuple[pl.DataFrame, list[Path]]:
    wide_path = data / WIDE / "w1-input/input.json"
    scans = bags.select("qid", pl.col("spectra").list.head(9))
    guard, paths = acquisition_guard(scans, wide_path)
    return scans.select("qid", admit=pl.Series(guard)), [wide_path, *paths.values()]
