"""Verify independent score releases and align them to the original held slates."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.chem import keys_sharing
from casmi.forward.refit import signed
from casmi.holdout import held_out_keys
from casmi.inverse.annotate import formula_counts
from casmi.queries import read_queries
from scripts.bench.refit_writer import SOURCE, SOURCE_SHA
from scripts.iso_unified.evaluate import align_spectra
from scripts.modifinder_align.panels import AlignmentPanel, panels as frozen_panels
from scripts.subspec.panels import DRAW, FWD, H1_SPECTRA, ISO, MODEL_ROW, NP, SPEC_FILES, _read, _require_same


@dataclass(frozen=True)
class FrontierPanel(AlignmentPanel):
    provenance: dict | None = None


TC = Path("tmp/gemini_20261125/treecross_v4")
TC_RUN = Path("runs/treecross/v4-dualbi")
TC_PARENT = Path("tmp/codex_frontier_autopsy_20261126/provenance/treecross-v4-step9212")
TC_STEP = 9212
TC_SHA = {
    "gate_s1/gate.json": "74a6451f46ee405917277eb59c142fff214518b8388aefa2c4ed5bcabba7b364",
    "gate_s1/np500_table_k64.parquet": "6bf221c6882d091d01a12fe6adb3273c70343060591e01269701fcf366842f9a",
    "gate_s1/np500_table_perm_k64.parquet": "e4a55d3444b51ab7859ea9ecc8a2e33b70380c9fd3b8fb9dc9f03d2b47ee078d",
    "gate_s1/h1_k128.parquet": "2992a8144c211b0a9ad628bbec666004f818b76c10ba46f3702d45ddbf2434d2",
    "gate_s1_w1/gate.json": "c680550b6633bc91a5c52d71c63bc1322f1cd48f852fa047c36ac50399f4b727",
    "gate_s1_w1/w1.parquet": "9a9245fc6a1b426558b254f0619383f218a051b8a2dbf19a3f0248fbd011146c",
}
TC_LANES = {
    "np500-table": "gate_s1/np500_table_k64.parquet",
    "np500-table_perm": "gate_s1/np500_table_perm_k64.parquet",
    "h1-k128": "gate_s1/h1_k128.parquet",
    "w1-disjoint": "gate_s1_w1/w1.parquet",
}
FORWARD = Path("tmp/forward_v31_20261126/peak-mono-scores")
FORWARD_RUN = Path("runs/forward/v31-peak-long")
FORWARD_FIT = Path("tmp/path_ion_full_20261126/audit.json")
FORWARD_ENDPOINT = Path("tmp/forward_v3_20261126/admission/receipt.json")
WRITER = Path("tmp/writer_analog_20261124")
WRITER_RUN = WRITER / "runs/analog_v4_24k"
WRITER_PACK = WRITER / "wpack2_p128_guarded"
WRITER_EVAL = WRITER / "eval/analog_v4_24k"
WRITER_PMI = Path("tmp/codex_writer_pmi_20261126")
WRITER_EXPOSURE_AUDIT = Path("tmp/redteam_keyleak_20261124")
H1_WRITER_TEST = Path("tmp/toys_20261119/astra/challenge_f0_placement/policy/fresh_confirmation/h1/input/test")


def pinned(path: Path, sha256: str) -> Path:
    if receipt.file_digest(path)["sha256"] != sha256:
        raise ValueError(f"registered engine input changed: {path}")
    return path


def treecross_fit(data: Path) -> tuple[set[str], list[Path]]:
    run = data / TC_PARENT
    checkpoint = pinned(run / "ema_fixed.pt", "d16bcccafb6f74e9df8e2aa703e15eb39901f289d551322ee0eca09d9d0f5cba")
    config = pinned(run / "config.json", "0bc95de6bf5634953ce94a03cd5a3550e16a8b39a38e52b20b1ba634fba87e46")
    mol_veto = data / "tmp/inverse2_20261121/refit/s1-novel-z/inverse-prepared/splits/train_excluded_mols.npy"
    ct = _read(config)
    expected = ct["corpus"]["blocked"]
    if Path(ct["train"]["s1p_excl_path"]).resolve() != mol_veto.resolve():
        raise ValueError("TreeCross v4 no longer addresses its registered additional S1-P molecule veto")
    structure = data / "corpus/structures.parquet"
    splits = data / "splits"
    blocked = set(held_out_keys(splits, structure).tolist())
    counts = {"data/splits": len(blocked)}
    sources = [structure, splits / "queries.parquet", splits / "train_excluded_mols.npy", config, checkpoint, mol_veto]
    for label, path, col in (
        ("series-guard-v2", "bench/series-guard/v2/held-corpus.parquet", "key"),
        ("np500", "tmp/setrank_20261124/cv/np500.queries.parquet", "metric_key"),
        ("h1-k128", "tmp/iso_unified_20261124/eval/h1-k128/bags.parquet", "truth_key"),
        ("w1", "tmp/iso_unified_20261124/eval/w1/bags.parquet", "truth_key"),
    ):
        path = data / path
        keys = pl.read_parquet(path, columns=[col])[col].drop_nulls().to_list()
        counts[label] = len(keys)
        blocked.update(keys)
        sources.append(path)
    attestation = {"n_blocked_keys": len(blocked), "sha256": hashlib.sha256("\n".join(sorted(blocked)).encode()).hexdigest(),
                   "sources": counts}
    if attestation != expected:
        raise ValueError("TreeCross v4 held metric-key sources do not reconstruct its fit digest")
    return blocked, sources


def treecross(data: Path, panel: AlignmentPanel, blocked: set[str]) -> tuple[pl.DataFrame, list[Path]]:
    if set(panel.queries["truth_key"]) - blocked:
        raise ValueError(f"{panel.name}: truth outside the TreeCross training holdout")
    lane = TC_LANES[panel.name]
    path = pinned(data / TC / lane, TC_SHA[lane])
    gate_name = str(Path(lane).with_name("gate.json"))
    gate = pinned(data / TC / gate_name, TC_SHA[gate_name])
    conf = _read(gate)
    if conf["step"] != TC_STEP or Path(conf["ckpt"]) != TC_RUN / "ema_fixed.pt":
        raise ValueError(f"{path}: TreeCross v4 score selects a different checkpoint")
    source = pl.read_parquet(path)
    is_np = panel.name.startswith("np500-")
    identity = DRAW if is_np else MODEL_ROW
    if not is_np:
        source = source.join(panel.queries.select("bag_id"), on="bag_id", how="semi")
    compare = [*identity, "formula", "ok", "row"]
    if not is_np:
        compare.append("key")
    _require_same(panel.rows, source, compare, f"{panel.name} TreeCross exact candidates")
    if "is_true" in source.columns:
        _require_same(panel.rows, source, [*identity, "is_true"], f"{panel.name} TreeCross truth labels")
    if is_np:
        nomination = source.select(*DRAW, kin2=pl.col("_prop").cast(panel.rows.schema["kin2"]))
        _require_same(panel.rows, nomination, [*DRAW, "kin2"], f"{panel.name} TreeCross nomination")
    return source.select(*identity, treecross=pl.col("tc_score"), treecross_bi=pl.col("tc_bi")), [path, gate]


def forward_fit(data: Path) -> tuple[dict, list[Path]]:
    root = data / FORWARD
    path = pinned(root / "scores.json", "88c136dab0477dfa13826dc973cf27beb538436d93162aeee47a0a33d865f1b2")
    seal = _read(path)
    wire = seal["binding"]
    result = signed(data.parent / FORWARD_RUN / "result.json", wire["fit_result"])
    fit = _read(result)
    ckpt = signed(data.parent / FORWARD_RUN / "ema_fixed.pt", wire["checkpoint"])
    guard = signed(data / FORWARD_FIT, wire["guard"])
    endpoint = signed(data / FORWARD_ENDPOINT, wire["endpoint_admission"])
    exclusion = _read(guard)
    if (wire["matching_law"] != "monoisotopic" or fit["checkpoint"] != wire["checkpoint"]
            or fit["guard"] != wire["guard"] or fit["step"] != 7308
            or exclusion["format"] != "path-ion-full-audit-v1" or any(exclusion["overlap"].values())
            or exclusion["held"]["unique_keys"] != 3406):
        raise ValueError("Forward-v3.1 score inputs do not bind the native peak fit and its measured embargo")
    return seal, [path, result, ckpt, guard, endpoint]


def forward(data: Path, panel: AlignmentPanel, seal: dict) -> tuple[pl.DataFrame, list[Path]]:
    lane = "w1" if panel.name == "w1-disjoint" else panel.name
    base = data / FORWARD
    side = signed(base / f"{lane}.json", seal["panels"][lane])
    conf = _read(side)
    stage_kind = "eval" if lane == "w1" else "eval-bounded"
    stage = signed(data / f"tmp/path_ion_fit_20261126/{stage_kind}/{lane}/manifest.json", conf["binding"]["stage"])
    counts = _read(stage)["counts"]
    if (conf["binding"]["panel"] != lane
            or any(conf["binding"].get(k) != v for k, v in seal["binding"].items())
            or len(conf["matching"]) < 2 or conf["matching"]["edge_overflow"] or conf["matching"]["hit_overflow"]):
        raise ValueError(f"{lane}: Forward-v3.1 stage and score tape disagree")
    tape = signed(base / f"{lane}.parquet", conf["output"])
    source = pl.read_parquet(tape)
    if (len(source) != conf["rows"] or len(source) != counts["candidates"]
            or source["scan_count"].sum() != counts["instances"] or not (source["panel"] == lane).all()):
        raise ValueError(f"{lane}: Forward-v3.1 candidate or acquisition count differs")
    compare = [*MODEL_ROW, "row", "scan_count"]
    old_proof = data / FWD / f"{lane}.json"
    old = signed(old_proof.with_suffix(".parquet"), _read(old_proof)["output"])
    _require_same(source, pl.read_parquet(old, columns=compare), compare, f"{lane} inherited Forward physical rows")
    identity = DRAW if panel.name.startswith("np500-") else MODEL_ROW
    if panel.name == "w1-disjoint":
        source = source.join(panel.queries.select("bag_id"), on="bag_id", how="semi")
    _require_same(panel.rows, source, identity, f"{lane} Forward-v3.1 slate")
    return source.select(*identity, forward=pl.col("forward_v3_ll"),
                         forward_explained=pl.col("mean_explained")), [side, stage, tape, old_proof, old]


def writer_fit(data: Path, held_keys: set[str]) -> tuple[dict[str, set[str]], list[Path]]:
    path = pinned(data / WRITER_RUN / "writer_synth_v4_release.json",
                  "422798947960718463bec63ef5c389360b834ca99e0db9244324e186d8d5aae8")
    seal = _read(path)
    if (seal["format"] != "c3-writer-synth-v4-release-v1" or seal["config"]["selected_step"] != 24000
            or seal["config"]["scope"] != "joint-key-series-copy" or seal["config"]["context"] != 4):
        raise ValueError("writer is not the registered 24k joint guard checkpoint")
    required = ("checkpoint", "fit_guard", "analog_guard", "guard_keys", "guard_rows", "training_receipt",
                "synth_teacher_ancestry", "synth_analog_meta", "synth_manifest")
    found = {kind: signed((path.parent / seal["paths"][kind]).resolve(), seal["inputs"][kind]) for kind in required}
    mixed = pinned(data / WRITER_EVAL / "summary_analog_mixed.json",
                   "4dede8dbc55ae05b2d73fa2309052c8c3118ad2e43d19e83c1a7914700295c01")
    blind = pinned(data / WRITER_EVAL / "summary_blind.json",
                   "3c34992f638375d942522479577358e579bea3d8ae5bdf0c58fbcf5cc743bf2a")
    for summary in (mixed, blind):
        config = _read(summary)
        if (config["step"] != 24000 or config["context"] != 4
                or (data.parent / config["run"]).resolve() != path.parent.resolve()):
            raise ValueError("archived writer score receipt points to a different evaluation run")
    guard = _read(found["fit_guard"])
    overlay = WRITER_PACK
    measured = signed(data / overlay / "molecules.parquet", guard["overlays"]["molecules.parquet"])
    prior_veto = signed(data / overlay / "prior_held.npy", guard["overlays"]["prior_held.npy"])
    manifest = found["synth_manifest"]
    item = _read(manifest)["arrays"]["eligible.npy"]
    eligible = signed((manifest.parent / item["relpath"]).resolve(), {k: item[k] for k in ("sha256", "bytes")})
    raw_source = pinned(data / SOURCE, SOURCE_SHA)
    audit = data / WRITER_EXPOSURE_AUDIT
    w1_proof = pinned(audit / "report.json", "8e1489bb51937a75712ecb3b66800848b05ddb65c30622eda2a404ef73d3ce2a")
    w1_truth = pinned(audit / "truths.parquet", "e4f461fe5559be1f379d4d4ad12d96069238fa2588f072e1f845a6e57d0c347a")
    w1_hits = pinned(audit / "prior_hits.parquet", "d008d72a75b220f83a169688129e53ce9a840b92b91e925737fc5de7f0ce1ab7")
    added = pinned(data / overlay / "prior_added.parquet", "a9bf308f99e6b454b5d27a36be8634e880ad5db20ba68c576d93ff35c8f1bfde")
    if _read(w1_proof)["prior_corpus_hits"]["rows"] or pl.read_parquet(w1_hits).height:
        raise ValueError("archived W1 normalized base prior census has positive hits")
    w1_table = data / "tmp/iso_unified_20261124/eval/w1/bags.parquet"
    w1_audited = pl.read_parquet(w1_truth).filter(src="eval_v1")["mk"]
    w1_requested = pl.read_parquet(w1_table, columns=["truth_key"])["truth_key"]
    if len(w1_audited) != 2750 or set(w1_audited) != set(w1_requested):
        raise ValueError("archived W1 normalized base prior census omits requested truths")
    included = ~pl.read_parquet(raw_source, columns=["excluded"])["excluded"].to_numpy()
    added_keys = np.asarray(pl.read_parquet(added, columns=["key"])["key"].to_list(), dtype="S14")
    alone = ~np.load(prior_veto, mmap_mode="r", allow_pickle=False)
    evidence = np.load(eligible, mmap_mode="r", allow_pickle=False)
    n_base = int(included.sum())
    if len(alone) != n_base + len(added_keys) or evidence.shape != alone.shape:
        raise ValueError("normalized writer prior identities do not reproduce native sampler ordinals")
    keys = np.asarray(sorted(held_keys), dtype="S14")
    if any(len(key) != 14 for key in held_keys):
        raise ValueError("a held writer identity is not a metric key")
    match = np.isin(added_keys, keys) & alone[n_base:]
    all_prior = set(added_keys[match].astype(str))
    all_synth = set(added_keys[match & evidence[n_base:]].astype(str))

    # Fresh H1 and NP500 queries were outside the archived W1 census. Check only
    # their fit-eligible formula rows, reusing the pack index and shared key cache.
    targets = [data / f"tmp/iso_unified_20261124/eval/{name}/bags.parquet" for name in ("np500-k128", "h1-k128")]
    truth = pl.concat([pl.read_parquet(p, columns=["truth_key", "truth_formula", "truth_smiles"]) for p in targets]).unique()
    formulas = data / overlay / "f_formula.npy"
    formula_ids = data / overlay / "prior_f.npy"
    f = np.load(formulas, mmap_mode="r", allow_pickle=False)
    fi = np.load(formula_ids, mmap_mode="r", allow_pickle=False)
    wanted = np.ascontiguousarray(formula_counts(truth["truth_formula"].unique().to_list()), dtype=f.dtype)
    vector = np.dtype(f"V{f.dtype.itemsize * f.shape[1]}")
    if len(fi) != len(alone) or wanted.shape[1] != f.shape[1] or not wanted.any(axis=1).all():
        raise ValueError("writer prior formula index no longer aligns with protected identities")
    use = np.isin(f.view(vector).ravel(), wanted.view(vector).ravel())
    rows = np.flatnonzero(alone[:n_base] & use[fi[:n_base]])
    raw_ords = np.flatnonzero(included)[rows]
    candidates = (pl.scan_parquet(raw_source).with_row_index("raw_ordinal")
                  .filter(pl.col("raw_ordinal").is_in(pl.Series(raw_ords, dtype=pl.UInt32).implode()))
                  .select("raw_ordinal", "smiles").collect(engine="streaming"))
    if not np.array_equal(candidates["raw_ordinal"].to_numpy(), raw_ords):
        raise ValueError("eligible writer prior rows do not bind native base corpus order")
    rekeyed = keys_sharing(candidates["smiles"], truth["truth_smiles"])
    match = np.isin(rekeyed, keys)
    all_prior.update(rekeyed[match].astype(str))
    all_synth.update(rekeyed[match & evidence[rows]].astype(str))
    train = pl.read_parquet(measured, columns=["key", "train"]).filter("train")
    scope = {"named_guard": set(pl.read_parquet(found["guard_keys"])["mkey"]),
             "measured": set(train["key"]) & held_keys, "synthetic": all_synth, "formula_prior": all_prior}
    return scope, [path, mixed, blind, *found.values(), measured, prior_veto, eligible, raw_source, added,
                   w1_proof, w1_truth, w1_hits, w1_table, formulas, formula_ids, *targets]


def writer_np(data: Path, panel: AlignmentPanel) -> tuple[pl.DataFrame, list[Path], dict]:
    perm = panel.name.endswith("_perm")
    lane = "table_perm" if perm else "table"
    report = pinned(data / WRITER_PMI / "v4-perm.json",
                    "d422e1c6b183e47270f1c9fa993fde21666439f57cda17a47b3e9264f382f62d")
    components = pinned(data / WRITER_PMI / "parent-perm-components.json",
                        "25d79c5ee69b7f83f6cb446546cfb0b4af8616daf079ec9442e79f320229a263")
    check = _read(report)["inputs"]
    table = signed(data / NP / lane / "table.parquet", check[lane])
    nomination = signed(data / NP / lane / "scores/kin2.parquet", check[f"{lane}_nomination"])
    common = data / WRITER_EVAL
    mixed = signed(common / "analog_mixed/np500_db.parquet", check["parent"])
    blind = signed(common / "blind/np500_db.parquet", _read(components)["inputs"]["tapes"][1])
    value = "writer_perm" if perm else "writer_canon"
    cols = ("formula", "is_true")
    b = pl.read_parquet(blind, columns=[*DRAW, *cols, value, "writer_prior"]).join(
        panel.rows.select(DRAW), on=DRAW, how="semi")
    m = pl.read_parquet(mixed, columns=[*DRAW, *cols, value, "writer_prior"]).join(
        panel.rows.select(DRAW), on=DRAW, how="semi")
    for score in (b, m):
        _require_same(panel.rows, score, [*DRAW, *cols], f"{lane} writer exact drawing and formula")
    score = b.select(*DRAW, writer=pl.col(value), writer_pmi=pl.col(value) - pl.col("writer_prior"))
    if not perm:
        score = score.join(m.select(*DRAW, writer_analog=pl.col(value),
                                    writer_analog_pmi=pl.col(value) - pl.col("writer_prior")), on=DRAW, validate="1:1")
    else:
        _require_same(b, m, [*DRAW, value], "identical analog-disabled writer swap tape across model context modes")
    return score, [report, components, table, nomination, mixed, blind], {
        "writer_mode": "blind", "writer_value": value, "writer_pmi_mode": "blind formula-prior subtraction",
        "writer_context_on_diagnostic": not perm,
    }


def writer_h1(data: Path, panel: AlignmentPanel) -> tuple[pl.DataFrame, list[Path], dict]:
    source = pinned(data / WRITER_EVAL / "analog_mixed/h1.parquet",
                    "389f265dc6865af491192fce882ad3faa7d6f17fb7cd713af026699929abc2b0")
    test = data / H1_WRITER_TEST
    query = test / "queries.parquet"
    q = read_queries(query)
    _require_same(panel.queries, q, ["qid", "molecule_id"], "H1 writer measured owners")
    align_spectra(panel.queries, q)
    physical = test / "spectra_store"
    sources = [source, query]
    for name in SPEC_FILES:
        sources.append(signed(physical / name, receipt.file_digest(data / H1_SPECTRA / name)))
    archive = pl.read_parquet(source)
    wr = archive.join(panel.rows.select(DRAW), on=DRAW, how="semi")
    verified = panel.rows.select(*DRAW, "formula", "is_true").join(wr, on=[*DRAW, "formula"], validate="1:1")
    if len(archive) != 52119 or archive["qid"].n_unique() != 105 or len(verified) != len(wr):
        raise ValueError("H1 writer archive differs from the registered partial same-formula read")
    mismatched_labels = verified.filter(pl.col("positive") != pl.col("is_true")).height
    out = verified.select(*DRAW, "writer_pmi", writer=pl.col("writer_canon"))
    return out, sources, {"writer_mode": "analog_mixed", "writer_archive_queries": 105,
                          "writer_intersect_rows": len(out), "writer_historical_label_disagreements": mismatched_labels,
                          "writer_pmi_mode": "stored formula-prior subtraction"}


def writer_w1(data: Path, panel: AlignmentPanel) -> tuple[pl.DataFrame, pl.DataFrame, list[Path], dict]:
    proof = pinned(data / WRITER_PMI / "v4-w1-fusion.json",
                   "6b06c63511b1d84d43d301dd3281f20345a1877c1c23b8962f96388f2a0851bc")
    source = signed(data / WRITER_EVAL / "analog_mixed/w1_all_q.parquet", _read(proof)["inputs"]["scores"][0])
    pack = data / WRITER_PACK
    pack_queries, pack_spectra = pack / "queries.parquet", pack / "spectra.parquet"
    raw = data / "splits/queries.parquet"
    q = read_queries(raw).select("qid", "mol_id").join(panel.queries.select("qid", "spectra"), on="qid", validate="1:1")
    w = pl.read_parquet(pack_queries).filter(set="eval").select("mol_id", pl.col("spectra").alias("pack_row"))
    coordinates = (w.join(q.select("mol_id"), on="mol_id", how="semi").explode("pack_row", empty_as_null=True)
                   .drop_nulls("pack_row"))
    # WriterPack's spec_id field is the physical corpus row ordinal, not the external vendor spec_id.
    store = pl.read_parquet(pack_spectra, columns=["spec_id"]).with_row_index("pack_row")
    spectra = (coordinates.join(store, on="pack_row", validate="m:1").group_by("mol_id")
               .agg(spectra=pl.col("spec_id").cast(pl.Int64).sort()).join(q.select("qid", "mol_id"), on="mol_id", validate="1:1"))
    align_spectra(q, spectra)
    tape = pl.read_parquet(source).rename({"q": "writer"})
    shelf = tape.join(panel.queries.select("qid"), on="qid", how="semi")
    _require_same(panel.shelf, shelf, DRAW, "W1 writer shelf")
    native = shelf.join(panel.rows.select(DRAW), on=DRAW, how="semi")
    _require_same(panel.rows, native, DRAW, "W1 writer native rows")
    return native, shelf, [source, proof, pack_queries, pack_spectra, raw], {
        "writer_mode": "analog_mixed", "writer_pmi_mode": "not archived on W1", "writer_verified_physical_queries": len(q),
        "writer_shelf_rows": len(shelf),
    }


def panels(data: Path) -> Iterator[FrontierPanel]:
    """Open frozen panels with exact per-engine joins and asymmetric source coverage."""
    data = data.resolve()
    tc_keys, tc_proof = treecross_fit(data)
    fw_seal, fw_proof = forward_fit(data)
    writer_scope, w_proof = writer_fit(data, tc_keys)
    for panel in frozen_panels(data):
        identity = DRAW if panel.name.startswith("np500-") else MODEL_ROW
        tc, tc_src = treecross(data, panel, tc_keys)
        fw, fw_src = forward(data, panel, fw_seal)
        shelf = panel.shelf
        if panel.name == "h1-k128":
            writer, w_src, details = writer_h1(data, panel)
        elif shelf is not None:
            writer, tail, w_src, details = writer_w1(data, panel)
            shelf = shelf.join(tail.rename({"writer": "writer_archive"}), on=DRAW, validate="1:1")
        else:
            writer, w_src, details = writer_np(data, panel)
        guards = panel.queries.select("qid", "pool", "truth_key").with_columns(
            *[pl.col("truth_key").is_in(sorted(keys)).alias(f"writer_{role}") for role, keys in writer_scope.items()]
        ).with_columns(
            writer_guard_clear=~pl.any_horizontal("writer_measured", "writer_synthetic", "writer_formula_prior")
        )
        details["writer_fit_eligibility_by_pool"] = guards.group_by("pool").agg(
            queries=pl.len(), **{name: pl.col(name).sum() for name in guards.columns if name.startswith("writer_")}
        ).sort("pool").to_dicts()
        queries = panel.queries.join(guards.select("qid", "writer_guard_clear"), on="qid", validate="1:1")
        if not guards["writer_guard_clear"].all():
            writer = (writer.rename({"writer": "writer_unchecked"})
                      .join(guards.select("qid", "writer_guard_clear"), on="qid", validate="m:1")
                      .with_columns(writer=pl.when("writer_guard_clear").then("writer_unchecked"),
                                    *[pl.when("writer_guard_clear").then(c).alias(c) for c in writer.columns
                                      if c.startswith("writer_")])
                      .drop("writer_guard_clear"))
        rows = (panel.rows.join(tc, on=identity, validate="1:1").join(fw, on=identity, validate="1:1")
                .join(writer, on=DRAW, how="left", validate="1:1"))
        sources = [*panel.inputs, *tc_proof, *fw_proof, *w_proof, *tc_src, *fw_src, *w_src]
        if panel.name.startswith("np500-"):
            details["deployed_stage2"] = "not archived on this K64 slate; Kin2 is the frozen reference"
            details["e2e_library"] = "ablated on both historical score-table lanes"
        else:
            details["e2e_library"] = "archived guarded R25; W1 disjointness is the registered audit"
        if panel.name == "w1-disjoint":
            path = data / ISO / "w1-norag.parquet"
            proof = path.with_suffix(".receipt.json")
            cfg = _read(proof)
            full = _read(path.with_name("w1.receipt.json"))
            if not cfg["config"]["library_ablated"] or any(cfg["inputs"][k] != full["inputs"][k]
                                                           for k in ("checkpoint", "bags", "candidates")):
                raise ValueError("W1 E2E spectral-only score does not hold its candidate and acquisition binding")
            control = pl.read_parquet(signed(path, cfg["output"]), columns=[*MODEL_ROW, "score"]).join(
                panel.queries.select("bag_id"), on="bag_id", how="semi")
            _require_same(panel.rows, control, MODEL_ROW, "W1 E2E no-RAG rows")
            rows = rows.join(control.rename({"score": "e2e_norag"}), on=MODEL_ROW, validate="1:1")
            sources += [path, proof]
        details.update({"treecross": "v4-dualbi step 9212 tc_score; tc_bi is a separate secondary read",
                        "treecross_holdout": "registered identity/series union plus S1-P owner veto; copy closure not assumed",
                        "forward": "native monoisotopic v3.1 peak gate step 7308", "writer": "analog_v4_24k"})
        bound = replace(panel, queries=queries.sort("qid"), rows=rows.sort(DRAW), inputs=list(dict.fromkeys(sources)),
                        shelf=shelf)
        yield FrontierPanel(**vars(bound), provenance=details)
