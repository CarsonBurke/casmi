"""Exact full v7-fix top-formula finalist arbitration evaluation for SpecDuel (BOTH members AND hypotheses).

Unlike c2-next (which only reorders ~member hypothesis slots and had 0/154 headroom on H1),
SpecDuel jointly arbitrates the top-K (K=16 and K=25) finalists of v7-fix's served top formula group
including BOTH catalogue members AND non-member/written hypotheses, while strictly pinning
direct-library heads (library_head) and verifying literal baseline parity through the frozen CPU issuer.

Evaluates:
  - H1 (154q vs .48523 baseline) — 100% zero-shot
  - NP500 (500q vs .719 baseline) — 100% zero-shot
  - W1 (all 7 lanes, 2,736q vs .72992 baseline) — out-of-fold tau calibration across lanes
with 5,000-draw paired family-bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.absent import slotfill
from casmi.aligned.feedback_contract import require_digest
from casmi.chem import metric_keys
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedStore, pack_store
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore
from casmi.specduel.infer import SpecDuelScorer, build_full_spectra, load_specduel
from casmi.specworld.data import check_unsealed
from scripts.iso_unified.evaluate import paired
from scripts.specworld.prepare_fragment_reader_drawings import exact_proposal_repairs, native_drawings

KEYS = ("qid", "ik14")
COMPOSITION = "tmp/kaggle_v8_composition_20261128"
PANEL_RUN = "tmp/kaggle_v8_20261128/v7fix-slotfill-append"
WEIGHT_FILE = "kaggle/casmi-writer-c2-slotfill-safe/slot_fill.json"
LANES = tuple(f"lane-{n}" for n in range(7))
PANELS = ("h1", "np500", *LANES)
DEFAULT_FORWARD = Path("runs/forward/v4-cascade-normuon/ema_fixed.pt")

WORKER_SHA = "cd5fc1c2be810da647398da7088d115d4a18f6b49df0d6ec9d3bb7855d79143b"
SLOT_SHA = "82aa0228de96a5b12919c0950dd093719a49a32b9eb2819b61a1877632501a76"
SUBMIT_SHA = "9f5bcc5514d895441d0a84c583b43df41957a93fc22a2495e8bb86253ba5fe2d"
WEIGHTS_SHA = "89f1e23321ab52cb7f454b64804f45d6ee74008eed909866cdbdde671e41f7c7"
PANEL_SHA = "1547a47d14a730ad59e005f9897d31c8b5de3694353a43a7b8b3dfb9c86627f7"
PANEL_SEALS = {
    "h1": "155cecc2ba910d47e9758ded693444a8a5b6e0a49bd20340bf5fbaa4e2e31a44",
    "np500": "0160f1eaef516fdfe696c8e04d16f243d1287a30d3094836f12ff83d98708e60",
}
W1_SCANS_SHA = "033b8a4aa304d5e780deeee1baf44b051bedcf6147350ec44c7b8bf967fead0e"
H1_PLAN_SHA = "1cb951db148dda3d9a38ba993d8a9c1cd7ceb5db706d52e9d3e98ceb23df1dbf"
NP500_PLAN_SHA = "d8f16dc086a0bae47976b2b1b82af536a24062f416c6e750aa991fcc872e1863"
SCAN_FILES = ("adducts.txt", "ce.npy", "intensity.npy", "meta.parquet", "mz.npy", "peak_off.npy")


def bound(path: Path, expected: str | dict) -> Path:
    path = check_unsealed(path)
    actual = receipt.file_digest(path)
    if (actual["sha256"] if isinstance(expected, str) else actual) != expected:
        raise ValueError(f"frozen artifact changed: {path}")
    return path


@dataclass(frozen=True)
class Panel:
    ranked: Path
    slots: Path
    issued: Path
    answers: Path | None = None
    rr: Path | None = None
    formulas: Path | None = None
    queries: Path | None = None
    library: Path | None = None


def panel_inputs(data: Path, name: str) -> Panel:
    if name in LANES:
        n = LANES.index(name)
        v8 = data / COMPOSITION
        root = v8 / "w1-refit-v2/writer-cpu"
        known = root / "issued" / f"lane{n}-v7fix_oof"
        work = root / "factorial/work" / f"lane{n}-v7fix_oof-actual"
        return Panel(
            v8 / "w1-comparator-v2" / name / "stage2.parquet",
            work / "slot_fill.parquet", known / "issued.parquet",
            rr=known / "rr.parquet", formulas=work / "flags.parquet",
        )
    base = data / PANEL_RUN / ("h1" if name == "h1" else "np500-right")
    run = base / "scores"
    scores = json.loads(bound(run / "scores.json", PANEL_SEALS[name]).read_text())
    plan = json.loads(bound(base / "plan.json", scores["plan"]).read_text())
    manifest = json.loads(bound(run / "manifest.json", scores["outputs"]["manifest.json"]).read_text())
    return Panel(
        bound(Path(plan["ranked"]), manifest["inputs"]["ranked"]),
        bound(run / "base-slots.parquet", manifest["outputs"]["base-slots.parquet"]),
        bound(run / "base-issued.parquet", scores["outputs"]["base-issued.parquet"]),
        answers=bound(run / "base-answers.parquet", manifest["outputs"]["base-answers.parquet"]),
        queries=bound(base / "queries.parquet", plan["outputs"]["queries.parquet"]),
        library=data / COMPOSITION / "frozen/data/corpus/structures.parquet",
    )


def archived_literals(path: Path, lane: bool) -> pl.DataFrame:
    t = pl.read_parquet(path).with_columns(pl.col("qid").cast(pl.Int64))
    if lane:
        t = t.sort("qid", "pos").group_by("qid", maintain_order=True).agg("smiles")
    return t.select("qid", "smiles").sort("qid")


def library_heads(panel: Panel, raw: pl.DataFrame, ranking: pl.LazyFrame) -> pl.DataFrame:
    if panel.library is None:
        heads = (pl.read_parquet(panel.issued, columns=["qid", "ik14", "pos", "member"])
                 .filter((pl.col("pos") == 1) & ~pl.col("member")).drop_nulls("ik14").select(KEYS))
        return (ranking.filter(pl.col("in_library")).select(KEYS)
                .join(heads.lazy(), on=KEYS, how="semi").collect(engine="streaming"))
    heads = archived_literals(panel.issued, False).select("qid", smiles=pl.col("smiles").list.first())
    keys = (pl.scan_parquet(panel.library).select(ik14=pl.col("train_ik14s").explode(empty_as_null=True))
            .drop_nulls("ik14").unique())
    return (raw.filter(~pl.col("member")).select(*KEYS, "smiles").lazy()
            .join(heads.lazy(), on=["qid", "smiles"], how="semi")
            .join(keys, on="ik14", how="semi").select(KEYS).collect(engine="streaming"))


def slot_rows(panel: Panel, weights: slotfill.Weights) -> pl.DataFrame:
    """Load frozen v7-fix slot rows, attach served_formula & library_head, and compute baseline slot_fill."""
    raw = pl.read_parquet(panel.slots).with_columns(pl.col("qid").cast(pl.Int64))
    ranking = pl.scan_parquet(panel.ranked).with_columns(pl.col("qid").cast(pl.Int64))
    if panel.formulas is not None:
        formulas = pl.read_parquet(panel.formulas, columns=["qid", "formula"]).with_columns(pl.col("qid").cast(pl.Int64))
    else:
        formulas = (ranking.group_by("qid").agg(
            pl.col("formula").sort_by("score", "ik14", descending=[True, False]).first()
        ).collect())
    listed = (ranking.select(*KEYS, "formula").join(
        raw.filter(~pl.col("written")).select(KEYS).lazy(), on=KEYS, how="semi"
    ).collect(engine="streaming"))
    pins = library_heads(panel, raw, ranking).with_columns(library_head=pl.lit(True))
    raw = (
        raw.join(listed, on=KEYS, how="left", maintain_order="left", validate="1:1")
        .join(formulas.rename({"formula": "served_formula"}), on="qid", how="left", validate="m:1", maintain_order="left")
        .join(pins, on=KEYS, how="left", validate="1:1", maintain_order="left")
        .with_columns(
            formula=pl.when("written").then("served_formula").otherwise("formula"),
            library_head=pl.col("library_head").fill_null(False),
        )
    )
    served = slotfill.serve(raw, weights)
    # Mark top-K finalists of served_formula (BOTH members AND hypotheses, excluding pinned library_head!).
    served = served.with_columns(
        sf_eligible=(pl.col("formula") == pl.col("served_formula")) & ~pl.col("library_head"),
    )
    return served


def panel_observations(data: Path, panel: str):
    source = data / PANEL_RUN
    if panel in LANES:
        root = source / "w1-full-acquisition"
        plan_path = bound(root / "manifest.json", W1_SCANS_SHA)
        plan = json.loads(plan_path.read_text())
        queries = bound(root / "queries.parquet", plan["outputs"]["queries.parquet"])
        spectra = check_unsealed(Path(plan["query_store"]))
    else:
        root = source / ("h1" if panel == "h1" else "np500-right")
        plan_path = bound(root / "plan.json", H1_PLAN_SHA if panel == "h1" else NP500_PLAN_SHA)
        plan = json.loads(plan_path.read_text())
        queries = panel_inputs(data, panel).queries
        spectra = check_unsealed(Path(plan["spectra"]))
    rows = pl.read_parquet(queries, columns=["qid", "spectra"]).cast({"qid": pl.Int64})
    return rows, spectra


def panel_owners(data: Path) -> pl.DataFrame:
    base = data / "tmp/issued_cell_panel_20261129"
    seal = json.loads(bound(base / "frozen.json", PANEL_SHA).read_text())
    return pl.read_parquet(bound(base / "owners.parquet", seal["output"]))


def truth_owners(data: Path, name: str, panel: Panel, registry: pl.DataFrame) -> pl.DataFrame:
    if name in LANES:
        base = pl.read_parquet(panel.rr).rename({"rank": "archive_rank", "rr": "archive_rr"})
        labels = registry.filter(panel="W1").select("qid", "truth_key", "pc_true", "catalogue_true")
        return base.join(labels, on="qid", validate="1:1", how="left")
    if name == "h1":
        return registry.filter(panel="H1").select(
            "qid", "family", "cls", "truth_key", "pc_true", "catalogue_true",
            archive_rank="rank", archive_rr="issued_rr",
        ).with_columns(exact=pl.lit(True), draws_unverified=pl.lit(False))
    from scripts.kaggle.v7fix_np500_blind_ranker import BLIND_SHA
    from scripts.kaggle.v7fix_slotfill_np500 import SHELF_SHA, TRUTH, TRUTH_SHA
    from scripts.specworld.read_union_incumbent import ROOT

    shelf = data / ROOT / "incumbent-plus/np500-shelf"
    stamp = json.loads(bound(shelf / "manifest.json", SHELF_SHA).read_text())
    families = pl.read_parquet(bound(shelf / "queries.parquet", stamp["outputs"]["queries.parquet"]),
                               columns=["qid", "truth_key", "family"])
    truth = pl.read_parquet(bound(data / TRUTH, TRUTH_SHA), columns=["molecule_id", "key"]).rename({"key": "truth_key"})
    blind = data / PANEL_RUN / "np500-blind"
    seal = json.loads(bound(blind / "manifest.json", BLIND_SHA).read_text())
    physical = pl.read_parquet(bound(blind / "right/queries.parquet", seal["outputs"]["right/queries.parquet"]))
    return (
        physical.select("qid", "molecule_id")
        .join(truth, on="molecule_id", validate="1:1")
        .join(families, on=["qid", "truth_key"], validate="1:1")
        .with_columns(pl.col("qid").cast(pl.Int64), exact=pl.lit(True), draws_unverified=pl.lit(False))
    )


def resolve_drawings(data: Path, smiles: pl.Series, work: Path, workers: int):
    """Resolve distinct SMILES to PackedStores (kmine2 native + packed mol_cache subset + exact repairs).

    Persists index.parquet + store directories in `work` so CPU prep can run under cpujob
    and GPU scoring mmaps the pre-packed stores in <0.1s with zero CPU work on GPU lease!
    """
    work.mkdir(parents=True, exist_ok=True)
    idx_path = work / "index.parquet"
    meta_path = work / "stores.json"
    native_path = check_unsealed(data / "e2s/kmine2/packed")
    if idx_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        idx_df = pl.read_parquet(idx_path)
        if len(idx_df) >= len(smiles):
            wanted = pl.DataFrame({"smiles": smiles})
            matched = wanted.join(idx_df, on="smiles", how="left", maintain_order="left", validate="1:1")
            if matched["store_idx"].null_count() == 0:
                stores = [PackedStore(Path(p)) for p in meta["store_paths"]]
                refs = np.column_stack((matched["store_idx"].to_numpy(), matched["mol_row"].to_numpy()))
                return stores, refs

    native = PackedStore(native_path)
    local, _ = native_drawings(native, smiles)
    refs = np.column_stack((np.zeros(len(smiles), np.int64), local))
    missing = local < 0
    raw_stores: list = [native]
    if missing.any():
        cache = mol_cache()
        found = cache.rows(smiles.filter(missing), workers=workers)
        if (found < 0).any():
            raise ValueError("mol_cache missing drawings")
        refs[missing, 0], refs[missing, 1] = 1, found
        raw_stores.append(MolStore(cache))
    status = np.empty(len(smiles), np.int8)
    for i, st in enumerate(raw_stores):
        m = refs[:, 0] == i
        if m.any():
            status[m] = st.status[refs[m, 1]]
    repair = status == 1
    stores: list[PackedStore] = [native]
    store_paths: list[str] = [str(native_path.resolve())]
    # Pack non-repair rows from MolStore(mol_cache()) into a lightweight PackedStore so RaggedCollator works natively.
    cache_ok = (refs[:, 0] == 1) & (status == 0)
    if cache_ok.any():
        cache_dir = work / "cache-packed"
        cache_rows = refs[cache_ok, 1]
        pack_store([(raw_stores[1], int(r)) for r in cache_rows], cache_dir, threads=workers)
        stores.append(PackedStore(cache_dir))
        store_paths.append(str(cache_dir.resolve()))
        refs[cache_ok, 0] = len(stores) - 1
        refs[cache_ok, 1] = np.arange(int(cache_ok.sum()), dtype=np.int64)
    if repair.any():
        exact_dir = work / "exact-geometry"
        exact, _ = exact_proposal_repairs(exact_dir, smiles.filter(repair), raw_stores, refs[repair], workers)
        refs[repair, 0], refs[repair, 1] = len(stores), np.arange(repair.sum(), dtype=np.int64)
        stores.append(exact)
        store_paths.append(str(exact_dir.resolve()))
    refs[status > 1] = -1
    pl.DataFrame({
        "smiles": smiles,
        "store_idx": pl.Series(refs[:, 0], dtype=pl.Int64),
        "mol_row": pl.Series(refs[:, 1], dtype=pl.Int64),
    }).write_parquet(idx_path)
    meta_path.write_text(json.dumps({"store_paths": store_paths, "n_smiles": len(smiles), "n_repair": int(repair.sum()), "n_cache": int(cache_ok.sum())}))
    return stores, refs


def _invoke_frozen_top(frozen: Path, worker: Path, answers_path: Path, out_path: Path, workers: int) -> pl.DataFrame:
    python = frozen.parent.parent / "lead/h1e2e/run/venv/bin/python"
    src = str(frozen / "src")
    env = {
        **os.environ, "PYTHONPATH": src, "CASMI_SRC": src, "PYTHONDONTWRITEBYTECODE": "1",
        "POLARS_MAX_THREADS": str(workers), "RAYON_NUM_THREADS": str(workers),
        "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    }
    subprocess.run([str(python), "-P", str(worker), "top", str(answers_path), str(out_path), str(workers)],
                   check=True, cwd=frozen, env=env)
    return archived_literals(out_path, False)


def issuance_ranks(owners: pl.DataFrame, base: pl.DataFrame, arm: pl.DataFrame, workers: int) -> pl.DataFrame:
    uniq = sorted({s for t in (base, arm) for row in t["smiles"] for s in row if s})
    keyed = dict(zip(uniq, (k.decode("ascii") for k in metric_keys(uniq, workers)), strict=True))

    def _r(table: pl.DataFrame, suf: str) -> pl.DataFrame:
        rows = owners.select("qid", "truth_key").join(table, on="qid", how="left", validate="1:1", maintain_order="left")
        ranks = []
        for key, guessed in rows.select("truth_key", "smiles").iter_rows():
            distinct = list(dict.fromkeys(keyed[s] for s in guessed if s and keyed[s]))
            ranks.append(distinct.index(key) + 1 if key in distinct[:25] else None)
        return (rows.select("qid")
                .with_columns(pl.Series(f"{suf}_rank", ranks, dtype=pl.Int32))
                .with_columns((1.0 / pl.col(f"{suf}_rank")).fill_null(0.0).alias(f"{suf}_rr")))

    return (owners.join(_r(base, "base"), on="qid", validate="1:1")
            .join(_r(arm, "arm"), on="qid", validate="1:1")
            .with_columns(delta=pl.col("arm_rr") - pl.col("base_rr")))


def summarize_rows(rows: pl.DataFrame) -> dict:
    base_h = pl.col("base_rank").eq(1).fill_null(False)
    arm_h = pl.col("arm_rank").eq(1).fill_null(False)
    imp, hurt = rows.filter(pl.col("delta") > 0), rows.filter(pl.col("delta") < 0)
    return {
        "queries": rows.height,
        "base": float(rows["base_rr"].mean()),
        "arm": float(rows["arm_rr"].mean()),
        **paired(rows["delta"].to_numpy(), rows["family"].to_numpy(), draws=5000),
        "rescues": imp.height,
        "rescue_rr": float(imp["delta"].sum()),
        "harms": hurt.height,
        "harm_rr": float(-hurt["delta"].sum()),
        "correct_heads": rows.filter(base_h).height,
        "correct_head_damage": rows.filter(base_h & ~arm_h).height,
        "new_correct_heads": rows.filter(~base_h & arm_h).height,
    }


def score_top_k_finalists(
    data: Path,
    panels_to_run: tuple[str, ...],
    scorer: SpecDuelScorer,
    weights: slotfill.Weights,
    top_k: int,
    work_dir: Path,
    workers: int,
) -> dict[str, pl.DataFrame]:
    """Score the top-K served_formula finalists (BOTH members + hypotheses) on GPU for each panel."""
    # Step 1: Collect all top-K finalist rows & distinct SMILES across requested panels.
    panel_served: dict[str, pl.DataFrame] = {}
    panel_finalists: dict[str, pl.DataFrame] = {}
    all_smiles: list[pl.Series] = []
    for name in panels_to_run:
        p = panel_inputs(data, name)
        sv = slot_rows(p, weights)
        panel_served[name] = sv
        fin = (
            sv.filter("sf_eligible")
            .sort("qid", "slot_fill", "ik14", descending=[False, True, False])
            .group_by("qid", maintain_order=True)
            .head(top_k)
            .with_columns(sf_rank=pl.int_range(1, pl.len() + 1).over("qid"))
            .select("qid", "ik14", "smiles", "member", "written", "slot_fill", "sf_rank")
        )
        panel_finalists[name] = fin
        all_smiles.append(fin["smiles"].unique())

    uniq_smiles = pl.concat(all_smiles).unique().sort()
    print(json.dumps({"event": "resolve_drawings", "unique_smiles": len(uniq_smiles), "top_k": top_k}), flush=True)
    stores, refs = resolve_drawings(data, uniq_smiles, work_dir, workers)
    sm_list = uniq_smiles.to_list()
    sm_to_idx = {s: i for i, s in enumerate(sm_list)}

    # Step 2: Score each panel on GPU using full physical scan bags.
    scored_tables: dict[str, pl.DataFrame] = {}
    raw_store, last_spec_path = None, None
    for name in panels_to_run:
        t0 = time.monotonic()
        fin = panel_finalists[name]
        q_scans, spec_path = panel_observations(data, name)
        if spec_path != last_spec_path:
            raw_store, last_spec_path = SpectrumStore(spec_path), spec_path
        fin_q = fin.join(q_scans, on="qid", how="left", validate="m:1")
        if fin_q["spectra"].null_count():
            raise ValueError(f"{name}: missing physical scan list for finalist qids")
        uniq_scans = fin_q["spectra"].explode().unique().sort().to_numpy().astype(np.int64)
        packed_sp = build_full_spectra(raw_store, uniq_scans)
        sc_to_slot = {int(s): idx for idx, s in enumerate(uniq_scans.tolist())}

        out_q, out_ik, out_cop, out_neu, out_cal, out_ll, out_gate = [], [], [], [], [], [], []
        n_bags = 0
        for (qid,), grp in fin_q.group_by(["qid"], maintain_order=True):
            iks = grp["ik14"].to_list()
            sms = grp["smiles"].to_list()
            bag_scans = grp["spectra"][0].to_list()
            scan_slots = np.array([sc_to_slot[int(s)] for s in bag_scans], dtype=np.int64)
            # Separate supported vs unsupported drawings (rare status > 1).
            sup_pos, mol_refs = [], []
            for idx_k, sm in enumerate(sms):
                ri = sm_to_idx[sm]
                si, mr = int(refs[ri, 0]), int(refs[ri, 1])
                if si >= 0:
                    sup_pos.append(idx_k)
                    mol_refs.append((si, mr))
            cop = np.zeros(len(iks), dtype=np.float64)
            neu = np.zeros(len(iks), dtype=np.float64)
            cal = np.zeros(len(iks), dtype=np.float64)
            rll = np.zeros(len(iks), dtype=np.float64)
            bg = 0.0
            if len(mol_refs) >= 1:
                res = scorer.score_bag(stores, packed_sp, mol_refs, scan_slots)
                bg = float(res.get("bag_spec_gate", 1.0))
                for j_loc, orig_k in enumerate(sup_pos):
                    cop[orig_k] = res["copeland"][j_loc]
                    neu[orig_k] = res["scores_neural"][j_loc]
                    cal[orig_k] = res["score"][j_loc]
                    rll[orig_k] = res["raw_ll"][j_loc]
                if len(sup_pos) < len(iks):
                    floor = float(res["copeland"].min()) - 1.0
                    for orig_k in range(len(iks)):
                        if orig_k not in sup_pos:
                            cop[orig_k] = floor
            out_q.extend([int(qid)] * len(iks))
            out_ik.extend(iks)
            out_cop.extend(cop.tolist())
            out_neu.extend(neu.tolist())
            out_cal.extend(cal.tolist())
            out_ll.extend(rll.tolist())
            out_gate.extend([bg] * len(iks))
            n_bags += 1

        sc_df = fin.join(
            pl.DataFrame({
                "qid": pl.Series(out_q, dtype=pl.Int64),
                "ik14": pl.Series(out_ik, dtype=pl.String),
                "copeland": pl.Series(out_cop, dtype=pl.Float64),
                "neural_resid": pl.Series(out_neu, dtype=pl.Float64),
                "cal_score": pl.Series(out_cal, dtype=pl.Float64),
                "raw_ll": pl.Series(out_ll, dtype=pl.Float64),
                "bag_spec_gate": pl.Series(out_gate, dtype=pl.Float64),
            }),
            on=KEYS, how="left", validate="1:1",
        )
        scored_tables[name] = sc_df
        print(json.dumps({"event": "scored_v7fix", "panel": name, "bags": n_bags,
                          "rows": len(sc_df), "wall_s": round(time.monotonic() - t0, 2)}), flush=True)
    return scored_tables, panel_served


@dataclass
class PanelReplayCache:
    panel: Panel
    owners: pl.DataFrame
    frozen: Path
    stock: pl.DataFrame
    pinned: pl.Series
    top_tail: pl.DataFrame | None
    fallback: pl.DataFrame | None
    base_iss: pl.DataFrame


def prepare_replay_cache(
    data: Path, name: str, served: pl.DataFrame, registry: pl.DataFrame, worker: Path, workers: int, work_dir: Path
) -> PanelReplayCache:
    """Compute baseline issuance ONCE per panel and verify literal parity with archived v7-fix."""
    panel = panel_inputs(data, name)
    owners = truth_owners(data, name, panel, registry)
    frozen = data / COMPOSITION / "frozen"
    bound(frozen / "src-writer/casmi/absent/slotfill.py", SLOT_SHA)
    bound(frozen / "src/casmi/submit.py", SUBMIT_SHA)
    stock = archived_literals(panel.issued, name in LANES)
    pinned = served.filter("library_head")["qid"]

    base_ans = served.select(*KEYS, "smiles", score="slot_fill")
    top_tail = None
    if panel.answers is not None:
        src = pl.scan_parquet(panel.answers).with_columns(pl.col("qid").cast(pl.Int64))
        ranked = pl.struct("ik14", "smiles", "score").top_k_by(["score", "ik14"], k=100, reverse=[False, True])
        top_tail = (src.group_by("qid").agg(row=ranked).explode("row", empty_as_null=False).unnest("row")
                    .join(base_ans.lazy().select(KEYS), on=KEYS, how="anti").collect(engine="streaming"))
        base_ans = pl.concat([base_ans, top_tail])

    fallback = None
    if name in LANES:
        fallback = (pl.read_parquet(panel.issued).filter(origin="fallback").sort("qid", "pos")
                    .with_columns(pl.col("qid").cast(pl.Int64))
                    .group_by("qid", maintain_order=True).agg("smiles"))

    with TemporaryDirectory(prefix=f".base-{name}-", dir=work_dir) as tmp:
        td = Path(tmp)
        base_ans.write_parquet(td / "base.parquet")
        base_iss = _invoke_frozen_top(frozen, worker, td / "base.parquet", td / "base-out.parquet", workers)
        if fallback is not None:
            base_iss = pl.concat([base_iss, fallback]).sort("qid")
        if not base_iss.equals(stock):
            raise ValueError(f"{name}: frozen CPU replay failed literal baseline parity")

    return PanelReplayCache(panel, owners, frozen, stock, pinned, top_tail, fallback, base_iss)


def replay_with_alpha(
    cache: PanelReplayCache,
    name: str,
    served: pl.DataFrame,
    scores_df: pl.DataFrame,
    alpha: float,
    top_k: int,
    worker: Path,
    workers: int,
    work_dir: Path,
    sig_col: str = "neural_resid",
    pure_replace: bool = False,
) -> pl.DataFrame:
    """Refill top-K served_formula positions (BOTH members AND hypotheses) via frozen CPU issuer."""
    sub = scores_df.filter(pl.col("sf_rank") <= top_k)
    scale_k = sig_col in ("copeland", "neural_resid")
    sub = sub.with_columns(
        k_q=pl.len().over("qid").cast(pl.Float64),
    ).with_columns(
        sd_val=pl.col(sig_col) * ((pl.col("k_q") - 1.0) / pl.col("k_q").clip(lower_bound=1.0)) if scale_k else pl.col(sig_col),
    )
    if pure_replace:
        sub = sub.with_columns(comb_score=pl.col("sd_val")).select(*KEYS, "comb_score")
    else:
        sub = sub.with_columns(
            sd_centered=pl.col("sd_val") - pl.col("sd_val").mean().over("qid"),
        ).with_columns(
            comb_score=pl.col("slot_fill") + alpha * pl.col("sd_centered"),
        ).select(*KEYS, "comb_score")

    joined = served.select(*KEYS, "smiles", "slot_fill").join(sub, on=KEYS, how="left", maintain_order="left", validate="1:1")
    mask = joined["comb_score"].is_not_null().to_numpy()
    fixed = joined["slot_fill"].to_numpy()
    evidence = joined["comb_score"].fill_null(-1e18).to_numpy()
    trial = slotfill.refill(joined["qid"].to_numpy(), fixed, mask, evidence)

    arm_ans = joined.select(*KEYS, "smiles").with_columns(score=pl.Series(trial))
    if cache.top_tail is not None:
        arm_ans = pl.concat([arm_ans, cache.top_tail])

    with TemporaryDirectory(prefix=f".replay-{name}-", dir=work_dir) as tmp:
        td = Path(tmp)
        arm_ans.write_parquet(td / "arm.parquet")
        arm_iss = _invoke_frozen_top(cache.frozen, worker, td / "arm.parquet", td / "arm-out.parquet", workers)
        if cache.fallback is not None:
            arm_iss = pl.concat([arm_iss, cache.fallback]).sort("qid")
        if len(cache.pinned):
            b_h = cache.base_iss.filter(pl.col("qid").is_in(cache.pinned.implode())).select("qid", pl.col("smiles").list.first())
            a_h = arm_iss.filter(pl.col("qid").is_in(cache.pinned.implode())).select("qid", pl.col("smiles").list.first())
            if not b_h.equals(a_h):
                raise ValueError(f"{name}: pinned library head moved!")
        res = issuance_ranks(cache.owners, cache.base_iss, arm_iss, workers)
        if "archive_rr" in res.columns and not np.allclose(res["base_rr"].to_numpy(), res["archive_rr"].to_numpy(), atol=1e-12):
            raise ValueError(f"{name}: baseline RR disagrees with archived v7-fix RR")
        return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--forward", default=DEFAULT_FORWARD, type=Path)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--drawings-dir", type=Path, help="Reusable directory for pre-packed finalist drawings")
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--panel", action="append", choices=PANELS)
    parser.add_argument("--prepare-drawings-only", action="store_true", help="CPU stage only: pre-pack all finalist drawings")
    parser.add_argument("--scores-only", action="store_true", help="GPU stage only: write <panel>-finalist-scores.parquet")
    parser.add_argument("--replay-only", action="store_true", help="CPU stage only: replay saved finalist scores through frozen issuer")
    args = parser.parse_args()

    cpu_only = args.replay_only or args.prepare_drawings_only
    if not cpu_only and (not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_available()):
        raise RuntimeError("eval_v7fix GPU scoring requires mlq and gpuscope")
    if not args.prepare_drawings_only and args.checkpoint is None:
        parser.error("--checkpoint is required unless --prepare-drawings-only is set")
    data = check_unsealed(args.data).resolve()
    out = check_unsealed(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    draw_dir = check_unsealed(args.drawings_dir).resolve() if args.drawings_dir else (out / "drawings")
    panels_to_run = tuple(args.panel) if args.panel else PANELS
    workers = max(1, min(4, grant()))

    weights = slotfill.Weights.load(bound(data / WEIGHT_FILE, WEIGHTS_SHA))
    worker = bound(data.parent / ".worktrees/kaggle-v8/scripts/kaggle/v8_writer_cpu_frozen.py", WORKER_SHA).resolve()
    registry = panel_owners(data)

    with usage.Scope() as scope:
        if args.prepare_drawings_only:
            all_sm = []
            for name in panels_to_run:
                sv = slot_rows(panel_inputs(data, name), weights)
                fin = (sv.filter("sf_eligible").sort("qid", "slot_fill", "ik14", descending=[False, True, False])
                       .group_by("qid", maintain_order=True).head(args.top_k))
                all_sm.append(fin["smiles"].unique())
            uniq_smiles = pl.concat(all_sm).unique().sort()
            print(json.dumps({"event": "prepare_drawings", "unique_smiles": len(uniq_smiles), "draw_dir": str(draw_dir)}), flush=True)
            resolve_drawings(data, uniq_smiles, draw_dir, workers)
            if "h1" in panels_to_run:
                prepare_replay_cache(data, "h1", slot_rows(panel_inputs(data, "h1"), weights), registry, worker, workers, out)
                print(json.dumps({"event": "h1_baseline_parity_ok"}), flush=True)
            print(json.dumps({"event": "prepare_drawings_done", "usage": scope.report()}), flush=True)
            return

        peak_vram = 0.0
        if args.replay_only:
            scored_tables = {name: pl.read_parquet(out / f"{name}-finalist-scores.parquet") for name in panels_to_run}
            panel_served = {name: slot_rows(panel_inputs(data, name), weights) for name in panels_to_run}
        else:
            device = torch.device("cuda")
            model = load_specduel(args.checkpoint, args.forward, device)
            scorer = SpecDuelScorer(model, device)
            scored_tables, panel_served = score_top_k_finalists(
                data, panels_to_run, scorer, weights, args.top_k, draw_dir, workers
            )
            for name, df in scored_tables.items():
                df.write_parquet(out / f"{name}-finalist-scores.parquet")
            peak_vram = torch.cuda.max_memory_reserved() / 2**30
            if args.scores_only:
                receipt.write(out / "scores_receipt.json", {
                    "format": "casmi-specduel-v7fix-scores-v1",
                    "checkpoint": receipt.file_digest(check_unsealed(args.checkpoint)),
                    "forward": receipt.file_digest(check_unsealed(args.forward)),
                    "panels": list(panels_to_run),
                    "top_k": args.top_k,
                    "peak_vram_gib": peak_vram,
                    "usage": scope.report(),
                })
                return

        replay_caches = {
            name: prepare_replay_cache(data, name, panel_served[name], registry, worker, workers, out)
            for name in panels_to_run
        }

        alpha_grids = {
            "neural_resid": (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0, 1.5, 2.0),
            "copeland": (0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75),
            "raw_ll": (0.0, 0.02, 0.05, 0.10, 0.20, 0.35),
        }
        k_evals = (16, args.top_k) if args.top_k != 16 else (16,)
        results_all = {}

        for K_cur in k_evals:
            k_res = {}
            w1_lanes = [n for n in LANES if n in panels_to_run]

            # Pure standalone SpecDuel reordering (replaces slot_fill order inside top-K).
            if w1_lanes:
                w1_pure = pl.concat([
                    replay_with_alpha(replay_caches[ln], ln, panel_served[ln], scored_tables[ln], 1.0, K_cur, worker, workers, out, sig_col="copeland", pure_replace=True)
                    for ln in w1_lanes
                ])
                k_res["w1_pure_specduel"] = summarize_rows(w1_pure)
            for pname in ("h1", "np500"):
                if pname in panels_to_run:
                    r_pure = replay_with_alpha(replay_caches[pname], pname, panel_served[pname], scored_tables[pname], 1.0, K_cur, worker, workers, out, sig_col="copeland", pure_replace=True)
                    k_res[f"{pname}_pure_specduel"] = summarize_rows(r_pure)

            # Continuous incumbent anchoring per signal mode.
            for sig_col, grid in alpha_grids.items():
                sig_res = {}
                if w1_lanes:
                    lane_tables: dict[float, dict[str, pl.DataFrame]] = {}
                    for a in grid:
                        lane_tables[a] = {
                            ln: replay_with_alpha(replay_caches[ln], ln, panel_served[ln], scored_tables[ln], a, K_cur, worker, workers, out, sig_col=sig_col)
                            for ln in w1_lanes
                        }
                    oof_rows, oof_alphas = [], {}
                    for ln in w1_lanes:
                        best_a = max(
                            grid,
                            key=lambda a: float(pl.concat([lane_tables[a][o] for o in w1_lanes if o != ln])["arm_rr"].mean()),
                        )
                        oof_alphas[ln] = best_a
                        oof_rows.append(lane_tables[best_a][ln])
                    w1_oof = pl.concat(oof_rows)
                    w1_global_a = max(grid, key=lambda a: float(pl.concat(list(lane_tables[a].values()))["arm_rr"].mean()))
                    sig_res["w1_oof"] = summarize_rows(w1_oof) | {"oof_alphas": oof_alphas}
                    sig_res["w1_global_alpha"] = w1_global_a
                    sig_res["w1_grid"] = {
                        str(a): round(float(pl.concat(list(lane_tables[a].values()))["arm_rr"].mean()), 6)
                        for a in grid
                    }
                    print(json.dumps({"K": K_cur, "sig": sig_col, "w1_oof": sig_res["w1_oof"], "global_alpha": w1_global_a}), flush=True)
                else:
                    w1_global_a = 0.5 if sig_col == "neural_resid" else 0.1

                for pname in ("h1", "np500"):
                    if pname not in panels_to_run:
                        continue
                    r_zs = replay_with_alpha(replay_caches[pname], pname, panel_served[pname], scored_tables[pname], w1_global_a, K_cur, worker, workers, out, sig_col=sig_col)
                    sig_res[f"{pname}_zeroshot"] = summarize_rows(r_zs) | {"alpha": w1_global_a}
                    if sig_col in ("neural_resid", "copeland"):
                        r_zs.write_parquet(out / f"{pname}-K{K_cur}-{sig_col}-zeroshot-rr.parquet")
                    print(json.dumps({"K": K_cur, "sig": sig_col, "panel": pname, "zeroshot": sig_res[f"{pname}_zeroshot"]}), flush=True)
                k_res[sig_col] = sig_res

            results_all[f"K{K_cur}"] = k_res

        receipt.write(out / "report.json", {
            "format": "casmi-specduel-v7fix-eval-v1",
            "checkpoint": receipt.file_digest(check_unsealed(args.checkpoint)),
            "forward": receipt.file_digest(check_unsealed(args.forward)),
            "panels": list(panels_to_run),
            "results": results_all,
            "peak_vram_gib": peak_vram,
            "usage": scope.report(),
        })


if __name__ == "__main__":
    main()
