"""Stage exact, label-free clean-z parent slots beside the shared lossless spectra."""
from __future__ import annotations

import argparse
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback import project_peaks
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.aligned.writer import ABSENT
from casmi.denovo.tokens import Vocab
from casmi.inverse.annotate import formula_counts
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_inputs import load_seed_pools
from scripts.editsearch.c3_feedback_context import _measured_shard
from scripts.editsearch.c3_inputs import paths
from scripts.editsearch.c3_mixed_pack import (
    ANALOG_ARMS,
    MEASURED,
    SLOT_FIELDS,
    WIDTH,
    assemble_slots,
    catalogue_slots,
    copy_guard,
)
from scripts.editsearch.c3_parent_pmi_inputs import read_ranks
from scripts.editsearch.c3_preference_pack import c3_key_scan_inputs, read_admission
from scripts.editsearch.c3_shift_inputs import read_shift_inputs

FORMAT = "c3-mixed-held-pack-v2"


def pmi_slots(data, c3, selected, blocked):
    """Resolve the guarded report's physical DB-PMI ordinal, excluding injected rows by physical domain."""
    from casmi.e2s.isomers import IsomerStore

    p = paths(data)
    source = c3 / "db.json"
    parent = read_json(c3 / "manifest.json")
    signed = read_json(require_digest(source, parent["inputs"][str(source.resolve())]))
    inputs = signed["inputs"]
    sources = (p.held_bucket, p.writer / "clean_z.parquet", p.isomers / "meta.json", p.writer / "summary.json")
    for path in sources:
        require_digest(path, inputs[str(path.resolve())])
    bucket, score, metadata, lineage = sources
    requested = selected.filter((pl.col("source") == "db") & (pl.col("rank") <= WIDTH)).select(
        pl.col("qid").cast(pl.UInt32), "smiles", "formula", metric_key="mkey", slot=pl.col("rank") - 1, score="score")
    raw = (pl.scan_parquet(bucket).filter(pl.col("bucket") & (pl.col("row") >= 0)).select("qid", "ik14", "row")
           .join(pl.scan_parquet(score).select("qid", "ik14", score=pl.col("writer_pmi").cast(pl.Float64)),
                 on=["qid", "ik14"], validate="1:1")
           .join(requested.lazy(), on=["qid", "score"], validate="m:m").collect())
    store = IsomerStore.open(p.isomers, unmasked=True)
    indexes = raw["row"].to_numpy()
    if not np.array_equal(store.ik14[indexes].astype(str), raw["ik14"].to_numpy()):
        raise ValueError("archived DB-PMI ordinals address another catalogue release")
    physical = (raw.filter(pl.Series(np.asarray(store.smiles(indexes)) == raw["smiles"].to_numpy()))
                .sort("qid", "slot", "row").unique(["qid", "slot"], keep="first", maintain_order=True))
    if len(physical) != len(requested) or not np.array_equal(
        store.group_formula[store.group_of(physical["row"].to_numpy())], formula_counts(physical["formula"].to_list())
    ):
        raise ValueError("a signed DB-PMI rank has no exact physical drawing and formula")
    return physical.filter(~pl.col("metric_key").is_in(blocked.implode())).select(
        pl.col("qid").cast(pl.Int64), "slot", "metric_key", "formula", "smiles", isomer_row="row"), {
            "db": receipt.file_digest(source), "bucket": receipt.file_digest(bucket),
            "score": receipt.file_digest(score), "catalogue": receipt.file_digest(metadata),
            "writer_eval": receipt.file_digest(lineage),
        }


def stage(data: Path, c3: Path, iso: Path, context: Path, out: Path, policy: str,
          rank_archive: Path | None = None) -> None:
    if (policy == "clean-pmi") != (rank_archive is not None):
        raise ValueError("clean PMI context needs the admitted rank archive")
    c3, data = c3.resolve(), data.resolve()
    base_stamp = context / "context.json"
    base = read_json(base_stamp)
    evidence_path = require_digest(context / "context.npz", base["config"]["output"])
    vocab = Vocab(tuple(base["config"]["vocab"]))
    if base["inputs"]["c3"] != receipt.file_digest(c3 / "manifest.json"):
        raise ValueError("lossless held evidence addresses another C3 panel")
    with usage.Scope() as scope:
        incoming = read_shift_inputs(data, c3, iso)
        pools = load_seed_pools(c3)
        q = pools.queries.filter(panel="clean_z").sort("qid").with_row_index("pack_mol")
        panel = c3 / "panels.json"
        _, _, veto, _, _, _, guard = read_admission(data, panel, c3_key_scan_inputs(panel))
        roots, held_roots, copies = copy_guard(data, panel)
        eligible = ~np.isin(roots, held_roots, kind="table")
        with np.load(evidence_path, allow_pickle=False) as stored:
            ev = {name: stored[name] for name in ("qids", "formula", "spectra", "p_slot", "p_mz", "p_w")}
        if (not np.array_equal(q["qid"], ev["qids"]) or not np.array_equal(formula_counts(q["formula"].to_list()), ev["formula"])
                or any(not np.isin(used[used >= 0], rows).all() for used, rows in zip(ev["spectra"], q["spectra"], strict=True))):
            raise ValueError("lossless evidence differs in query, formula or physical scans")
        token_cap, n, peaks = base["config"]["token_capacity"], len(q), ev["p_mz"].shape[1]
        peak_scans = np.take_along_axis(ev["spectra"], np.minimum(ev["p_slot"], ev["spectra"].shape[1] - 1), axis=1)
        peak_scans[ev["p_slot"] == ABSENT] = -1
        peak = np.zeros((n, peaks, WIDTH, 4), np.float32)
        pos = dict(q.select("qid", "pack_mol").iter_rows())
        allowed = {(d.qid, d.rank, d.ref_row, d.metric_key) for donors in incoming.donors.values() for d in donors}
        meta_path = data / "library/spectra_store/meta.parquet"
        owners = pl.read_parquet(meta_path, columns=["mol_id"])["mol_id"].to_numpy()
        source = iso / "clean-z-stage/clean-z.json"
        shards = read_json(source)["outputs"]["shards"]
        measured = []
        for name, digest in sorted(shards.items()):
            rows, keys, mz, values, _, _, _ = _measured_shard(
                iso, name, digest, q, owners, pools, base["inputs"]["queries"],
                base["inputs"]["library_meta"], base["config"]["query_store"])
            if any(row not in allowed for row in rows.select("bag_id", "rank", "lib_row", "metric_key").iter_rows()):
                raise ValueError("projected measured donors differ from the verified reference ledger")
            safe = pl.Series(eligible[rows["lib_row"].to_numpy()])
            for (qid,), donors in rows.filter(safe & ~pl.col("metric_key").is_in(veto.implode())).group_by("bag_id"):
                i = pos[qid]
                a, b = np.searchsorted(keys[:, 0], [qid, qid + 1])
                align = project_peaks(peak_scans[i], ev["p_mz"][i], keys[a:b, 1], mz[a:b], values[a:b])
                for row in donors.select("rank", "metric_key", "smiles", "formula", "lib_row", "query_row").iter_rows(named=True):
                    rank = row.pop("rank")
                    peak[i, :, rank] = align[:, rank]
                    measured.append(dict(qid=qid, slot=rank, **row))
        spec = pl.DataFrame(measured)
        if policy == "pmi":
            db, db_binding = pmi_slots(data, c3, pools.seeds.filter(panel="clean_z"), veto)
        else:
            ranks, pmi = (read_ranks(rank_archive, c3 / "manifest.json", "clean_z", q)
                          if rank_archive is not None else (None, None))
            db, _, db_binding = catalogue_slots(data, guard["joint_guard"], q.with_columns(metric_key=pl.lit("")),
                                                  veto, vocab, token_cap, 1, ranks=ranks)
            if pmi is not None:
                db_binding["pmi"] = pmi
        rows = pl.concat([spec.with_columns(archive=pl.lit("spectral")), db.with_columns(archive=pl.lit(policy))],
                         how="diagonal_relaxed").drop("parent", "pack_mol", strict=False)

        @cache
        def encode(s):
            return vocab.encode(s)

        options = [(row, encode(row["smiles"])) for row in rows.iter_rows(named=True)]
        tokens, ledger = [], []
        for row, ids in options:
            if ids is None or len(ids) > token_cap:
                continue
            i = pos[row["qid"]]
            padded = np.full(token_cap, vocab.pad, np.uint8)
            padded[:len(ids)] = ids
            ledger.append(dict(**row, pack_mol=i, parent=len(tokens)))
            tokens.append(padded)
        if not tokens:
            raise ValueError("no spellable guarded parent slots exist on the held panel")
        rows = pl.DataFrame(ledger, schema_overrides={"pack_mol": pl.UInt32, "slot": pl.UInt8, "parent": pl.Int32,
                                                     "lib_row": pl.Int64, "query_row": pl.Int64, "isomer_row": pl.Int64})
        slot, kind = assemble_slots(n, rows.filter(archive="spectral").select(*SLOT_FIELDS),
                                   rows.filter(archive=policy).select(*SLOT_FIELDS))
        arrays = dict(slots=slot, slot_kind=kind, tokens=np.stack(tokens),
                      parent_formula=formula_counts(rows["formula"].to_list()), peak=peak)
        count = {pool: {arm: int((kind[q["pool"].to_numpy() == pool, i] > 0).any(-1).sum())
                        for i, arm in enumerate(ANALOG_ARMS)} for pool in ("z_np", "z_other")}
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        np.savez(dest / "parents.npz", **arrays)
        rows.write_parquet(dest / "slots.parquet")
        meta = receipt.receipt({"base": base_stamp, "evidence": evidence_path, "c3": c3 / "manifest.json", "iso": source},
                               {"format": FORMAT, "db_source": policy, "db_proof": db_binding, "guard": guard,
                                "physical_measured": incoming.binding, "copy_closure": copies, "arms": ANALOG_ARMS, "coverage": count,
                                "scope": scope.report()})
        meta["outputs"] = {p.name: receipt.file_digest(p) for p in dest.iterdir()}
        receipt.write(dest / "meta.json", meta)
    print(count, flush=True)


def open_context(root: Path, context: Path, arm: str, *, allow_historical: bool = False) -> dict[str, np.ndarray]:
    """Open the admitted catalogue control, or explicitly opt into an archival PMI diagnostic."""
    meta = read_json(root / "meta.json")
    if meta["config"]["format"] != FORMAT or arm not in ANALOG_ARMS:
        raise ValueError("unknown mixed held context or arm")
    policy = meta["config"]["db_source"]
    if policy not in ("pmi", "catalogue-order", "clean-pmi"):
        raise ValueError("unknown held DB parent policy")
    if policy == "pmi" and arm != "measured" and not allow_historical:
        raise ValueError("archived PMI uses an exposed retriever and requires explicit diagnostic admission")
    base = read_json(require_digest(context / "context.json", meta["inputs"]["base"]))
    evidence = require_digest(context / "context.npz", meta["inputs"]["evidence"])
    parent_path = require_digest(root / "parents.npz", meta["outputs"]["parents.npz"])
    i = ANALOG_ARMS.index(arm)
    with np.load(parent_path, allow_pickle=False) as packed, np.load(evidence, allow_pickle=False) as source:
        live = {name: source[name] for name in source.files if name not in
                ("c_tok", "c_formula", "c_feat", "p_analog", "lib_rows")}
        if live["source"].any():
            raise ValueError("held writer prompts must contain measured query evidence only")
        slot, kind = packed["slots"][:, i], packed["slot_kind"][:, i]
        safe = slot.clip(min=0)
        pad = Vocab(tuple(base["config"]["vocab"])).pad
        live["c_tok"] = np.where((kind != 0)[..., None], packed["tokens"][safe], pad)
        live["c_formula"] = np.where((kind != 0)[..., None], packed["parent_formula"][safe], 0)
        live["p_analog"] = packed["peak"] * (kind == MEASURED)[:, None, :, None]
        live["c_feat"] = np.zeros((*slot.shape, 4), np.float32)
        present = live["p_analog"][..., (0, 2)] > 0
        live["c_feat"][..., 2:] = ((live["p_w"][:, :, None, None] * present).sum(1)
                                   / np.maximum(live["p_w"].sum(1)[:, None, None], 1e-6))
    rows = pl.read_parquet(require_digest(root / "slots.parquet", meta["outputs"]["slots.parquet"]))
    reference = rows["lib_row"].fill_null(-1).to_numpy()
    live["lib_rows"] = np.where(kind == MEASURED, reference[safe], -1)
    return live


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "c3", "iso", "context", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--db-source", choices=("pmi", "catalogue-order", "clean-pmi"), required=True)
    ap.add_argument("--rank-archive", type=Path)
    a = ap.parse_args()
    stage(a.data, a.c3, a.iso, a.context, a.out, a.db_source, a.rank_archive)


if __name__ == "__main__":
    main()
