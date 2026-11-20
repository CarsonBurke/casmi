"""Seal the complete blind edit insertion panel and its exact F0 requests."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import polars as pl

from casmi.usage import Scope, process
from scripts.denovo.edit_miss_benchmark import FROZEN, bind_sources
from scripts.denovo.judge_search import EditProposer, file_hash
from scripts.denovo.writer_benchmark import ORDER, intervals, metrics, score
from scripts.denovo.writer_yardstick import F0_SHA, KEY, F, archive, evaluate

D24 = Path("tmp/denovo_edit_miss_20261120")
SPECTRA = Path("tmp/toys_20261119/astra/challenge_f0_placement/scoring/spectra")
PHYSICAL = ["sid", "spectrum_row"]
PREFIX = 16
DRAWINGS = 24


def prefix(candidates):
    return candidates.sort("qid", "proposal_order").group_by("qid", maintain_order=True).head(PREFIX)


def propose(data, out, workers):
    d24 = data / D24
    reference = json.loads((d24 / "result.json").read_text())
    if file_hash(d24 / "edits.parquet") != reference["outputs"]["edits.parquet"]:
        raise ValueError("The D24 emitted structures changed")
    old_edits = pl.read_parquet(d24 / "edits.parquet").drop("edit_rank")
    d24_queries = pl.read_parquet(d24 / "queries.parquet", columns=["qid"])
    frozen = data / FROZEN
    yardstick = json.loads((frozen / "release512.json").read_text())
    if file_hash(frozen / "bags.parquet") != yardstick["outputs"]["bags.parquet"]:
        raise ValueError("The blind acquisition cut changed")
    queries = pl.read_parquet(frozen / "bags.parquet").rename({"w1_formula": "formula"})
    untouched = queries.join(d24_queries, on="qid", how="anti")
    # D24 performed the exact-key deletion for its entire targeted cell.
    # The other bags retain the historical native input view used by .510.
    no_deletion = queries.head(0).select("qid", metric_key=pl.lit(None, pl.String))
    parents, blocked, _, _ = bind_sources(data, untouched, no_deletion, verify_donors=False)
    parents.write_parquet(out / "control_parents.parquet")
    queries.write_parquet(out / "queries.parquet")
    fresh, timings = EditProposer(data, out, parents, "seed_graphs").expand(
        parents, blocked, 1, width=PREFIX, drawings=DRAWINGS, exchanges=256, key_workers=workers,
    )
    eligible = pl.concat([
        fresh, prefix(old_edits.filter((pl.col("depth") == 1) & (pl.col("proposal_order") < DRAWINGS))),
    ])
    scored = pl.concat([fresh, old_edits]).sort("qid", "depth", "proposal_order").join(
        eligible.select(KEY).with_columns(eligible=pl.lit(True)), on=KEY, how="left", validate="1:1",
    ).with_columns(pl.col("eligible").fill_null(False))
    if scored.select(KEY).n_unique() != len(scored):
        raise ValueError("Expected one edit drawing per competition key")
    scored.write_parquet(out / "edits.parquet")
    return {"queries": len(queries), "already_bound_queries": len(d24_queries), "accepted_prefix": len(eligible),
            "new_queries": fresh["qid"].n_unique(), "fresh_edits": len(fresh), "total": len(scored),
            "search": timings, "files": {n: file_hash(out / n) for n in
                                        ("edits.parquet", "queries.parquet", "control_parents.parquet")}}


def prefix_coverage(data, edits):
    """Evaluator read of the sealed eligible set, with no feedback to the score request."""
    q = pl.read_parquet(data / D24 / "readout.parquet", columns=["qid", "key", "pool", "headline", "judge_weight"])
    eligible = edits.filter("eligible").select(KEY)
    hits = q.join(eligible, left_on=["qid", "key"], right_on=KEY, how="semi")
    return {
        name: {
            "hits": len(cell), "native_weight": cell["judge_weight"].sum(),
            "source_hits": cell.group_by("pool").len().to_dicts(),
        }
        for name, cell in (("all138", hits), ("far96", hits.filter("headline")))
    }


def instance_key(rows, spectra):
    return (np.asarray(rows, np.int64) << 32) | np.asarray(spectra, np.int64)


def validate_acquisitions(directory, signatures, physical_ids):
    from casmi.e2s.kpack import PackedSpectra

    pack = PackedSpectra.load(directory)
    wanted = set(map(int, physical_ids))
    published = dict(signatures.select("spectrum_row", "read_input_sha256").iter_rows())
    if not wanted.issubset(published):
        raise ValueError("F score requests outside the frozen native acquisition pack")
    for row in sorted(wanted):
        h = sha256()
        a, b = pack.off[row:row + 2]
        h.update(np.asarray([b - a, pack.lib_id[row], pack.domain_id[row], pack.adduct_id[row],
                             pack.charge[row], pack.carrier_h[row]], dtype="<i8").tobytes())
        h.update(np.asarray([pack.precursor_mz[row], pack.carrier_mass[row]], dtype="<f8").tobytes())
        h.update(np.asarray(pack.ce[row], dtype="<f4").tobytes())
        for values, dtype in ((pack.mz, "<f8"), (pack.w, "<f4"), (pack.feat, "<f4")):
            h.update(np.asarray(values[a:b], dtype=dtype).tobytes())
        if h.digest() != published[row]:
            raise ValueError(f"The packed F0 acquisition changed at physical row {row}")


def issued_anchors(data, asked):
    """Exact graph SID and spelling of the row that actually issued each .510 key."""
    identity = [*KEY, "ik14", "source"]
    return (
        pl.scan_parquet(data / ORDER).filter(pl.col("old_rank") <= 25).join(
            asked.lazy(), on="qid", how="semi",
        ).join(
            pl.scan_parquet(data / "eval_lists/v1/rows.parquet").select(
                *identity, sid="issued_sid", smiles="issued_smiles",
            ), on=identity, how="left", validate="1:1",
        ).select(*KEY, "sid", "smiles", "old_rank").collect()
    )


def plan_f(data, out, workers):
    from casmi.molstore import mol_cache
    from casmi.one import fread
    from casmi.structure.graph import graph_cache

    proposal = json.loads((out / "propose.json").read_text())
    policy = json.loads((out / "policy.json").read_text())
    if file_hash(data / ORDER) != policy["old_order_sha256"]:
        raise ValueError("The frozen .510 order changed")
    if any(file_hash(out / f) != sha for f, sha in proposal["files"].items()):
        raise ValueError("The emitted input roster changed")
    edits = pl.read_parquet(out / "edits.parquet", columns=[*KEY, "drawing", "smiles", "eligible"])
    coverage = prefix_coverage(data, edits)
    anchors = issued_anchors(data, edits.filter("eligible").select("qid").unique())
    edits = edits.drop("eligible")
    queries = pl.read_parquet(out / "queries.parquet")
    graph = graph_cache()
    f = json.loads((data / F / "binding.json").read_text())
    if (f["checkpoint_sha256"] != F0_SHA or f["graph_store"] != graph.root.name
            or f["graph_store_generation"] != graph.generation()
            or f["files"]["view_ll.parquet"]["sha256"] != file_hash(data / F / "view_ll.parquet")):
        raise ValueError("The existing F0 cache does not bind the required graph rows")
    drawings = edits.select("drawing", "smiles").unique().sort("smiles")
    before = len(graph)
    sid = graph.rows(drawings["smiles"], workers=workers)
    cols = graph.columns()
    drawings = drawings.with_columns(sid=pl.Series(sid, dtype=pl.UInt32))
    anchors = anchors.with_columns(
        drawing=pl.col("smiles").map_elements(lambda smiles: sha256(smiles.encode()).hexdigest(), return_dtype=pl.String),
        sid=pl.when(pl.col("sid") >= 0).then("sid").cast(pl.UInt32),
    )
    physical_drawings = pl.concat([
        drawings.select("sid", "smiles"), anchors.select("sid", "smiles").drop_nulls(),
    ]).unique()
    if physical_drawings["sid"].n_unique() != len(physical_drawings):
        raise ValueError("One exact graph SID points to multiple issuing spellings")
    physical_drawings = physical_drawings.with_columns(
        supported=pl.Series(fread.graph_supported(cols, physical_drawings["sid"].to_numpy())),
    )
    edit_pairs = edits.drop("smiles").join(
        drawings.select("drawing", "sid"), on="drawing", validate="m:1",
    ).with_columns(role=pl.lit("edit"))
    incumbents = anchors.select(*KEY, "drawing", "sid").with_columns(role=pl.lit("incumbent"))
    pairs = pl.concat([edit_pairs, incumbents]).join(
        physical_drawings.select("sid", "supported"), on="sid", how="left", validate="m:1",
    ).with_columns(pl.col("supported").fill_null(False)).join(
        queries.select("qid", spec_id="spectra"), on="qid", validate="m:1",
    )
    views = pairs.filter("supported").select("sid", "spec_id").explode(
        "spec_id", empty_as_null=False,
    ).rename({"spec_id": "spectrum_row"}).cast({"spectrum_row": pl.UInt32}).unique().sort(PHYSICAL)
    archived = pl.scan_parquet(data / F / "view_ll.parquet").select(
        *PHYSICAL, "f0_ll",
    ).filter(pl.col("f0_ll").is_finite()).join(
        views.lazy(), on=PHYSICAL, how="semi",
    ).collect(engine="streaming")
    ordered = views.join(archived, on=PHYSICAL, how="left", maintain_order="left", validate="1:1")
    keys = instance_key(ordered["sid"], ordered["spectrum_row"])
    old = ordered["f0_ll"].to_numpy()
    reused = np.flatnonzero(np.isfinite(old))
    ctrl = reused[np.linspace(0, len(reused) - 1, min(64, len(reused)), dtype=np.int64)]
    needed = ~np.isfinite(old)
    needed[ctrl] = True
    positions = np.flatnonzero(needed)
    instances = views[positions]
    fdir = out / "fread"
    fdir.mkdir(exist_ok=True)
    local_spectra = fdir / "spectra"
    if not local_spectra.exists():
        local_spectra.symlink_to((data / SPECTRA).resolve(), target_is_directory=True)
    cached_hash = f["files"]["acquisition_signatures.parquet"]["sha256"]
    if file_hash(data / F / "acquisition_signatures.parquet") != cached_hash:
        raise ValueError("Native acquisition signatures changed")
    signatures = pl.read_parquet(data / F / "acquisition_signatures.parquet")
    validate_acquisitions(local_spectra, signatures, views["spectrum_row"].unique().to_numpy())
    distinct_sid = instances["sid"].unique()
    fragments = physical_drawings.filter(pl.col("sid").is_in(distinct_sid.implode())).sort("sid")
    cache = mol_cache()
    n_fragments = len(cache)
    mrows = cache.rows(fragments["smiles"], workers=workers, chunk=256)
    np.savez(fdir / "fragment_rows.npz", sid=fragments["sid"].to_numpy(), mrow=mrows)
    np.savez(fdir / "instances.npz", row=instances["sid"].to_numpy(), spec=instances["spectrum_row"].to_numpy())
    np.savez(fdir / "assignment.npz", keys=keys, old=old, positions=positions, ctrl=ctrl)
    pairs.rename({"sid": "graph"}).write_parquet(fdir / "rows.parquet")
    anchors.select(*KEY, "drawing", "sid", "old_rank").write_parquet(fdir / "anchors.parquet")
    jobs = fread.chunks(instances["sid"].to_numpy(), cols["atom_off"])
    by_bucket = [{"atoms": sh.atoms, "chunks": sum(k == i for k, _ in jobs),
                  "views": sum(len(j) for k, j in jobs if k == i)} for i, sh in enumerate(fread.fdata.SHAPES)]
    return {"checkpoint": F0_SHA, "pairs": len(pairs), "incumbent_pairs": len(anchors),
            "edit_pairs": len(edits), "distinct_drawings": len(physical_drawings),
            "appended_graphs": len(graph) - before, "supported_pairs": pairs["supported"].sum(),
            "assigned_fragments": len(fragments), "appended_fragments": len(cache) - n_fragments,
            "frozen_prefix_coverage": coverage,
            "fragment_store": cache.root.name, "fragment_generation": cache.generation(),
            "views": len(views), "cached": len(reused), "parity_controls": len(ctrl),
            "views_to_read": len(positions), "by_bucket": by_bucket,
            "policy_sha256": file_hash(out / "policy.json"),
            "files": {n: file_hash(fdir / n) for n in ("instances.npz", "assignment.npz", "rows.parquet", "fragment_rows.npz", "anchors.parquet")},
            "source_bindings": {str(f): file_hash(data / f) for f in (F / "binding.json", ORDER)}}


def plan_refresh(data, out, workers):
    """Refresh just the reused archive views after a failed cross-runtime control."""
    from casmi.molstore import mol_cache

    first_dir = out / "fread"
    first_plan = json.loads((out / "plan_f.json").read_text())
    if file_hash(first_dir / "assignment.npz") != first_plan["files"]["assignment.npz"]:
        raise ValueError("The original archived view schedule changed")
    base = out / "refresh"
    fdir = base / "fread"
    fdir.mkdir(parents=True, exist_ok=True)
    links = {base / "policy.json": out / "policy.json", fdir / "spectra": first_dir / "spectra"}
    for path, source in links.items():
        if not path.exists():
            path.symlink_to(source.resolve(), target_is_directory=path == fdir / "spectra")
    with np.load(first_dir / "assignment.npz") as a:
        keys = a["keys"]
        pos = np.flatnonzero(np.isfinite(a["old"]))
        sid = keys[pos] >> 32
        spectra = keys[pos] & 0xFFFFFFFF
    np.savez(fdir / "instances.npz", row=sid, spec=spectra)
    np.save(fdir / "positions.npy", pos)
    needed = pl.DataFrame({"sid": np.unique(sid).astype(np.uint32)})
    high = pl.read_parquet(first_dir / "anchors.parquet", columns=["qid"]).unique()
    anchors = issued_anchors(data, high).select("sid", "smiles").drop_nulls().cast({"sid": pl.UInt32})
    edits = pl.read_parquet(out / "edits.parquet", columns=["drawing", "smiles"]).unique()
    graph = pl.read_parquet(first_dir / "rows.parquet", columns=["drawing", "graph", "role"]).filter(
        pl.col("role") == "edit",
    ).select("drawing", sid="graph").unique().join(edits, on="drawing", validate="1:1").select("sid", "smiles")
    wanted = pl.concat([anchors, graph]).unique().join(needed, on="sid", how="semi").sort("sid")
    if len(wanted) != len(needed) or wanted["sid"].n_unique() != len(wanted):
        raise ValueError("Unresolved exact drawing among reused archive views")
    cache = mol_cache()
    positions = cache.rows(wanted["smiles"], workers=workers, chunk=256)
    np.savez(fdir / "fragment_rows.npz", sid=wanted["sid"].to_numpy(), mrow=positions)
    fields = ("checkpoint", "policy_sha256", "fragment_store", "fragment_generation")
    record = {k: first_plan[k] for k in fields}
    record.update(views_to_read=len(pos), assigned_fragments=len(wanted),
                  files={n: file_hash(fdir / n) for n in ("instances.npz", "positions.npy", "fragment_rows.npz")},
                  parent_sha256=file_hash(out / "plan_f.json"))
    (base / "plan_f.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def read_f(out, run, workers):
    from casmi.molstore import mol_cache
    from casmi.one import fread

    plan = json.loads((out / "plan_f.json").read_text())
    fdir = out / "fread"
    store = mol_cache()
    if (plan["checkpoint"] != file_hash(run / "last.pt") or plan["policy_sha256"] != file_hash(out / "policy.json")
            or store.root.name != plan["fragment_store"] or store.generation() != plan["fragment_generation"]
            or any(file_hash(fdir / n) != h for n, h in plan["files"].items())):
        raise ValueError("The signed F0 runtime inputs changed")
    fread.read(run, fdir, shard=0, shards=1, workers=workers)
    return {"plan_sha256": file_hash(out / "plan_f.json"), "reader_sha256": file_hash(Path(fread.__file__)),
            "read_0_sha256": file_hash(fdir / "read_0.json"), "ll_0_sha256": file_hash(fdir / "ll_0.npz")}


def gather_f(out, use_refresh=False):
    from casmi.one.fread import row_scores

    plan = json.loads((out / "plan_f.json").read_text())
    fdir = out / "fread"
    raw = json.loads((fdir / "read_0.json").read_text())
    bound = json.loads((out / "read_f.json").read_text())
    files = {"plan": out / "plan_f.json", "read_0": fdir / "read_0.json", "ll_0": fdir / "ll_0.npz"}
    if any(file_hash(p) != bound[f"{tag}_sha256"] for tag, p in files.items()):
        raise ValueError("The F0 read receipt or output changed")
    if (raw["step"] != 4737 or raw["instances"] != plan["views_to_read"]
            or any(file_hash(fdir / n) != d for n, d in plan["files"].items())):
        raise ValueError("The F0 reader does not bind the signed physical instances")
    refresh = out / "refresh"
    with np.load(fdir / "assignment.npz") as a, np.load(fdir / "ll_0.npz") as r:
        if not r["mine"].all():
            raise ValueError("Some requested graph/acquisition pairs were not attempted")
        keys, ll = a["keys"], a["old"].astype(np.float64)
        p = a["positions"]
        ctrl = np.isin(p, a["ctrl"])
        diff = np.abs(ll[p[ctrl]] - r["ll"][ctrl])
        if len(diff) != plan["parity_controls"]:
            raise ValueError("The controls differ from the signed physical view request")
        ll[p[~ctrl]] = r["ll"][~ctrl]
        if use_refresh:
            refresh_plan = json.loads((refresh / "plan_f.json").read_text())
            refresh_receipt = json.loads((refresh / "read_f.json").read_text())
            refresh_dir = refresh / "fread"
            for n, h in refresh_plan["files"].items():
                if file_hash(refresh_dir / n) != h:
                    raise ValueError("Changed signed refresh inputs")
            if (refresh_plan["parent_sha256"] != file_hash(out / "plan_f.json")
                    or refresh_receipt["plan_sha256"] != file_hash(refresh / "plan_f.json")
                    or refresh_receipt["reader_sha256"] != bound["reader_sha256"]
                    or refresh_receipt["ll_0_sha256"] != file_hash(refresh_dir / "ll_0.npz")):
                raise ValueError("The fresh partitions do not share one bound runtime")
            pos = np.load(refresh_dir / "positions.npy")
            with np.load(refresh_dir / "ll_0.npz") as reuse:
                if not reuse["mine"].all() or not np.array_equal(pos, np.flatnonzero(np.isfinite(a["old"]))):
                    raise ValueError("Refresh does not cover precisely the previously cached comparison slots")
                right = np.searchsorted(pos, p[ctrl])
                diff = np.abs(r["ll"][ctrl] - reuse["ll"][right])
                ll[pos] = reuse["ll"]
    pairs = pl.read_parquet(fdir / "rows.parquet")
    scores = pairs.select(*KEY, "drawing", "role").with_columns(f0=row_scores(pairs, keys >> 32, keys & 0xFFFFFFFF, ll))
    edits = scores.filter(pl.col("role") == "edit").drop("role")
    incumbents = scores.filter(pl.col("role") == "incumbent").select(*KEY, "f0")
    edits.write_parquet(out / "f0.parquet")
    incumbents.write_parquet(out / "incumbent_f0.parquet")
    return {"finite": edits["f0"].count(), "pairs": len(edits), "controls": len(diff),
            "incumbent_finite": incumbents["f0"].count(), "incumbent_pairs": len(incumbents),
            "incumbent_f0_sha256": file_hash(out / "incumbent_f0.parquet"),
            "fresh_only": use_refresh,
            "control_abs_max": float(np.max(diff)) if len(diff) and np.isfinite(diff).all() else None,
            "control_abs_median": float(np.median(diff)) if len(diff) and np.isfinite(diff).all() else None,
            "f0_scores_sha256": file_hash(out / "f0.parquet"), "read_sha256": file_hash(fdir / "read_0.json")}


def decision_table(rows):
    result = metrics(rows)
    c3 = rows.filter(pl.col("cls") == "C3")
    for label, selected in (("c3", c3), ("c1_c2", rows.filter(pl.col("cls") != "C3"))):
        per_query = selected["absent_credit"]
        result[f"gross_{label}_native"] = (selected["judge_weight"] * per_query).sum()
        result[f"gross_{label}_uniform"] = per_query.sum() / len(rows)
    was_first = pl.col("baseline_rr") == 1.
    is_first = pl.col("new_rr") == 1.
    was_listed = pl.col("baseline_rr") > 0.
    is_listed = pl.col("new_rr") > 0.
    result["slot_movements_by_class"] = rows.group_by("cls").agg(
        first_before=was_first.sum(), first_after=is_first.sum(),
        firsts_won=(~was_first & is_first).sum(), firsts_lost=(was_first & ~is_first).sum(),
        top25_won=(~was_listed & is_listed).sum(), top25_lost=(was_listed & ~is_listed).sum(),
        listed_truths_lowered=(pl.col("listed_loss") > 0.).sum(),
    ).to_dicts()
    result["paired95"] = intervals(rows)
    return result


def diagnose_d24(data, out, proposed, f0, panel, queries):
    d24 = data / D24
    cohorts = panel.join(pl.read_parquet(d24 / "queries.parquet", columns=["qid"]), on="qid", how="semi")
    bags = queries.join(cohorts.select("qid"), on="qid", how="semi")
    stock, writer, _ = archive(data, cohorts, bags)
    edit = f0.select(*KEY, "drawing", "f0").join(cohorts.select("qid"), on="qid", how="semi")
    exclusive = edit.join(writer.select(KEY), on=KEY, how="anti")
    kept = edit.join(proposed.filter("eligible").select(KEY), on=KEY, how="semi")
    arms = {"full_edit": edit, "eligible_edit": kept, "archived_writer": writer,
            "union": pl.concat([writer, exclusive])}
    rows = []
    for arm, candidates in arms.items():
        outcomes = evaluate(cohorts, stock, candidates).with_columns(arm=pl.lit(arm))
        rows.append(outcomes)
    combined = pl.concat(rows)
    combined.write_parquet(out / "d24_f0_ranks.parquet")
    result = []
    for (arm, name), subset in combined.with_columns(
        cell=pl.when("headline").then(pl.lit("far96")).otherwise(pl.lit("remaining42")),
    ).group_by("arm", "cell"):
        result.append({"arm": arm, "cohort": name, "n": len(subset), "reached": subset["reach512"].sum(),
                       "truth_f0_complete": subset["writer_scored"].fill_null(False).sum(),
                       "top25": subset["mixed_top25_worst"].sum(),
                       "native_rr_lower": (subset["judge_weight"] * subset["mixed_rr_worst"]).sum(),
                       "native_rr_upper_if_scored": (subset["judge_weight"] * subset["mixed_rr_best"]).sum()})
    return result


def issue(data, out):
    from scripts.toys.challenge_safe_placement import protected_f0_order

    baseline = data / FROZEN
    panel = pl.read_parquet(baseline / "panel.parquet")
    policy = json.loads((out / "policy.json").read_text())
    if file_hash(Path(protected_f0_order.__code__.co_filename)) != policy["astra_module_sha256"]:
        raise ValueError("The frozen placement code changed")
    plan = json.loads((out / "plan_f.json").read_text())
    if any(file_hash(data / name) != sha for name, sha in plan["source_bindings"].items()):
        raise ValueError("The native judge/order binding changed")
    if file_hash(out / "edits.parquet") != json.loads((out / "propose.json").read_text())["files"]["edits.parquet"]:
        raise ValueError("Edit membership changed before issuance")
    q = pl.read_parquet(out / "queries.parquet")
    if file_hash(out / "policy.json") != plan["policy_sha256"]:
        raise ValueError("The pre-read policy binding changed")
    old = pl.read_parquet(data / ORDER)
    proposed = pl.read_parquet(out / "edits.parquet")
    if proposed.join(old.select(KEY), on=KEY, how="semi").height:
        raise ValueError("An external edit is already present in .510")
    fresh = json.loads((out / "gather_f.json").read_text())
    if file_hash(out / "f0.parquet") != fresh["f0_scores_sha256"]:
        raise ValueError("Physical edit scores changed")
    if fresh["controls"] and (fresh["control_abs_max"] is None or fresh["control_abs_max"] > .01):
        raise ValueError("Fresh and archived physical scores failed the parity gate")
    f0 = pl.read_parquet(out / "f0.parquet")
    edited = proposed.filter("eligible").select(*KEY, "drawing", "proposal_order").join(
        f0, on=[*KEY, "drawing"], how="left", validate="1:1",
    ).sort("qid", "proposal_order")
    if file_hash(out / "incumbent_f0.parquet") != fresh["incumbent_f0_sha256"]:
        raise ValueError("Physical incumbent scores changed")
    incumbent_f = pl.read_parquet(out / "incumbent_f0.parquet")
    old_keys = old.sort("qid", "old_rank").group_by("qid", maintain_order=True).agg(keys=pl.col("metric_key"))
    f_by_query = {k[0]: dict(g.select("metric_key", "f0").iter_rows())
                  for k, g in incumbent_f.group_by("qid")}
    edits_by_query = {k[0]: g.select("metric_key", "f0").rows() for k, g in edited.group_by("qid", maintain_order=True)}
    proposed_orders = []
    actions = []
    for qid, keys in q.select("qid").join(old_keys, on="qid", how="left", validate="1:1").iter_rows():
        keys = keys or []
        head = f_by_query.get(qid, {})
        edits = edits_by_query.get(qid, ())
        new = protected_f0_order(keys, head, edits)
        inserted = new != keys
        if inserted and (len(new) != len(keys) + 1 or new[0] != keys[0] or new[2:] != keys[1:]):
            raise ValueError("Protected .510 order changed beyond its one allowed insertion")
        if inserted:
            reason = "inserted"
        elif not keys or not edits:
            reason = "empty_insertion_roster"
        elif any(head.get(k) is None or not np.isfinite(head[k]) for k in keys[:25]):
            reason = "unread_incumbent"
        elif any(v is None or not np.isfinite(v) for _, v in edits):
            reason = "unread_edit"
        else:
            reason = "did_not_beat_incumbent"
        proposed_orders.append((qid, new[:25]))
        actions.append((qid, new[1] if inserted else None, reason))
    issued = pl.DataFrame(proposed_orders, schema={"qid": q.schema["qid"], "keys": pl.List(pl.String)}, orient="row")
    trace = pl.DataFrame(actions, schema={"qid": q.schema["qid"], "inserted": pl.String,
                                         "decision_reason": pl.String}, orient="row")
    issued.write_parquet(out / "issued25.parquet")
    scored = score(panel, issued).join(trace, on="qid", validate="1:1")
    scored.write_parquet(out / "paired.parquet")
    miss = scored.filter((pl.col("cls") == "C3") & ~pl.col("stock_present"))
    groups = {
        "full2750": scored,
        "miss138": miss,
        "far96": scored.filter(pl.col("headline") & ~pl.col("stock_present")),
        **{f"full_{k[0]}": g for k, g in scored.group_by("pool")},
        **{f"miss_{k[0]}": g for k, g in miss.group_by("pool")},
    }
    result = {name: {**decision_table(g), "admissions": g["inserted"].count(),
                     "abstain_rate": g["inserted"].null_count() / len(g),
                     "decision_reasons": g.group_by("decision_reason").len().to_dicts()} for name, g in groups.items()}
    result["d24_ranking"] = diagnose_d24(data, out, proposed, f0, panel, q)
    result["eligible_pairs"] = len(edited)
    result["eligible_pairs_complete"] = edited["f0"].count()
    result["coverage"] = {"incumbent_top25": len(incumbent_f), "incumbent_top25_finite": incumbent_f["f0"].count()}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("propose", "plan_f", "plan_refresh", "read_f", "gather_f", "issue"))
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", type=Path, default=Path("runs/one/forward/f0/step4737"))
    p.add_argument("--workers", type=int, default=6, choices=range(1, 9))
    p.add_argument("--use-refresh", action="store_true")
    a = p.parse_args()
    with Scope() as scope:
        if a.stage == "propose":
            result = propose(a.data, a.out, a.workers)
        elif a.stage == "plan_f":
            result = plan_f(a.data, a.out, a.workers)
        elif a.stage == "plan_refresh":
            result = plan_refresh(a.data, a.out, a.workers)
        elif a.stage == "read_f":
            result = read_f(a.out, a.run, a.workers)
        elif a.stage == "gather_f":
            result = gather_f(a.out, a.use_refresh)
        else:
            result = issue(a.data, a.out)
    result.update(scope=scope.report(), main=process())
    (a.out / f"{a.stage}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
