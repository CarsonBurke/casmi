"""Replay frozen family-OOF W1 placements with a different candidate order."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.metric import MAX_RANK
from scripts.editsearch.c3_w1_oof_placement import ACTIONS, CAP, SLOTS, exact_geometry, placements
from scripts.editsearch.c3_w1_writer_issue import baseline, read, signed, sources
from scripts.iso_unified.evaluate import paired

ROOT = Path("tmp/c3_open_20261126")
LABELS = Path("tmp/lead_ideas_20261126/frontier_w1_bags.parquet")
ID = ["qid", "key", "smiles"]
POLICIES = ("guarded", "all")


def _archives(data: Path) -> tuple[Path, dict, Path, dict]:
    root = data / ROOT
    archive = read(root / "oof_final/report.json")
    feature_path = signed(root / "oof_features/features.json", archive["inputs"]["features"])
    return root, archive, feature_path, read(feature_path)


def candidate_pool(data: Path) -> pl.DataFrame:
    """Return only the fixed strict-request candidate representatives and label-free features."""
    root, archive, feature_path, features = _archives(data)

    def feature(name: str) -> Path:
        return signed(feature_path.with_name(name), features["outputs"][name])

    score_path = signed(root / "oof_final/writer-scores.parquet", archive["outputs"]["writer-scores.parquet"])
    plan_name = "writer-multi-guarded.parquet"
    plan = signed(root / "oof_final" / plan_name, archive["outputs"][plan_name])
    strict = pl.read_parquet(plan, columns=["qid"])
    requests = pl.read_parquet(feature("requests.parquet")).join(strict, on="qid", how="semi")
    rows = pl.read_parquet(feature("candidates.parquet")).join(strict, on="qid", how="semi")
    calibrated = pl.read_parquet(score_path)
    if strict.height != 549 or requests.height != strict.height or rows.height != calibrated.height:
        raise ValueError("strict W1 candidate or route roster changed")
    ranked = (
        rows.join(calibrated, on=["qid", "key"], validate="1:1")
        .join(requests.select("qid", "spectra", "gate_rank"), on="qid", validate="m:1")
        .sort(["qid", "p_hit", "key"], descending=[False, True, False])
        .with_columns(writer_rank=pl.col("key").cum_count().over("qid"))
    )
    if ranked.height != calibrated.height or not ranked["p_hit"].is_finite().all():
        raise ValueError("W1 exact-hypothesis scores do not cover the signed candidate pool")
    return ranked


def rerank_prefix(keys: np.ndarray, scores: np.ndarray, depth: int) -> np.ndarray:
    """Permute only scorer-supported positions in the frozen writer prefix."""
    arr = keys.copy()
    observed = np.flatnonzero(np.isfinite(scores[:depth]))
    arr[observed] = keys[observed[np.argsort(-scores[observed], kind="stable")]]
    return arr


def _scope_report(bags: pl.DataFrame, after: np.ndarray, reference: np.ndarray, keys: list[list[str]]) -> dict:
    parent = bags["legacy_2q"].to_numpy()
    families = bags["family"].to_numpy()
    true_key = bags["truth_key"].to_list()
    hits = np.array([t in proposed for t, proposed in zip(true_key, keys, strict=True)])
    parent_missing = (bags["requested"] & ~bags["parent_hit"]).to_numpy()
    scopes = {
        "strict": np.ones(bags.height, dtype=bool),
        "disjoint": ~bags["any_candidate_identity_donor"].to_numpy(),
        "routed_parent_missing": parent_missing,
        "np_nonmember": ((bags["pool"] == "np") & ~bags["member"]).to_numpy(),
        **{c: (bags["cls"] == c).to_numpy() for c in ("C1", "C2", "C3")},
    }
    result = {}
    for name, use in scopes.items():
        delta = after[use] - reference[use]
        result[name] = {
            "n": int(use.sum()),
            "mrr": float(after[use].mean()),
            "vs_writer": paired(delta, families[use]),
            "vs_parent": float((after[use] - parent[use]).mean()),
            "true_issued": int(hits[use].sum()),
            "gains": int((delta > 1e-12).sum()),
            "losses": int((delta < -1e-12).sum()),
            "top25_evictions": int(((parent[use] > 0) & (after[use] == 0)).sum()),
        }
    return result


def replay(
    data: Path, scores: pl.DataFrame, score_cols: tuple[str, ...], depths: tuple[int, ...] = (16, 48),
) -> tuple[dict, pl.DataFrame]:
    """Issue alternate key orders at pre-existing W1 slots without a new fit."""
    if not depths or min(depths) < CAP or len(set(depths)) != len(depths):
        raise ValueError("cutoffs must be distinct and preserve the frozen maximum issue width")
    if len(set(score_cols)) != len(score_cols):
        raise ValueError("W1 scorer names must be distinct")
    root, archive, feature_path, features = _archives(data)
    oof = root / "oof_final"
    feature_req = signed(feature_path.with_name("requests.parquet"), features["outputs"]["requests.parquet"])
    label_path = signed(data / LABELS, archive["inputs"]["labels"])
    prior_path = signed(root / "issuance/full-read/blind-per-query.parquet", archive["inputs"]["prior_read"])
    guard_root = root / "oof_h1"
    guard_receipt = signed(guard_root / "guard.json", archive["inputs"]["guard_receipt"])
    guard_path = signed(guard_root / "w1-acquisition.parquet", archive["inputs"]["guard"])
    signed(guard_path, read(guard_receipt)["outputs"][guard_path.name])
    prior = pl.read_parquet(prior_path, columns=["qid", "legacy_2q", "parent_hit", "requested"])
    bags = pl.read_parquet(label_path).filter("guarded").join(prior, on="qid", validate="1:1").sort("qid")
    req = (
        pl.read_parquet(feature_req).join(
            bags.filter("requested").select("qid", "fold_family", "family"),
            on="qid", validate="1:1",
        )
        .join(pl.read_parquet(guard_path, columns=["qid", "admit"]), on="qid", validate="1:1")
        .sort("qid")
    )
    if (bags.height != 2736 or req.height != 549 or req["admit"].sum() != 468
            or req["fold_family"].n_unique() != 5
            or req.group_by("family").agg(pl.col("fold_family").n_unique())["fold_family"].max() != 1):
        raise ValueError("W1 route admission or family split has changed")
    pool = candidate_pool(data)
    supplied = scores.select(*ID, *(pl.col(c).cast(pl.Float64) for c in score_cols)).cast(pool.select(ID).schema)
    if supplied.select(ID).is_duplicated().any() or supplied.join(pool.select(ID), on=ID, how="anti").height:
        raise ValueError("new W1 scores do not bind one-to-one to frozen physical drawings")
    pool = pool.join(supplied, on=ID, how="left", validate="1:1", maintain_order="left")
    owner = np.searchsorted(req["qid"].to_numpy(), pool["qid"].to_numpy())
    starts = np.r_[0, np.cumsum(np.bincount(owner, minlength=req.height))]
    ranges = list(zip(starts[:-1], starts[1:], strict=True))
    qids = req["qid"].to_numpy()
    bag_index = np.searchsorted(bags["qid"].to_numpy(), qids)
    target = bags["truth_key"].to_numpy()[bag_index]
    all_keys = pool["key"].to_numpy()
    reaches = all_keys == target[owner]
    if int(reaches.sum()) != 149 or int((~bags["parent_hit"].to_numpy()[bag_index]).sum()) != 214:
        raise ValueError("W1 reached-target or routed-parent-miss roster changed")
    paths, _ = sources(data)
    for name in ("rows", "fit", "oof", "legacy"):
        signed(paths[name], archive["inputs"][name])
    parent = bags["legacy_2q"].to_numpy()
    full = baseline(paths, bags)
    geometry = exact_geometry(full.join(req.select("qid"), on="qid", how="semi"), req)
    del full
    ranks, damage = placements(
        geometry.select(*(f"gap_{s}" for s in SLOTS)).to_numpy(),
        geometry["truth_level"].fill_null(0).to_numpy(), geometry["truth_width"].to_numpy(),
        parent[bag_index],
    )
    refs = {}
    state = {}
    outputs = bags.select("qid", "bag_id", "family", "cls", "pool", "parent_hit", "requested", "legacy_2q")
    plan_inputs = {}
    for policy in POLICIES:
        name = f"writer-multi-{policy}.parquet"
        plan_path = signed(oof / name, archive["outputs"][name])
        plan_inputs[policy] = receipt.file_digest(plan_path)
        plan = pl.read_parquet(plan_path).sort("qid")
        if not plan.select("qid", "fold").equals(req.select("qid", pl.col("fold_family").alias("fold"))):
            raise ValueError("frozen issue plan has different routes or held folds")
        slots = [tuple(s) for s in plan["slots"].to_list()]
        width = np.asarray([len(s) for s in slots])
        if (policy == "guarded" and (width[~req["admit"].to_numpy()] != 0).any()):
            raise ValueError("guarded W1 policy issued a candidate on a rejected acquisition")
        prior_keys = plan["keys"].to_list()
        if prior_keys != [all_keys[lo:lo+n].tolist() for (lo, _), n in zip(ranges, width, strict=True)]:
            raise ValueError("out-of-fold writer score order differs from archived issued keys")
        action = np.asarray([ACTIONS.index(s) for s in slots])
        qidx = np.arange(req.height)
        rank = ranks[qidx, action]
        reward = np.divide(1., rank, out=np.zeros(rank.shape), where=(rank > 0) & (rank <= MAX_RANK))
        after_issue_cost = parent[bag_index] - damage[qidx, action]
        state[policy] = width, reward, after_issue_cost

    def issue(policy: str, ranked: list[np.ndarray]) -> tuple[np.ndarray, list[list[str]]]:
        width, reward, after_issue_cost = state[policy]
        issued = [keys[:n].tolist() for keys, n in zip(ranked, width, strict=True)]
        hits = np.zeros_like(reward)
        for i, keys in enumerate(issued):
            hits[i, :len(keys)] = np.asarray(keys, dtype=object) == target[i]
        observed = parent.copy()
        observed[bag_index] = after_issue_cost + (reward * hits).sum(1)
        all_issued = [[] for _ in parent]
        for ix, keys in zip(bag_index, issued, strict=True):
            all_issued[ix] = keys
        return observed, all_issued

    report = {
        "requests": req.height,
        "guarded_requests": int(req["admit"].sum()),
        "strict_bags": bags.height,
        "candidate_rows": pool.height,
        "parent_mrr": float(parent.mean()),
        "inputs": {
            "oof": receipt.file_digest(oof / "report.json"),
            "features": receipt.file_digest(feature_path),
            "guard": receipt.file_digest(guard_path),
            "labels": receipt.file_digest(label_path),
            "plans": plan_inputs,
        },
        "control": {},
        "coverage": {},
        "arms": {},
    }
    writer_order = [all_keys[a:b] for a, b in ranges]
    for policy in POLICIES:
        rr, issued = issue(policy, writer_order)
        reference = archive["measurements"]["writer"]["policies"][f"multi_{policy}"]["scopes"]
        control = _scope_report(bags, rr, rr, issued)
        for scope, metric in reference.items():
            if (abs(control[scope]["mrr"] - metric["mrr"]) > 1e-14
                    or control[scope]["true_issued"] != metric["true_issued"]
                    or control[scope]["top25_evictions"] != metric["top25_evictions"]):
                raise ValueError(f"W1 frozen issuance parity failed for {policy}/{scope}")
        refs[policy] = rr
        report["control"][policy] = control
        outputs = outputs.with_columns(pl.Series(f"writer_{policy}", rr))

    def record(name: str, ranked: list[np.ndarray]):
        nonlocal outputs
        report["arms"][name] = {}
        for policy in POLICIES:
            rr, issued = issue(policy, ranked)
            report["arms"][name][policy] = _scope_report(bags, rr, refs[policy], issued)
            outputs = outputs.with_columns(pl.Series(f"{name}_{policy}", rr))

    baseline_rank = pool["writer_rank"].to_numpy()
    for depth in depths:
        oracle = []
        for i, keys in enumerate(writer_order):
            hit = np.flatnonzero(keys[:depth] == target[i])
            reordered = keys.copy()
            if len(hit):
                pos = int(hit[0])
                reordered[:pos+1] = np.r_[keys[pos:pos+1], keys[:pos]]
            oracle.append(reordered)
        record(f"oracle_at{depth}", oracle)
        prefix = baseline_rank <= depth
        for arm in score_cols:
            values = pool[arm].to_numpy()
            available = np.isfinite(values) & prefix
            required = np.bincount(owner, weights=prefix, minlength=req.height)
            covered = np.bincount(owner, weights=available, minlength=req.height)
            name = f"{arm}_at{depth}"
            report["coverage"][name] = {
                "scored_candidates": int(available.sum()),
                "prefix_candidates": int(prefix.sum()),
                "bags_any": int((covered > 0).sum()),
                "bags_all_nonempty": int(((covered > 0) & (covered == required)).sum()),
            }
            record(name, [rerank_prefix(keys, values[a:b], depth)
                          for keys, (a, b) in zip(writer_order, ranges, strict=True)])
    return report, outputs
