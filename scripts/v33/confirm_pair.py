"""Fixed Arm A live-minus-frozen comparison on the reserved fold-0 owners.

Run from the main checkout. Before fitting, call
    confirm_pair.py declare --live runs/v33_joint_e2e/L --frozen runs/v33_joint_e2e/F --epochs 5
After fitting, call `confirm_pair.py replay` under mlq. A crash may only
resume the same claimed pair. For a reusable comparison restricted to the
development bags, use `dev` with the same options as `declare`.

This is a ranking comparison on the original top-128 slates. Earlier panel
exposure, retrieval cross-fitting and acquisition copies remain uncertified.
The local lock prevents accidental reuse. It cannot prevent deliberate file
replacement or users directly reading raw data.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

TREE = Path(__file__).resolve().parents[2]
for root in (TREE, TREE / "src"):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

from casmi.metric import grouped_rr  # noqa: E402
from scripts.v33.blind_split import (  # noqa: E402
    BAGS,
    FORWARD,
    SLATES,
    Owner,
    _bags,
    _components,
    _require,
    _sha,
)
from scripts.v33.verify_blind_split import (  # noqa: E402
    ARM_A_SHA256,
    SPECTRA,
    TRAIN,
    TRUTHS,
    _check_hash,
    verify_arm_a_split,
)

ROOT = Path("data/tmp/v33_blind_20261211")
RUNS = Path("runs/v33_joint_e2e")
ROLES = ("live", "frozen")
COVERAGE = {"development": (3765, 2951), "confirmation": (992, 777)}
DECLARATION = ROOT / "pair.declaration.json"
CLAIM = ROOT / "pair.claim.json"
RECEIPT = ROOT / "pair.receipt.json"


def _publish(path: Path, payload: dict) -> None:
    """Create once. A reader must never see a partial declaration, claim or result."""
    encoded = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        f.write(encoded)
        f.flush()
        os.fchmod(f.fileno(), 0o444)
        os.fsync(f.fileno())
        os.link(f.name, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _plan(live: Path, frozen: Path, epochs: int) -> dict:
    _require(type(epochs) is int and epochs > 0, "need a positive epoch count")
    runs = {}
    for role, path in zip(ROLES, (live, frozen), strict=True):
        _require(
            path.resolve() == RUNS.resolve() / path.name and path.name not in ("", ".", ".."),
            f"expected separate run directories directly under {RUNS}",
        )
        runs[role] = str(RUNS / path.name)
    _require(runs["live"] != runs["frozen"], "cannot compare a run with itself")
    return {
        "runs": runs,
        "epochs": epochs,
        "blind_split_sha256": ARM_A_SHA256,
        "policy": "Arm A final EMA, top-128, all owners, paired family bootstrap v1",
        "protocol_sha256": _sha(Path(__file__)),
    }


def declare(plan: dict) -> None:
    _check_hash(ROOT / "manifest.json", ARM_A_SHA256)
    _require(not CLAIM.exists() and not RECEIPT.exists(), "already claimed")
    for raw in plan["runs"].values():
        path = Path(raw)
        _require(not path.exists() or not any(path.iterdir()), "declare before training into empty runs")
    _publish(DECLARATION, plan)


def _claim_once(binding: dict) -> None:
    _require(not RECEIPT.exists(), "confirmation already spent")
    try:
        _publish(CLAIM, binding)
    except FileExistsError:
        _require(json.loads(CLAIM.read_bytes()) == binding, "different pair or code already claimed")


def _verified_split() -> dict:
    dev = ROOT / "dev"
    digest = verify_arm_a_split(
        forward_ckpt=FORWARD,
        train_shards=sorted(TRAIN.glob("*.pt")),
        val_bags=dev,
        val_shards=sorted(dev.glob("*.pt")),
        spectra_store=SPECTRA,
        train_truth_file=TRUTHS,
        warm_start=False,
        init_split_sha256=None,
    )
    raw = (ROOT / "manifest.json").read_bytes()
    _require(digest == ARM_A_SHA256 == hashlib.sha256(raw).hexdigest(), "split not verified")
    return json.loads(raw)


def _owners(inputs: dict[str, str]) -> dict[int, Owner]:
    """Reconstruct the exact family graph from the pinned fold-0 identity files."""
    roster = SLATES / "owners_selected.parquet"
    queries = sorted(
        Path(p) for p in inputs if Path(p).parent == SLATES / "queries" and p.endswith("-f0.parquet")
    )
    for path in [roster, *queries]:
        _check_hash(path, inputs[str(path)])
    owners = pl.read_parquet(
        roster,
        columns=["fold_id", "mol_id", "key", "train_ik14s", "formula", "family_id", "regime", "bag_scan_ids"],
    ).filter(pl.col("fold_id") == 0)
    data = owners.join(
        pl.read_parquet(queries, columns=["owner_id", "truth_aliases"]),
        left_on="mol_id",
        right_on="owner_id",
        validate="1:1",
    )
    result = {}
    for r in data.iter_rows(named=True):
        family = r["family_id"]
        result[r["mol_id"]] = Owner(
            r["key"],
            frozenset([r["key"], *r["train_ik14s"], *r["truth_aliases"]]),
            r["formula"],
            int(family[5:]) if family.startswith("skel:") else 0,
            r["regime"],
            tuple(r["bag_scan_ids"]),
        )
    return result


def _families(source: dict[int, Owner], roles: dict[int, str], dev: bool) -> dict[int, int]:
    _require(roles.keys() == source.keys(), "source roster mismatch")
    development = {i for i, r in roles.items() if r == "dev"}
    confirmation = {i for i, r in roles.items() if r.startswith("confirm:")}
    selected = development if dev else confirmation
    families = {}
    for group in _components(source):
        _require(not (group & development and group & confirmation), "shared family")
        for i in group & selected:
            families[i] = min(group)
    _require(families.keys() == selected and bool(families), "incomplete family graph")
    return families


def _roster(split: dict, *, dev: bool, train_keys: set[str]):
    from scripts.v33.eval_joint_v33_panel import _coerce_bag, validate_panel_bags

    inputs = split["inputs_sha256"]
    source = _owners(inputs)
    roles = {int(i): role for i, role in split["roles"].items()}
    families = _families(source, roles, dev)
    _require(all(train_keys.isdisjoint(source[i].aliases) for i in families), "training overlap")
    retained = set(families).intersection(split["retained_owners"])
    expected = COVERAGE["development" if dev else "confirmation"]
    _require((len(families), len(retained)) == expected, "unexpected owner coverage")
    if dev:
        directory = ROOT / "dev"
        digests = {str(directory / name): sha for name, sha in split["dev_sha256"].items()}
    else:
        directory = BAGS / "pretrain_25k/val"
        digests = {p: sha for p, sha in inputs.items() if Path(p).parent == directory}
    _require(set(directory.glob("*.pt")) == set(map(Path, digests)), "unregistered shard set")
    bags, meta = [], []
    seen = set()
    for i, raw, m in _bags(directory, digests, 0, source):
        seen.add(i)
        if i in families:
            bags.append(_coerce_bag(raw))
            meta.append(m)
    _require(seen == (retained if dev else set(split["retained_owners"])), "incomplete shard roster")
    validate_panel_bags(bags, meta, k_cap=128)
    hidden = [replace(b, target=-1, owner_id="", fold_id=-1, bag_formula="", weight=1.0) for b in bags]
    return families, retained, hidden, meta


def _check_gates(val: dict) -> None:
    from scripts.v33.train_joint_v33 import check_all_validation_gates

    report = val["eval"]["full_total"]
    probe, swap, bias = val["k_grad_probe_auc"], val["joint_sf_swap"], val["train_truth_rival_bias"]
    _require(
        check_all_validation_gates(val)[0]
        and report["n_bags"] == report["n_scored"] == 2951
        and 0 <= report["mrr25"] <= 1
        and 0 <= probe["probe_auroc"] <= probe["max_auroc_threshold"] <= 0.52
        and 0 <= probe["max_abs_diff"] <= (1e-4 if probe["bf16_tested"] else 0.0)
        and 0 <= probe["pre_sub_max_rel_diff"] <= probe["pre_sub_max_rel_limit"] <= 0.05
        and bias["n_compared_bags"] > 0
        and abs(bias["mean_bag_bias_nats"]) <= bias["max_bias_threshold_nats"] <= 0.15
        and all(
            swap[h]["same_formula_n_pairs"] > 0
            and all(
                0 <= swap[h][k] <= swap["max_auroc_threshold"] <= 0.52
                for k in ("per_bag_auroc", "overall_auroc", "same_formula_auroc")
            )
            for h in ("ll_phys", "ll_total")
        ),
        "final EMA did not pass all development gates",
    )


def _eligibility(ck: dict, summary: dict, role: str, epochs: int) -> dict:
    """The trainer stores final gates inside history. best.pt is never eligible."""
    audit = summary["disjointness_audit"]
    _require(
        all(obj["blind_split_sha256"] == ARM_A_SHA256 for obj in (ck, summary, audit))
        and audit["train_folds"] == [1]
        and audit["val_folds"] == [0]
        and audit["n_train_bags"] == 5355
        and audit["n_val_bags"] == 2951
        and audit["owner_overlap"] == audit["ik14_overlap"] == 0
        and audit["skeleton_checked"] is True
        and audit["forward_excluded_folds"] == [0, 1]
        and audit["val_exclusion_status"] == "verified_oof_fold_excluded"
        and audit["allow_in_sample_forward_train"] is False,
        "missing strict Arm A audit",
    )
    args = dict(ck["training_args"])
    _require(
        args == summary["training_args"]
        and args["freeze_forward"] is (role == "frozen")
        and args["epochs"] == epochs
        and args["max_steps"] == 0
        and args["init_joint_ckpt"] is None
        and args["mol_store"] is None
        and args["k_grad_truth_policy"] == "label_blind"
        and args["no_identical_numerics"] is False
        and not any(
            args[k]
            for k in (
                "allow_unverified_forward_ckpt",
                "allow_in_sample_forward_train",
                "allow_no_pretrain_truth_audit",
            )
        ),
        "unexpected training arguments",
    )
    for field in (
        "freeze_forward",
        "out_dir",
        "log_every",
        "audit_hybrid_grad_parity",
        "audit_hybrid_grad_max_k",
        "profile_serve_latency",
        "profile_warmup",
        "profile_repeats",
    ):
        args.pop(field, None)
    cfg = dict(ck["joint_cfg"])
    _require(
        cfg.pop("freeze_forward") is summary["freeze_forward"] is (role == "frozen")
        and cfg["k_total"] == 128,
        "wrong arm or slate",
    )
    history = ck["history"]
    ema = ck["ema_state_dict"]
    steps = [h["steps"] for h in history]
    _require(
        len(history) == ck["epoch"] == epochs
        and [h["epoch"] for h in history] == list(range(1, epochs + 1))
        and json.dumps(history, sort_keys=True) == json.dumps(summary["history"], sort_keys=True)
        and all(step > prev for step, prev in zip(steps, [0, *steps[:-1]], strict=True))
        and ck["step"] == steps[-1] == summary["final_step"]
        and ck["optimizer_state_dict"]
        and ck["train_truth_ik14s"]
        and ema
        and ema["num_updates"] == steps[-1]
        and 0 < ema["decay"] == args["ema_decay"] < 1
        and ema["shadow"]
        and ck["ema_model_state_dict"]
        and ck["ema_model_state_dict"].keys() == ck["model_state_dict"].keys()
        and ema["shadow"].keys() == {k for k, t in ck["model_state_dict"].items() if t.is_floating_point()}
        and all(torch.equal(t, ck["ema_model_state_dict"][k]) for k, t in ema["shadow"].items())
        and history[-1]["gates_passed"] is True
        and history[-1]["failed_gates"] == [],
        "incomplete history, final gates or EMA",
    )
    _check_gates(history[-1]["val"])
    return {
        "steps": steps,
        "training_args": args,
        "joint": cfg,
        "pairformer": ck["pairformer_cfg"],
        "forward": ck["forward_cfg"],
        "decay": ema["decay"],
        "truths": set(ck["train_truth_ik14s"]),
    }


def _preflight(plan: dict) -> tuple[dict, set[str]]:
    """Hash before inspecting. The payload is checked again at actual model loading."""
    hashes = {}
    attrs = []
    for role in ROLES:
        run = Path(plan["runs"][role])
        path, summary = run / "last.pt", run / "summary.json"
        hashes[role] = {"last.pt": _sha(path), "summary.json": _sha(summary)}
        ck = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        _require(Path(ck["training_args"]["out_dir"]).resolve() == run.resolve(), "wrong run directory")
        attrs.append(_eligibility(ck, json.loads(summary.read_bytes()), role, plan["epochs"]))
        del ck
    _require(attrs[0] == attrs[1], "unmatched steps, configuration or training identities")
    sources = [
        TREE / "scripts/v33" / name
        for name in (
            "confirm_pair.py",
            "eval_joint_v33_panel.py",
            "train_joint_v33.py",
            "blind_split.py",
            "verify_blind_split.py",
        )
    ]
    sources.extend(sorted((TREE / "src/casmi/models/v33").glob("*.py")))
    sources.append(TREE / "src/casmi/core/metric.py")
    return {
        "plan": plan,
        "hashes": hashes,
        "steps": attrs[0]["steps"],
        "source_sha256": {str(p.relative_to(TREE)): _sha(p) for p in sources},
    }, attrs[0]["truths"]


def _models(binding: dict):
    from scripts.v33.eval_joint_v33_panel import load_joint_checkpoint

    models = []
    for role in ROLES:
        run = Path(binding["plan"]["runs"][role])
        model, meta, _ = load_joint_checkpoint(
            run / "last.pt", device=torch.device("cuda"), prefer_ema=True, verify_train_truths=TRUTHS
        )
        for name, sha in binding["hashes"][role].items():
            _check_hash(run / name, sha)
        _require(
            meta["used_ema"]
            and meta["step"] == binding["steps"][-1]
            and meta["epoch"] == binding["plan"]["epochs"]
            and meta["effective_k_total"] == 128,
            "unexpected model",
        )
        # The only permitted config difference is training-time requires_grad.
        # Both models use the same static host pack in eval and run their own
        # Forward discovery, absent peak selection and candidate scoring.
        model.joint_cfg = replace(model.joint_cfg, freeze_forward=True)
        models.append(model)
    return models


def _paired_forward(bags, models, ms, spectra, stream) -> np.ndarray:
    blocks, expected = [], []
    seen = 0
    for sub, packed in stream:
        sizes = [len(b.cand_mc_rows) for b in sub]
        _require(
            all(b is bags[seen + j] and b.target == -1 for j, b in enumerate(sub)),
            "mismatched input batch",
        )
        seen += len(sub)
        expected.append((np.arange(max(sizes))[None, :] < np.asarray(sizes)[:, None]).ravel())
        parts = []
        for model in models:
            out = model(sub, ms, spectra, prepacked_all=packed)
            score, valid = out["ll_total"], out["cand_valid"]
            _require(score.shape == valid.shape == (len(sub), max(sizes)), "unexpected output shape")
            # Keep all masks, including padded slots, until one device-to-host transfer.
            parts.extend((score.float(), valid.float()))
            del out
        blocks.append(torch.stack(parts, dim=-1).flatten(0, 1))
    _require(seen == len(bags) and len(models) == 2, "incomplete replay")
    raw = torch.cat(blocks).cpu().numpy()
    _require(np.array_equal(raw[:, 1], raw[:, 3]), "pair scored different slates")
    # Reconstruct the exact expected mask from the batch boundaries, never
    # drop a candidate because the model failed to produce a score.
    mask = np.concatenate(expected)
    _require(np.array_equal(mask, raw[:, 1]), "scored candidate mask differs from the packed slate")
    return raw[mask, ::2]


def _predict(bags, models) -> np.ndarray:
    from casmi.molstore import Heavy3CutMolStore, mol_cache
    from casmi.v33.async_pack import AsyncJointBatchPrefetcher, build_budgeted_batches
    from scripts.v33.eval_joint_v33_panel import load_packed_spectra

    ms = Heavy3CutMolStore(mol_cache())
    spectra = load_packed_spectra(SPECTRA)
    cfg = models[0].joint_cfg
    batches = build_budgeted_batches(
        bags, max_bags=2, max_cand_scans=512, k_total=128, max_scans_per_bag=cfg.max_scans_per_bag
    )
    with (
        torch.inference_mode(),
        torch.amp.autocast("cuda", dtype=torch.bfloat16),
        AsyncJointBatchPrefetcher(
            batches,
            ms,
            spectra,
            cfg,
            models[0].pairformer.cfg,
            training=False,
            num_workers=2,
            prefetch_depth=3,
        ) as stream,
    ):
        return _paired_forward(bags, models, ms, spectra, stream)


def _aggregate(families: dict[int, int], retained: set[int], meta: list[dict], scores: np.ndarray) -> dict:
    ids = [int(m["owner_id"]) for m in meta]
    _require(set(ids) == retained <= families.keys() and len(ids) == len(retained), "retained owners differ")
    keys = [key for m in meta for key in m["metric_keys"]]
    _require(scores.shape == (len(keys), 2) and np.isfinite(scores).all(), "incomplete or invalid scores")
    truth = np.concatenate([m["is_true"] for m in meta]).astype(bool)
    starts = np.cumsum([0] + [len(m["metric_keys"]) for m in meta[:-1]])
    rr = np.zeros((len(families), 2), dtype=float)
    order = sorted(families)
    rows = np.searchsorted(order, ids)
    for j in range(2):
        rr[rows, j] = grouped_rr(starts, truth, scores[:, j], keys=keys)
    _require(np.isfinite(rr).all(), "missing truth in a retained bag")

    # Shared draws of connected families. Sum paired owner deltas, then
    # normalize by the number of owners drawn, including all retrieval misses.
    delta = rr[:, 0] - rr[:, 1]
    _, cluster = np.unique([families[i] for i in order], return_inverse=True)
    counts = np.bincount(cluster)
    sums = np.bincount(cluster, weights=delta)
    rng = np.random.default_rng(20261211)
    draws = rng.integers(len(counts), size=(2000, len(counts)))
    ci = np.quantile(sums[draws].sum(1) / counts[draws].sum(1), [0.025, 0.975])
    return {
        "n_owners": len(order),
        "n_retained": len(ids),
        "n_zero_absent": len(order) - len(ids),
        "n_families": len(counts),
        "live_mrr25": float(rr[:, 0].mean()),
        "frozen_mrr25": float(rr[:, 1].mean()),
        "delta_live_minus_frozen": float(delta.mean()),
        "paired_family_ci95": ci.tolist(),
    }


def _compare(plan: dict, *, dev: bool) -> dict:
    _require(
        os.environ.get("MLQ_JOB_ID") and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "replay and dev require an mlq GPU allocation with BF16",
    )
    split = _verified_split()
    binding, train_keys = _preflight(plan)
    if not dev:
        binding["declaration_sha256"] = _sha(DECLARATION)
        _claim_once(binding)
    models = _models(binding)
    families, retained, hidden, meta = _roster(split, dev=dev, train_keys=train_keys)
    metrics = _aggregate(families, retained, meta, _predict(hidden, models))
    return {
        "mode": "development" if dev else "confirmation",
        "scope": split["scope"],
        "end_to_end_blind": False,
        "binding": binding,
        "aggregate": metrics,
    }


def replay() -> dict:
    # The fixed shared declaration inode also serializes retry after an interruption.
    with DECLARATION.open("rb") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _require(not RECEIPT.exists(), "confirmation already spent")
        original = json.load(f)
        runs = original["runs"]
        plan = _plan(Path(runs["live"]), Path(runs["frozen"]), original["epochs"])
        _require(plan == original, "protocol or split changed since declaration")
        receipt = _compare(plan, dev=False)
        _publish(RECEIPT, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("declare", "dev"):
        p = modes.add_parser(mode)
        for role in ROLES:
            p.add_argument(f"--{role}", type=Path, required=True)
        p.add_argument("--epochs", type=int, required=True)
    modes.add_parser("replay")
    args = parser.parse_args()
    _require(Path(".git").is_dir(), "run from the main checkout to share the confirmation lock")
    if args.mode == "replay":
        result = replay()
    else:
        plan = _plan(args.live, args.frozen, args.epochs)
        if args.mode == "declare":
            declare(plan)
            result = {"declaration": str(DECLARATION), "sha256": _sha(DECLARATION)}
        else:
            result = _compare(plan, dev=True)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
