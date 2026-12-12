"""Replay fold-specific candidate scores exactly before any fixed-weight ensemble.

Run each replay and the final ensemble through mlq. Saved scores are inference
artifacts on the frozen shortlist, never averages of query reciprocal ranks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.rank import as_non_np
from casmi.studies import poe
from casmi.studies.compact_poe import OUT, SOURCE, digest
from casmi.studies.refactor_eval import BASE, paired, query_table

MODELS = ("base", "gate_add", "v3_add", "v3_swap", "csls_scaled")


def train_stats(asis: pl.DataFrame, cont: list[str], rows: np.ndarray) -> dict:
    """Literal historical training-statistic arithmetic and null treatment."""
    stats = {}
    for name in cont:
        x = asis[name].filter(rows).cast(pl.Float64).fill_nan(None).drop_nulls().to_numpy()
        stats[name] = (float(x.mean()), float(x.std()) or 1.0) if len(x) else (0.0, 1.0)
    return stats


def candidate_rr(qid: np.ndarray, true: np.ndarray, qids: np.ndarray,
                 s: np.ndarray, sc: np.ndarray) -> np.ndarray:
    lists = poe.Lists(qid, true, qids)
    return ((1 - poe.NON_NP_SHARE) * poe.expected_tie_rr(lists.pad(s[lists.rows]), lists)
            + poe.NON_NP_SHARE * poe.expected_tie_rr(lists.pad(sc[lists.rows]), lists))


def replay_features(asis: pl.DataFrame, cleared: pl.DataFrame, q: pl.DataFrame,
                    cont: list[str], flags: list[str], theta_for_fold) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute held-out scores with exact full-training statistics and saved feature order."""
    qid, true = asis["qid"].to_numpy(), asis["is_true"].to_numpy()
    qids, fold, weight = q["qid"].to_numpy(), q["fold"].to_numpy(), q["wh"].to_numpy()
    if not np.array_equal(np.unique(qid), qids):
        raise ValueError("feature query keys/order differ from evaluation")
    s, sc = np.empty(asis.height), np.empty(asis.height)
    covered = np.zeros(asis.height, dtype=bool)
    for k in range(5):
        held = np.isin(qid, qids[fold == k])
        stats = train_stats(asis, cont, np.isin(qid, qids[(fold != k) & (weight > 0)]))
        a = poe.Design(asis.filter(held), cont, flags, stats)
        c = poe.Design(cleared.filter(held), cont, flags, stats)
        theta = theta_for_fold(k)
        if theta.shape != (a.n_params,) or not np.isfinite(theta).all():
            raise ValueError(f"fold {k}: invalid theta")
        rows = np.arange(int(held.sum()))
        truth_rows = np.flatnonzero(true[held])
        value = poe.score_rows(theta, a.idx, a.frac, a.flags, rows, a.flag_off)
        clear_value = value.copy()
        clear_value[truth_rows] = poe.score_rows(theta, c.idx, c.frac, c.flags, truth_rows, c.flag_off)
        s[held], sc[held], covered[held] = value, clear_value, True
        print(f"replayed fold {k}", flush=True)
    if not covered.all() or not np.isfinite(s).all() or not np.isfinite(sc).all():
        raise ValueError("incomplete or nonfinite candidate scores")
    return s, sc, candidate_rr(qid, true, qids, s, sc)


def assert_rr_exact(actual: np.ndarray, expected: np.ndarray) -> None:
    if not np.array_equal(actual, expected):
        raise ValueError(f"OOF RR replay mismatch: shape {actual.shape}/{expected.shape}; refusing score ensemble")


def model_path(model: str, protocol: str) -> tuple[Path, str]:
    if model == "base":
        return BASE, "poe_v2" if protocol == "full" else "abl_gen"
    return SOURCE, f"{model}_{protocol}"


def replay(model: str, protocol: str, out: Path) -> dict:
    directory, tag = model_path(model, protocol)
    meta_path = directory / f"{tag}.json"
    meta = json.loads(meta_path.read_text())
    shortlist = Path(meta.get("shortlist", str(poe.SHORT)))
    if shortlist.resolve() != poe.SHORT.resolve():
        raise ValueError("ensemble is restricted to the frozen A3 shortlist")
    t = pl.read_parquet(shortlist).sort("qid", "ik14")
    extras = [Path(p) for p in meta.get("extra", [])]
    # Preserve the original input tables; where receipts exist, verify their bytes too.
    receipt_path = directory / f"{tag}_paired.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        for binding in receipt.get("extra", []):
            if digest(Path(binding["path"])) != binding["sha256"]:
                raise ValueError("historical extra input bytes changed")
    evidence = []
    for path in extras:
        extra = pl.read_parquet(path)
        cols = [name for name in extra.columns if name not in ("qid", "ik14")]
        if set(cols) & set(t.columns):
            raise ValueError("extra column collision")
        t = t.join(extra.with_columns(pl.col("qid").cast(t.schema["qid"])), on=["qid", "ik14"], how="left", validate="m:1")
        evidence.extend(cols)
    t = t.sort("qid", "ik14")
    scores = [name for name in poe.EVIDENCE + evidence if not meta.get("only") or name in meta["only"]]
    asis, cleared = poe.features(t, scores), poe.features(as_non_np(t), scores)
    cont, flags = meta["continuous"], meta["flags"]
    names = ["qid", "is_true", *cont, *flags]
    s, sc, rr = replay_features(asis.select(names), cleared.select(names), query_table(), cont, flags,
                               lambda k: np.load(directory / f"{tag}_theta_0.03_f{k}.npy"))
    original = directory / f"{tag}_oof_0.03.npy"
    assert_rr_exact(rr, np.load(original))
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / f"{model}_{protocol}"
    score_path = prefix.with_suffix(".npz")
    np.savez(score_path, s=s, sc=sc)
    result = {"model": model, "protocol": protocol, "rr_exact": True, "rows": t.height,
              "shortlist_sha256": digest(shortlist), "qid_order_sha256": hashlib.sha256(t["qid"].to_numpy().tobytes()).hexdigest(),
              "queries_sha256": digest(poe.QUERIES), "folds_sha256": digest(poe.FOLDS),
              "score_sha256": digest(score_path), "metadata_sha256": digest(meta_path), "oof_sha256": digest(original),
              "extra": {str(path): digest(path) for path in extras},
              "theta": {str(directory / f"{tag}_theta_0.03_f{k}.npy"): digest(directory / f"{tag}_theta_0.03_f{k}.npy") for k in range(5)}}
    prefix.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def blend_scores(scores: list[tuple[np.ndarray, np.ndarray]], weights: list[float]) -> tuple[np.ndarray, np.ndarray]:
    if len(scores) != len(weights) or not weights or not np.isfinite(weights).all() or min(weights) < 0 or not np.isclose(sum(weights), 1):
        raise ValueError("fixed weights must be finite, nonnegative and sum to one")
    shape = scores[0][0].shape
    s, sc = np.zeros(shape), np.zeros(shape)
    for (a, c), weight in zip(scores, weights, strict=True):
        if a.shape != shape or c.shape != shape or not np.isfinite(a).all() or not np.isfinite(c).all():
            raise ValueError("candidate scores must share finite shape")
        s += weight * a
        sc += weight * c
    return s, sc


def validate_receipt(receipt: dict, model: str, protocol: str, score_path: Path) -> None:
    if receipt.get("model") != model or receipt.get("protocol") != protocol:
        raise ValueError("replay model/protocol identity mismatch")
    if receipt.get("rr_exact") is not True or digest(score_path) != receipt["score_sha256"]:
        raise ValueError("unverified or changed replay scores")


def ensemble(protocol: str, out: Path, weights: list[float]) -> dict:
    receipts, scores = [], []
    for model in MODELS:
        prefix = out / f"{model}_{protocol}"
        receipt = json.loads(prefix.with_suffix(".json").read_text())
        score_path = prefix.with_suffix(".npz")
        validate_receipt(receipt, model, protocol, score_path)
        receipts.append(receipt)
        with np.load(score_path) as arrays:
            scores.append((arrays["s"], arrays["sc"]))
    for key in ("shortlist_sha256", "qid_order_sha256", "rows", "queries_sha256", "folds_sha256"):
        if len({receipt[key] for receipt in receipts}) != 1:
            raise ValueError("ensemble replay key bindings disagree")
    if digest(poe.SHORT) != receipts[0]["shortlist_sha256"]:
        raise ValueError("shortlist changed after replay")
    if digest(poe.QUERIES) != receipts[0]["queries_sha256"] or digest(poe.FOLDS) != receipts[0]["folds_sha256"]:
        raise ValueError("query weights or folds changed after replay")
    t = pl.read_parquet(poe.SHORT, columns=["qid", "ik14", "is_true"]).sort("qid", "ik14")
    s, sc = blend_scores(scores, weights)
    q = query_table()
    rr = candidate_rr(t["qid"].to_numpy(), t["is_true"].to_numpy(), q["qid"].to_numpy(), s, sc)
    _, base_tag = model_path("base", protocol)
    result = {"protocol": protocol, "models": list(MODELS), "fixed_weights": weights,
              "scope": "fold-consistent candidate-score blend; individual saved OOF RR reproduced exactly",
              "readout": paired(q, rr, np.load(BASE / f"{base_tag}_oof_0.03.npy")), "replays": receipts}
    np.save(out / f"ensemble_{protocol}_oof.npy", rr)
    np.savez(out / f"ensemble_{protocol}_scores.npz", s=s, sc=sc)
    (out / f"ensemble_{protocol}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["replay", "ensemble"])
    ap.add_argument("--protocol", choices=["full", "route_free"], required=True)
    ap.add_argument("--model", choices=MODELS, default="base")
    ap.add_argument("--out", type=Path, default=OUT / "score_replay")
    ap.add_argument("--weights", type=float, nargs=5, default=[.2] * 5)
    args = ap.parse_args()
    result = replay(args.model, args.protocol, args.out) if args.action == "replay" else ensemble(args.protocol, args.out, args.weights)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
