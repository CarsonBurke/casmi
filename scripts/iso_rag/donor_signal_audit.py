"""Compare two fixed donor weights on the same signed physical Iso-RAG slots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.metric import grouped_rr

WIDE = Path("tmp/iso_rag_20261125/wide-donors")
UNIFIED = Path("tmp/iso_unified_20261124")
PRIMARY = {"w1": 2750, "np500-k128": 500, "h1-k128": 154}
# The signed sidecar fields are defined in casmi.isoformer.library.
MODIFIED_COSINE = 1
TANIMOTO = 0
CHUNK = 8192


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def checked(path: Path, expected: dict) -> Path:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"signed bytes changed: {path}")
    return path


def quarantine(wide: Path, labels: pl.DataFrame, label_digest: dict, native_digest: dict) -> tuple[pl.Series, dict]:
    path = wide / "fit-impact" / "manifest.json"
    impact = read(path)
    if (impact["format"] != "iso-rag-fit-impact-v1" or impact["inputs"]["w1_bags"] != label_digest
            or impact["inputs"]["native_w1"] != native_digest):
        raise ValueError("W1 quarantine addresses a different frozen slate")
    name = "w1-query-flags.parquet"
    flags = pl.read_parquet(checked(path.with_name(name), impact["outputs"][name])).sort("bag_id")
    identity = ["bag_id", "qid", "truth_key"]
    if not flags.select(identity).equals(labels.select(identity)):
        raise ValueError("W1 quarantine does not cover the frozen label roster")
    excluded = flags["exclude_from_strict_w1"]
    if excluded.null_count() or excluded.sum() != 14:
        raise ValueError("the wide-fit W1 source quarantine must contain fourteen owners")
    return excluded, {"manifest": receipt.file_digest(path), "flags": impact["outputs"][name]}


def read_lane(data: Path, wide: Path, panel: str):
    source = wide / f"{panel}-input"
    spec_path = source / "input.json"
    spec = read(spec_path)
    sidecar = wide / f"{panel}-sidecar"
    side_path = sidecar / "manifest.json"
    side = read(side_path)
    if (spec["format"] != "iso-rag-input-v1" or side["format"] != "iso-rag-sidecar-v2"
            or (side["width"], side["peak_width"]) != (spec["donor_width"], spec["peak_width"])
            or (side["width"], side["peak_width"]) != (25, 4)):
        raise ValueError("require the signed 25-donor, 4-peak sidecar")
    spec_stamp = receipt.file_digest(spec_path)
    if side["inputs"]["origin"] != spec_stamp:
        raise ValueError("sidecar refers to a different donor input contract")

    def table(role: str, name: str, columns: list[str]) -> pl.DataFrame:
        binding = spec["tables"][role]
        if binding["digest"] != side["inputs"][name]:
            raise ValueError(f"sidecar refers to a different {role} table")
        return pl.read_parquet(checked(source / binding["path"], binding["digest"]), columns=columns)

    native = data / UNIFIED / "eval" / panel / "eval.json"
    release = read(native)
    native_digest = receipt.file_digest(native)
    evidence = read(checked(data / UNIFIED / "scorer-input-v2" / panel / "evidence.json", spec["native_evidence"]))
    if release["panel"] != panel.removesuffix("-k128") or evidence["slate"] != native_digest:
        raise ValueError("native labels are from a different evaluation slate")
    label_digest = release["outputs"]["bags.parquet"]
    columns = ["bag_id", "qid", "spectra", "truth_key", "variant", "bag_has_truth", "family", "mass"]
    if panel == "w1":
        columns.extend(("pool", "cls", "member"))
    labels = pl.read_parquet(checked(native.with_name("bags.parquet"), label_digest), columns=columns).sort("bag_id")
    native_bags = table("bags", "bags.parquet", ["bag_id", "spectra"]).sort("bag_id")
    if not native_bags.equals(labels.select("bag_id", "spectra")) or labels["bag_id"].is_duplicated().any():
        raise ValueError("signed label and sidecar acquisition bags differ")
    if labels.filter(variant="primary").height != PRIMARY[panel]:
        raise ValueError(f"{panel} primary denominator changed")
    excluded, proof = (quarantine(wide, labels, label_digest, native_digest) if panel == "w1"
                       else (pl.Series([False] * labels.height), {}))
    labels = labels.with_columns(excluded.alias("quarantined"))
    candidates = table("candidates", "lists_s3.parquet", ["bag_id", "qid", "row", "key", "ok"]).sort("bag_id", "row")
    donors = table("donors", "donors.parquet", ["bag_id", "lib_row", "query_row", "key", "rank", "sim"])
    arrays = {}
    for name in ("bag_ids", "candidate_keys", "donor_present", "donor", "pair"):
        file = f"{name}.npy"
        arrays[name] = np.load(checked(sidecar / file, side["outputs"][file]), mmap_mode="r", allow_pickle=False)
    if (not np.array_equal(arrays["bag_ids"], labels["bag_id"].to_numpy())
            or not np.array_equal(arrays["candidate_keys"], candidates.select("bag_id", "row").to_numpy())):
        raise ValueError("signed arrays do not address the frozen bag and candidate rows")
    shape = (labels.height, side["width"])
    if (arrays["donor_present"].shape != shape or arrays["donor_present"].dtype != bool
            or arrays["donor"].shape[:2] != shape
            or arrays["pair"].shape[:2] != (candidates.height, side["width"])):
        raise ValueError("signed donor and pair array axes differ")
    return labels, candidates, donors, arrays, {
        "sidecar": receipt.file_digest(side_path), "input": spec_stamp, "native": native_digest,
        "labels": label_digest, "quarantine": proof,
    }


def score(labels: pl.DataFrame, candidates: pl.DataFrame, donors: pl.DataFrame, arrays: dict, *, skip: int) -> pl.DataFrame:
    bag_ids = arrays["bag_ids"]
    presence = arrays["donor_present"]
    donors = donors.sort("bag_id", "rank")
    rk = donors["rank"].to_numpy()
    db = np.searchsorted(bag_ids, donors["bag_id"].to_numpy())
    cb = np.searchsorted(bag_ids, candidates["bag_id"].to_numpy())
    joined = donors.join(labels.select("bag_id", "spectra"), on="bag_id", how="left", validate="m:1")
    if (not joined.select(pl.col("spectra").list.contains(pl.col("query_row")).fill_null(False).all()).item()
            or donors.select("bag_id", "rank").is_duplicated().any()
            or donors.select("bag_id", "key").is_duplicated().any()
            or not (donors["rank"] == donors.select(pl.int_range(pl.len()).over("bag_id")).to_series()).all()
            or np.any(rk >= presence.shape[1])
            or (candidates["key"].str.len_bytes() != 14).any() or (donors["key"].str.len_bytes() != 14).any()):
        raise ValueError("invalid physical donor roster or corrected metric key")
    keys = np.full(presence.shape, b"", dtype="S14")
    keys[db, rk] = donors["key"].to_numpy().astype("S14")
    signed_present = keys != b""
    candidate_count = np.bincount(cb, minlength=len(bag_ids))
    if np.any(presence & ~(signed_present & (candidate_count[:, None] > 0))):
        raise ValueError("a measured donor does not address a signed physical slot")
    flash = np.zeros(presence.shape, dtype=np.float64)
    flash[db, rk] = donors["sim"].to_numpy()
    modcos = arrays["donor"][..., MODIFIED_COSINE].astype(np.float64)
    use = presence.copy()
    use[:, :skip] = False
    if (not np.isfinite(flash[use]).all() or (flash[use] <= 0).any()
            or not np.isfinite(modcos[use]).all() or (modcos[use] < 0).any()):
        raise ValueError("non-finite or invalid measured similarity")
    weights = np.stack((np.where(use, flash, 0) ** 4, np.where(use, modcos, 0) ** 4))
    truth = labels["truth_key"].to_numpy().astype("S14")
    candidate_keys = candidates["key"].to_numpy().astype("S14")
    truth_slots = signed_present & (keys == truth[:, None])
    is_true = candidate_keys == truth[cb]
    readable = candidates["ok"].to_numpy()
    scores = np.full((2, len(cb)), np.nan)
    own_sizes = np.zeros(len(cb), dtype=np.int32)
    for lo in range(0, len(cb), CHUNK):
        part = slice(lo, lo + CHUNK)
        b = cb[part]
        own = use[b] & (keys[b] == candidate_keys[part, None])
        own_sizes[part] = own.sum(axis=1) * readable[part]
        weighted = weights[:, b, :] * ~own
        denominator = weighted.sum(axis=-1)
        valid = readable[part] & (denominator > 0).all(axis=0)
        tanimoto = arrays["pair"][part, :, TANIMOTO]
        if not np.isfinite(tanimoto[use[b]]).all():
            raise ValueError("non-finite measured Morgan Tanimoto")
        numerator = (weighted * np.where(use[b], tanimoto, 0)).sum(axis=-1)
        np.divide(numerator, denominator, out=scores[:, part], where=valid)

    starts = np.flatnonzero(np.r_[True, np.diff(cb) != 0]) if len(cb) else np.empty(0, np.int64)
    rr = np.zeros((2, labels.height))
    for arm in range(2):
        rr[arm, cb[starts]] = np.nan_to_num(grouped_rr(starts, is_true, scores[arm], keys=candidate_keys), nan=0)
    supported = np.isfinite(scores[0])
    return labels.drop("spectra").with_columns(
        flash_rr25=pl.Series(rr[0]), modcos_rr25=pl.Series(rr[1]),
        measured_donors=pl.Series(use.sum(axis=1)),
        truth_donor_all_slots=pl.Series(truth_slots.sum(axis=1)),
        truth_donor_used_slots=pl.Series((truth_slots & use).sum(axis=1)),
        candidates=pl.Series(candidate_count),
        paired_scored_candidates=pl.Series(np.bincount(cb[supported], minlength=len(bag_ids))),
        truth_paired_scored=pl.Series(np.bincount(cb[supported & is_true], minlength=len(bag_ids)) > 0),
        withheld_candidate_pairs=pl.Series(np.bincount(cb, weights=own_sizes, minlength=len(bag_ids)).astype(np.int64)),
        withheld_truth_pairs=pl.Series(np.bincount(cb[is_true], weights=own_sizes[is_true],
                                                  minlength=len(bag_ids)).astype(np.int64)),
    )


def summary(rows: pl.DataFrame) -> dict:
    diff = rows["modcos_rr25"] - rows["flash_rr25"]
    return {
        "bags": rows.height, "frozen_truth_on_slate": int(rows["bag_has_truth"].sum()),
        "truth_paired_scored": int(rows["truth_paired_scored"].sum()),
        "bags_with_measured_donors": int((rows["measured_donors"] > 0).sum()),
        "bags_with_paired_candidate_scores": int((rows["paired_scored_candidates"] > 0).sum()),
        "measured_donor_slots": int(rows["measured_donors"].sum()),
        "bags_with_truth_key_any_slot": int((rows["truth_donor_all_slots"] > 0).sum()),
        "bags_with_truth_key_used_slot": int((rows["truth_donor_used_slots"] > 0).sum()),
        "withheld_candidate_pairs": int(rows["withheld_candidate_pairs"].sum()),
        "withheld_truth_pairs": int(rows["withheld_truth_pairs"].sum()),
        "flash_mrr25": rows["flash_rr25"].mean(), "modcos_mrr25": rows["modcos_rr25"].mean(),
        "modcos_minus_flash": diff.mean(),
        "modcos_wins": int((diff > 0).sum()), "modcos_losses": int((diff < 0).sum()),
        "oracle_mrr25": rows.select(pl.max_horizontal("flash_rr25", "modcos_rr25").mean()).item(),
    }


def audit(data: Path, wide: Path) -> tuple[list[pl.DataFrame], dict]:
    detail, results = [], {}
    for panel in PRIMARY:
        labels, candidates, donors, arrays, binding = read_lane(data, wide, panel)
        readout = score(labels, candidates, donors, arrays, skip=4 if panel == "w1" else 0)
        primary = readout.filter(variant="primary")
        rows = primary.filter(~pl.col("quarantined"))
        pure = pl.col("truth_donor_all_slots") == 0
        cohorts = {"qualified_primary": rows, "pure_primary": rows.filter(pure)}
        if panel == "w1":
            np_c3 = (pl.col("pool") == "np") & (pl.col("cls") == "C3") & ~pl.col("member")
            cohorts.update(
                np_c3_nonmember=rows.filter(np_c3),
                np_c3_nonmember_pure=rows.filter(np_c3 & pure),
                np_c2_pure=rows.filter((pl.col("pool") == "np") & (pl.col("cls") == "C2") & pure),
                e180_c2=rows.filter((pl.col("pool") == "e180") & (pl.col("cls") == "C2")),
                e180_c2_pure=rows.filter((pl.col("pool") == "e180") & (pl.col("cls") == "C2") & pure),
            )
        detail.append(primary.with_columns(panel=pl.lit(panel)))
        results[panel] = {"primary_bags": primary.height, "quarantined": int(primary["quarantined"].sum()),
                          "bindings": binding, "cohorts": {name: summary(part) for name, part in cohorts.items()}}
    return detail, results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--wide", type=Path, help="override the published wide donor bundle")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output directory already exists")
    data = args.data.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".donor-signal-", dir=args.out.parent) as scratch:
        out = Path(scratch) / "result"
        out.mkdir()
        with usage.Scope() as scope:
            detail, results = audit(data, args.wide or data / WIDE)
            rows = out / "bags.parquet"
            pl.concat(detail, how="diagonal_relaxed").write_parquet(rows)
        report = {"format": "iso-rag-donor-signal-audit-v1", "panels": results, "usage": scope.report(),
                  "output": receipt.file_digest(rows), "source": receipt.source_digests()}
        receipt.write(out / "audit.json", report)
        out.rename(args.out)
    print(json.dumps({"panels": results, "usage": report["usage"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
