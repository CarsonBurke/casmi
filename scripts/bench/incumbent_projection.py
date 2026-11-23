"""Project paired served writer scalars onto their exact catalogue drawings."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

KEYS = ("qid", "ik14")


def _digest(path: Path) -> dict:
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def panel_answers(test: Path) -> pl.DataFrame:
    from casmi.queries import read_queries

    native = read_queries(test / "queries.parquet").select(pl.col("qid").cast(pl.UInt32), "molecule_id")
    membership = pl.read_parquet(test.parent / "answers.parquet", columns=["qid", "molecule_id", "key", "formula"])
    membership = membership.rename({"qid": "panel_qid"})
    out = native.join(membership, on="molecule_id", how="left", validate="1:1", maintain_order="left").sort("qid")
    if len(out) != len(membership) or out["key"].null_count() or out["panel_qid"].n_unique() != len(out):
        raise ValueError("the native query IDs do not map one-to-one to panel membership")
    return out


def development_ids(data: Path, arm: str, test: Path) -> tuple[pl.Series, dict]:
    from casmi.queries import read_queries

    root = data / "bench/series-guard/confirmation-v1"
    membership = root / "members.parquet"
    member_manifest = root / "manifest.json"
    answers = test.parent / "answers.parquet"
    member_binding = json.loads(member_manifest.read_text())
    panel = test.parent / "manifest.json"
    prior = [sig for path, sig in member_binding["inputs"].items()
             if Path(path).parts[-4:] == ("bench", arm, test.parent.name, panel.name)]
    membership_id, answers_id = _digest(membership), _digest(answers)
    if (membership_id != member_binding["outputs"][membership.name] or prior != [_digest(panel)] or
            answers_id != json.loads(panel.read_text())["outputs"][answers.name]):
        raise ValueError("the development selector requires the frozen answers and role membership")
    roles = pl.read_parquet(membership, columns=["arm", "panel_qid", "role"]).filter(pl.col("arm") == arm)
    owners = pl.read_parquet(answers, columns=["qid", "molecule_id"]).rename({"qid": "panel_qid"})
    native = read_queries(test / "queries.parquet").select("qid", "molecule_id")
    if len(roles) != len(owners) or len(native) != len(owners):
        raise ValueError("the role and native identity tables address different populations")
    mapped = (roles.join(owners, on="panel_qid", how="left", validate="1:1")
              .join(native, on="molecule_id", how="left", validate="1:1"))
    if mapped["qid"].null_count() or set(mapped["role"]) != {"dev", "confirmation"}:
        raise ValueError("the confirmation roles lack a complete native query mapping")
    return mapped.filter(pl.col("role") == "dev")["qid"].sort(), {
        "membership": _digest(member_manifest), "answers": answers_id, "role": "dev",
    }


def np_mass_window(data: Path) -> tuple[pl.DataFrame, dict]:
    roster = data / "roster/v2"
    path = roster / "queries.parquet"
    signature = _digest(path)
    if signature != json.loads((roster / "manifest.json").read_text())["outputs"][path.name]:
        raise ValueError("the nominal precursor window must use the signed roster queries")
    rows = (pl.scan_parquet(path).filter(pl.col("pop") == "np")
            .select(pl.col("local").cast(pl.UInt32).alias("panel_qid"), "truth_in_window").collect())
    if rows["truth_in_window"].null_count() or rows["panel_qid"].n_unique() != len(rows):
        raise ValueError("the nominal precursor windows must bind one value per panel query")
    return rows, signature


def catalogue_rows(roster, scored, store):
    windows = {qid: (lo, hi) for qid, lo, hi in roster.select("qid", "isomer_start", "isomer_stop").iter_rows()}
    matches = []
    for (qid,), group in scored.group_by("qid", maintain_order=True):
        lo, hi = windows[qid]
        candidates = store.ik14[lo:hi]
        wanted = np.unique(np.asarray(group["ik14"].to_list(), dtype="S14"))
        physical = lo + np.flatnonzero(np.isin(candidates, wanted))
        by_drawing = {}
        for i, key, drawn in zip(physical, store.ik14[physical].astype(str), store.smiles(physical), strict=True):
            by_drawing.setdefault((key, drawn), []).append(int(i))
        for key, smiles, spelling, q, prior, origin in group.select(
            "ik14", "smiles", "spelling", "writer", "prior", "origin",
        ).iter_rows():
            for i in by_drawing.get((key, smiles), by_drawing.get((key, spelling), [])):
                matches.append((qid, i, q, prior, origin, spelling))
    return pl.DataFrame(matches, schema={"qid": pl.UInt32, "isomer_row": pl.Int64, "q": pl.Float64, "q_prior": pl.Float64,
                                      "origin": pl.String, "spelling": pl.String}, orient="row").unique(
        ["qid", "isomer_row"], keep="first", maintain_order=True,
    ).sort("qid", "isomer_row")


def project(args, out):
    from casmi import receipt
    from casmi.e2s.isomers import IsomerStore

    home = args.test.parents[1] / "catalogue-v1"
    binding = json.loads((home / "manifest.json").read_text())
    path = home / "rosters.parquet"
    if receipt.file_digest(path) != binding["outputs"][path.name]:
        raise ValueError("the catalogue windows changed after binding")
    store = IsomerStore.open(args.test.parents[3] / "e2s/isomers", unmasked=True)
    if binding["isomer_store"] != store.meta["build"]:
        raise ValueError("the catalogue row ordinals refer to a different store")
    mapping = panel_answers(args.test).filter(pl.col("qid").is_between(args.start, args.stop - 1))
    rosters = pl.read_parquet(path).join(mapping.select(pl.col("panel_qid").alias("qid"), "molecule_id"),
                                         on=["qid", "molecule_id"], how="semi")
    if len(rosters) != len(mapping):
        raise ValueError("the catalogue roster belongs to different panel members")
    root = args.work / "writer"
    pieces = []
    for scores, drawings, label in (("rows", "cands", "shortlist"), ("written", "written", "written")):
        table = pl.read_parquet(root / f"{scores}.parquet", columns=[*KEYS, "writer", "prior"]).filter(
            pl.col("writer").is_finite(),
        )
        if not table["prior"].is_finite().fill_null(False).all():
            raise ValueError("a served q row lacks formula-only q_prior")
        spelling = pl.read_parquet(root / f"{drawings}-scored-drawings.parquet")
        table = table.join(spelling, on=KEYS, validate="1:1", maintain_order="left").with_columns(origin=pl.lit(label))
        pieces.append(table)
    scored = pl.concat(pieces).join(mapping.select("qid", "panel_qid"), on="qid", how="left", validate="m:1",
                                    maintain_order="left")
    if scored["panel_qid"].null_count():
        raise ValueError("native writer scores include a query outside the bound tranche")
    scored = scored.drop("qid").rename({"panel_qid": "qid"})
    projected = catalogue_rows(rosters, scored, store)
    projected.write_parquet(out / "q-and-prior.parquet")
    return {"native_scored_rows": len(scored), "catalogue_rows": len(projected), "isomer_store": store.meta["build"],
            "roster_binding": receipt.file_digest(home / "manifest.json"),
            "query_identity": "molecule_id"}


def conditional_rr(
    scope: pl.DataFrame, metric: pl.DataFrame, channels: tuple[str, ...] = (),
) -> tuple[pl.DataFrame, int]:
    from casmi.metric import grouped_rr

    rows = scope.join(metric, on="smiles", how="left", validate="m:1").filter(pl.col("key").is_not_null()).sort("qid")
    if rows.is_empty():
        return pl.DataFrame(schema={"qid": pl.UInt32, "F_rr": pl.Float64, "c2_q_rr": pl.Float64,
                                    **{f"channel_{c}_rr": pl.Float64 for c in channels},
                                    **{f"channel_{c}_truth_scored": pl.Boolean for c in channels}}), 0
    groups = rows["qid"].to_numpy()
    starts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1]
    targets = rows.select(pl.col("key") == pl.col("truth")).to_series().to_numpy()
    keys = rows["key"].to_list()
    scores = {
        f"{name}_rr": pl.Series(grouped_rr(starts, targets, rows[field].to_numpy(), keys=keys)).fill_nan(None)
        for name, field in (("F", "fwd_readout"), ("c2_q", "writer"))
    }
    for channel in channels:
        values = rows[channel].to_numpy()
        scores[f"channel_{channel}_rr"] = grouped_rr(starts, targets, values, keys=keys)
        scores[f"channel_{channel}_truth_scored"] = np.logical_or.reduceat(targets & np.isfinite(values), starts)
    return pl.DataFrame({"qid": rows["qid"][starts], **scores}), len(rows)


def main() -> None:
    from casmi.cache import CACHE
    from casmi.chem import MetricKeys
    from casmi.eval.candidates import metric_keys

    parser = argparse.ArgumentParser(description="Resolve benchmark metric keys and score the truth-formula shortlist")
    parser.add_argument("smiles", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--shortlist", type=Path, required=True)
    parser.add_argument("--conditional", type=Path, required=True)
    parser.add_argument("--channels", nargs="*", default=[])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    drawings = pl.read_parquet(args.smiles)["smiles"].unique().to_list()
    keys = metric_keys(drawings, args.workers, store=args.data / "cache" / CACHE.name / MetricKeys.NAME)
    keys.write_parquet(args.out)
    result, rows = conditional_rr(pl.read_parquet(args.shortlist), keys, tuple(args.channels))
    result.write_parquet(args.conditional)
    print(rows, flush=True)


if __name__ == "__main__":
    main()
