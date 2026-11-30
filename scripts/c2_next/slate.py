"""Plan common teacher rows for the signed, banked V4 same-formula slates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt, usage
from casmi.chem import MORGAN_BITS, morgan_cache
from casmi.compile_cache import grant
from casmi.inverse.fingerprint import fp_cache
from casmi.specworld.data import check_unsealed
from scripts.c2_next.mine import open_truth_drawings
from scripts.frag_physics.roster import Inputs
from scripts.specworld.evaluate_substructure_families import candidate_scale
from scripts.specworld.fragment_reader_roster import open_fold
from scripts.specworld.nominate_specreader_v7 import open_encoder
from scripts.specworld.prepare_fragment_reader_drawings import open_drawings
from scripts.specworld.substructure_families import BITS
from scripts.specworld.train_fragment_reader import plateau_roles

SOURCE = Path("tmp/ranker_union_20261128")
ROSTER = SOURCE / "specreader-hard-negatives/packed"
FORMAT = "casmi-c2-next-teacher-slate-v1"
QUARTER = Path("tmp/specreader_frag_quarter_20261128")
BANKS = Path("tmp/specreader_frag_20261128/v4-banks")
KEY = ["qid", "metric_key"]


def bank(data, fold):
    return data / (QUARTER if fold == 0 else BANKS / f"fold-{fold}")


def select_rivals(negatives):
    """Keep the same source allocation for every owner with an offered head."""
    chosen = []
    for rank, cap in (("catalogue_rank", 2), ("writer_rank", 2), ("edit_moves", 1)):
        chosen.append(
            negatives.drop_nulls(rank).sort("qid", rank, "metric_key")
            .group_by("qid", maintain_order=True).head(cap)
        )
    return pl.concat(chosen).unique(KEY).sort(KEY)


@njit(cache=True, nogil=True)
def sparse_likelihood(weights, query, drawing, morgan_rows, morgan_off, morgan_idx, extra_rows, extra_off, extra_idx):
    scores = np.empty(len(query), np.float64)
    counts = np.empty(len(query), np.int32)
    for i in range(len(query)):
        row = drawing[i]
        slopes = weights[query[i]]
        morgan, extra = morgan_rows[row], extra_rows[row]
        score = 0.
        count = 0
        for at in range(morgan_off[morgan], morgan_off[morgan + 1]):
            score += slopes[morgan_idx[at]]
            count += 1
        for at in range(extra_off[extra], extra_off[extra + 1]):
            bit = MORGAN_BITS + int(extra_idx[at])
            if bit >= BITS:
                break
            score += slopes[bit]
            count += 1
        scores[i], counts[i] = score, count
    return scores, counts


def stage1_scores(slate, owners, slopes):
    """Read the cross-fitted V7 substructure posterior for every exact spelling."""
    names = slate["smiles"].unique().sort().to_frame().with_row_index("drawing")
    draws = (slate.select(*KEY, "smiles").join(names, on="smiles", validate="m:1", maintain_order="left")
             ["drawing"].to_numpy())
    query = np.searchsorted(owners["qid"].to_numpy(), slate["qid"].to_numpy())
    if not np.array_equal(owners["qid"].to_numpy()[query], slate["qid"].to_numpy()):
        raise ValueError("Stage-1 slope does not address the signed owner")
    morgan, extra = morgan_cache(), fp_cache()
    workers = min(4, grant())
    first, second = morgan.rows(names["smiles"], workers=workers), extra.rows(names["smiles"], workers=workers)
    a_idx, _, a_off = morgan.arrays()
    b_idx, _, b_off = extra.arrays()
    scores = np.empty(len(slate), np.float64)
    for start in range(0, len(owners), 2048):
        stop = min(start + 2048, len(owners))
        lo, hi = np.searchsorted(query, [start, stop])
        raw, count = sparse_likelihood(slopes[np.arange(start, stop)], query[lo:hi] - start, draws[lo:hi],
                                       first, a_off, a_idx, second, b_off, b_idx)
        if (count == 0).any():
            raise ValueError("Stage-1 route has a drawing with no admitted fingerprint")
        scores[lo:hi] = raw * candidate_scale(count)
    if not np.isfinite(scores).all():
        raise ValueError("Stage-1 route has a nonfinite candidate read")
    return slate.select(KEY).with_columns(score=pl.Series(scores))


def prepare(data, fold, out):
    inputs = Inputs()
    roster = open_fold(data, data / ROSTER / f"fold-{fold}", fold)
    encoder = data / SOURCE / f"specreader-hard-negatives/v7-encoded/fold{fold}"
    route = data / SOURCE / "family-routes"
    route_info = json.loads((route / "manifest.json").read_text())
    routes = pl.read_parquet(inputs.bind(route / "keys.parquet", route_info["outputs"]["keys.parquet"]))
    reserves = routes.filter(fold=0).sort("qid")
    reserved = plateau_roles(reserves["component_key"].to_numpy())
    validation = reserves.filter(reserved).select("qid", reserve_key="metric_key")
    draws = open_drawings(bank(data, fold) / "drawings", fold=fold)
    if not np.array_equal(draws.qids, roster.owners["qid"].to_numpy()):
        raise ValueError("drawing and training-owner order differs")
    available = roster.negatives[draws.proposal_positions]
    expected = np.repeat(draws.qids, np.diff(draws.offsets))
    if (not np.array_equal(available["qid"].to_numpy(), expected)
            or not np.array_equal(available["metric_key"].to_numpy().astype("S14"), draws.proposal_keys)):
        raise ValueError("drawing bank does not bind the packed roster proposal rows")
    permitted = available.filter(
        pl.col("qid").is_in(validation["qid"].implode()) |
        ~pl.col("metric_key").is_in(validation["reserve_key"].implode())
    )
    rivals = select_rivals(permitted)
    truth, _ = open_truth_drawings(data, roster)
    slate = pl.concat([truth.select(*KEY, "smiles", "formula"), rivals.select(*KEY, "smiles", "formula")]).sort(KEY)
    if slate["smiles"].null_count() or slate.select(pl.struct(KEY).is_duplicated().any()).item():
        raise ValueError("teacher slate must contain one literal drawing per key")
    _, owners, _, slopes, _ = open_encoder(encoder, route, fold, inputs)
    if not owners["qid"].equals(roster.owners["qid"]):
        raise ValueError("Stage-1 cross-fit route differs from signed slate")
    scores = stage1_scores(slate, owners, slopes)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp:
        stage = Path(temp)
        slate.write_parquet(stage / "slate.parquet")
        scores.write_parquet(stage / "stage1.parquet")
        receipt.write(stage / "manifest.json", {
            "format": FORMAT, "fold": fold, "owners": truth.height, "rivals": rivals.height,
            "roster": roster.binding, "drawings": draws.binding, "inputs": inputs.digests,
            "stage1": "family/copy-out-of-fold V7 spectral posterior (length-normalized)",
            "outputs": {name: receipt.file_digest(stage / name) for name in ("slate.parquet", "stage1.parquet")},
        })
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=Path("data"), type=Path)
    parser.add_argument("--fold", required=True, choices=range(4), type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with usage.Scope() as scope:
        prepare(check_unsealed(args.data), args.fold, check_unsealed(args.out))
        print(json.dumps(scope.report()), flush=True)


if __name__ == "__main__":
    main()
