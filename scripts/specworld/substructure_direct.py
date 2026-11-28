"""Parameter-free similarity-weighted direct analog fingerprint retrieval."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt
from casmi.fingerprint_bits import _popcount
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.neuralms.evaluate import open_panel
from scripts.path_ion_fit.report import PHYSICAL, score_k64
from scripts.specworld.analog_stage1 import HeldAnalogs
from scripts.specworld.evaluate_stage1 import (
    ACQUISITIONS,
    DATA,
    FormulaCatalogue,
    compare_recall,
    load_roster,
    rank_slice,
    result_row,
)
from scripts.specworld.evaluate_substructure import held_donor_fingerprints
from scripts.specworld.evaluate_substructure_v2 import FIT_PACK

BASE = Path("data/tmp/specworld_substructure_v4_20261127/source/eval/queries.parquet")
PREP = Path("data/tmp/specworld_substructure_v3_20261127/families/prep")
METHODS = ("direct", "top_one")


def cosine_weights(sim):
    sim = np.asarray(sim, np.float32)
    if not len(sim):
        return sim
    sim = np.where(np.isfinite(sim), np.maximum(sim, 0), 0)
    return sim / sim.sum() if sim.sum() > 0 else np.full_like(sim, 1 / len(sim))


@njit(cache=True, nogil=True)
def analog_score(candidates, refs, weights):
    scores = np.zeros((len(candidates), 2), np.float32)
    for i in range(len(candidates)):
        row = candidates[i]
        for j in range(len(refs)):
            both, either = 0, 0
            for k in range(row.size):
                both += _popcount(row[k] & refs[j, k])
                either += _popcount(row[k] | refs[j, k])
            value = both / either if either else 0.
            scores[i, 0] += weights[j] * value
            if j == 0:
                scores[i, 1] = value
    return scores


class Direct:
    def __init__(self, donors, inputs):
        pack = json.loads(inputs.bind(FIT_PACK).read_text())
        ids, fp = held_donor_fingerprints(donors, inputs, pack["binding"]["structures"])
        self.fp = fp.view(np.uint64)
        self.at = {int(row): i for i, row in enumerate(ids)}
        self.donors = donors

    def rank(self, packed, panel, qid):
        positions = [self.at[row] for row, _ in self.donors.lanes[panel].get(qid, ())]
        sim = cosine_weights(self.donors.similarities[panel].get(qid, ()))
        return analog_score(packed, self.fp[positions], sim)


def fixed(model, inputs, out):
    tapes = {}
    for receiver in ACQUISITIONS:
        rows = pl.read_parquet(inputs.bind(PREP / f"{receiver}-rows.parquet"))
        # The 8,192-bit prepared tape puts the identical r2 fingerprint first.
        full = np.load(PREP / f"{receiver}-fingerprints.npy", mmap_mode="r", allow_pickle=False)
        packed = full[:, :256].view(np.uint64)
        lanes = ACQUISITIONS if receiver == ACQUISITIONS[0] else (receiver,)
        for donor in lanes:
            score = np.empty((len(rows), len(METHODS)), np.float32)
            for cell in rows.with_row_index("_at").group_by("qid").agg(pl.col("_at"))["_at"]:
                ix = cell.to_numpy()
                score[ix] = model.rank(packed[ix], donor, int(rows["qid"][int(ix[0])]))
            name = donor if donor == receiver else "np500-perm-on-right"
            tables = rows.select(PHYSICAL).with_columns(*(pl.Series(m, score[:, j]) for j, m in enumerate(METHODS)))
            tables.write_parquet(out / f"{name}-k64.parquet")
            tapes[name] = tables
    mrr = {}
    for lane, t in tapes.items():
        panel = ACQUISITIONS[0] if lane == "np500-perm-on-right" else lane
        mrr[lane] = {}
        for m in METHODS:
            report, _ = score_k64(DATA, panel, t.select(*PHYSICAL, pl.col(m).alias("score"), pl.col(m).alias("ll")), inputs)
            mrr[lane][m] = report["mrr_at_25"]["pathion"]
    pair = tapes[ACQUISITIONS[0]].join(tapes["np500-perm-on-right"], on=list(PHYSICAL), suffix="_swap", validate="1:1")
    rho = {}
    for m in METHODS:
        v = pair.group_by("qid").agg(r=pl.corr(m, m + "_swap", method="spearman")).filter(pl.col("r").is_finite())["r"]
        rho[m] = {"median": v.median(), "usable": len(v)}
    return {"mrr": mrr, "rho": rho}


def whole(catalogue, model, tape):
    store = catalogue.store
    rows, n_draws = [], 0
    for (formula,), queries in tape.group_by("truth_formula", maintain_order=True):
        try:
            group = store.group(formula)
        except KeyError:
            rows.extend({**result_row(b, 0, None, 0, 0.), "top_one_rr": 0., "top_one_r48": 0., "top_one_r128": 0.}
                        for b in queries.to_dicts())
            continue
        fp = store.fp[group.start:group.stop]
        n_draws += len(fp)
        ids = catalogue.identities(group)
        for b in queries.to_dicts():
            own = b["truth_row"]
            truth = int(ids[own - group.start]) if own is not None and own >= group.start else -1
            score = model.rank(fp, b["panel"], b["qid"])
            r, single = [rank_slice(score[:, i], ids, group.reps, truth) for i in range(2)]
            result = result_row(b, len(fp), *r)
            result.update({f"top_one_{k}": result_row(b, len(fp), *single)[k] for k in ("rr", "r48", "r128")})
            rows.append(result)
    if n_draws != 8261601 or len(rows) != 3390:
        raise ValueError("direct analog read did not cover frozen whole-slice roster")
    answer = pl.DataFrame(rows, infer_schema_length=None)
    return answer.with_columns(pl.col("^top_one_.*$").fill_null(0)), n_draws


def evaluate(out):
    started = time.perf_counter()
    inputs, panels = Inputs(), {}
    _, signed = load_roster(inputs, panels)
    keys = {b["truth_key"] for rows in signed.values() for b in rows}
    panels.update({p: open_panel(DATA, p, inputs) for p in ACQUISITIONS})
    analogs = HeldAnalogs(DATA, keys, panels, inputs)
    model = Direct(analogs, inputs)
    cat = FormulaCatalogue(inputs)
    frozen_stamp = json.loads(inputs.bind(PREP / "prep.json").read_text())["whole_fp_stamp"]
    if receipt.file_identity(cat.store.path / "fp.npy") != frozen_stamp:
        raise ValueError("direct analog corpus differs from the v3 physical catalogue")
    out.mkdir(parents=True, exist_ok=True)
    fixed_report = fixed(model, inputs, out)
    tape = pl.read_parquet(inputs.bind(PREP / "query-roles.parquet")).filter(~pl.col("panel").is_in(ACQUISITIONS))
    rows, n = whole(cat, model, tape)
    keys = ["panel", "qid", "bag_id", "drawings", "legacy_retained"]
    b = pl.read_parquet(inputs.bind(BASE))
    pair = rows.join(b.select(*keys, pl.col("r128").alias("v4_source")), on=keys, validate="1:1")
    if len(pair) != len(b) or len(pair) != len(rows):
        raise ValueError("direct diagnostic failed the frozen v4 join")
    misses = {panel: {
        "n": x.height, "direct_top128_credit": x["r128"].sum(), "direct_top1_donor_top128_credit": x["top_one_r128"].sum(),
    } for panel in ("np500-k128", "h1-k128")
        if (x := pair.filter((pl.col("panel") == panel) & (pl.col("v4_source") == 0))).height}
    report = {"fixed": fixed_report, "whole": compare_recall(rows),
              "top_one": compare_recall(rows.with_columns(*[pl.col("top_one_" + k).alias(k) for k in ("r128", "r48", "rr")])),
              "v4_source_miss_cohort": misses, "drawings": n, "analog_coverage": analogs.binding,
              "wall_s": time.perf_counter() - started}
    rows.write_parquet(out / "queries.parquet")
    (out / "report.json").write_text(json.dumps({**report, "inputs": inputs.digests}, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    evaluate(check_unsealed(args.out))
