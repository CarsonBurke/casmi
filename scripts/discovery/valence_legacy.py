"""Aggregate-only historical gap audit at fixed, pre-existing joint offer prices."""

from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import incumbent_transfer as legacy
from scripts.discovery import v13_scalar_audit as audit
from scripts.discovery import valence_global as stage
from scripts.discovery import valence_global_grade as grade
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_valence_legacy_20261212")


def historical(panel):
    frame = pl.scan_parquet(checked(legacy.ROOT / "v13_slates.parquet", legacy.SLATES))
    g = (
        frame.filter(pl.col("variant") == "nw_raw")
        .select("qid", "ik14", "mk", "score", "member", "guided", "generated")
        .join(panel.lazy().select("qid"), on="qid", how="semi")
        .sort(["qid", "score", "ik14"], descending=[False, True, False])
        .group_by("qid", "mk", maintain_order=True)
        .agg(pl.col("member", "guided", "generated").any())
        .filter(~pl.col("member"))
        .with_columns(order=pl.col("qid").cum_count().over("qid"))
        .collect()
    )
    m = panel.select("qid", "truth_key").join(
        g,
        left_on=["qid", "truth_key"],
        right_on=["qid", "mk"],
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    r = m["order"].fill_null(0).to_numpy()
    a = m["generated"].fill_null(False).to_numpy()
    b = m["guided"].fill_null(False).to_numpy()
    return dict(nw=r > 0, nw_first=r == 1, initial=a, guided=b), r


def count(db, x, p, sk, keys, ref):
    hit, check = grade.judge.target(db, x, sk, keys)
    require(
        check == ref["match"] and ref["owners"] == sha(db.owners) and ref["truth"] == sha(keys),
        "changed mapping",
    )
    ids = np.arange(hit.shape[1])

    def top(scores):
        use = np.isfinite(scores)
        return (hit & use & (scores == scores.max(axis=1, keepdims=True))).any(1)

    out = dict(c=hit[:, 128:256].any(1), w=hit[:, 256:].any(1), raw=hit[:, 128:].any(1))
    for name in ("paths", "external"):
        z = getattr(p, name)
        active = hit & np.isfinite(z)
        out[name] = active[:, 128:].any(1)
        out[name + "_first"] = top(z)
        out[name + "_gen_first"] = top(np.where(ids < 128, -np.inf, z))
        out[name + "_w_first"] = top(np.where(ids < 256, -np.inf, z))
    return out


def run():
    tables = {}
    for system in stage.SETS:
        db, x, p = stage.exposure(system, "history")
        if not tables:
            panel = audit.align(db.owners)
            family, keys, _, _, sk = grade.judge.labels.receivers("history")
            require(np.array_equal(keys, panel["truth_key"].to_numpy().astype("S14")), "axis mismatch")
            mask = audit.cells(panel)
            old, rank = historical(panel)
            a, b = old["initial"], old["guided"]
            npcase = mask["C3_np"]
            cells = dict(
                np=npcase,
                enveda=mask["C3_e180"],
                members=mask["v13_C1C2"],
                both=npcase & a & b,
                np_only=npcase & a & ~b,
                guide_only=npcase & ~a & b,
                neither=npcase & ~a & ~b,
            )
            rr = np.where((rank > 0) & (rank <= 25), 1 / np.maximum(rank, 1), 0)
            require(
                npcase.sum() == 97
                and (old["nw"] & npcase).sum() == 94
                and abs(rr[npcase].mean() - 0.90302) < 0.00001,
                "different history",
            )
            owners = db.owners
        require(np.array_equal(db.owners, owners), "changed owner order")
        root = stage.duplex.ROOT if system == "duplex" else stage.io.ROOT
        path = "joint_grade.json" if system == "duplex" else "grade.json"
        ref = read_receipt(root / "history" / path, grade.GRADES[system]["history"])
        tables[system] = count(db, x, p, sk, keys, ref)
    results = {}
    for name, m in cells.items():
        rows = dict(**old)
        for label, t in tables.items():
            rows.update({label + "_" + k: v for k, v in t.items()})
            for key in ("raw", "paths", "external"):
                rows[label + "_" + key + "_lost"] = old["nw"] & ~t[key]
                rows[label + "_" + key + "_new"] = ~old["nw"] & t[key]
        rows["nw_no_modern"] = old["nw"] & ~tables["duplex"]["raw"] & ~tables["balanced"]["raw"]
        results[name] = {"n": int(m.sum()), **{k: int((m & v).sum()) for k, v in rows.items()}}
    print(results["np"], flush=True)
    return dict(program=digest(__file__), slates=legacy.SLATES, controls=stage.SETS, results=results)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        stage.io.publish(ROOT / "report.json", scope, **run())
