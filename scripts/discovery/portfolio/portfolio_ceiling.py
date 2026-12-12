"""Privileged whole-output switching among archived issuers on previously exposed owners."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from scipy.optimize import brentq
from scipy.special import softmax

from casmi import usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import historical_exposure_stats as exposure
from scripts.v33.masked_policy import opaque

DATA = Path("data/tmp")
ROOT = DATA / "discovery_portfolio_ceiling_20261212"
HEAD = DATA / "discovery_head_contest_20261212"
RAW = DATA / "discovery_atom_literal_two_20261212"
CLEAN = DATA / "v15_mixed_slate_20261205/clean_r2/slates"
ARCHIVE = {
    "su34": "issuer_v34_v16_fusion_20261206/v16_final_su34_c1v6_isodiffv4",
    "su35": "issuer_v17_fusion_20261207/arm4_su35p1_c1v6v7blend",
    "su36": "issuer_v18_su36_fusion_20261207/armA_su36_c1v6",
    "late2": "issuer_v18_su36_fusion_20261207/armC_late2way_su36_su35p1",
    "late3": "issuer_v18_su36_fusion_20261207/armD_late3way_su34_su35p1_su36A",
    "su37": "issuer_v19_su37_20261207/armA_su37_c1v6",
}
EXTRAS = {
    "v23": "issuer_v23_equal_sawri_20261206/eval_armG_r4_final",
    "v159": "issuer_v32_5eng_e2e_20261206/v32_5eng_coalesce_sawri",
}
NAMES = ["v13", *ARCHIVE]
LABELS = {
    "np500": DATA / "ranker_union_20261128/incumbent-plus/np500-shelf/queries.parquet",
    "h1": DATA / "issued_cell_panel_20261129/owners.parquet",
    "w1": exposure.ROOT / "ledger.parquet",
}
PINS = {
    "np500": {
        "label": "4a69307e3cce1a8fd1cdb36f4b6030d4c5639344847b84b8ab8d494f970ee3c6",
        "head": "4b790e860e3ccca4e1b62a5d598721c5e3da0dd00594b10dd6a1f315c3ff2a27",
        "keys": "ff1c2d59758d617837a0a335d4c041d09da1a635fcdb81bf128689edf67fd291",
        "order": "d89a99e2d3c9733a545220e511e4504d06a0985e480bfb6851a6bdcf6d47b448",
        "su34": "da109e37ddc439607d577c79f250fb2330d3729b0edaf80e7355e5caef1cd55b",
        "su35": "392045119659edbd039bcce52c6684bc6bc877f3337f299b48c65e56206329ea",
        "su36": "952457d0a43fc4ad3e9a45a9732b37c32dfdb46f7f6be7fb583d41adfe206aa4",
        "late2": "26b569ac6adbe22e7c8113f256094ddd29c26604e597d6b90bcc66546bd963a6",
        "late3": "a8cd7da2dcce64e04b9eb096267f9af5800ac4bb65fc384b681867513f8fda75",
        "su37": "98bf582ffed72847e8ff33a2df0671d6f13a16c8412c92c0c9fa4d46ae5e6c3b",
    },
    "h1": {
        "label": "05f803924a864742c278e941aed6177cd4dc77e943ba8fe7b39e9e20380af2e7",
        "head": "10e7ee24d7061a6f8a83f32187cccb32591704b391cc0835b3e00184e2285d39",
        "keys": "89be73c2cbc86635f02347651c717aeb90b35f78dc416b75f6cc4d39dc7b76c0",
        "order": "b4ad9d09b3a23b524bb41ae6e10bda3fff6363b337b779d836739b19411a3c71",
        "su34": "5c378b06cdec8ca63e8a4342b08f9f6a78a68190280a64a3ecbc446a3e7d5310",
        "su35": "f223bae9e30f25a19319b44a20c5d1358d82b617771cbdbc7cdc16d82fcc9c7d",
        "su36": "8eee6c32858aac6d5d6fb4fc800f61ee37e24429624fb060921f75f29e52a142",
        "late2": "3f73700568590f1571db2106d9f0593060a3f8a9a3641fda5fec29d06a8e609a",
        "late3": "ed5b1b6f566a374852a8a5ad0e8abd007d6e11e01a828145b6644ecc7b485b45",
        "su37": "af5e12b89bbeaf97d0b420fe86b8b168f7b7714c3097b0deb6e388fa8223f177",
    },
    "w1": {
        "label": "06e12c1992355c9eef0780d87e976a42fa0fc50c10fd335e7c6a35e650a2641e",
        "head": "34859971fe44606b849be00fdfcf41dd999dd6a33231e5dd53f12316dc555af9",
        "keys": "7476da477d0c4e7d42e698349fca5f5a2c788e276b3a504d7f3c57a28909db37",
        "su34": "6411a2a7ac282c80212a83c8343d766eb004c9476714d2de0350207f00597cab",
        "su35": "ffe9985123d1fe68842abbd58b5e344e1a004e759b25c8b7c6ef151988e5a3a0",
        "su36": "4c59b3d1d339fffb75f1f0d6b62e6f3eb7343dbe73b74983d7d24ac94c17f723",
        "late2": "4be49fab19e13b7b6a4c560c67bd84678f7de729b599c01560b0bd53e908c5e5",
        "late3": "e28b03eb89d81951dd88f4d0db418302d1d127738f5b7909219ab7a8367d7bf6",
        "su37": "72a5ad2a1f0bf23b1f8951b4496680f75067f3370305dfbd8871b79cc6140687",
        "v23": "d629f49edbd700fcd9659724a564265df0d51c04d1662ba546e81fde647f1f68",
        "v159": "37f50876468c092a346dcc2b7fe3b708796abfc277d720df62af0150c8c49df8",
    },
}


def sources(role):
    names = ARCHIVE | EXTRAS if role == "w1" else ARCHIVE
    filename = "w1_oof" if role == "w1" else role
    return {
        "label": LABELS[role],
        "head": HEAD / f"{role}.npz",
        "keys": CLEAN / f"{role}_owners.parquet",
        **({"order": RAW / f"{role}_v13.npz"} if role != "w1" else {}),
        **{n: DATA / path / f"{filename}_rr.parquet" for n, path in names.items()},
    }


def read(role):
    paths = {k: checked(path, PINS[role][k]) for k, path in sources(role).items()}
    with np.load(paths.pop("head"), allow_pickle=False) as f:
        r, w, g = f["rank"], f["weight"], f["v13"][:, 0] - f["v13"][:, 1]
        size = f["valid"][:, :2].sum(1)
        have = size == 2
        require(np.isfinite(g[have]).all() and g[have].min() >= 0, "invalid gap")
        gap = np.where(have, np.searchsorted(np.quantile(g[have], [0.2, 0.4, 0.6, 0.8]), g), size + 5)
        require((r[size == 0] <= 0).all(), "empty answer")
    base = ((r > 0) & (r <= 25)) / np.maximum(r, 1)
    y = pl.scan_parquet(paths.pop("label"))
    labels = ["qid", "truth_key"]
    groups = {}
    if role == "w1":
        frame = y.collect()
        d = frame.with_columns(pl.Series("id", [opaque(s) for s in frame["uid"]])).sort("id")
        require(np.array_equal(base, d["v13_raw_window"]), "unmatched incumbent")
        c3 = d["v13_cls"].to_numpy() == "C3"
        groups = dict(members=~c3, masked=c3)
        for key in ("np", "e180", "pub"):
            for name, mask in list(groups.items())[:2]:
                cell = mask & (d["pool"].to_numpy() == key)
                if cell.any():
                    groups[f"{name}_{key}"] = cell
        labels.append("cls")
        d = d.rename({"v13_cls": "cls"}).select(labels)
    else:
        if role == "h1":
            y = y.filter(pl.col("panel") == "H1")
        d = y.select(labels).sort("qid").collect()
        with np.load(paths.pop("order"), allow_pickle=False) as f:
            require(np.array_equal(f["qid"], d["qid"]), "unmatched qid order")
    d = d.with_columns(pl.col("qid").cast(pl.Int64))
    ids = d["qid"].to_list()

    def subset(k, cols):
        part = pl.scan_parquet(paths.pop(k)).filter(pl.col("qid").is_in(ids)).select(cols).collect()
        require(part.height == part["qid"].n_unique() == len(ids), f"missing or duplicate {k}")
        return d.select("qid").join(
            part.with_columns(pl.col("qid").cast(pl.Int64)), on="qid", maintain_order="left"
        )

    require(subset("keys", labels).equals(d), "different answers or roles")
    names = ["v13", *paths]
    scores = np.column_stack([base, *(subset(k, ["qid", "rr"])["rr"].to_numpy() for k in names[1:])])
    require(np.isin(scores, np.r_[0, 1 / np.arange(1, 26)]).all(), "not literal RR")
    if role == "w1":
        paired = checked(
            DATA / EXTRAS["v159"] / "paired_vs_v8_526.parquet",
            "e2ffef65b45cc4d6c52141548c4c8dc5c9369a209ff51f9a8ee32776e80ec8e0",
        )
        paths["v159_pair"] = paired
        require(
            np.array_equal(scores[:, -1], subset("v159_pair", ["qid", "candidate_rr"])["candidate_rr"]),
            "different v15.9",
        )
    else:
        reference = {"h1": 0.58795, "np500": 0.81833}[role]
        require(abs(scores[:, names.index("su36")].mean() - reference) < 5.1e-6, "wrong su36")
    require(abs(w @ base - dict(w1=0.780506, h1=0.554422, np500=0.834846)[role]) < 5.1e-6, "wrong baseline")
    return SimpleNamespace(
        role=role,
        truth=d["truth_key"].to_numpy(),
        s=scores,
        w=w,
        names=names,
        groups=groups,
        gap=gap,
    )


def limits(x, y, target):
    """Extrema of E[y] at fixed E[x] over distributions on distinct x."""
    i, j = np.where((x[:, None] < x[None, :]) & (x[:, None] <= target) & (x[None, :] >= target))
    z = y[i] + (target - x[i]) * (y[j] - y[i]) / (x[j] - x[i])
    return [float(z.min()), float(z.max())]


def stress(base, uplift, w, reach):
    tail = (base > 0) & (base < 1)
    miss = base == 0
    mass = reach - 0.440
    t = (0.529 - 0.440) / mass
    x = base[tail]
    if not x.size or not x.min() < t < x.max():
        return None

    def tilt(b):
        return softmax(np.log(w[tail]) + b * x)

    weights = tilt(brentq(lambda b: tilt(b) @ x - t, -5000, 5000))
    cost = float(weights @ uplift[tail])
    rr = np.unique(x)
    gain = np.array([np.average(uplift[base == v], weights=w[base == v]) for v in rr])
    a, b = limits(rr, gain, t)
    absent = float(np.average(uplift[miss], weights=w[miss])) if miss.any() else None
    return dict(
        tail=mass * cost,
        ess=float(1 / (weights @ weights)),
        miss_n=int(miss.sum()),
        miss=(1 - reach) * absent if absent is not None else None,
        low=mass * a,
        high=mass * b,
    )


def summarize(s, w, names):
    w = w / w.sum()
    b = s[:, 0]
    best = s.max(1)
    out = {}
    for j, k in enumerate(names):
        delta = s[:, j] - b
        out[k] = dict(
            net=float(w @ delta),
            gross=float(w @ delta.clip(min=0)),
            damage=float(w @ (-delta).clip(min=0)),
            unique=float(w @ (best - np.delete(s, j, axis=1).max(1))),
        )
    return dict(
        n=len(w),
        base=float(w @ b),
        oracle=float(w @ best),
        miss=float(w @ ((b == 0) * best)),
        paid=float(w @ ((b > 0) * (best - b))),
        spoiled=int(((b == 1) & (s[:, 1:].max(1) < 1)).sum()),
        arms=out,
    )


def choose(target, panels):
    result = np.zeros_like(target.w)
    winners = []
    for q in np.unique(target.gap):
        values = []
        for p in panels:
            use = p.gap == q
            if p is not target:
                use &= ~np.isin(p.truth, target.truth)
            if not use.any():
                require(q >= 5, "empty source quintile")
                continue
            values.append(np.average(p.s[use, : len(NAMES)], axis=0, weights=p.w[use]))
        slot = np.mean(values, axis=0).argmax() if values else (NAMES.index("late3") if q == 5 else 0)
        winners.append(NAMES[slot])
        mask = target.gap == q
        result[mask] = target.s[mask, slot]
    return dict(choices=winners, gain=float(target.w @ (result - target.s[:, 0])))


def evaluate(p, others):
    s = p.s[:, : len(NAMES)]
    report = summarize(s, p.w, NAMES)
    report["stress"] = {
        str(k): stress(s[:, 0], s.max(1) - s[:, 0], p.w, k) for k in (0.70149, 0.78944, 0.888)
    }
    report["local"] = choose(p, [p])
    if others:
        report["transfer"] = choose(p, others)
    if p.groups:
        report["extended"] = summarize(p.s, p.w, p.names)
        report["empty"] = summarize(p.s[p.gap == 5], p.w[p.gap == 5], p.names)
        report["groups"] = {k: summarize(p.s[m], p.w[m], p.names) for k, m in p.groups.items()}
    print(p.role, report["base"], report["oracle"], report["stress"], flush=True)
    return report


def main(scope, profile):
    require(
        np.allclose(limits(np.array([0.1, 0.2, 0.3]), np.array([1.0, 0.0, 1.0]), 0.2), [0.0, 1.0]),
        "wrong bounds",
    )
    panels = [read(k) for k in (["h1"] if profile else LABELS)]
    reports = {p.role: evaluate(p, [q for q in panels if q is not p]) for p in panels}
    ROOT.mkdir(exist_ok=True)
    out = ROOT / ("profile.json" if profile else "report.json")
    report = dict(
        scope=scope.report(),
        process=usage.process(),
        inputs=PINS,
        reports=reports,
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        allow_evaluation=False,
        promotion=False,
    )
    with out.open("x") as f:
        json.dump(report, f, allow_nan=False, sort_keys=True, indent=2)
    out.chmod(0o444)
    print(out, hashlib.sha256(out.read_bytes()).hexdigest(), report["process"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true")
    with usage.Scope() as scope:
        main(scope, parser.parse_args().profile)
