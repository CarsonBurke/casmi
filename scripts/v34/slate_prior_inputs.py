"""Project archived OOF score components on the exact Direct slate without grading.

Run via cpujob from the repository root. The issuer reads only numeric OOF
packets, prediction columns, proposal identities and preassigned selectors.
Neither full-data coefficients nor a judge file enter the projection.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.discovery import arbitrate, choice_inputs, choice_model, choice_observations, direct_issue
from scripts.posterior import domains, prepare
from scripts.v34 import slate_inputs, slate_judge_inputs
from scripts.v34 import slate_prior as prior
from scripts.v34.slate_prior import require, sha

DATA = Path("data")
LIBRARIES = tuple(sorted((*domains.LIBRARIES, "other")))
PRIMARY = "v32_full_run_20261211/part5_v32_zeroshot_dropalt_export/v32_zs_dropalt_oof_scores.parquet"
KEY = ["uid", "metric_key"]
SLOT = ["uid", "mk"]


def library_folds(ids):
    """Reproduce acquisition-defined holdouts, using library labels only to select packet rows."""

    def read(path, *names):
        return pl.read_parquet(checked(DATA / path, domains.INPUTS[path]), columns=list(names))

    queries = read(domains.Q, "mol_id", "spectra").with_row_index("qid")
    scans = read(domains.S, "mol_id", "lib", "domain", "mode", "precursor_mz")
    lib = domains.acquisition_axes(queries, scans)["library"]
    mapping = dict(zip(queries["mol_id"], lib, strict=True))
    require(len(queries) == len(mapping), "ambiguous library selector")
    index = np.array([LIBRARIES.index(mapping[int(uid.split(":")[1])]) for uid in ids])
    require(set(index) == set(range(len(LIBRARIES))), "changed library coverage")
    return index


def search_terms(primary, components, slots):
    """Match winning raw drawings. Counterfactual ranks include *all* distinct raw-search keys."""
    require(
        not any(components.null_count().row(0))
        and components["is_c3"].dtype == pl.Boolean
        and np.isfinite(components.select("score", *prior.SEARCH).to_numpy()).all(),
        "invalid primary components",
    )
    data = primary.join(components, on=KEY, how="left", validate="1:1", suffix="_oof")
    require(
        not data["score_oof"].null_count()
        and data["score"].equals(data["score_oof"])
        and data["is_c3"].cast(pl.Boolean).equals(data["is_c3_oof"]),
        "changed primary drawing or source",
    )
    total = sum(data[k] for k in prior.SEARCH)
    error = float((data["score"] - total).abs().max())
    require(error < 1e-11, "primary decomposition drift")
    # No subtraction on residual columns. Recompute both the canonical best and
    # the query maximum, including competitors outside the retained top 25.
    cleared = (
        data.group_by(SLOT)
        .agg(clear=(pl.col("ll_E") + pl.col("c1_term")).max())
        .with_columns(
            rank=pl.col("clear").rank("average", descending=True).over("uid"),
            gap=pl.col("clear").max().over("uid") - pl.col("clear"),
        )
    )
    rows = (
        slots.select("uid", "metric_key", "mk", "score", "writer_formula")
        .join(
            data.select(*KEY, "mk", "score", "formula", "is_c3", *prior.SEARCH),
            on=[*KEY, "mk", "score"],
            how="left",
            maintain_order="left",
            validate="m:1",
        )
        .join(cleared, on=SLOT, how="left", maintain_order="left", validate="m:1")
    )
    search = rows["score"].is_not_null()
    for name in (*prior.SEARCH, "is_c3", "rank", "gap", "clear"):
        require(search.equals(rows[name].is_not_null()), f"unbound {name}")
    formula = rows.select(pl.coalesce("formula", "writer_formula")).to_series()
    require(not formula.null_count(), "missing formula")
    values = {k: rows[k].fill_null(0).to_numpy() for k in prior.SEARCH}
    values.update(
        generated=rows["is_c3"].fill_null(1).cast(pl.Boolean).to_numpy(),
        formula_id=slate_inputs.formula_groups(formula.to_numpy()),
        is_search=search.to_numpy(),
    )
    clear = rows["clear"].fill_null(0).to_numpy()
    origin = np.column_stack(
        (-np.log(rows["rank"].fill_null(1).to_numpy()), -np.log1p(rows["gap"].fill_null(0).to_numpy()))
    )
    return values, clear, origin, error


def project_primary(ids, slots):
    path = prepare.CANON
    primary = (
        pl.scan_parquet(checked(DATA / "tmp" / path, prepare.INPUTS[path]))
        .filter((pl.col("is_alt_precursor_hyp") == 0) & pl.col("uid").is_in(ids.implode()))
        .select(*KEY, "mk", "score", "formula", "is_c3")
        .collect()
    )
    components = pl.read_parquet(
        checked(DATA / "tmp" / PRIMARY, prior.PRIMARY),
        columns=[*KEY, "score", "is_c3", *prior.SEARCH],
    )
    return search_terms(primary, components, slots)


def issue(packet, selectors, data, x, clear, clear_rank):
    """Keep proposal availability fixed. The two search features change under prior clearing."""
    obj = json.loads(packet)
    require(direct_issue.pack_weights(obj["direct"], obj["global"]) == packet, "malformed Direct packet")
    weights = np.asarray(obj["direct"])
    require(
        selectors.shape == data["start"].shape
        and selectors.dtype == np.int64
        and np.all((selectors >= 0) & (selectors < len(weights))),
        "invalid fold selection",
    )
    owner = data["owner"]
    modeled = np.logical_or.reduceat(data["channel"] != 0, data["start"])[owner]
    fold_by_slot = selectors[owner]
    direct = data["fallback"].copy()
    direct_clear = np.where(modeled, 0, clear)
    terms = np.empty_like(x)
    for fold in np.unique(selectors):
        idx = np.flatnonzero(fold_by_slot == fold)
        supported = modeled[idx]
        block = x[idx]
        block[~supported] = 0
        w = weights[fold]
        terms[idx] = block * w
        # Same matrix product and fold partitioning as choice_attribution.reconstruct.
        direct[idx] += block @ w
        block[supported, :2] = clear_rank[idx[supported]]
        direct_clear[idx] += block @ w
    return dict(
        terms=terms,
        direct=direct,
        direct_clear=direct_clear,
        source=terms[:, 2] + terms[:, 4],
        proposal=terms[:, :6].sum(1),
    )


def project():
    ids, census, keys, table, _ = choice_inputs.inputs()
    owner = census.owner[census.retain]
    start = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    require(
        ids.gather(owner).equals(table["uid"])
        and np.array_equal(table["mk"].to_numpy(), keys[census.retain]),
        "wrong retained keys",
    )
    slots = choice_observations.slot_hash(table["uid"], table["mk"])
    with np.load(checked(choice_observations.TARGET, prior.OBSERVATIONS), allow_pickle=False) as z:
        require(z["slots"].item() == slots, "wrong observation order")
        inverse = z["direct"][:, :4].astype(float)
    origin = census.x[census.retain, :6].copy()
    channel = (origin[:, 4] + 2 * origin[:, 2]).astype(np.uint8)
    del census, keys
    data, clear, clear_rank, error = project_primary(ids, table)
    require(np.array_equal(channel != 2, data["is_search"]), "changed search availability")
    physical = table.select("log_p_ppm", "log_p_iso", "log_L_E").to_numpy()
    search = data["is_search"]
    require(
        np.array_equal(np.isfinite(physical), np.broadcast_to(search[:, None], physical.shape)),
        "wrong spectrum coverage",
    )
    np.testing.assert_allclose(inverse[search, 0], table["s_ret"].to_numpy()[search], atol=3e-5, rtol=0)
    x = np.empty((len(owner), len(direct_issue.DIRECT)))
    x[:, :6] = origin
    require(direct_issue.DIRECT == direct_issue.GLOBAL + choice_model.DIRECT, "changed Direct feature order")
    for a, b in zip(start, np.r_[start[1:], len(owner)], strict=True):
        x[a:b, 6:] = choice_model.direct(inverse[a:b], physical[a:b], origin[a:b])
    fallback = ~np.logical_or.reduceat(channel != 0, start)[owner]
    data.update(
        owner=owner,
        start=start,
        channel=channel,
        origin=origin,
        fallback=np.where(fallback, table["score"].to_numpy(), 0),
        flat=np.zeros(len(owner)),
        catalogue=np.where(data["generated"], 0, data["log_pi"]),
        balanced=prior.balanced(start, data["generated"], data["log_pi"]),
    )
    axes = dict(panel=slate_judge_inputs.panel_folds(ids), libraries=library_folds(ids))
    for name, suffix in (("panel", ""), ("libraries", "_library")):
        package = arbitrate.ROOT / "direct_issue" / f"full_{name}.json"
        packet = checked(package, prior.PACKETS[name]).read_bytes()
        outputs = issue(packet, axes[name], data, x, clear, clear_rank)
        data.update({k + suffix: a for k, a in outputs.items()})
    prior.validate(data)
    layout = json.loads(checked(slate_inputs.ROOT / "receipt.json", prior.PROJECTION).read_bytes())
    require(layout["slots"] == slots, "wrong slate order")
    for name in ("start", "owner", "formula_id", "generated"):
        file = name + ".npy"
        other = np.load(checked(slate_inputs.ROOT / file, layout["files"][file]), allow_pickle=False)
        require(np.array_equal(data[name], other), f"wrong slate {name}")
    return data, dict(
        slots=slots,
        owners=sha("\n".join(ids).encode()),
        selectors={name: prior.array_sha(a) for name, a in axes.items()},
        counts=dict(
            owners=len(ids),
            slots=len(owner),
            fallback=int(fallback[start].sum()),
            channels=np.bincount(channel).tolist(),
            generated_by_channel=np.bincount(channel[data["generated"]]).tolist(),
        ),
        max_primary_error=error,
        max_direct_error=max(
            float(np.max(np.abs(data["terms" + suffix].sum(1) + data["fallback"] - data["direct" + suffix])))
            for suffix in ("", "_library")
        ),
    )


def publish():
    require(not prior.ROOT.exists(), "prior projection already exists")
    modules = (
        arbitrate,
        choice_inputs,
        choice_observations,
        choice_model,
        direct_issue,
        domains,
        prepare,
        slate_inputs,
        slate_judge_inputs,
        prior,
    )
    paths = (
        prepare.CANON,
        f"{prepare.SPLIT}/{prepare.TEST}/panel_meta.json",
        f"{prepare.SPLIT}/{prepare.TEST}/assembled_candidates.parquet",
        f"{prepare.SCORE}/oof_{prepare.TEST}.parquet",
    )
    with Scope() as scope:
        data, stats = project()
    with TemporaryDirectory(dir=prior.ROOT.parent) as tmp:
        stage = Path(tmp) / "sealed"
        stage.mkdir()
        np.savez(stage / "prior.npz", **data)
        receipt = dict(
            schema=prior.SCHEMA,
            direction="higher",
            allow_promotion=False,
            primary=prior.PRIMARY,
            projection=prior.PROJECTION,
            observations=prior.OBSERVATIONS,
            packets=prior.PACKETS,
            features=direct_issue.DIRECT,
            channels=prior.SOURCES,
            libraries=LIBRARIES,
            arrays={name: prior.array_sha(a) for name, a in data.items()},
            predictions=sha((stage / "prior.npz").read_bytes()),
            writer=arbitrate.RELEASE,
            writer_features=choice_inputs.WRITER_FP,
            inputs={k: prepare.INPUTS[k] for k in paths}
            | {k: domains.INPUTS[k] for k in (domains.Q, domains.S)},
            code=sha(Path(__file__).read_bytes()),
            sources={m.__name__: sha(Path(m.__file__).read_bytes()) for m in modules},
            usage=process(),
            scope=scope.report(),
            **stats,
        )
        raw = json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
        (stage / "receipt.json").write_bytes(raw)
        prior.load(sha(raw), root=stage)
        os.rename(stage, prior.ROOT)
    print(json.dumps({**stats, "receipt_sha": sha(raw), "usage": process(), "scope": scope.report()}))


if __name__ == "__main__":
    publish()
