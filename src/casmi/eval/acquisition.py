"""Freeze acquisition weights before scoring. Run under cpujob from the main checkout.

The downloadable test is a training-copy control. The host margins are a
scenario for the entire scoring set, with no public split information.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.kaggle.protocol_panel import HOST_DESCRIPTION_SHA256, HOST_MEDIAN_DA, acquisition_cells
from scripts.posterior import domains
from scripts.posterior.prepare import INPUTS, PANEL
from scripts.v33.masked_policy import opaque

ROOT = Path("tmp/acquisition_shift_20261211")
OFFICIAL = "raw/competition/test.parquet"
SOURCE = "tmp/v33_masked_20261211/inputs/test.parquet"
COPIES = "roster/v2/test/copies.parquet"
LIB = "library/spectra_store/meta.parquet"
TEST_META = "roster/v2/test/spectra_store/meta.parquet"
TEST_BAGS = "roster/v2/test/queries.parquet"
PINS = {
    OFFICIAL: "2fa29c4aa06e93b48e0cd6619fd2de3f4e956f0019d242141678b7287f2b43e0",
    SOURCE: "5dc3249ff6d79ea3a84676e20cbc040b19e3ec06a0ed3c131ca6382b32d55d92",
    COPIES: "0b35c67f5b4be2745b0ea9fd3e55d2bb997479dcde95b2f46b59576ccf16590e",
    LIB: "97b1853a692f3f7b89da5bdc7e6ad21632d819a0e057af64ac3ad31faac6d4c3",
    TEST_META: "032cc764a405e7733811329f65d19c6ce64c2a15fe0940d9b2a6218d894d091e",
    TEST_BAGS: "5d659084f7194472105f3d9117493e000b8be31595257d9b31efab5db765125d",
    f"tmp/{PANEL}": INPUTS[PANEL],
    **{k: domains.INPUTS[k] for k in (domains.Q, domains.S, domains.FRAME)},
}
CELL = ("scans", "band", "has_positive", "has_negative", "multi_pmz")
FEATURES = (
    "log_mass",
    "log_scans",
    "single",
    "has_positive",
    "has_negative",
    "has_sodium",
    "has_ce",
    "multi_pmz",
    "log_peaks",
)
LIBRARIES = {"e180": "enveda-180", "np": "enveda-np-examples"}


def summarize(raw: pl.DataFrame) -> pl.DataFrame:
    """Sole feature projection for both test-format inputs."""
    key = "molecule_id"
    scans = raw.select(
        key,
        "adduct",
        "precursor_mz",
        instrument=pl.col("instrument_type").str.to_lowercase(),
        ce="collision_energy_ev",
        n_peaks=pl.col("ms2_mzs").list.len(),
    )
    require(
        not any(scans.drop("ce").null_count().row(0))
        and scans["precursor_mz"].is_finite().all()
        and scans["n_peaks"].min() > 0,
        "incomplete acquisition",
    )
    span = scans.group_by(key).agg(
        multi_pmz=(pl.col("precursor_mz").max() - pl.col("precursor_mz").min()) > 0.01
    )
    bags = acquisition_cells(scans, key).join(span, on=key, validate="1:1", maintain_order="left")
    require(
        bags["unknown_adducts"].sum() == 0
        and not any(bags.null_count().row(0))
        and (bags["query_mass"] > 0).all(),
        "unsupported acquisition",
    )
    return bags.with_columns(
        instrument=pl.col("instrument").list.join("+"),
        log_mass=pl.col("query_mass").log(),
        log_scans=pl.col("scans").cast(pl.Float64).log(),
        single=pl.col("scans") == 1,
        log_peaks=pl.col("median_peaks").log1p(),
    )


def inputs(data: Path):
    paths = {k: checked(data / k, sha) for k, sha in PINS.items()}

    def raw(k):
        return pl.read_parquet(
            paths[k],
            columns=[
                "molecule_id",
                "adduct",
                "precursor_mz",
                "instrument_type",
                "collision_energy_ev",
                "ms2_mzs",
            ],
        )

    public = raw(OFFICIAL)
    visible = summarize(public)
    source = summarize(raw(SOURCE))
    # Roster indices follow test scan order. Verify this before deduplicating.
    copies = pl.read_parquet(paths[COPIES]).sort("scan")
    owners = pl.read_parquet(paths[TEST_BAGS]).explode("spectra", empty_as_null=True).sort("spectra")
    test = pl.read_parquet(paths[TEST_META], columns=["adduct", "precursor_mz", "n_peaks"])
    require(
        public.height == copies.height == copies["lib_row"].n_unique() == 1213
        and np.array_equal(copies["scan"], np.arange(public.height))
        and owners["spectra"].equals(copies["scan"])
        and owners["molecule_id"].equals(public["molecule_id"])
        and test.select("adduct", "precursor_mz").equals(public.select("adduct", "precursor_mz"))
        and visible.height == 400
        and (visible["instrument"] == "timstof").all(),
        "changed copy alignment",
    )
    clean_peaks = test["n_peaks"]
    visible_clean = public.select(
        "molecule_id",
        raw=pl.col("ms2_mzs").list.len(),
        clean=clean_peaks,
    )
    changed = int((visible_clean["raw"] != visible_clean["clean"]).sum())
    # Match the cleaned source representation for the peak sensitivity only.
    counts = visible_clean.group_by("molecule_id").agg(pl.col("clean").median()).sort("molecule_id")
    require(counts["molecule_id"].equals(visible["molecule_id"]), "bad peak alignment")
    visible = visible.with_columns(log_peaks=counts["clean"].log1p())

    def metadata(k):
        cols = ["lib", "adduct", "precursor_mz", "n_peaks", "domain"]
        return pl.read_parquet(paths[k], columns=cols)[copies["lib_row"].to_numpy()]

    library = metadata(LIB)
    require(
        library.equals(metadata(domains.S)) and (library["lib"] == LIBRARIES["e180"]).all(),
        "copy rows no longer align to Enveda-180",
    )
    panel = pl.read_parquet(paths[f"tmp/{PANEL}"], columns=["uid", "family"]).sort("uid")
    ids = np.asarray([opaque(u) for u in panel["uid"]])
    keep = np.isin(ids, source["molecule_id"].to_numpy())
    require(source.height == keep.sum() == 845 and len(set(ids)) == len(ids), "changed development roster")
    source = pl.DataFrame({"molecule_id": ids[keep]}).join(
        source, on="molecule_id", validate="1:1", maintain_order="left"
    )
    # Resolve both family maps before selecting the 845 or dropping relatives.
    q = pl.read_parquet(paths[domains.Q], columns=["mol_id", "spectra"]).with_row_index("qid")
    frame = pl.read_parquet(paths[domains.FRAME], columns=["qid", "family"]).sort("qid")
    require(frame["qid"].equals(q["qid"]) and q["mol_id"].n_unique() == 2750, "changed W1 map")
    index = {m: i for i, m in enumerate(q["mol_id"])}
    views = np.asarray([index[int(uid.split(":")[1])] for uid in panel["uid"]])
    family = domains.family_union(frame["family"].to_numpy(), views, panel["family"])
    exact = views[keep]
    require(len(np.unique(exact)) == source.height, "duplicate source owner")
    shared = (
        q.select("qid", "spectra")
        .explode("spectra", empty_as_null=True)
        .join(copies, left_on="spectra", right_on="lib_row", validate="1:1")
    )
    drop = np.isin(family[exact], family[shared["qid"].to_numpy()])
    rows = pl.read_parquet(paths[domains.S], columns=["mol_id", "lib", "domain", "mode", "precursor_mz"])
    ordered = q[exact].drop("qid").with_row_index("qid")
    axes = domains.acquisition_axes(ordered, rows)
    # The archived domain grouping calls mixed-instrument bags "other".
    instrument = source["instrument"].replace_strict(
        {k: k for k in ("timstof", "qtof", "orbitrap")}, default="other"
    )
    require(
        axes["instrument"].equals(instrument) and source["scans"].equals(q[exact]["spectra"].list.len()),
        "archived bag alignment changed",
    )
    audit = dict(
        visible_training_copy_scans=copies.height,
        visible_cleaned_peak_counts_changed=changed,
        shared_w1_scans=shared.height,
        shared_w1_owners=shared["qid"].n_unique(),
        purged_visible_source_owners=int(drop.sum()),
        purged_visible_source_families=len(set(family[exact][drop])),
    )
    return source, visible, family[exact], axes["library"].to_numpy(), drop, audit


def folds(groups: np.ndarray, rng, n=5):
    unique, inv = np.unique(groups, return_inverse=True)
    require(len(unique) >= n, "insufficient independent groups for ratio")
    return (rng.permutation(len(unique)) % n)[inv]


def log_ratio(x, tx, groups, targets):
    """OOF log p(target features)/p(source features) with equal class priors."""
    x, tx = np.asarray(x, float), np.asarray(tx, float)
    require(
        len(groups) == len(x) and len(targets) == len(tx) and not np.intersect1d(groups, targets).size,
        "overlapping or missing split groups",
    )
    rng = np.random.default_rng(20261211)
    fold = np.r_[folds(groups, rng), folds(targets, rng)]
    design = np.vstack([x, tx])
    domain = np.arange(len(design)) >= len(x)
    pred = np.empty(len(design))
    for k in np.unique(fold):
        train = fold != k
        scale = StandardScaler().fit(design[train])
        model = LogisticRegression(C=1, class_weight="balanced", max_iter=500, tol=1e-8)
        model.fit(scale.transform(design[train]), domain[train])
        require(model.n_iter_.max() < model.max_iter, "density fit did not converge")
        pred[~train] = model.decision_function(scale.transform(design[~train]))
    return pred[: len(x)], float(roc_auc_score(domain, pred))


def normalize(w):
    w = np.asarray(w, float)
    require(
        w.ndim == 1 and w.size and np.isfinite(w).all() and w.min() >= 0 and w.max() > 0, "invalid weights"
    )
    return w / w.sum()


def host_design(scans, low_mass, mean):
    """Center constraints as E[x] = 0 (mass and optional mean), then E[x] <= 0 (median)."""
    scans = np.asarray(scans, float)
    low_mass = np.asarray(low_mass, float)
    require(
        scans.ndim == 1
        and scans.size > 0
        and low_mass.shape == scans.shape
        and np.all(np.floor(scans) == scans)
        and np.isin(low_mass, [0, 1]).all()
        and np.all((scans >= 1) & (scans <= 16)),
        "bad host support",
    )
    columns = [low_mass - 0.5]
    if mean is not None:
        columns.append(scans - mean)
    n_eq = len(columns)
    return np.column_stack([*columns, (scans < 3) - 0.5, (scans > 3) - 0.5]), n_eq


def host_weights(scans, low_mass, mean=3.75):
    """Minimum-KL weights subject to reported host margins, when attainable."""
    x, eq = host_design(scans, low_mass, mean)

    def dual(theta):
        scores = x @ theta
        f = logsumexp(scores)
        return f, np.exp(scores - f) @ x

    result = minimize(
        dual,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * eq + [(None, 0)] * (x.shape[1] - eq),
        options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 500},
    )
    scores = x @ result.x
    w = np.exp(scores - logsumexp(scores))
    d = w @ x
    require(
        result.success and np.max(abs(d[:eq])) < 1e-7 and d[eq:].max() < 1e-7,
        "infeasible or unconverged host margins",
    )
    return normalize(w)


def ess(w, family):
    w = normalize(w)
    _, inv = np.unique(family, return_inverse=True)
    grouped = np.bincount(inv, weights=w)
    return dict(
        owners=int((w > 0).sum()),
        families=int((grouped > 0).sum()),
        owner_ess=float(1 / (w @ w)),
        family_ess=float(1 / (grouped @ grouped)),
        max_owner=float(w.max()),
        max_family=float(grouped.max()),
    )


def coverage(source, target, family):
    """Joint cell support counts independent source families, retaining all targets."""
    distinct = (
        source.select(CELL)
        .with_columns(family=pl.Series(family))
        .group_by(CELL)
        .agg(n_family=pl.col("family").n_unique())
    )
    rows = target.select(CELL).join(distinct, on=CELL, how="left").fill_null(0)
    n = rows["n_family"]
    return dict(
        n=rows.height,
        unsupported=int((n == 0).sum()),
        below_five=int((n < 5).sum()),
        cells=rows.group_by(*CELL, "n_family").len().sort(CELL).to_dicts(),
    )


def profiles(bags, w):
    w = normalize(w)
    scans = bags["scans"].to_numpy()
    return dict(
        mean_scans=float(w @ scans),
        below_three=float(w @ (scans < 3)),
        above_three=float(w @ (scans > 3)),
        high_mass=float(w @ bags["heavy"].to_numpy()),
        low_mass=float(w @ (bags["query_mass"].to_numpy() <= HOST_MEDIAN_DA)),
        max_scans=int(scans[w > 0].max()),
    )


def estimate(source, visible, family, library, drop):
    tims = source["instrument"].to_numpy() == "timstof"
    eligible = tims & source["query_mass"].is_between(157, 1159).to_numpy()
    eligible &= source["scans"].is_between(1, 16).to_numpy()
    all_q = np.ones(source.height, bool)
    scores, audit = {}, {}

    def add(name, mask, values=None):
        w = np.zeros(source.height)
        w[mask] = normalize(np.ones(mask.sum()) if values is None else values)
        scores[name] = w
        audit[name] = {
            **ess(w, family),
            **profiles(source, w),
            "library": {k: float(w[library == k].sum()) for k in np.unique(library).tolist()},
        }

    add("uniform", all_q)
    add("sensor", tims)
    add("eligible", eligible)
    for name, mean in [("host", 3.75), ("no_mean", None), ("mean3", 3), ("mean35", 3.5), ("mean4", 4)]:
        try:
            w = host_weights(
                source["scans"].to_numpy()[eligible],
                source["query_mass"].to_numpy()[eligible] <= HOST_MEDIAN_DA,
                mean,
            )
        except ValueError as exc:
            audit[name] = {"error": str(exc)}
        else:
            add(name, eligible, w)
    library_masks = {k: tims & (library == v) for k, v in LIBRARIES.items()}
    require(
        np.array_equal(tims, np.logical_or.reduce(list(library_masks.values()))), "unexpected tims source"
    )
    transfers = {}

    def ratio(name, mask, target, target_groups):
        src = source.filter(pl.Series(mask))
        obs = coverage(src, target, family[mask])
        x = src.select(FEATURES).to_numpy().astype(float)
        tx = target.select(FEATURES).to_numpy().astype(float)
        std = np.vstack([x, tx]).std(axis=0)

        def gaps(w):
            d = normalize(w) @ x - tx.mean(axis=0)
            return dict(zip(FEATURES, (d / np.where(std > 0, std, 1)).tolist(), strict=True))

        add(name + "_base", mask)
        obs["standardized_gap"] = {name + "_base": gaps(np.ones(mask.sum()))}
        obs["target"] = profiles(target, np.ones(len(target)))
        for extra in (False, True):
            k = len(FEATURES) if extra else len(FEATURES) - 1
            pred, auc = log_ratio(x[:, :k], tx[:, :k], family[mask], target_groups)
            obs["auc_peaks" if extra else "auc"] = auc
            for cap in [10] if extra else [5, 10, 20]:
                label = name + ("_peaks" if extra else f"_{cap}")
                w = np.exp(np.minimum(pred, np.log(cap)))
                add(label, mask, w)
                audit[label]["n_capped"] = int((pred > np.log(cap)).sum())
                obs["standardized_gap"][label] = gaps(w)
        transfers[name] = obs

    for k, target in library_masks.items():
        train = tims & ~np.isin(family, family[target])
        ratio("to_" + k, train, source.filter(pl.Series(target)), family[target])
        add(k + "_target", target)
    visible_owners = -1 - np.arange(visible.height)
    ratio("visible", tims & ~drop, visible, visible_owners)
    for k, src in library_masks.items():
        ratio("visible_from_" + k, src & ~drop, visible, visible_owners)

    # Keep enough grouping information for conditional sensitivity only. No
    # score, truth or library fields are needed to apply these frozen vectors.
    weights = source.select("molecule_id", *CELL).with_columns(
        family=pl.Series(family),
        **{k: pl.Series(w) for k, w in scores.items()},
    )
    return weights, {"weights": audit, "transfers": transfers}


def main():
    data = Path("data")
    out = data / ROOT
    source, visible, family, library, drop, audit = inputs(data)
    weights, info = estimate(source, visible, family, library, drop)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "weights.parquet"
    if dest.exists():
        require(pl.read_parquet(dest).equals(weights), "refusing to replace changed frozen weights")
    else:
        weights.write_parquet(dest)
    digest = file_digest(dest)
    info.update(
        audit=audit,
        hosts=HOST_DESCRIPTION_SHA256,
        pins=PINS,
        frozen=digest,
        usage=process(),
    )
    (out / "diagnostics.json").write_text(json.dumps(info, allow_nan=False, indent=2) + "\n")
    print(json.dumps({"frozen": digest, "audit": audit, "usage": info["usage"]}))


if __name__ == "__main__":
    main()
