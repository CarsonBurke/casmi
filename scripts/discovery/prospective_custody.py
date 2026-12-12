"""Private assignment of source IDs to metric keys after the immutable raw scan projection."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.cache import CACHE, ValueStore
from casmi.chem import morgan_cache
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery import panel_allowlist, panel_inner_folds
from scripts.discovery import panel_capacity_cohort as cohort
from scripts.discovery import prospective_frame as source
from scripts.discovery.prospective_frame import require, sha

FRAME_SHA = "2ba3592b99f9df39b5bda91c559b2cfe6ff8511ec7b4d3371d1a2284745eff05"
DATA = Path("data")
TMP = DATA / "tmp"
STRUCTURES = DATA / "corpus/structures.parquet"
CORRECTED = TMP / "inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet"
META = DATA / "corpus/spectra_store/meta.parquet"
SCAFFOLDS = TMP / "aligned_20261116/agents/novel-eval/corpus_murcko.parquet"
COPIES = TMP / "omni_np_v4_20261125/corpus/copy-components.npz"
MIRRORS = (
    DATA
    / "library/mirrors/v1_build0.005_tol0.001_icos0.99_n4_prec1.5/mz.npy.2204481296.1794199880975976289/group.npy"
)
PRETRAIN = TMP / "pretrain_slates_20261211/owners_selected.parquet"
H2 = DATA / "splits/h2_embargo_mask_library_open_v2.npy"
HISTORICAL = DATA / "splits/train_excluded_mols.npy"
PINS = {
    STRUCTURES: "487733202f37cf89ad7abd87a7c412099667f231774ea04e5d59abd653775aab",
    CORRECTED: "9e194dab95839da17b5dd011f35d22fc2cf996489b19d719cf7b31c77e0a5ca5",
    META: panel_allowlist.METADATA_SHA,
    SCAFFOLDS: "8026c25cd8a1abf0779109b38fd71958f909839813bc1b74233c179b672a453b",
    COPIES: "e2a76cb7935618d0f6451750c20eaa9be2bacae1c3eac1b8b853b63014b48aa1",
    MIRRORS: "b1e2d37b6e472e631e613a38faa05832b9ccc55c517482a246c22644e2d41910",
    PRETRAIN: "8436b1957b4d7c4dae7ef445e1841942d6b594fd4db44867cbb1456281683205",
    H2: "43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70",
    HISTORICAL: "38540b95c9c3c925299d83fa6fd76f9eb40acb23123f72a361c497f117e50b84",
    cohort.ROLES: "490cf149f65bff0756e70b697dd71ec23455148b2e4553219adf7b0fcb1a30f3",
}
N = 274194
NAMES = tuple(source.EXPECTED)


def bound(path, pin):
    raw = path.read_bytes()
    require(not path.is_symlink() and hashlib.sha256(raw).hexdigest() == pin, "wrong physical source")
    return raw


def frame(*, rehash=True):
    receipt = json.loads(bound(source.FRAME / "frame.json", FRAME_SHA))
    require(
        sha(source.__file__) == receipt["producer"]
        and source.RAW.stat().st_size == receipt["raw_bytes"]
        and source.RAW.stat().st_mtime_ns == receipt["raw_mtime_ns"],
        "changed acquisition or frame",
    )
    if rehash:
        require(
            source.physical_digest(source.RAW) == (receipt["sha256"], receipt["bytes"]),
            "changed raw observations",
        )
    rows = np.frombuffer(bound(source.FRAME / "ids", receipt["physical"]), "<u4")
    origin = np.frombuffer(bound(source.FRAME / "origin", receipt["source"]), "u1")
    require(
        len(rows) == len(origin) == sum(source.EXPECTED.values()) and (rows[1:] > rows[:-1]).all(),
        "incomplete acquisition roster",
    )
    return rows, origin


def metadata():
    for path, pin in PINS.items():
        require(sha(path) == pin, "stale custody source " + str(path))
    owners = pl.read_parquet(
        STRUCTURES, columns=["mol_id", "key", "train_ik14s", "smiles", "formula", "mass", "n_heavy"]
    )
    corrections = pl.read_parquet(CORRECTED, columns=["mol_id", "key", "metric_key"])
    scaffolds = pl.read_parquet(SCAFFOLDS)
    owners = (
        owners.join(corrections, on=["mol_id", "key"], validate="1:1")
        .join(scaffolds, on="mol_id", validate="1:1")
        .sort("mol_id")
    )
    require(np.array_equal(owners["mol_id"].to_numpy(), np.arange(N)), "changed metric axis")
    return owners


def labels(rows, owners):
    # Membership is determined by the raw alias, never by the post-filtered spectrum store.
    aliases = (
        owners.select("mol_id", "train_ik14s")
        .explode("train_ik14s", empty_as_null=False)
        .drop_nulls()
        .group_by("train_ik14s")
        .agg(
            pl.when(pl.col("mol_id").n_unique() == 1)
            .then(pl.col("mol_id").first())
            .otherwise(None)
            .alias("mol_id")
        )
    )
    roster = pl.read_parquet(source.RAW, columns=["inchikey14"])[rows]
    mapped = roster.join(
        aliases,
        left_on="inchikey14",
        right_on="train_ik14s",
        how="left",
        maintain_order="left",
        validate="m:1",
    )
    return mapped["mol_id"].cast(pl.Int32).fill_null(-1).to_numpy()


def masks(owners):
    a = panel_inner_folds.Allocation()
    pretrain = pl.read_parquet(PRETRAIN, columns=["mol_id"])["mol_id"].to_numpy()
    all_ids = owners["mol_id"].to_numpy()
    with np.load(cohort.ROLES) as f:
        embargo = np.isin(all_ids, f["mol_id"])
    return dict(
        fit=np.isin(all_ids, a.owners[a.fold != 0]),
        development=np.isin(all_ids, a.owners[a.fold == 0]),
        protected=embargo & ~np.isin(all_ids, a.owners),
        pretrain=np.isin(all_ids, pretrain),
        h2=np.load(H2, allow_pickle=False)[:N],
        historical=np.isin(all_ids, np.load(HISTORICAL, allow_pickle=False)),
    )


def present(owners):
    names = owners["smiles"]
    grid = graph_cache()
    store = DigestStore()
    store.check()
    graph = names.to_frame().join(
        grid.found(names), on="smiles", how="left", maintain_order="left", validate="m:1"
    )
    rows = graph["row"].cast(pl.Int64).fill_null(-1).to_numpy()
    known = (rows >= 0) & (rows < len(store))
    skeleton = np.zeros(len(rows), np.uint64)
    skeleton[known] = store.skeleton[rows[known]]
    packed = morgan_cache().found(names)
    fp = names.is_in(packed["smiles"].implode()).to_numpy()
    np_prior = ValueStore(CACHE / "np_score_rdkit", {"np_score": pl.Float64}).get(names)
    scores = (
        names.to_frame()
        .join(np_prior, on="smiles", how="left", maintain_order="left", validate="m:1")["np_score"]
        .to_numpy()
    )
    return skeleton, fp, scores


def profile():
    rows, origin = frame()
    owners = metadata()
    mapped = labels(rows, owners)
    groups = masks(owners)
    present_ids = np.unique(mapped[mapped >= 0])
    ids = np.unique(np.r_[present_ids, np.flatnonzero(groups["fit"])])
    subset = owners[ids]
    skeleton, fp, scores = present(subset)
    print(
        "Population",
        len(mapped),
        "owners",
        len(present_ids),
        "closure",
        len(ids),
        "skeleton",
        int((skeleton > 0).sum()),
        "morgan",
        int(fp.sum()),
        "np",
        np.isfinite(scores).sum(),
    )
    print("Owner metadata", dict(zip(owners.columns, owners.null_count().row(0), strict=True)))
    print("Roles", {k: int(v.sum()) for k, v in groups.items()})
    print("Key differences", int((owners["key"] != owners["metric_key"]).sum()))
    for i, name in enumerate(NAMES):
        active = mapped[origin == i]
        a = np.unique(active[active >= 0])
        print(
            name,
            len(active),
            "unresolved",
            int((active < 0).sum()),
            "owners",
            len(a),
            {k: int(v[a].sum()) for k, v in groups.items()},
        )
    print("Unresolved in FIT", int((~fp | ~(skeleton > 0))[groups["fit"][ids]].sum()))


if __name__ == "__main__":
    with usage.Scope() as scope:
        profile()
    print(usage.process(), scope.report())
