"""Prepare one globally thinned library and catalogue for raw v33 development.

Only test.parquet and the two numeric masks go to inference. The original
roster, identities and mappings remain with the external judge. The protocol
is insensitive to how a future model would have ranked the deleted rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.compile_cache import grant
from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from casmi.oof_folds import _build_ik14_ht, _lookup_ik14_ht
from casmi.usage import process

PANEL = "6acb7db99139e5f9200b355815ad34049c2a2025f18db1eb78febda11d14e6c6"
DATASET = Path("data/tmp/v33_joint_stage_20261211/dataset")
ROOT = Path("data/tmp/v33_masked_20261211")
STEP = 1 << 20


def opaque(uid: str) -> str:
    return hashlib.sha256(f"v33.raw.1/{uid}".encode()).hexdigest()[:20]


def population(data: Path) -> pl.DataFrame:
    panel, cells = roster(data)
    src = checked(data / "tmp/reach_vs_order_20261211/panel.parquet", PANEL)
    rows = pl.read_parquet(src).sort("uid")
    require(rows["uid"].equals(panel["uid"]), "wrong query order")
    exact = rows.filter(pl.Series(cells["v13_C1C2"] | cells["c3"]))
    require(
        exact.height == exact["truth_key"].n_unique() == 845
        and exact["masked_c3"].sum() == 238
        and exact["masked_c3"].equals(exact["is_c3_query"])
        and exact["masked_c3"].equals(exact["v13_cls"] == "C3")
        and (exact["v13_cls"] == "C1").sum() == 48,
        "changed evaluation population",
    )
    ids = [opaque(u) for u in exact["uid"]]
    require(len(set(ids)) == len(ids), "query ID collision")
    return exact.with_columns(pl.Series("id", ids)).sort("id")


def as_keys(seq) -> np.ndarray:
    """Identities have a fixed alphabet. Never truncate a malformed key."""
    if isinstance(seq, np.ndarray) and seq.dtype == np.dtype("S14"):
        return np.ascontiguousarray(seq)
    require(all(not x or len(x) == 14 for x in seq), "invalid source key length")
    return np.asarray([x or b"" for x in seq], dtype="S14")


def hits(column: np.ndarray, target: set[bytes]) -> np.ndarray:
    """Blocked positions across the full store, using the shared 14-byte index."""
    require(column.dtype == np.dtype("S14") and column.ndim == 1, "wrong key storage")
    require(bool(target) and all(len(v) == 14 for v in target), "invalid blocked identity")
    q = np.array(sorted(target), dtype="S14").view(np.uint8).reshape(-1, 14)
    ht = _build_ik14_ht(q)
    yes = np.ones(len(target), dtype=np.uint64)
    parts = []
    for start in range(0, len(column), STEP):
        block = np.ascontiguousarray(column[start : start + STEP]).view(np.uint8).reshape(-1, 14)
        parts.append(start + np.flatnonzero(_lookup_ik14_ht(block, *ht, yes)))
    return np.concatenate(parts) if parts else np.empty(0, np.int64)


def closure(initial: set[bytes], tables: list[tuple[np.ndarray, np.ndarray]]) -> set[bytes]:
    """Least fixed point across all raw-to-metric dictionaries, including conflicts."""
    reached, frontier = set(initial), set(initial)
    while frontier:
        adjacent = set()
        for a, b in tables:
            require(a.shape == b.shape, "misaligned alias table")
            adjacent.update(b[hits(a, frontier)].tolist())
            adjacent.update(a[hits(b, frontier)].tolist())
        adjacent.discard(b"")
        frontier = adjacent - reached
        reached.update(frontier)
    return reached


def matched_rows(pair, target):
    return np.union1d(hits(pair[0], target), hits(pair[1], target))


def verify_representatives(ident: np.ndarray, key_rows: np.ndarray, banned: np.ndarray) -> None:
    """Check both directions of the store's alias-class invariant."""
    require(np.isin(ident[banned], banned).all(), "incomplete identity closure")
    for offset in range(0, len(key_rows), STEP):
        rows = key_rows[offset : offset + STEP]
        duplicates = rows[np.isin(ident[rows], banned)]
        require(np.isin(duplicates, banned).all(), "unmasked alias of a blocked representative")


def skeleton_candidates(skeletons: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Prefilter on 20 low bits, then require the full digest to agree."""
    require(np.all(wanted != 0), "unresolved truth skeleton")
    mask = (1 << 20) - 1
    likely = np.zeros(mask + 1, bool)
    likely[wanted & mask] = True
    parts = []
    for offset in range(0, len(skeletons), STEP):
        x = skeletons[offset : offset + STEP]
        i = np.flatnonzero(likely[x & mask])
        parts.append(offset + i[np.isin(x[i], wanted)])
    return np.concatenate(parts)


def alias_keys(rows: pl.DataFrame) -> set[bytes]:
    vals = set().union(*(set(rows[k]) for k in ("truth_key", "truth_ik14", "key")))
    require(all(v and len(v) == 14 and v.isalpha() and v.isupper() for v in vals), "invalid panel key")
    return {s.encode("ascii") for s in vals}


def curated(path: Path):
    df = pl.read_parquet(path, columns=["ik14", "metric_key"])
    return as_keys(df["ik14"]), as_keys(df["metric_key"])


def index_masks(panel, dataset, db, lib):
    from casmi.e2s.isomers import IsomerStore
    from casmi.structure.digests import skeletons

    store = IsomerStore(db, unmasked=True)
    masked = panel.filter(pl.col("masked_c3"))
    members = panel.filter(~pl.col("masked_c3"))
    c1 = members.filter(pl.col("v13_cls") == "C1")
    c2 = members.filter(pl.col("v13_cls") == "C2")
    prior = curated(dataset / "curated_prior_v2.parquet")
    missing = curated(dataset / "curated_missing_structures_v2.parquet")
    refs = (as_keys(lib.mol_ik14), as_keys(lib.mol_metric_key))
    sparse = (store.ik14[store.key_rows], store.key)
    # key_rows is sparse. Compare even singleton skeletons under *any*
    # formula to catch tautomer and charge differences with the query.
    wanted = skeletons(masked["smiles"].to_list(), workers=grant())
    near = skeleton_candidates(store.skel, wanted)
    near_keys = store.metric_keys(near, workers=grant())
    require((near_keys != b"").all(), "unkeyed catalogue skeleton candidate")
    tables = [prior, missing, refs, sparse, (store.ik14[near], near_keys)]
    excluded = closure(alias_keys(masked), tables)
    require(excluded.isdisjoint(alias_keys(members)), "alias closure removes a member control")
    disallowed_refs = closure(excluded | alias_keys(c2), tables)
    require(disallowed_refs.isdisjoint(alias_keys(c1)), "reference closure removes a C1 control")
    direct = hits(store.ik14, excluded)
    banned = np.unique(
        np.concatenate(
            [direct, store.key_rows[hits(store.key, excluded)], near[hits(near_keys, excluded)]]
        ).astype(np.int64)
    )
    # The store guarantees every duplicated identity has keys recorded on
    # all drawings. Check its representative relation as an independent test.
    verify_representatives(store.ident, store.key_rows, banned)
    row_mask = {
        "isomer_rows": banned.tolist(),
        "curated_prior_rows": matched_rows(prior, excluded).tolist(),
        "curated_missing_rows": matched_rows(missing, excluded).tolist(),
    }
    ref_mols = matched_rows(refs, disallowed_refs)
    stats = {
        "isomer_build": store.meta["build"],
        "n_db_rows": len(store.ik14),
        "n_skeleton_candidates": len(near),
        "n_excluded_aliases": len(excluded),
        "n_excluded_ref_aliases": len(disallowed_refs),
        "n_direct_rows": len(direct),
        "n_extra_rows": len(banned) - len(direct),
        "n_c3_with_db_match": int(np.isin(as_keys(masked["truth_key"]), near_keys).sum()),
        **{k: len(v) for k, v in row_mask.items()},
    }
    return row_mask, ref_mols, stats


def raw_inputs(panel, data_root: Path, dest: Path):
    from scripts.kaggle.run_v33_gate2_replay import _write_raw_test_parquet

    # Assign opaque identifiers before materialising anything for the runner.
    mapping = dict(panel.select("uid", "id").iter_rows())
    _write_raw_test_parquet([(u, "exact") for u in mapping], data_root, dest, aliases=mapping)
    df = pl.read_parquet(dest, columns=["molecule_id", "spectrum_id"])
    require(
        df["molecule_id"].unique(maintain_order=True).to_list() == list(mapping.values()), "lost raw query"
    )
    require(df["spectrum_id"].n_unique() == df.height, "repeated scan ID")


def reference_rows(panel, data, path, lib, blocked_mols):
    from casmi.v32.input import load_test_bags
    from casmi.v32.retrieval import bag_to_reflib_scans

    raw = load_test_bags(path)
    require([q.molecule_id for q in raw] == panel["id"].to_list(), "changed raw roster")
    own = dict(pl.read_parquet(data / "splits/queries.parquet", columns=["mol_id", "spectra"]).iter_rows())
    masked = np.isin(lib.spec_mol, blocked_mols)
    n_identity = int(masked.sum())
    for q, uid in zip(raw, panel["uid"], strict=True):
        rows = own[int(uid.split(":")[1])]
        scans = bag_to_reflib_scans(q)
        require(rows and scans, "missing acquisition")
        # No truth key is needed for provenance and spectral copy exclusion.
        ids = lib.eval_exclusions(scans, (), own_rows=rows)
        masked[ids] = True
    remaining = set(lib.mol_metric_key[np.unique(lib.spec_mol[~masked])].tolist())
    c1 = panel.filter(pl.col("v13_cls") == "C1")
    return np.flatnonzero(masked), {
        "n_reference_by_identity": n_identity,
        "n_reference_extra_acquisitions": int(masked.sum()) - n_identity,
        "n_c1_remaining": sum(k.encode() in remaining for k in c1["truth_key"]),
    }


def prepare(data: Path, dataset: Path, out: Path):
    from casmi.retrieval.reflib_v2 import Reflib
    from scripts.kaggle.run_v33_serve import catalogue_input_hashes, slate_file_sha256

    panel = population(data)
    index, reflib = data / "e2s/isomers", dataset / "reflib_v2"
    library = Reflib(reflib)
    out.mkdir(exist_ok=False, parents=True)
    raw, refs, mask = (out / s for s in ("test.parquet", "references.json", "catalogue.json"))
    raw_inputs(panel, data.parent, raw)
    rows, blocked, sizes = index_masks(panel, dataset, index, library)
    excluded, ref_sizes = reference_rows(panel, data, raw, library, blocked)
    require(len(excluded) and len(rows["isomer_rows"]), "empty withholding")
    refs.write_text(
        json.dumps({"version": 1, "roster": panel["id"].to_list(), "global_rows": excluded.tolist()})
    )
    sha = catalogue_input_hashes(
        raw,
        refs,
        index,
        dataset / "curated_prior_v2.parquet",
        dataset / "curated_missing_structures_v2.parquet",
        reflib,
    )
    mask.write_text(json.dumps({"version": 1, "sha256": sha, **rows}))
    report = {
        "version": 1,
        "n_questions": len(panel),
        "panel_sha256": PANEL,
        "catalogue_sha256": slate_file_sha256(mask),
        "n_reference_rows": len(excluded),
        **sizes,
        **ref_sizes,
        "usage": process(),
        "allow_promotion": False,
    }
    (out / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "inputs")
    p.add_argument("--dataset", type=Path, default=DATASET)
    args = p.parse_args()
    print(json.dumps(prepare(Path("data"), args.dataset, args.out), indent=2))
