"""Audit peptide and two-donor writer truths across every admitted database formula.

A cached heavy-graph digest can rule out every other row in one pass. For a row of that skeleton in another
formula, its competition metric key settles the identity. Leave unavailable evidence explicit.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.candidates import metric_keys
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from casmi.structure.skeleton import check_skeleton
from casmi.usage import Scope, process

SCHEMA = dict(
    mol_id=pl.UInt32,
    key=pl.String,
    formula=pl.String,
    sequence=pl.String,
    rank=pl.Int64,
    skeleton_rows=pl.Int64,
    other_formula_rows=pl.Int64,
    unchecked_rows=pl.Int64,
    matched_row=pl.Int64,
    verdict=pl.String,
)


def target_skeletons(data, targets, build):
    """Use the drawn-graph index as a reader; it maps molecular spellings to SIDs, not corpus mol_ids."""
    graphs = graph_cache()
    digests = DigestStore()
    assert digests.meta["store_build"] == build and digests.meta["graphs"] == graphs.root.name
    check_skeleton(digests.meta["skeleton"], digests.root)
    # The 1,647 clean-holdout structures already have a persisted corpus mol_id -> SID correspondence.
    held = pl.read_parquet(
        data / "tmp/assembly_20261119/truths.parquet", columns=["mol_id", "key", "sid", "skel"]
    )
    known = targets.join(held, on=["mol_id", "key"], validate="1:1")
    values = digests.skeleton
    assert np.array_equal(values[known["sid"].to_numpy()], known["skel"].to_numpy())
    out = dict(known.select("smiles", "skel").iter_rows())
    missing = targets.filter(~pl.col("smiles").is_in(list(out)))
    if len(missing):
        found = graphs.found(missing["smiles"]).filter(pl.col("row") < len(digests))
        assert found["smiles"].n_unique() == len(found)
        rows = found["row"].to_numpy()
        out.update(zip(found["smiles"], values[rows].tolist(), strict=True))
    return out


def canonical_keys(db_rows, iso):
    """Read stored row metric keys, then use the shared canonical-key cache only for the surviving spellings."""

    def mapped(name):
        return np.load(iso / f"{name}.npy", mmap_mode="r")

    stored_rows, keys = mapped("key_rows"), mapped("key")
    at = np.searchsorted(stored_rows, db_rows)
    has = at < len(stored_rows)
    has[has] = stored_rows[at[has]] == db_rows[has]
    known = dict(zip(db_rows[has].tolist(), keys[at[has]].astype("U14").tolist(), strict=True))
    missing = db_rows[~has]
    if len(missing):
        heap, off = mapped("smiles_heap"), mapped("smiles_off")
        smiles = [heap[off[i] : off[i + 1]].tobytes().decode() for i in missing]
        cache = metric_keys(sorted(set(smiles)), workers=1)
        by_smiles = dict(cache.select("smiles", "key").iter_rows())
        known.update((int(i), by_smiles.get(s)) for i, s in zip(missing, smiles, strict=True))
    return known


def target_panel(data, out, panel, own):
    corpus = pl.read_parquet(
        data / "corpus/structures.parquet", columns=["mol_id", "smiles", "formula", "key"]
    )
    if panel == "peptide":
        bags = (
            pl.read_parquet(out / "bags.parquet")
            .filter(pl.col("split") == "test")
            .select("mol_id", "key", "sequence")
        )
        targets = bags.filter(pl.Series(own[bags["mol_id"].to_numpy()] == -1)).join(
            corpus, on=["mol_id", "key"], validate="1:1"
        )
        hits = pl.read_parquet(out / "emitted.parquet", columns=["mol_id", "key", "rank"]).join(
            targets.select("mol_id", "key"), on=["mol_id", "key"]
        )
        return targets.join(hits, on=["mol_id", "key"], how="left", validate="1:1")
    arm = (pl.col("width") == 25) & (pl.col("context") == "own") & (pl.col("arm") == "2048")
    panels = (
        pl.read_parquet(out / "read.parquet")
        .filter(arm)
        .select(
            mol_id=pl.col("qid").cast(pl.UInt32),
            rank=pl.when(pl.col("rank") <= 25).then(pl.col("rank")).cast(pl.Int64),
        )
    )
    targets = panels.join(corpus, on="mol_id", validate="1:1")
    assert targets.height == 685
    written = (
        pl.read_parquet(out / "emitted.parquet")
        .filter(arm)
        .select(mol_id=pl.col("qid").cast(pl.UInt32), written_rank=pl.col("rank").cast(pl.Int64), key="key")
    )
    actual = targets.join(written, on=["mol_id", "key"], how="left", validate="1:1")
    assert actual["rank"].equals(actual["written_rank"])
    assert (own[targets["mol_id"].to_numpy()] < 0).all()
    return targets.with_columns(sequence=pl.lit(None, dtype=pl.String))


def run(data, out, panel):
    iso = data / "e2s/isomers"

    def mapped(name):
        return np.load(iso / f"{name}.npy", mmap_mode="r")

    meta = json.loads((iso / "meta.json").read_text())
    check_skeleton(meta["skeleton"], iso)
    own = mapped("anchors/own")
    groups = mapped("anchors/group")
    targets = target_panel(data, out, panel, own)
    cases = []
    if len(targets):
        digest = target_skeletons(data, targets, meta["build"])
        skel = mapped("skel")
        assert len(skel) == meta["rows"]
        wanted = np.array(sorted(set(digest.values()) - {0}), np.uint64)
        hits_by_digest = {int(s): [] for s in wanted}
        if len(wanted):
            # At 685 distinct large digests, sorting every half-million-row block wastes most of the scan.
            # Reject via 16 low bits first, then check full 64-bit equality before recording a database row.
            low = np.zeros(1 << 16, bool)
            low[wanted & 65535] = True
            for lo in range(0, len(skel), 1 << 19):
                block = skel[lo : lo + (1 << 19)]
                possible = np.flatnonzero(low[block & 65535])
                for rel in possible[np.isin(block[possible], wanted)]:
                    hits_by_digest[int(block[rel])].append(int(lo + rel))
        targets_by_id, key_rows = {}, set()
        off = mapped("group_off")
        for case in targets.iter_rows(named=True):
            mid = case["mol_id"]
            s = digest.get(case["smiles"], 0)
            if s:
                same_skeleton = np.array(hits_by_digest[s], dtype=np.int64)
                g = groups[mid]
                cross = (
                    same_skeleton
                    if g < 0
                    else same_skeleton[(same_skeleton < off[g]) | (same_skeleton >= off[g + 1])]
                )
                targets_by_id[mid] = (same_skeleton.tolist(), len(cross))
                key_rows.update(same_skeleton.tolist())
        checked = canonical_keys(np.array(sorted(key_rows), np.int64), iso) if key_rows else {}
        for r in targets.iter_rows(named=True):
            info = targets_by_id.get(r["mol_id"])
            n, cross, unknown, match, verdict = None, None, None, None, "missing_target_digest"
            if info is not None:
                all_rows, cross = info
                n = len(all_rows)
                unknown = sum(not checked[i] for i in all_rows)
                match = next((i for i in all_rows if checked[i] == r["key"]), None)
                verdict = "present" if match is not None else ("missing_row_keys" if unknown else "absent")
            cases.append(
                {
                    **{k: r[k] for k in ("mol_id", "key", "formula", "sequence", "rank")},
                    "skeleton_rows": n,
                    "other_formula_rows": cross,
                    "unchecked_rows": unknown,
                    "matched_row": match,
                    "verdict": verdict,
                }
            )
    result = pl.DataFrame(cases, schema=SCHEMA)
    result.write_parquet(out / "all_formula_absence.parquet")
    return dict(
        panel=panel, store_build=meta["build"], store_rows=meta["rows"], measurements=result.to_dicts()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel", choices=("peptide", "bond"), default="peptide")
    args = parser.parse_args()
    with Scope(whole=True) as scope:
        result = run(args.data, args.out, args.panel)
    result.update(scope=scope.report(), process=process())
    (args.out / "all_formula_absence.json").write_text(json.dumps(result, indent=2))
