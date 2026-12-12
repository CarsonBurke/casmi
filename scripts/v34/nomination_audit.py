"""Judge-only validation of independently reconstructed acquisition cells and component closure."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked

ROOT = Path("data/tmp/v34_nomination_audit_20261211")
ENERGY = "fff6166746ed5461fd6a1d144dce767904e43b0ce75c711091b4be4e4d604cea"
PREVIOUS = "6f4858ad831d98840fe46077c1a9d256339088b13479cbab7f5894391fc9107b"
COHORT = "d19115161bcf6e4a6e9412f05d05921033d2988aa66939632a6b66995ef95adb"
ARCHIVE = "8472ea66bd84962fc88bfa16b485270fb37f37b0f62ad30c49810070eb83549f"
ARCHIVE_PATH = Path("data/tmp/v34_physics_20261211")


def components(formula, skeleton):
    """Connected components of the bipartite graph independent of union-find order."""
    require(len(formula) == len(skeleton) and np.all(skeleton > 0), "unresolved skeleton")
    adj = defaultdict(set)
    for f, s in zip(formula, skeleton, strict=True):
        key = f"#{s}"
        adj[key].add(f)
        adj[f].add(key)
    tags = {}
    for root in sorted(adj):
        if root in tags:
            continue
        tag = hashlib.sha256(root.encode()).hexdigest()[:16]
        tags[root] = tag
        todo = [root]
        while todo:
            for v in adj[todo.pop()]:
                if v not in tags:
                    tags[v] = tag
                    todo.append(v)
    return np.asarray([tags[f] for f in formula])


def partition(keys):
    """Cell IDs, full widths and stable owner order from value tuples."""
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        groups[key].append(i)
    n = sum(map(len, groups.values()))
    code, width = np.empty(n, np.int64), np.empty(n, np.int64)
    require(n > 0, "no eligibility")
    for j, group in enumerate(groups.values()):
        code[group], width[group] = j, len(group)
    require(np.all(width % 2 == 0) and np.array_equal(code[::2], code[1::2]), "original pair split")
    return code, width


def verify_grid(cell, start, candidate):
    """Compare a role's full CSR against independent named-cell membership."""
    require(start.dtype == candidate.dtype == np.int64, "wrong index type")
    members = defaultdict(list)
    for i, key in enumerate(cell):
        members[key].append(i)
    expected = np.asarray([len(members[key]) for key in cell])
    require(
        np.array_equal(start, np.r_[0, expected.cumsum()]) and candidate.shape == (start[-1],),
        "incorrect candidate lengths",
    )
    order = np.fromiter((j for k in cell for j in members[k]), np.int64, count=len(candidate))
    require(np.array_equal(candidate, order), "candidate omission, reordering or wrong cell")
    query = np.repeat(np.arange(len(cell)), expected)
    stored = query // 2 == candidate // 2
    require(
        np.array_equal(candidate[stored].reshape(-1, 2), np.arange(len(cell)).reshape(-1, 2).repeat(2, 0)),
        "reused side changed",
    )
    return query, stored


def sensitivity(trigger, cell, group):
    """Mark the complete grouping unit whenever any selected scan is affected."""
    require(trigger.dtype == bool and cell.shape == trigger.shape == group.shape, "invalid flags")
    return dict(
        query=trigger,
        cell=np.isin(cell, cell[trigger]),
        component=np.isin(group, group[trigger]),
    )


def concentration(tags):
    counts = np.unique(tags, return_counts=True)[1]
    return {
        "groups": len(counts),
        "largest": int(counts.max(initial=0)),
        "effective": float(counts.sum() ** 2 / (counts @ counts)) if counts.size else None,
    }


def census_slice(mask, width, cell, group, flags):
    out = {}
    for name, bad in {"all": np.zeros_like(mask), **flags}.items():
        kept = mask & ~bad
        out[name] = dict(
            queries=int(kept.sum()),
            slots=int(width[kept].sum()),
            cells=concentration(cell[kept]),
            components=concentration(group[kept]),
        )
    return out


def oof(owners):
    from casmi.oof_folds import oof_folds_for_skel_and_ik14, resolve_ik14_to_skel
    from scripts.v33 import response_checks_run as audit

    parent = json.loads(checked(ARCHIVE_PATH / "receipt.json", ARCHIVE).read_bytes())
    require(parent["pairs"] == COHORT and parent["inputs"]["manifest"] == audit.MANIFEST, "wrong archive")
    inputs = json.loads(checked(audit.OUT / "pairs.json", audit.MANIFEST).read_bytes())["input_hashes"]
    hashes = parent["inputs"]
    paths = {Path(p).name: Path(p) for p in inputs}
    for name in ("config.json", "ema_best.pt", "foldA_pretrain_truth_ik14.txt"):
        checked(paths[name], inputs[str(paths[name])])
    require(
        hashes["config"] == inputs[str(paths["config.json"])]
        and hashes["checkpoint"] == inputs[str(paths["ema_best.pt"])],
        "wrong checkpoint",
    )
    cfg = json.loads(paths["config.json"].read_bytes())
    policy = cfg["oof_exclusion"]
    require(
        policy["excluded_folds"] == [0, 1]
        and policy["n_skeleton_folds"] == 4
        and policy["split_mode"] == "skeleton_disjoint_v1",
        "ineligible FoldA checkpoint",
    )
    aliases = set(
        owners.select(pl.concat_list("key", "train_ik14s").alias("a"))
        .explode("a", empty_as_null=False)["a"]
        .drop_nulls()
    )
    train = paths["foldA_pretrain_truth_ik14.txt"].read_text().splitlines()
    require(aliases.isdisjoint(train), "owner alias in upstream training roster")
    keys = owners["key"].to_numpy().astype("S14")
    (sk,) = resolve_ik14_to_skel([keys])
    require(np.all(oof_folds_for_skel_and_ik14(keys, sk, 4) == 1), "upstream fold drift")
    tags = components(owners["formula"].to_list(), sk)
    require(np.array_equal(tags, owners["component"]), "disconnected or mixed component")
    require(np.array_equal([int(t, 16) % 5 for t in tags], owners["fold"]), "local split drift")
    return dict(
        owners=len(keys),
        aliases=len(aliases),
        upstream_fit_keys=len(train),
        checkpoint=hashes["checkpoint"],
        components=len(np.unique(tags)),
        skeletons=len(np.unique(sk)),
    )


def selected(owners):
    from casmi.e2s.kpack import PackedSpectra
    from scripts.v33 import energy_roles_guard as guard
    from scripts.v33 import response_checks_run as audit

    prior = json.loads(checked(guard.ROOT / "guard.json", ENERGY).read_bytes())
    require(prior["cohort"] == COHORT, "wrong guard cohort")
    parts = []
    for role, proof in prior["roles"].items():
        doc = json.loads(checked(guard.ROOT / f"{role}.json", proof["sha256"]).read_bytes())
        part = pl.read_parquet(checked(guard.ROOT / f"{role}.parquet", doc["artifact"]["sha256"]))
        parts.append(part.filter("selected"))
    frame = pl.concat(parts).sort("pair")
    require(np.array_equal(frame["pair"], np.arange(len(frame))), "missing anchors")
    ids = owners["scan_id"].to_numpy()
    require(np.array_equal(ids, frame.select("s", "t").to_numpy().ravel()), "different scan pairing")
    sp = PackedSpectra.load(audit.SPECTRA)
    for key in (
        "lib",
        "domain",
        "adduct",
        "adduct_id",
        "lib_id",
        "domain_id",
        "formula",
        "component",
        "fold",
    ):
        require(np.array_equal(owners[key], np.repeat(frame[key].to_numpy(), 2)), f"condition {key}")
    raw = np.load(audit.LIBRARY / "spectra_store/ce.npy", mmap_mode="r")[ids]
    require(np.array_equal(raw, sp.ce[ids], equal_nan=True), "collision energy drift")
    require(np.array_equal(sp.precursor_mz[ids], owners["precursor_mz"]), "precursor drift")
    bank, zero, signature = guard.inventory(frame, sp)
    dose = np.where(np.isfinite(raw) & (raw > 0), raw, 0.0)
    require(np.all(dose.max(1) > 0), "unknown collision energy")
    labels = owners.select("formula", "lib", "domain", "adduct", "lib_id", "domain_id", "adduct_id")
    cell, width = partition(
        (*key, c, *d) for key, c, d in zip(labels.iter_rows(), sp.charge[ids], dose, strict=True)
    )
    return bank, zero, signature, cell, width


def audit_axes(owners, cell):
    from scripts.v34 import nomination, nomination_hold

    axes = {}
    held = owners["fold"].to_numpy() == 0
    for name, mask in (("fit", ~held), ("held", held)):
        if name == "fit":
            p, ids, rows = nomination.roster()
        else:
            p, ids, rows, original = nomination_hold.roster()
            require(np.array_equal(original, np.flatnonzero(mask)), "shifted held slots")
        require(np.array_equal(ids, owners["scan_id"].to_numpy()[mask]), "different scan axis")
        require(np.array_equal(rows, owners["row"].to_numpy()[mask]), "different drawing axis")
        start, candidate = nomination.nomination_grid(p)
        query, stored = verify_grid(cell[mask], start, candidate)
        require(
            np.array_equal(
                owners["fold"].to_numpy()[mask][query], owners["fold"].to_numpy()[mask][candidate]
            ),
            "crossed assignment",
        )
        h = hashlib.sha256()
        for values in (np.flatnonzero(mask), ids, rows, start, candidate):
            h.update(np.ascontiguousarray(values, dtype=np.int64))
        axes[name] = dict(axis=h.hexdigest(), reused=int(stored.sum()), extra=int((~stored).sum()))
    return axes


def copy_edges(bank, batch=512):
    """All directions and all roles. Keep only exact production hits, never a dense pair matrix."""
    from casmi.retrieval import reflib_v2 as lib
    from scripts.v33.energy_roles_guard import occupancy, possible

    bits = occupancy(bank.peak_off, bank.peak_mz)
    directed = set()
    candidates = survivors = 0
    for neg, shifts in ((False, lib.COPY_ADDUCT_DELTAS_POS), (True, lib.COPY_ADDUCT_DELTAS_NEG)):
        side = np.flatnonzero(bank.is_neg == neg)
        side = side[np.argsort(bank.precursor_mz[side])]
        sorted_mz = bank.precursor_mz[side].astype(float)
        delta = np.r_[0.0, shifts, -shifts]
        tol = np.full(len(delta), lib.COPY_ADDUCT_TOL + 1e-9)
        tol[0] = lib.COPY_PREC + 1e-9
        for offset in range(0, len(side), batch):
            block = side[offset : offset + batch]
            scans = []
            for i in block:
                a, b = bank.peak_off[i : i + 2]
                scans.append(lib.Scan(bank.peak_mz[a:b], bank.peak_in[a:b], bank.precursor_mz[i], neg))
            prepared = lib.prepare(scans)
            centers = bank.precursor_mz[block, None] + delta
            lo = sorted_mz.searchsorted(centers - tol)
            hi = sorted_mz.searchsorted(centers + tol, "right")
            for z, i in enumerate(block):
                refs = np.concatenate([side[a:b] for a, b in zip(lo[z], hi[z], strict=True) if b > a])
                refs = refs[refs != i]
                candidates += len(refs)
                refs = refs[possible(bits, prepared, z, refs)]
                if len(refs):
                    refs = np.unique(refs)
                    survivors += len(refs)
                    hits = refs[lib.is_query_copy_mask(bank, prepared, refs, scan_idx=z)]
                    directed.update((int(i), int(j)) for j in hits)
    exact = set()
    first = {}
    for i in range(len(bank.precursor_mz)):
        a, b = bank.peak_off[i : i + 2]
        h = hashlib.sha256(bank.peak_mz[a:b])
        h.update(bank.peak_in[a:b])
        j = first.setdefault(h.digest(), i)
        if i != j:
            exact.add((j, i))
    edges = sorted({tuple(sorted(pair)) for pair in directed} | exact)
    return np.asarray(edges, np.int64).reshape(-1, 2), dict(
        indexed=candidates,
        bound_pass=survivors,
        exact_repetitions=len(exact),
        one_direction=sum((j, i) not in directed for i, j in directed),
        edges=len(edges),
    )


def main():
    from casmi.retrieval import reflib_v2 as lib
    from scripts.v33 import response_checks_run as audit

    dest = ROOT / "census.json"
    require(not dest.exists(), "census already issued")
    with usage.Scope() as scope:
        pairs, owners, lengths = audit.load()
        require(audit.PAIR == COHORT, "roster changed")
        stats = oof(owners)
        print("OOF verified", stats, usage.process(), flush=True)
        bank, zero, sha, cell, width = selected(owners)
        require(np.array_equal(zero, lengths == 0), "empty scan changed")
        axes = audit_axes(owners, cell)
        print("grid verified", axes, usage.process(), flush=True)
        edges, checks = copy_edges(bank)
        held = owners["fold"].to_numpy() == 0
        group = owners["component"].to_numpy()
        near = np.repeat(pairs["similarity"].to_numpy() >= 0.50, 2)
        a, b = edges.T
        cross = held[a] != held[b]
        checks.update(
            across_role=int(cross.sum()),
            across_component=int((group[a] != group[b]).sum()),
            in_cell=int((cell[a] == cell[b]).sum()),
            same_anchor=int((a // 2 == b // 2).sum()),
            fit_only=int((~held[a] & ~held[b]).sum()),
            held_only=int((held[a] & held[b]).sum()),
            empty=int(zero.sum()),
        )
        prior = json.loads(checked(audit.DEST / "report.json", PREVIOUS).read_bytes())
        markers = pl.read_parquet(checked(audit.DEST / "held.parquet", prior["held"]["sha256"]))
        require(
            markers.select("s", "t", "row_x", "row_y").equals(
                pairs.filter(pl.col("fold") == 0).select("s", "t", "row_x", "row_y")
            )
            and not markers["graph_overlap"].any(),
            "prior chemistry conflict",
        )
        bad = np.zeros(len(held), bool)
        bad[edges[cross].ravel()] = True
        require(
            np.all(~markers["acquisition_copy"].to_numpy() | bad[held].reshape(-1, 2).any(1)),
            "missing previously identified cross-role copy",
        )
        flags = sensitivity(bad, cell, group)
        checks["cross_multi_held_queries"] = int((held & (width > 2) & flags["component"]).sum())
        bad[edges.ravel()] = True
        masks = sensitivity(bad | zero, cell, group)
        groups = {
            role: {
                subset: census_slice(select & region, width, cell, group, masks)
                for subset, region in (
                    ("all", width >= 2),
                    ("two", width == 2),
                    ("multi", width >= 4),
                    ("near_multi", near & (width >= 4)),
                    ("wide", width >= 10),
                )
            }
            for role, select in (("fit", ~held), ("held", held))
        }
        # The only retained per-row output is a judge-only exclusion bit in original held scan order.
        proof = np.packbits(masks["component"][held]).tobytes().hex()
    ROOT.mkdir(exist_ok=True)
    result = dict(
        cohort=COHORT,
        archive=ARCHIVE,
        prior=PREVIOUS,
        acquisition_guard=ENERGY,
        measured=sha,
        axes=axes,
        oof=stats,
        copies=checks,
        groups=groups,
        held_bad_component_hex=proof,
        sources={Path(path).name: receipt.file_digest(Path(path)) for path in (__file__, lib.__file__)},
        process=usage.process(),
        scope=scope.report(),
    )
    receipt.write(dest, result)
    print(receipt.file_digest(dest), checks, groups["held"]["multi"], usage.process(), scope.report())


if __name__ == "__main__":
    main()
