"""Cached-only partial identification of answer support on the 37443 post-consolidation lists."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.discovery import system_grade as archived
from scripts.discovery.graph_index_cost import first_ranks

DATA = Path("data/tmp")
GRADE = "a735770f14e9cef327608cc9a678dc3a77e29fc15755be71862bbaa020d7d9ad"
POLICY = "dee0fa4d0497753febba4977177fad46e74d021b06cc0f2c07aee16ab0423ef9"
RELEASE = "68b5762e02c85503edff835e8d1e3839ea097fdc81300be49907f4ea7c65b5d9"
SCORES = "75028e07719613e1c9baeea9443eb10b45df7ddd32978143662b89960d8554a5"
UNION = "55503c8d0b3297ba9192fa14cd61f39e3e4972bdf94d8629720985883648cd6d"
KEYS = "49783a36456f52296ebfa04ea5c589cff61f8084e12b0505e5b51c061c3d618f"
DIGEST = "certificate_sha256"
# Stop at the 37533 spelling inventory, before the next shared append at 20:29:55 MST.
AT_INITIAL_READ = 57_799_724
# Only exclude by raw sizes for ordinary connected, neutral organic drawings. Explicit H
# atoms, isotopes, atypical bonds, metals and possible salts leave the candidate unresolved.
EXCEPTION = r"\.|\[\d|\[H|\[[^\]]*[+-]|Na|K|Si|As|Se|se|as|\s|[<>*|~?$:+]"


def slot_digest(frame):
    rows = frame.select(pl.concat_str("uid", "mk", separator="/")).to_series()
    return hashlib.sha256(rows.str.join("\n").item().encode()).hexdigest()


def references():
    grade = json.loads(checked(archived.OUTPUT / f"grade_{POLICY}.json", GRADE).read_bytes())
    meta, ids, rankings = archived.read_release(POLICY)
    require(
        grade["receipt"] == POLICY
        and grade["policy"] == meta["predictions"]
        and meta["assembly"] == grade["assembly"]["receipt"] == RELEASE,
        "wrong policy ancestry",
    )
    root = archived.ASSEMBLY
    release = json.loads(checked(root / "release.json", RELEASE).read_bytes())
    archived.check_sources(meta, release)
    require(
        release["scores"] == SCORES and meta["binding"] == release["outputs"]["top25.parquet"],
        "wrong release",
    )
    receipt = json.loads(checked(root / "scores.json", SCORES).read_bytes())
    top = pl.read_parquet(checked(root / "top25.parquet", grade["assembly"]["file"]))
    ranked = pl.read_parquet(checked(root / "ranked.parquet", receipt["outputs"]["ranked.parquet"]["sha256"]))
    require(
        len(ranked) == 60183
        and ranked.filter(pl.col("rank") <= 25).equals(top.drop_nulls("smiles").drop("mk"))
        and not ranked[DIGEST].null_count()
        and ranked.select("molecule_id", DIGEST).n_unique() == len(ranked),
        "wrong proposal positions",
    )
    # The W1 development tape contains union membership. No score columns are needed.
    union = pl.read_parquet(
        checked(DATA / "wide_rank_20261211/full_held.parquet", UNION), columns=["uid", "mk", "retain"]
    )
    require(
        len(union) == 429665
        and union["retain"].sum() == 34615
        and slot_digest(union) == KEYS
        and slot_digest(union.filter("retain")) == grade["roster"]["slots"]
        and union["uid"].unique(maintain_order=True).to_list() == ids.tolist(),
        "changed Direct support",
    )
    source = checked(DATA / "reach_vs_order_20261211/per_query.parquet", grade["roster"]["anchors"])
    target = (
        pl.scan_parquet(source)
        .filter(pl.col("uid").is_in(pl.Series(ids).implode()))
        .select("uid", "truth_key", "key", "smiles", "masked_c3")
        .sort("uid")
        .collect()
    )
    require(
        target["uid"].to_list() == ids.tolist()
        and target["truth_key"].n_unique() == 845
        and target["masked_c3"].sum() == 238
        and not target["smiles"].null_count(),
        "wrong targets",
    )
    opaque = [hashlib.sha256(f"v33.raw.1/{u}".encode()).hexdigest()[:20] for u in ids]
    _, paid = archived.assembly_positions(opaque, top)
    answer = target["truth_key"].to_numpy()
    direct = (rankings["direct"] == answer[:, None]).any(1)
    issued = (paid == answer[:, None]).any(1)
    match = union.join(target.select("uid", mk="truth_key"), on=["uid", "mk"], how="semi")
    offered = target["uid"].is_in(match["uid"].implode()).to_numpy()
    retained = target["uid"].is_in(match.filter("retain")["uid"].implode()).to_numpy()
    require(
        not np.any((issued & ~direct) | (direct & ~retained) | (retained & ~offered))
        and (issued.sum(), direct.sum(), retained.sum(), offered.sum()) == (27, 784, 792, 816),
        "changed grade",
    )
    target = target.with_columns(
        molecule_id=pl.Series(opaque),
        direct=pl.Series(direct),
        prefix=pl.Series(issued),
        offered=pl.Series(offered),
        retained=pl.Series(retained),
    ).sort("molecule_id")
    return target, ranked.select("molecule_id", "rank", "smiles", DIGEST), top.select("smiles", "mk")


def cached(names):
    """One row per spell. No ensure, keying, graph extraction or writes."""
    from casmi.cache import random_access
    from casmi.chem import MetricKeys
    from casmi.structure.digests import DigestStore
    from casmi.structure.graph import graph_cache

    registry = MetricKeys()
    historical = registry.found(names).filter(pl.col("row") < AT_INITIAL_READ)
    keys = registry.held(historical["smiles"])
    graph = graph_cache()
    digests = DigestStore()
    digests.check()
    found = graph.found(names).sort("row")
    rows = found["row"].to_numpy()
    columns = graph.columns()
    registered = rows < len(digests)

    def read(array):
        random_access(array)
        output = np.zeros(len(rows), array.dtype)
        output[registered] = array[rows[registered]]
        return output

    def sizes(name):
        offsets = columns[name]
        random_access(offsets)
        return offsets[rows + 1] - offsets[rows]

    plain = read(digests.route) == 0
    found = found.with_columns(
        atoms=pl.Series(sizes("atom_off")),
        bonds=pl.Series(sizes("bond_off")),
        identity=pl.Series(read(digests.identity)),
        skeleton=pl.Series(np.where(plain, read(digests.skeleton), 0)),
    )
    result = (
        names.to_frame()
        .join(found, on="smiles", how="left", maintain_order="left", validate="1:1")
        .join(keys, on="smiles", how="left", maintain_order="left", validate="1:1")
        .with_columns(
            pl.col("key").cast(pl.String).alias("cached_key"),
            pl.col("atoms", "bonds", "identity", "skeleton").fill_null(0),
        )
        .drop("row", "key")
    )
    return result.with_columns(ordinary=ordinary(result))


def ordinary(table):
    return (table["atoms"] > 0) & ~table["smiles"].str.contains(EXCEPTION)


def positions(target, ranked, inventory):
    """Join literal names to existing compatible certificate digests. Never transfer a key by digest."""
    known = ranked.select("smiles", DIGEST).unique()
    require(known["smiles"].n_unique() == len(known), "ambiguous drawing signature")
    target = (
        target.with_row_index("owner")
        .join(known, on="smiles", how="left", maintain_order="left", validate="m:1")
        .join(inventory, on="smiles", how="left", maintain_order="left", validate="m:1")
    )
    projected = first_ranks(
        ranked.select("molecule_id", DIGEST, "rank"), target.select("molecule_id", DIGEST)
    )
    target = target.with_columns(drawing_rank=pl.Series(projected))
    offered = ranked.join(
        target.select("molecule_id", "owner"),
        on="molecule_id",
        how="left",
        maintain_order="left",
        validate="m:1",
    ).join(inventory, on="smiles", how="left", maintain_order="left", validate="m:1")
    require(not offered["owner"].null_count(), "unknown owner")
    return target, offered


def assess(target, offered):
    """Status for each binding, including cache hits that explicitly resolved to no key."""
    owner = offered["owner"].to_numpy()
    truth = target["truth_key"].to_numpy()
    bound = target["cached_key"].to_numpy() == truth
    signed = (target["key"].to_numpy() == truth) & (bound | target["cached_key"].is_null().to_numpy())
    trusted = bound | signed
    candidate_key = offered["cached_key"].to_numpy()
    literal = (offered["smiles"].to_numpy() == target["smiles"].to_numpy()[owner]) & trusted[owner]
    exact = (candidate_key == truth[owner]) | literal
    unresolved = offered["cached_key"].is_null().to_numpy() & ~exact

    def comparable(field):
        a, b = offered[field].to_numpy(), target[field].to_numpy()[owner]
        return (a != 0) & (b != 0), a == b

    both, same = comparable("identity")
    paired, compatible = comparable("skeleton")
    size_ok = trusted[owner] & (target["ordinary"].to_numpy()[owner] & offered["ordinary"].to_numpy())
    atoms = size_ok & ~comparable("atoms")[1]
    bonds = size_ok & ~comparable("bonds")[1]
    skeleton = trusted[owner] & paired & ~compatible
    reject = atoms | bonds | skeleton
    require(not np.any(exact & reject), "metadata screen rejects a known answer")
    return dict(
        match=exact,
        literal=literal,
        unknown=unresolved,
        identity=both & same,
        shared_digest=both,
        no_skeleton=skeleton,
        no_atoms=atoms,
        no_bonds=bonds,
        comparable=size_ok,
        survivor=unresolved & ~reject,
    )


def summarize(target, offered, signals):
    owner = offered["owner"].to_numpy()
    names = offered["smiles"].to_numpy()
    n = len(target)

    def owners(mask):
        return np.bincount(owner[mask], minlength=n) > 0

    definite = owners(signals["match"])
    early = owners(signals["match"] & (offered["rank"].to_numpy() <= 25))
    require(np.array_equal(early, target["prefix"].to_numpy()), "prefix witness changed")
    possible = definite | owners(signals["unknown"])
    screened = definite | owners(signals["survivor"])
    direct, retained, union = (target[k].to_numpy() for k in ("direct", "retained", "offered"))
    weights = np.where(target["masked_c3"].to_numpy(), 0.15 / 238, 0.85 / 607)
    masks = {
        "development": np.ones(n, bool),
        "direct_miss": ~direct,
        "retained_miss": retained & ~direct,
        "outside_retained": ~retained,
        "pruned": union & ~retained,
        "unproposed": ~union,
    }
    report = {}
    for label, use in masks.items():
        tail = (use & ~definite)[owner]

        def count(values, use=use):
            return int((use & values).sum())

        def slots(values, tail=tail):
            return int((tail & values).sum())

        def distinct(values, tail=tail):
            return len(set(names[tail & values]))

        report[label] = dict(
            n=count(use),
            prefix=count(early),
            literal=count(owners(signals["literal"])),
            existing_cert=count(target[DIGEST].is_not_null().to_numpy()),
            cert_hit=count(target["drawing_rank"].to_numpy() > 0),
            existing_identity=count(target["identity"].to_numpy() > 0),
            comparable_identity=count(owners(signals["shared_digest"])),
            identity_match=count(owners(signals["identity"])),
            linked_key=count((target["cached_key"] == target["truth_key"]).fill_null(False).to_numpy()),
            lower=count(definite),
            upper=count(possible),
            conditional_upper=count(screened),
            unresolved=slots(signals["unknown"]),
            distinct_unknown=distinct(signals["unknown"]),
            noncomparable=slots(signals["unknown"] & ~signals["comparable"]),
            reject_atoms=slots(signals["unknown"] & signals["no_atoms"]),
            reject_bonds_only=slots(signals["unknown"] & ~signals["no_atoms"] & signals["no_bonds"]),
            reject_skeleton_only=slots(
                signals["unknown"] & ~(signals["no_atoms"] | signals["no_bonds"]) & signals["no_skeleton"]
            ),
            survivor=slots(signals["survivor"]),
            distinct_survivor=distinct(signals["survivor"]),
            weights=[float(weights[use & m].sum()) for m in (definite, screened, possible)],
        )
    return report


def run():
    target, ranked, top = references()
    names = pl.concat([ranked["smiles"], target["smiles"]]).unique().sort()
    inventory = cached(names)
    keyed = top.drop_nulls("smiles").join(inventory, on="smiles", how="left", validate="m:1")
    require(
        not keyed["cached_key"].null_count() and keyed["mk"].equals(keyed["cached_key"]), "prefix cache drift"
    )
    target, offered = positions(target, ranked, inventory)
    signals = assess(target, offered)
    return summarize(target, offered, signals)


if __name__ == "__main__":
    with Scope() as scope:
        result = run()
    print(json.dumps(result))
    print(process(), scope.report())
