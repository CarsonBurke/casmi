"""Project training endpoints and unlabelled nominations. Never request a held target."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import assembly_rank_graph as project
from scripts.discovery import generated_competition as model
from scripts.discovery import generated_competition_split as split
from scripts.discovery import generated_search_lock as search
from scripts.discovery.far_proposer_grammar import FIT, OWNER_SHA, SCAN_SHA, require, sha

SPLIT = "7df8a555af05fe4984c99af75a02d522d7708e4ee51a5406561b39b1da10068f"
OFFERS = "a53f6ab76f5bc1335ad81845aa6e16dafba50df1cffb0dd9f2f4ce8853ff7ddb"
BANK = split.ROOT / "graphs.parquet"
PROOF = BANK.with_suffix(".json")
OBS = ("molecule_id", "spectrum_id", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities")


def source():
    return {Path(p).name: sha(Path(p)) for p in [__file__, search.__file__, model.__file__, project.__file__]}


def scans(owners):
    ids = pl.Series("molecule_id", owners)
    data = (
        pl.scan_parquet(checked(FIT / "scans.parquet", SCAN_SHA))
        .filter(pl.col("molecule_id").is_in(ids.implode()))
        .select(*OBS)
        .collect()
    )
    require(data["molecule_id"].unique(maintain_order=True).equals(ids), "unbound scans")
    return data


def inputs():
    require(search.ISSUED == OFFERS, "changed generation")
    rows, doc = search.lock()
    require(doc["assignment"] == SPLIT, "wrong search assignment")
    masks = split.load(SPLIT)
    r = split.custody.load()
    require(np.array_equal(rows["owner_idx"].to_numpy(), masks["ordinals"]), "unbound proposals")
    return rows, masks, r


def authorized_endpoints(masks, r):
    """Only the contrast generator sees a measured isomer. Never admit it as donor."""
    train = masks["train_keep"]
    formula = split.training_formulas(r, train)
    pairs = split.pair_rows(formula, r.source_ids, r.disjoint, train)
    pairs = pairs[masks["fit"][pairs[:, 0]]]
    selected = masks["fit"].copy()
    selected[pairs[:, 1]] = True
    require(not (selected & ~train).any(), "unapproved training target")
    peers = {q: [] for q in np.flatnonzero(masks["fit"])}
    for a, b in pairs:
        if a != b:
            require(r.disjoint[r.source_ids[a], b] and formula[a] == formula[b], "invalid measured contrast")
            peers[a].append(b)
    ids = pl.Series("molecule_id", r.owner[selected])
    table = (
        pl.scan_parquet(checked(FIT / "owners.parquet", OWNER_SHA))
        .filter(pl.col("molecule_id").is_in(ids.implode()))
        .select("molecule_id", "smiles", "truth_key")
        .collect()
    )
    require(table["molecule_id"].equals(ids), "changed fit endpoints")
    keys = table["truth_key"].to_numpy().astype("U")
    require((np.char.str_len(keys) == 14).all(), "invalid canonical training key")
    ix = np.flatnonzero(selected)
    return peers, dict(zip(ix, table["smiles"], strict=True)), dict(zip(ix, keys, strict=True))


def drawings(offers, positive=()):
    names = pl.concat(
        [offers[key].explode(empty_as_null=True) for key in model.ROLES]
        + [pl.Series(list(positive), dtype=pl.String)]
    )
    return names.drop_nulls().filter(names.drop_nulls() != "").unique().sort().alias("smiles")


def inventory(rows, masks, r):
    _, smiles, _ = authorized_endpoints(masks, r)
    return drawings(rows, smiles.values())


def lookup(table):
    graphs = {s: (c, p) for s, c, p in table.iter_rows()}
    require(len(graphs) == len(table), "duplicated bank record")
    model.validate_graphs(graphs)
    return graphs


def load(digest):
    payload = json.loads(checked(PROOF, digest).read_bytes())
    require(
        payload["source"] == source() and payload["offers"] == OFFERS and payload["split"] == SPLIT,
        "projector drift",
    )
    rows, masks, r = inputs()
    table = pl.read_parquet(checked(BANK, payload["graphs"]))
    require(table["smiles"].equals(inventory(rows, masks, r)), "altered graph requests")
    return rows, masks, r, table


def build():
    scope = usage.Scope()
    require(not BANK.exists() and not PROOF.exists(), "graph output exists")
    names = inventory(*inputs())
    print("Distinct requests", len(names), flush=True)
    with threadpool_limits(1):
        table, known = project.project(names)
    graphs = lookup(table)
    del graphs
    table.write_parquet(BANK)
    payload = {
        "offers": OFFERS,
        "split": SPLIT,
        "source": source(),
        "graphs": sha(BANK),
        "count": len(names),
        "unique": table["code"].n_unique(),
        "no_cut": sum(not p for p in table["paths"]),
        "known": known,
        "process": usage.process(),
        "usage": scope.report(),
    }
    receipt.write(PROOF, payload)
    print(sha(PROOF), payload)


if __name__ == "__main__":
    build()
