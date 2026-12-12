"""Audit raw axis mapping, packed identity and same-source historical opportunities."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.eval.transfer import checked
from casmi.inverse import fingerprint
from casmi.queries import read_queries
from scripts.discovery import retrieval_agree_issue as issue
from scripts.discovery import v13_ko_rank_inputs
from scripts.discovery.refit_model_data import digest, require

PREPARED = "29e24624e0ae1f96fa4f5b478be40434d5c34fc4e8030882a7f8b0e3455dec77"
GENERATION = "c09e5b9e3a8a4800e64ecabfe9204d5b20ac663a0c70c30618efcd51bbe76b5a"
ISSUE = "768e2d561788f07892167f6784129a7ec3a8d04b9f98086bee1dcbb9f9842d28"


def audit(name):
    inputs = issue.inputs
    path = checked(inputs.w1.ROOT / "discovery_provider.py", inputs.PROVIDER)
    sys.path.insert(0, str(path.parent.resolve()))
    import discovery_provider as mod

    require(Path(mod.__file__).resolve() == path.resolve(), "wrong provider")
    record = inputs.load(name, PREPARED)
    prices = issue.read(name, GENERATION, PREPARED, ISSUE)
    slots = inputs.slots(name)
    qpath = checked(*inputs.PANELS[name][1])
    queries = read_queries(qpath).select(pl.col("qid").cast(pl.Int64), "molecule_id")
    ids = queries.sort("qid")["molecule_id"]
    scan = (
        pl.scan_parquet(checked(*inputs.PANELS[name][0]))
        .select(sorted(mod._RAW))
        .filter(pl.col("molecule_id").is_in(ids.implode()))
        .collect()
    )
    reordered = queries.sort("qid").join(scan, on="molecule_id", how="left", maintain_order="left_right")
    with TemporaryDirectory(dir=inputs.ROOT.parent) as tmp:
        raw = Path(tmp) / "reordered.parquet"
        reordered.select(sorted(mod._RAW)).write_parquet(raw)
        mapping, sparse = mod.inputs(raw, qpath)
    pos = record["qid"].argsort()
    require(np.array_equal(record["qid"][record["owner"]], slots["qid"].to_numpy()), "row owner drift")
    require(np.array_equal(mapping.sort("owner")["qid"], record["qid"][pos]), "query axis")
    for i, j in enumerate(pos):
        a, b = slice(*sparse[0][i : i + 2]), slice(*record["ptr"][j : j + 2])
        require(
            np.array_equal(sparse[1][a], record["idx"][b]) and np.array_equal(sparse[2][a], record["w"][b]),
            "observation drift",
        )
    names = slots["smiles"].unique(maintain_order=True)
    require(names.gather(record["drawing"]).equals(slots["smiles"]), "literal misalignment")
    ix = np.linspace(0, len(names) - 1, 256, dtype=int)
    packed = np.empty((len(ix), 1152), np.uint8)
    for store, columns, counts in (
        (chem.morgan_cache(), packed[:, :256], False),
        (fingerprint.fp_cache(), packed[:, 256:], True),
    ):
        inputs.w1.encoder._packed(names.gather(ix), store, columns, counts)
    require(np.array_equal(packed, record["packed"][ix]), "wrong fingerprint")
    full, owners, _ = v13_ko_rank_inputs.acquire(name, corrected=True)
    require(full.select(slots.columns).equals(slots), "archive order")
    truth = owners.sort("qid")["truth_key"].to_numpy()
    key = np.char.decode(chem.MetricKeys().keys(full["smiles"], require_cached=True), "ascii")
    owner = np.searchsorted(record["qid"][pos], full["qid"].to_numpy())
    matched = key == truth[owner]
    member = (full["member"] & ~full["written"]).to_numpy()
    result = {}
    for tag in ("duplex", "agree"):
        z = prices[tag]
        order = np.lexsort((full["ik14"].to_numpy().astype("S14"), -z, owner))
        subset = (
            pl.DataFrame({"owner": owner[order], "mk": key[order]})
            .with_row_index("row")
            .unique(["owner", "mk"], keep="first", maintain_order=True)["row"]
            .to_numpy()
        )
        ordered = order[subset]
        selected = ordered[matched[ordered]]
        rows = []
        for which in (True, False):
            ix = selected[member[selected] == which]
            if not len(ix):
                continue
            lead = np.full(len(truth), np.inf)
            lead[owner[ix]] = z[ix]
            above = z[ordered] > lead[owner[ordered]]
            same = np.bincount(owner[ordered][above & (member[ordered] == which)], minlength=len(truth))[
                owner[ix]
            ]
            cross = np.bincount(owner[ordered][above & (member[ordered] != which)], minlength=len(truth))[
                owner[ix]
            ]

            def rr(v):
                return float(np.where(v < 25, 1 / (v + 1), 0).mean())

            rows.append(
                dict(
                    member=bool(which),
                    found=len(ix),
                    all=rr(same + cross),
                    restricted=rr(same),
                    above_same=float(np.median(same)),
                    above_other=float(np.median(cross)),
                )
            )
        result[tag] = rows
    return dict(scores=result, code=digest(__file__), allow_promotion=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=("h1", "np500"))
    name = p.parse_args().name
    with usage.Scope() as scope:
        report = audit(name)
    report.update(process=usage.process(), scope=scope.report())
    path = issue.fit.ROOT / f"{name}_audit.json"
    with path.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(path, digest(path), report)
