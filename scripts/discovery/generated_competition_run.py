"""Freeze all raw scores in both intensity conditions before opening any held target."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import far_panel_release as release
from scripts.discovery import generated_competition as model
from scripts.discovery import generated_competition_bank as bank
from scripts.discovery import generated_competition_fit as fit
from scripts.discovery import generated_competition_issue as issuer
from scripts.discovery.far_proposer_grammar import require, sha

FIT = "3200b19f39afa10ba3811b4e0121aace305f68faec5fea5c9278d5cda2e84b7d"
ROOT = fit.ROOT
PROOF = ROOT / "issue.json"
ISSUER = Path(issuer.__file__).resolve()
ARMS = ("real", "permuted")


def scripts():
    return {Path(p).name: sha(Path(p)) for p in [__file__, fit.__file__, ISSUER, release.__file__]}


def inputs():
    beta = fit.load(FIT)
    offers, masks, r, table = bank.load(fit.BANK)
    held = masks["held"]
    rows = offers.filter(pl.Series(held[masks["ordinals"]]))
    require(np.array_equal(rows["owner_idx"].to_numpy(), np.flatnonzero(held)), "held ordinals")
    table = table.filter(pl.col("smiles").is_in(bank.drawings(rows).implode()))
    scans = bank.scans(r.owner[held])
    return scans, rows.select(*model.ROLES), table, beta, masks, r


def physical(scans):
    return scans.select(pl.col("molecule_id").rle_id().alias("group"), *issuer.PHYSICAL)


def score(scans, rows, table, beta):
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp).resolve()
        scans.write_ipc(folder / "test.arrow")
        rows.write_ipc(folder / "offers.arrow")
        table.write_ipc(folder / "graphs.arrow")
        np.save(folder / "weights.npy", beta)
        payload = {p.name: sha(p) for p in folder.iterdir()}
        require(payload["weights.npy"] == sha(fit.PARAMS), "unregistered coefficients")
        env = {
            k: os.environ[k]
            for k in ("PATH", "OPENBLAS_NUM_THREADS", "POLARS_MAX_THREADS", "OMP_NUM_THREADS", "MLQ_CPUS")
            if k in os.environ
        }
        env.update(CUDA_VISIBLE_DEVICES="", CASMI_CACHE_ROOT=str(folder / "empty"))
        subprocess.run([sys.executable, "-I", str(ISSUER)], cwd=folder, env=env, check=True)
        reply = pl.read_ipc(folder / "scores.arrow", memory_map=False)
    return reply, payload


def verify(response, rows, graphs):
    require(
        tuple(response.columns) == ("names", "prior", "logits") and len(response) == len(rows),
        "incomplete scores",
    )
    for record, streams in zip(response.iter_rows(), rows.iter_rows(), strict=True):
        names, prior = model.menu(streams, graphs)
        require(record[0] == names and np.array_equal(record[1], prior), "altered nominees")
        logits = np.array(record[2], float)
        require(
            (not len(names) and not logits.size or logits.shape == (len(names), len(model.MODELS)))
            and np.isfinite(logits).all(),
            "invalid likelihoods",
        )


def freeze():
    scope = usage.Scope()
    require(
        not PROOF.exists() and not any((ROOT / f"{arm}.parquet").exists() for arm in ARMS), "prior issuance"
    )
    scans, rows, table, beta, masks, r = inputs()
    graphs = bank.lookup(table)
    views = [physical(frame) for frame in (scans, release.negative(scans))]
    require(
        views[0].drop("ms2_normalized_intensities").equals(views[1].drop("ms2_normalized_intensities")),
        "placebo changed physical axis",
    )
    changed_support = 0
    for x, y in zip(*[v["ms2_normalized_intensities"].to_list() for v in views], strict=True):
        require(np.array_equal(np.sort(x), np.sort(y)), "changed peak distribution")
        changed_support += int(not np.array_equal(np.asarray(x) > 0, np.asarray(y) > 0))
    replies, items = {}, {}
    for arm, view in zip(ARMS, views, strict=True):
        replies[arm], payload = score(view, rows, table, beta)
        verify(replies[arm], rows, graphs)
        items[arm] = {"inputs": payload}
    require(
        replies["real"].select("names", "prior").equals(replies["permuted"].select("names", "prior")),
        "arm menu drift",
    )
    for arm, reply in replies.items():
        path = ROOT / f"{arm}.parquet"
        reply.write_parquet(path, metadata={"fit": FIT, "arm": arm, "offers": bank.OFFERS})
        require(reply.equals(pl.read_parquet(path)), "changed outputs")
        items[arm]["sha256"] = sha(path)
    doc = {
        "arms": items,
        "changed_support": changed_support,
        "scripts": scripts(),
        "fit": FIT,
        "owners": int(masks["held"].sum()),
        "families": len(np.unique(r.family[masks["held"]])),
        "scans": len(scans),
        "choices": int(replies["real"]["names"].list.len().sum()),
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(PROOF, doc)
    print(sha(PROOF), doc)


def lock(digest):
    doc = json.loads(checked(PROOF, digest).read_bytes())
    require(doc["scripts"] == scripts() and doc["fit"] == FIT, "scoring drift")
    scans, rows, table, beta, masks, r = inputs()
    require(
        doc["owners"] == len(rows) == masks["held"].sum() and doc["scans"] == len(scans),
        "incomplete register",
    )
    graphs = bank.lookup(table)
    replies = {}
    for arm in ARMS:
        proof = doc["arms"][arm]
        path = checked(ROOT / f"{arm}.parquet", proof["sha256"])
        meta = pl.read_parquet_metadata(path)
        require((meta["arm"], meta["fit"], meta["offers"]) == (arm, FIT, bank.OFFERS), "wrong issuance")
        require(proof["inputs"]["weights.npy"] == sha(fit.PARAMS), "wrong model")
        replies[arm] = pl.read_parquet(path)
        verify(replies[arm], rows, graphs)
    return replies, scans, graphs, beta, masks, r


if __name__ == "__main__":
    with threadpool_limits(1):
        freeze()
