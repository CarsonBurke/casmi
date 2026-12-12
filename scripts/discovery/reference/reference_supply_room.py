"""Ceiling from published CID labels, excluding the simulated omission population."""

import argparse
import json

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import reference_supply_qtof as probe
from scripts.discovery.refit_model_data import digest, require, sha

old = probe.old
ROOT = probe.ROOT
PIN = "ce4839bf48fb782416bfac26a56fe6d9130b698ead0c3a0959312715ed96db9b"


def certify():
    doc = json.loads(old.checked(ROOT / "qtof.json", PIN).read_bytes())
    require(doc["program"] == digest(probe.__file__), "changed public reader")
    info, pairs = probe.collect()
    require(all(doc[k] == v for k, v in info.items()), "different public metadata")
    path = ROOT / "qtof_labels.parquet"
    with path.open("xb") as f:
        pairs.write_parquet(f)
    return dict(source=PIN, program=digest(__file__), payload=digest(path), rows=len(pairs))


def grade(pin):
    doc = json.loads(old.checked(ROOT / "qtof_labels.json", pin).read_bytes())
    require(doc["source"] == PIN and doc["program"] == digest(__file__), "changed lock")
    pairs = pl.read_parquet(old.checked(ROOT / "qtof_labels.parquet", doc["payload"]))
    proof = json.loads(old.checked(old.ROOT / "release.json", probe.prior.contacts.PIN).read_bytes())
    z = old.io.load(old.ROOT / "offers.npz", proof["payload"])
    bands, profile = old.prior.load()
    require(sha(z.owners) == profile["history"]["owners"], "different exposure roster")
    d = old.audit.align(z.owners)
    cls = d["v13_cls"].to_numpy()
    keep = np.isin(cls, ["C1", "C2"])
    require(keep.sum() == 607, "wrong scope")
    cls = cls[keep]
    d = d.filter(pl.Series(keep))
    truth = d["truth_key"].to_numpy().astype("S14")
    offer = z.keys[keep]
    scores = d["v13_raw_window"].to_numpy()
    require(np.array_equal(scores, old.rr(offer[:, :25] == truth[:, None])), "wrong control")
    eligible = np.isin(truth, bands["history"].key)
    old_contacts = np.zeros(z.keys.shape, bool)
    old_contacts[z.owner, z.col] = True
    valid = (old_contacts[keep] & (offer == truth[:, None])).any(1)
    require(valid.sum() == 25 and not (valid & ~eligible).any(), "changed approval")
    cid = pairs.filter(pl.col("mode") == "CID")
    arms = dict(
        all=pairs,
        cid=cid,
        proton=cid.filter(pl.col("adduct").is_in(["[M+H]+", "[M-H]-"])),
        replicated=cid.group_by("key", "adduct").len().filter(pl.col("len") >= 2),
    )
    masks = dict(
        members=np.ones(len(cls), bool),
        C1=cls == "C1",
        C2=cls == "C2",
        np=d["pool"].to_numpy() == "np",
        pub=d["pool"].to_numpy() == "pub",
        e180=d["pool"].to_numpy() == "e180",
    )
    summary = {}
    for name, frame in arms.items():
        keys = frame["key"].unique().to_numpy().astype("S14")
        matches = np.isin(truth, keys)
        exposed = np.isin(offer, keys)
        summary[name] = {}
        for group, m in masks.items():
            pos = matches & m
            if not m.any():
                continue
            summary[name][group] = dict(
                n=int(m.sum()),
                hits=int(pos.sum()),
                eligible=int((pos & eligible).sum()),
                already=int((pos & valid).sum()),
                first=int((pos & (scores == 1)).sum()),
                unoffered=int((pos & ~(offer == truth[:, None]).any(1)).sum()),
                leader_wrong=int((m & exposed[:, 0] & (scores < 1)).sum()),
                exposed=int((m & exposed.any(1)).sum()),
                wrong_only=int((m & exposed.any(1) & ~matches).sum()),
                ceiling=float((1 - scores[pos]).sum() / m.sum()),
                credit=float(scores[pos].sum()),
            )
    require(
        summary["cid"]["members"]["hits"] == 36 and summary["cid"]["np"]["hits"] == 20,
        "changed public overlap",
    )
    print(summary["cid"], flush=True)
    return dict(lock=pin, summary=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        if args.pin:
            old.io.publish(ROOT / "qtof_room.json", scope, **grade(args.pin))
        else:
            old.io.publish(ROOT / "qtof_labels.json", scope, **certify())
