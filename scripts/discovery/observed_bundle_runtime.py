"""Standalone observation, scoring, and submission interfaces."""

from __future__ import annotations

import csv
import io
import json
import os
from types import SimpleNamespace

import numpy as np

from scripts.discovery.observed_bundle import Certificates, read_public, read_smiles, require, verified


def bank(root, test, pins):
    from scripts.discovery import inverse_live, observed_bank, observed_search

    grid = observed_search.catalogue(root)
    vocab = inverse_live.adducts(root / "adducts.txt")
    observed = observed_search.from_parquet(test, grid=grid, vocab=vocab)
    return observed_bank.from_search(observed, grid, pin=pins["presence"], root=root / "presence")


def menu(raw, index):
    return SimpleNamespace(**{name: value[index] for name, value in raw.items()})


def select(m, values):
    require(values.shape == m.sid.shape and np.isfinite(values).all(), "invalid score")
    # The offline operator uses stable proposal order for exact score ties.
    order = np.argsort(-np.where(m.sid >= 0, values, -np.inf), axis=1, kind="stable")
    return np.take_along_axis(m.sid, order[:, :25], axis=1)


def project(root, pins, sid):
    from scripts.discovery import observed_sites
    from scripts.discovery.transfer_prior_lookup import decode

    sites = observed_sites.read(root / "graph", sid, pins["graph"])
    public = decode(read_public(root / "identity", sid, pins["identity"]))
    return sites, public


def transfer(root, pins, table, m, policy, arm, transport, *, device="cuda"):
    import torch

    from scripts.discovery import observed_transfer

    require(arm in observed_transfer.ARMS and transport in ("cross", "preserve"), "unsupported readout")
    blob = verified(root / "transfer.pt", pins["transfer"])
    state = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
    models = observed_transfer.from_state(state, device=device)
    del state, blob
    logits = observed_transfer.score(
        models,
        table.search.ions.values,
        {policy: m},
        lambda sid: project(root, pins, sid),
        arms=(arm,),
    )[policy]
    return getattr(logits, transport)[0]


def submit(path, ids, text, sample=None):
    require(text.shape == (len(ids), 25) and len(set(ids)) == len(ids), "wrong submission shape")
    by_id = {}
    for uid, seq in zip(ids, text.tolist(), strict=True):
        require(
            len(set(seq)) == 25 and all(x and not any(b in x for b in (";", "\r", "\n")) for x in seq),
            "duplicate, blank or malformed drawing",
        )
        by_id[uid] = ";".join(seq)
    order = list(ids)
    columns = ["molecule_id", "smiles"]
    if sample is not None and sample.is_file():
        with sample.open(newline="") as f:
            reader = csv.reader(f)
            require(next(reader) == columns, "different submission schema")
            names = [row[0] for row in reader]
        # The hidden rerun may replace the test roster without replacing the public sample.
        if len(names) == len(order) and set(names) == set(order):
            order = names
    tmp = path.with_suffix(".csv.partial")
    with tmp.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows((uid, by_id[uid]) for uid in order)
    os.replace(tmp, path)


def run(root, pins, test, output, policy, arm, transport, sample=None):
    import torch

    from scripts.discovery import observed_bank_io, runtime

    table = bank(root, test, pins)
    require(policy in runtime.POLICIES, "unknown menu")
    cert = Certificates(root / "identity", pins["identity"])
    with torch.inference_mode():
        network = runtime.restore(root / "structure.pt", pins["structure"])
        out, audit = runtime.serve(table, network, observed_bank_io.Stream, cert, cert.resolve)
        del network
        m = menu(out, runtime.POLICIES.index(policy))
        score = m.scores if arm == "structure" else transfer(root, pins, table, m, policy, arm, transport)
    chosen = select(m, score)
    fallback = fill_short(root, test, table, cert, chosen)
    text = read_smiles(root / "identity", chosen, pins["identity"])
    submit(output, table.ids, text, sample)
    print(
        json.dumps(
            dict(
                owners=len(table.ids),
                physical=len(table.sid),
                audit=audit,
                resolved=cert.resolved,
                fallback=fallback,
            )
        )
    )


def _nearest(grid, measurements, span):
    """Nearest inventories under each physical channel, including unrecognized raw adducts."""
    from casmi.chem import parse_adduct
    from casmi.inverse.observed_search import channels

    groups = {}
    for mz, raw in measurements:
        if mz is None or not np.isfinite(mz) or mz <= 0:
            continue
        name = raw or ""
        parsed = parse_adduct(name)
        if parsed is None or not parsed.charge or parsed.n_mol < 1:
            name = "[M-H]-" if name.endswith("-") else "[M+H]+"
        for channel in channels(name):
            carrier = parse_adduct(channel.adduct)
            neutral = carrier.neutral_mass(mz) - channel.shift / carrier.n_mol
            mid = int(np.searchsorted(grid.mass, neutral))
            near = np.arange(max(0, mid - span), min(mid + span, len(grid.mass)))
            for g in near[channel.allowed(grid.formula[near])]:
                distance = (abs(grid.mass[g] - neutral), -channel.log_prior)
                if g not in groups or distance < groups[g]:
                    groups[g] = distance
    if not groups:
        return range(min(span, len(grid.mass)))
    return sorted(groups, key=lambda g: (*groups[g], g))


def complete(row, grid, measurements, cert, banned):
    """Fill only the missing suffix. Keep proposed and added skeletons disjoint."""
    cursor = int((row >= 0).sum())
    require(np.all(row[:cursor] >= 0) and np.all(row[cursor:] == -1), "non-suffix padding")
    if cursor == len(row):
        return
    used = set(cert[row[:cursor]].tolist())
    done = set()
    span = min(32, len(grid.mass))
    while span:
        for g in _nearest(grid, measurements, span):
            if g in done:
                continue
            done.add(g)
            start = int(grid.off[g])
            stop = start + int(grid.reps[g])
            for pos in range(start, stop, 128):
                ids = np.arange(pos, min(pos + 128, stop))
                for sid, skeleton in zip(ids.tolist(), cert[ids].tolist(), strict=True):
                    if sid in banned or skeleton in used:
                        continue
                    used.add(skeleton)
                    row[cursor] = sid
                    cursor += 1
                    if cursor == len(row):
                        return
        if span == len(grid.mass):
            break
        span = min(span * 2, len(grid.mass))
    raise ValueError("catalogue too small for a complete submission")


def fill_short(root, test, table, cert, chosen):
    import polars as pl

    from scripts.discovery import observed_search

    missing = np.flatnonzero((chosen < 0).any(axis=1))
    count = int((chosen < 0).sum())
    if len(missing):
        grid = observed_search.catalogue(root)
        raw = pl.read_parquet(test, columns=["molecule_id", "precursor_mz", "adduct"])
        banned = set(table.search.banned.tolist())
        for i in missing:
            rows = raw.filter(pl.col("molecule_id") == str(table.ids[i]))
            measurements = rows.select("precursor_mz", "adduct").unique().rows()
            complete(chosen[i], grid, measurements, cert, banned)
    return dict(owners=len(missing), positions=count, offline_credit=0)
