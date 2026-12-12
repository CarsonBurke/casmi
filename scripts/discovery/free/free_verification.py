"""Audit signed paired Writer draws and the observable rank prefix without issuing proposals.

Inputs are the pinned acquired query order and vocabulary, raw token archives, locked
offers, and a read-only exact-literal key projection. This verifier neither imports
the writer/resolver nor recomputes any molecular structure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

import casmi
from casmi import _moved, cache, chem, receipt, usage
from scripts.discovery import sibling

ROOT = Path("data/tmp/discovery_free_writer_20261211")
BUNDLE = Path("data/tmp/discovery_20261211/raw-v5-clean")
LOCK = "21bffec33ea0d78295dc5bbba14d3dc0afca25ebac8cde42c10d812aeb150a5a"
MANIFEST = "54727b31aa5a339bc1a372526a6482d998121e543257db9f3ddee8568bfeb51f"
ISSUER = "6ddab582d551bd22a9dcbaf88b56123e0dd838549914532720b6fa2cc33a40bc"
RESOLVER = "2dff3b517dab87848617f43435ceb4052748dc65452d7d8caa49b1cd80c81c55"
TREE = "bc677c7d63967e90be72ba0a63204e255e5095d5"
ARMS = ("native", "free")
N = 845
WIDTHS = (160, 64, 32)
START = (0, 160, 224)
BUDGETS = {256: (16, (160, 64, 32)), 128: (8, (80, 32, 16))}
OUTPUTS = {"routes", "offers", "origins", "counts", "offers128", "origins128", "counts128"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path, digest):
    check(not path.is_symlink(), "unexpected redirected input")
    actual = receipt.file_digest(path)
    check(actual == digest if isinstance(digest, dict) else actual["sha256"] == digest, "digest mismatch")


def read_json(path, digest):
    verify(path, digest)
    return json.loads(path.read_bytes())


def read_frame(path, digest):
    verify(path, digest)
    return pl.read_parquet(path)


def bind(sha):
    check(sha == LOCK and not ROOT.is_symlink(), "unexpected release")
    proof = read_json(ROOT / "resolution.json", sha)
    code = proof["source"]
    check(
        proof["version"] == 1
        and set(proof["arms"]) == set(ARMS)
        and code["resolver"]["sha256"] == RESOLVER
        and code["issuer"]["sha256"] == ISSUER,
        "unexpected release code",
    )
    verify(sibling("free_draw.py"), code["issuer"])
    verify(sibling("free_resolve.py"), code["resolver"])
    for name, path in {
        "casmi.cache": Path(cache.__file__),
        "casmi.chem": Path(chem.__file__),
        "casmi.denovo.tokens": _moved.module_file("casmi.denovo.tokens", Path(casmi.__file__).parents[1]),
        "scripts.discovery.issue_blind": sibling("issue_blind.py"),
        "scripts.discovery.resolve_blind": sibling("resolve_blind.py"),
    }.items():
        verify(path, code["dependencies"][name])
    manifest = read_json(BUNDLE / "manifest.json", MANIFEST)
    verify(BUNDLE / "queries.parquet", manifest["files"]["queries.parquet"])
    names = pl.read_parquet(BUNDLE / "queries.parquet", columns=["molecule_id"])["molecule_id"].to_list()
    check(len(names) == N and sorted(set(names)) == names, "wrong owner axis")
    vocab = read_json(BUNDLE / "context/vocab.json", manifest["files"]["context/vocab.json"])["tokens"]
    return proof, names, Decoder(vocab)


@dataclass
class Decoder:
    vocab: list
    codes: dict = field(default_factory=dict)
    index: dict = field(default_factory=dict)

    def __post_init__(self):
        check(len(self.vocab) == len(set(self.vocab)), "ambiguous vocabulary")
        self.stop = bytes([self.vocab.index("<eos>")])
        self.drop = {self.vocab.index("<pad>"), self.vocab.index("<bos>")}

    def decode(self, row):
        prefix = row.tobytes().split(self.stop, 1)[0]
        if prefix not in self.codes:
            literal = "".join(self.vocab[t] for t in prefix if t not in self.drop)
            self.codes[prefix] = self.index.setdefault(literal, len(self.index))
        return self.codes[prefix]


@dataclass
class Stream:
    menus: list
    score: np.ndarray
    literal: np.ndarray
    frames: dict


def read_stream(proof, arm, decoder, n):
    root, issued = ROOT / arm, ROOT / f"{arm}-offers"
    check(not root.is_symlink() and not issued.is_symlink(), "redirected arm")
    pub = read_json(issued / "receipt.json", proof["arms"][arm])
    check(pub["arm"] == arm and set(pub["outputs"]) == OUTPUTS, "wrong published arm")
    raw = read_json(root / "receipt.json", pub["decoder"])
    stats = raw["measurements"]
    check(
        raw["arm"] == arm
        and raw["zero_donors"] is (arm == "free")
        and raw["version"] == 2
        and raw["revision"] == TREE
        and raw["manifest"] == MANIFEST
        and raw["inputs"] == proof["source"]["issuer"]
        and raw["issuer"]["sha256"] == proof["source"]["dependencies"]["scripts.discovery.issue_blind"]
        and raw["draws"] == list(WIDTHS)
        and raw["seed"] == 173
        and raw["batch"] == raw["slab"] == raw["width"] == 32
        and stats["dtype"] == "bf16"
        and stats["queries"] == stats["eligible"] == n
        and stats["scans"] == stats["scans_used"] == 2053
        and stats["donors"] == (13488 if arm == "native" else 0),
        "wrong draw receipt",
    )
    frames = {k: read_frame(issued / f"{k}.parquet", sha) for k, sha in pub["outputs"].items()}
    files = dict(raw["files"])
    routes = read_frame(root / "routes.parquet", files.pop("routes.parquet"))
    check(routes.equals(frames.pop("routes")) and len(routes) == 3 * n, "wrong menu transfer")
    menus = [[None] * 3 for _ in range(n)]
    for k, (q, i, f, w) in enumerate(routes.select("qid", "route", "formula", "planned_draws").iter_rows()):
        check((i, q) == divmod(k, n) and WIDTHS[i] == w and f, "wrong menu or owner")
        menus[q][i] = signature(f)

    score = np.full((n, 256), np.nan, dtype=np.float32)
    ordinal = np.full((n, 256), -1, dtype=np.int32)
    for i, width in enumerate(WIDTHS):
        for slab, a in enumerate(range(0, n, 32)):
            name = f"formula-{i + 1}-{slab:03d}_w0p00.npz"
            verify(root / name, files.pop(name))
            b = min(n, a + 32)
            with np.load(root / name, allow_pickle=False) as z:
                check(
                    set(z.files) == {"qids", "ids", "done", "score_cond", "score_prior"},
                    "unexpected tape fields",
                )
                check(np.array_equal(z["qids"], np.arange(a, b)), "query permutation")
                ids, done, cond = z["ids"], z["done"], z["score_cond"]
                check(
                    ids.ndim == 3
                    and ids.dtype == np.uint8
                    and ids.shape[2] > 0
                    and done.dtype == np.bool_
                    and cond.dtype == np.float32
                    and ids.shape[:2] == done.shape == cond.shape == (b - a, width),
                    "unexpected tape dimensions",
                )
                score[a:b, START[i] : START[i] + width] = cond
                r, c = np.nonzero(done & np.isfinite(cond))
                ordinal[r + a, c + START[i]] = np.fromiter(
                    (decoder.decode(ids[x, y]) for x, y in zip(r, c, strict=True)),
                    dtype=np.int32,
                    count=len(c),
                )
    check(not files, "unconsumed tapes")
    return Stream(menus, score, ordinal, frames)


@lru_cache(maxsize=8192)
def signature(formula):
    counts = chem.parse_formula(formula)
    check(counts, "empty formula")
    return tuple(sorted(counts.items()))


@lru_cache(maxsize=8192)
def mass(formula):
    m = re.search(r"([+-])(\d*)$", formula)
    charge = 0 if m is None else int(m[2] or "1") * (-1 if m[1] == "-" else 1)
    return chem.formula_mass(chem.parse_formula(formula)) - charge * chem.ELECTRON


def warm(index, store):
    names = list(index)
    projection = store.held(pl.Series("smiles", names, dtype=pl.String))
    check(projection["smiles"].n_unique() == len(projection), "non-unique cache records")
    values = [None] * len(names)
    for s, raw in projection.iter_rows():
        values[index[s]] = raw.decode("ascii")
    digest = hashlib.sha256()
    for s, k in zip(names, values, strict=True):
        digest.update(s.encode() + b"\0" + (b"?" if k is None else k.encode()) + b"\n")
    return values, digest.hexdigest()


def route(draw):
    check(0 <= draw < 256, "out-of-range draw")
    i = 2 if draw >= 224 else int(draw >= 160)
    return i, draw - START[i]


def trace(stream, names, budget, keys, witnesses):
    """Bind every claimed rank to its own raw bytes, never to another occurrence of the key."""
    suffix = "128" if budget == 128 else ""
    cap, limits = BUDGETS[budget]
    counts, offers, origins = (stream.frames[k + suffix] for k in ("counts", "offers", "origins"))
    check(
        counts.columns == ["molecule_id", "count"]
        and counts["molecule_id"].to_list() == names
        and counts["count"].dtype == pl.UInt16
        and not counts["count"].null_count()
        and len(offers) == len(origins) == counts["count"].sum()
        and offers.columns == ["molecule_id", "rank", "metric_key", "smiles", "formula", "exact_mass"]
        and origins.columns == ["molecule_id", "rank", "route", "draw", "route_draw", "score_cond"]
        and origins["score_cond"].dtype == pl.Float32,
        "changed response axis",
    )
    pairs = zip(offers.iter_rows(), origins.iter_rows(), strict=True)
    rows = []
    for q, count in enumerate(counts["count"]):
        check(count <= cap, "excess offers")
        claimed = []
        seen = set()
        for pos in range(1, count + 1):
            (name, rank, key, smiles, formula, m), (owner, k, i, j, local, score) = next(pairs)
            check(
                name == owner == names[q] and rank == k == pos and key not in seen, "wrong rank or duplicate"
            )
            check(route(j) == (i, local) and local < limits[i], "wrong route or nested budget")
            token = stream.literal[q, j]
            check(
                token >= 0
                and np.isfinite(score)
                and np.float32(score).tobytes() == stream.score[q, j].tobytes(),
                "incomplete or altered score",
            )
            check(key == keys[token] and re.fullmatch("[A-Z]{14}", key) and smiles, "unbacked winner key")
            check(signature(formula) == stream.menus[q][i] and m == mass(formula), "wrong formula or mass")
            witness = (formula, smiles)
            check(
                witnesses.setdefault(token, witness) == witness,
                "one literal has conflicting output chemistry",
            )
            seen.add(key)
            claimed.append(j)
        rows.append(claimed)
    return rows


def replay(stream, claims, budget, keys, witnesses, mandatory, possible):
    """Exhaustively check the prefix, bounding unknown formula and cold literal evidence separately."""
    cap, sizes = BUDGETS[budget]
    slots = np.concatenate([np.arange(start, start + size) for start, size in zip(START, sizes, strict=True)])
    stats = Counter(rows=len(claims))
    for q, winners in enumerate(claims):
        available = slots[stream.literal[q, slots] >= 0]
        order = available[np.lexsort((available, -stream.score[q, available]))]
        stats["eligible"] += len(order)
        stats["empty"] += not winners
        stats["full"] += len(winners) == cap
        seen = set()
        unknown = set()
        unresolved = set()
        last_score = None
        k = 0
        for draw in order.tolist():
            i, _ = route(draw)
            atom_counts = stream.menus[q][i]
            token = int(stream.literal[q, draw])
            key = keys[token]
            possible.add(token)
            stats["inspected"] += 1
            score = float(stream.score[q, draw])
            stats["tied_draws"] += last_score == score
            last_score = score
            if key == "" or key in seen:
                stats["empty_or_repeated_key"] += 1
                continue
            mandatory.add(token)
            if key is None:
                unknown.add((token, atom_counts))
                continue
            if token not in witnesses:
                unresolved.add((token, atom_counts))
                continue
            if signature(witnesses[token][0]) != atom_counts:
                stats["incompatible_formula"] += 1
                continue
            check(k < len(winners) and winners[k] == draw, "qualifying draw omitted or out of order")
            seen.add(key)
            stats["winners"] += 1
            stats["uncontested_winners"] += not unknown and not unresolved
            k += 1
            if k == cap:
                break
        check(k == len(winners), "missing claimed winner in independent replay")
        stats["cold_pairs"] += len(unknown)
        stats["unwitnessed_warm_pairs"] += len(unresolved)
        stats["rows_with_cold"] += bool(unknown)
        stats["rows_with_unwitnessed_warm"] += bool(unresolved)
        stats["uncontested_rows"] += not unknown and not unresolved
    return dict(stats)


def audit(streams, names, keys, counts):
    witnesses = {}
    rows = {(arm, b): trace(streams[arm], names, b, keys, witnesses) for arm in streams for b in BUDGETS}
    mandatory, possible = set(), set()
    report = {
        f"{arm}_{b}": replay(streams[arm], claims, b, keys, witnesses, mandatory, possible)
        for (arm, b), claims in rows.items()
    }
    held = sum(k is not None for k in keys)
    check(
        counts["literals"] == len(keys) and held >= counts["held"] + counts["new_keys"],
        "cache inventory mismatch",
    )
    check(len(mandatory) <= counts["described"] <= len(possible), "descriptor count outside prefix bounds")
    report["support"] = dict(
        distinct_literals=len(keys),
        witnessed_literals=len(witnesses),
        held=held,
        growth_after_issue=held - counts["held"] - counts["new_keys"],
        mandatory=len(mandatory),
        possible=len(possible),
        described=counts["described"],
        cold_distinct=sum(keys[i] is None for i in mandatory),
        warm_unwitnessed_distinct=sum(keys[i] is not None and i not in witnesses for i in mandatory),
        max_unexamined_if_no_overfetch=len(possible) - counts["described"],
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        proof, names, decoder = bind(args.sha256)
        streams = {arm: read_stream(proof, arm, decoder, len(names)) for arm in ARMS}
        decoder.codes.clear()
        keys, digest = warm(decoder.index, chem.MetricKeys())
        report = audit(streams, names, keys, proof["stats"])
        print(
            json.dumps(
                dict(
                    results=report,
                    warm_projection_sha256=digest,
                    release=args.sha256,
                    code=receipt.file_digest(Path(__file__)),
                    usage=scope.report(),
                    process=usage.process(),
                ),
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
