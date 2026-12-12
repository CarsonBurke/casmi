"""Issue the exact K16 and nested K8 Writer proposals without opening any answers.

Every frontier advances in stable score order. Its next r distinct literal/composition
pairs must all be examined if it still needs r keys. Schedule only those pairs,
sharing a single literal, formula and metric-key lookup across both arms and budgets.
"""

from __future__ import annotations

import argparse
import heapq
import json
import multiprocessing as mp
import tempfile
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi import cache, chem, receipt, usage
from casmi.compile_cache import grant
from casmi.denovo import tokens
from scripts.discovery import issue_blind
from scripts.discovery import resolve_blind as ref
from scripts.discovery.issue_blind import bound, check

ROOT = Path("data/tmp/discovery_free_writer_20261211")
ARMS = ("native", "free")
DRAWS = (160, 64, 32)
BUDGETS = {"": 16, "128": 8}
SLAB = 32
OWNERS = 845
ISSUER = "6ddab582d551bd22a9dcbaf88b56123e0dd838549914532720b6fa2cc33a40bc"
ROUTE = np.repeat(np.arange(3), DRAWS).tolist()
LOCAL = [j for n in DRAWS for j in range(n)]
PREFIX = [2 * j < DRAWS[i] for j, i in zip(LOCAL, ROUTE, strict=True)]
ORIGINS = {
    "molecule_id": pl.String,
    "rank": pl.UInt16,
    "route": pl.UInt8,
    "draw": pl.UInt16,
    "route_draw": pl.UInt16,
    "score_cond": pl.Float32,
}
ROUTES = {
    "qid": pl.Int64,
    "route": pl.UInt8,
    "formula": pl.String,
    "formula_choices": pl.UInt8,
    "planned_draws": pl.UInt16,
    "fallback_delta_da": pl.Float64,
}
PINS = {
    issue_blind: "fc480f39d36dd9aa88b1ccf998a1a9970b68ce3b994463fed7f09d8c2abcd978",
    ref: "111f52db81d3d4dcb7d303f0bd91fc4a92e9df7395cc8ab9649b9e4fa4dd5b69",
    chem: "112470588092acdc2ceb14702c4d592e6ca6357ca6631c1e115a6a63962b7ba7",
    cache: "2aefd4d083309456e0509d3916cdd96e1cc528a23ab881676a11f1f07413f878",
    tokens: "e680295b03f244d274803932326f22f36149253b00786c245c6dc35f94cfedb7",
}


def source():
    issuer = receipt.file_digest(Path(__file__).with_name("free_draw.py"))
    check(issuer["sha256"] == ISSUER, "unregistered paired issuer")
    for module, sha in PINS.items():
        check(
            receipt.file_digest(Path(module.__file__))["sha256"] == sha, f"changed source {module.__name__}"
        )
    return {
        "resolver": receipt.file_digest(Path(__file__)),
        "issuer": issuer,
        "dependencies": {module.__name__: sha for module, sha in PINS.items()},
    }


def verify(path, expected):
    check(not path.is_symlink() and receipt.file_digest(path) == expected, f"corrupt payload {path}")


def inputs():
    manifest = bound(ref.BUNDLE / "manifest.json", ref.MANIFEST)
    for name in ("queries.parquet", "context/vocab.json"):
        verify(ref.BUNDLE / name, manifest["files"][name])
    vocab = tokens.Vocab(tuple(json.loads((ref.BUNDLE / "context/vocab.json").read_bytes())["tokens"]))
    roster = pl.read_parquet(ref.BUNDLE / "queries.parquet", columns=["molecule_id"])
    ids = roster["molecule_id"]
    check(not ids.null_count() and ids.is_sorted() and ids.n_unique() == len(roster) == OWNERS, "bad roster")
    return vocab, roster


def chunks(n):
    for route, width in enumerate(DRAWS):
        for j, start in enumerate(range(0, n, SLAB)):
            yield f"formula-{route + 1}-{j:03d}_w0p00.npz", route, start, width


def authorize(arm, sha, program):
    folder = ROOT / arm
    check(arm in ARMS and not folder.is_symlink(), "unknown issue arm")
    report = bound(folder / "receipt.json", sha)
    stats = report["measurements"]
    check(
        report["version"] == 2
        and report["arm"] == arm
        and report["revision"] == ref.REVISION
        and report["issuer"]["sha256"] == PINS[issue_blind]
        and report["inputs"] == program["issuer"]
        and report["manifest"] == ref.MANIFEST
        and report["zero_donors"] is (arm == "free")
        and report["draws"] == list(DRAWS)
        and report["width"] == report["batch"] == report["slab"] == SLAB
        and report["seed"] == 173
        and stats["dtype"] == "bf16"
        and stats["scans"] == stats["scans_used"] == 2053
        and stats["queries"] == stats["eligible"] == OWNERS
        and stats["donors"] == (0 if arm == "free" else 13488),
        f"unregistered {arm} draw",
    )
    expected = {"routes.parquet", *(name for name, *_ in chunks(OWNERS))}
    check(set(report["files"]) == expected, "wrong draw list")
    for name, digest in report["files"].items():
        verify(folder / name, digest)


@dataclass
class Tape:
    routes: pl.DataFrame
    ids: np.ndarray
    done: np.ndarray
    scores: np.ndarray


def formulas(routes, n):
    check(
        routes.schema == ROUTES
        and len(routes) == 3 * n
        and np.array_equal(routes["route"].to_numpy(), np.repeat(np.arange(3), n))
        and np.array_equal(routes["qid"].to_numpy(), np.tile(np.arange(n), 3))
        and np.array_equal(routes["planned_draws"].to_numpy(), np.repeat(DRAWS, n))
        and not routes["formula"].null_count(),
        "wrong routes",
    )
    return list(zip(*[routes["formula"].slice(i * n, n).to_list() for i in range(3)], strict=True))


def tape(folder, n):
    routes = pl.read_parquet(folder / "routes.parquet")
    formulas(routes, n)
    scores = np.empty((n, sum(DRAWS)), np.float32)
    done = np.empty_like(scores, dtype=bool)
    ids = None
    for name, route, start, width in chunks(n):
        with np.load(folder / name, allow_pickle=False) as batch:
            check(set(batch.files) == {"ids", "qids", "done", "score_cond", "score_prior"}, "wrong arrays")
            qids, raw, valid, score = (batch[key] for key in ("qids", "ids", "done", "score_cond"))
            group = np.arange(start, min(n, start + SLAB))
            check(np.array_equal(qids, group) and qids.dtype == np.int64, "changed query order")
            if ids is None:
                check(raw.ndim == 3 and raw.shape[2] > 0, "bad token dimension")
                ids = np.empty((*scores.shape, raw.shape[2]), np.uint8)
            check(
                raw.shape == (len(group), width, ids.shape[2])
                and raw.dtype == ids.dtype
                and valid.shape == score.shape == raw.shape[:2]
                and score.dtype == scores.dtype
                and valid.dtype == done.dtype,
                "wrong draw shape or type",
            )
            offset = sum(DRAWS[:route])
            take = np.s_[start : start + SLAB, offset : offset + width]
            ids[take], done[take], scores[take] = raw, valid, score
    return Tape(routes, ids, done, scores)


@lru_cache(maxsize=8192)
def signature(formula):
    return tuple(sorted((ref.composition(formula) or {}).items()))


@dataclass(slots=True)
class Frontier:
    queue: list
    limit: int
    cursor: int = 0
    winners: dict = field(default_factory=dict)
    draws: list = field(default_factory=list)

    def advance(self, records, held):
        """Return the first unresolved literal. Never accept a later key out of order."""
        while self.cursor < len(self.queue) and len(self.draws) < self.limit:
            literal, expected, draw = self.queue[self.cursor]
            key = held.get(literal)
            if key != "" and key not in self.winners:
                if literal not in records:
                    return literal
                key, smiles, formula = records[literal]
                if key and key not in self.winners and signature(formula) == expected:
                    self.winners[key] = (smiles, formula)
                    self.draws.append(draw)
            self.cursor += 1
        return None


def prepare(arms, vocab):
    """Decode once. Deduplicate separately after each budget's route mask."""
    spellings, targets, frontiers = {}, defaultdict(set), {}
    eos = bytes([vocab.eos])
    for arm, raw in arms.items():
        menus = formulas(raw.routes, len(raw.ids))
        groups = frontiers[arm] = {budget: [] for budget in BUDGETS}
        for q, menu in enumerate(menus):
            expected = tuple(map(signature, menu))
            scores = raw.scores[q]
            good = np.flatnonzero(raw.done[q] & np.isfinite(scores))
            order = good[np.argsort(-scores[good], kind="stable")]
            full, half = {}, {}
            for j in order.tolist():
                atoms = expected[ROUTE[j]]
                if not atoms:
                    continue
                row = raw.ids[q, j]
                code = row.tobytes().partition(eos)[0]
                if code not in spellings:
                    spellings[code] = vocab.decode(row)
                literal = spellings[code]
                targets[literal].add(atoms)
                full.setdefault((literal, atoms), j)
                if PREFIX[j]:
                    half.setdefault((literal, atoms), j)
            for budget, unique in (("", full), ("128", half)):
                queue = [(s, atoms, j) for (s, atoms), j in unique.items()]
                groups[budget].append(Frontier(queue, BUDGETS[budget]))
    return frontiers, targets


def describe(jobs):
    """Key the literal spelling only if its formula is usable on at least one route."""
    RDLogger.DisableLog("rdApp.*")
    out = {}
    for literal, cached, targets in jobs:
        mol = Chem.MolFromSmiles(literal) if literal else None
        if mol is None or not mol.GetNumAtoms():
            out[literal] = ("", "", "")
            continue
        formula = CalcMolFormula(mol)
        if signature(formula) not in targets:
            out[literal] = ("", "", formula)
            continue
        key = (chem.metric_key_mol(mol) or "") if cached is None else cached
        Chem.RemoveStereochemistry(mol)
        out[literal] = (key, Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False), formula)
    return out, usage.process()


def resolve(frontiers, targets, pool, n_workers, store):
    """Wake only frontiers waiting for a completed chunk, without global round barriers."""
    held = {
        s: k.decode("ascii")
        for s, k in store.held(pl.Series("smiles", list(targets), dtype=pl.String)).iter_rows()
    }
    records, pending = {}, set()
    waiters = defaultdict(list)
    workers = usage.Workers()
    cold, warm = [], []

    def advance(frontier):
        first = frontier.advance(records, held)
        if first is None:
            return
        waiters[first].append(frontier)
        stop = frontier.cursor + frontier.limit - len(frontier.draws)
        for s, _, _ in frontier.queue[frontier.cursor : stop]:
            if s in pending or s in records or held.get(s) == "" or held.get(s) in frontier.winners:
                continue
            pending.add(s)
            heapq.heappush(warm if s in held else cold, (-len(s), s))

    for groups in frontiers.values():
        for group in groups.values():
            for frontier in group:
                advance(frontier)

    running = set()
    while cold or warm or running:
        while (cold or warm) and len(running) < 2 * n_workers:
            queue, size = (cold, 4) if cold else (warm, 32)
            batch = [heapq.heappop(queue)[1] for _ in range(min(size, len(queue)))]
            running.add(pool.submit(describe, [(s, held.get(s), targets[s]) for s in batch]))
        complete, running = wait(running, return_when=FIRST_COMPLETED)
        for future in complete:
            result, reading = future.result()
            workers.add(reading)
            records.update(result)
            for s in result:
                pending.remove(s)
                for frontier in waiters.pop(s, ()):
                    advance(frontier)

    check(not waiters and not pending, "unresolved draws")
    new = {s: key for s, (key, smiles, _) in records.items() if s not in held and smiles}
    if new:
        store.add(list(new), {"key": np.asarray(list(new.values()), dtype=chem.KEY)})
    return dict(
        literals=len(targets),
        held=len(held),
        described=len(records),
        new_keys=len(new),
        skipped_for_formula=sum(bool(f) and not smiles for _, smiles, f in records.values()),
        workers=workers.report(),
    )


def publish(roster, raw, groups):
    frames = {"routes": raw.routes}
    names = roster["molecule_id"].to_list()
    for suffix, frontiers in groups.items():
        counts, offers = ref.publish(roster, np.arange(len(names)), [f.winners for f in frontiers])
        origins = [
            (names[q], rank, ROUTE[j], j, LOCAL[j], raw.scores[q, j])
            for q, f in enumerate(frontiers)
            for rank, j in enumerate(f.draws, 1)
        ]
        frames["counts" + suffix] = counts
        frames["offers" + suffix] = offers
        frames["origins" + suffix] = pl.DataFrame(origins, schema=ORIGINS, orient="row")
    return frames


def validate(frames, roster):
    names = roster["molecule_id"].to_list()
    menus = formulas(frames["routes"], len(names))
    for suffix, cap in BUDGETS.items():
        counts, offers, origins = (frames[k + suffix] for k in ("counts", "offers", "origins"))
        check(
            counts.schema == {"molecule_id": pl.String, "count": pl.UInt16}
            and counts["molecule_id"].to_list() == names
            and not counts["count"].null_count()
            and counts["count"].max() <= cap
            and counts["count"].sum() == len(offers)
            and offers.schema == ref.COLUMNS
            and origins.schema == ORIGINS
            and origins.select("molecule_id", "rank").equals(offers.select("molecule_id", "rank")),
            "changed output schema or roster",
        )
        rows = zip(offers.iter_rows(), origins.iter_rows(), strict=True)
        for q, count in enumerate(counts["count"]):
            seen, previous = set(), None
            for pos in range(1, count + 1):
                (name, rank, key, smiles, formula, mass), (_, _, route, draw, local, score) = next(rows)
                order = (-score, draw)
                check(
                    name == names[q]
                    and rank == pos
                    and key
                    and key not in seen
                    and smiles
                    and draw < len(ROUTE)
                    and route == ROUTE[draw]
                    and local == LOCAL[draw]
                    and (not suffix or PREFIX[draw])
                    and np.isfinite(score)
                    and (previous is None or previous < order)
                    and signature(formula)
                    and signature(formula) == signature(menus[q][route])
                    and mass == ref.exact_mass(formula),
                    "invalid origin or rank",
                )
                previous = order
                seen.add(key)


def load(sha):
    """Read only a complete, locked pair of proposals, aligned to the signed input order."""
    proof = bound(ROOT / "resolution.json", sha)
    program = source()
    check(
        proof["version"] == 1 and proof["source"] == program and set(proof["arms"]) == set(ARMS), "wrong lock"
    )
    _, roster = inputs()
    pair = {}
    expected = {"routes", *(key + suffix for key in ("counts", "offers", "origins") for suffix in BUDGETS)}
    for arm in ARMS:
        folder = ROOT / f"{arm}-offers"
        check(not folder.is_symlink(), "redirected proposals")
        doc = bound(folder / "receipt.json", proof["arms"][arm])
        check(doc["arm"] == arm and set(doc["outputs"]) == expected, "wrong offer arm")
        authorize(arm, doc["decoder"], program)
        frames = pair[arm] = {}
        for key, digest in doc["outputs"].items():
            path = folder / f"{key}.parquet"
            verify(path, digest)
            frames[key] = pl.read_parquet(path)
        check(frames["routes"].equals(pl.read_parquet(ROOT / arm / "routes.parquet")), "changed routes")
        validate(frames, roster)
    return pair


def issue(digests, scope):
    paths = {arm: ROOT / f"{arm}-offers" for arm in ARMS}
    lock = ROOT / "resolution.json"
    check(all(not p.exists() and not p.is_symlink() for p in [lock, *paths.values()]), "release exists")
    program = source()
    vocab, roster = inputs()
    for arm in ARMS:
        authorize(arm, digests[arm], program)
    arms = {arm: tape(ROOT / arm, len(roster)) for arm in ARMS}
    frontiers, targets = prepare(arms, vocab)
    n_workers = min(4, grant())
    print("distinct eligible spellings", len(targets), "workers", n_workers, flush=True)
    with ProcessPoolExecutor(n_workers, mp_context=mp.get_context("forkserver")) as pool:
        stats = resolve(frontiers, targets, pool, n_workers, chem.MetricKeys())
    proof = {"version": 1, "source": program, "arms": {}, "stats": stats}
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        for arm in ARMS:
            stage = Path(scratch) / arm
            stage.mkdir()
            frames = publish(roster, arms[arm], frontiers[arm])
            validate(frames, roster)
            outputs = {}
            for key, frame in frames.items():
                path = stage / f"{key}.parquet"
                frame.write_parquet(path)
                outputs[key] = receipt.file_digest(path)
            doc = dict(arm=arm, decoder=digests[arm], outputs=outputs)
            receipt.write(stage / "receipt.json", doc)
            proof["arms"][arm] = receipt.file_digest(stage / "receipt.json")["sha256"]
            print(arm, {k: len(df) for k, df in frames.items()}, flush=True)
        check(source() == program, "source drift")
        for arm in ARMS:
            (Path(scratch) / arm).rename(paths[arm])
    proof.update(usage=scope.report(), process=usage.process())
    receipt.write(lock, proof)
    print("resolution", proof, receipt.file_digest(lock), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ARMS:
        parser.add_argument(f"--{arm}-sha256", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        issue({arm: getattr(args, arm + "_sha256") for arm in ARMS}, scope)


if __name__ == "__main__":
    main()
