"""Nominate fixed-budget exact edits and rooted joins from sealed C3 neighbors."""
from __future__ import annotations

import argparse
import multiprocessing as mp
from functools import cache, lru_cache
from itertools import zip_longest
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.absent.evolve import MAX_ATOMS, Parent, _unpack, prepare_parents
from casmi.absent.evolve import propose as bridge_proposals
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.analogs import _clean
from casmi.chem import ELEMENTS, hill, metric_keys
from casmi.compile_cache import grant
from casmi.generate.delta import DIRECT, ZERO, H, counts, graph_counts, subtract
from casmi.generate.edit_beam import neighbours
from casmi.generate.switch import FP_WORDS, fingerprint, to_smiles
from casmi.spectra import SpectrumStore
from scripts.editsearch.c3_neighbor_inputs import C3, KEY

FORMAT = "c3-neighbor-beam-v1"
FIRST_CAP, OPEN_CAP, SECOND_CAP = 48, 8, 48
BEAM_WIDTH = 8
CHILD_CAP = 6
BRIDGE_CAP = 12
DRAWING = (*KEY, "ik14", "mkey", "smiles", "formula")
STATE = {"panel": pl.String, "qid": pl.Int64, "ik14": pl.String, "mkey": pl.String, "smiles": pl.String,
         "formula": pl.String, "lane": pl.String, "move": pl.String, "terminal": pl.Boolean,
         "proxy": pl.Float64, "order": pl.Int64}
ARMS = {"panel": pl.String, "qid": pl.Int64, "arm": pl.String, "ik14": pl.String, "rank": pl.Int64,
        "round": pl.Int64, "move": pl.String}


@cache
def _store(data: Path) -> SpectrumStore:
    return SpectrumStore(data / "corpus/spectra_store")


@lru_cache(maxsize=256)
def _graph(wire: bytes):
    return _unpack(wire).graph


def _init() -> None:
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")


def _observations(data: Path, scans: list[int]) -> list[tuple[str, np.ndarray]]:
    store = _store(data)
    return [(store.adducts.names[store.adduct_id[row]], _clean(*store.peaks(row), store.precursor_mz[row]))
            for row in scans if store.adduct_id[row] >= 0 and np.isfinite(store.precursor_mz[row])]


def _sources(seeds: pl.DataFrame) -> pl.DataFrame:
    # Original lane ranks are comparable orderings, unlike raw model scores.
    return (seeds.sort(*KEY, "rank", "source", "mkey")
            .unique([*KEY, "mkey"], keep="first", maintain_order=True))


def _products(task: tuple) -> tuple[list[dict], dict]:
    data, query, seeds, arms, wires, guide_wires, seen = task
    return _search(data, query, seeds, arms, wires, guide_wires, dict.fromkeys(arms, seen),
                   remaining=2 if "first" in arms else 1)


def _search(data, query, seeds, arms, wires, guide_wires, seen_by_arm, *, remaining: int) -> tuple[list[dict], dict]:
    """Share edit menus across arms with the same observed query, horizon and guide."""
    if not query["spectra"] or not query["formula"]:
        return [], usage.process()
    try:
        target = counts(query["formula"])
    except (KeyError, ValueError, OverflowError):
        return [], usage.process()
    if not 1 <= sum(target) - target[H] <= MAX_ATOMS:
        return [], usage.process()
    q = {key: query[key] for key in KEY}
    guide = [_graph(wire) for wire in guide_wires if wire is not None][:BEAM_WIDTH]
    references = np.asarray([fingerprint(graph.element, graph.hs, graph.bonds) for graph in guide],
                            dtype=np.uint64).reshape((-1, FP_WORDS))
    menus = []
    no_sites = np.empty(0)
    for wire in wires:
        closed, opened = [], []
        if wire is not None:
            for item in neighbours(_graph(wire), target, remaining, references, no_sites, CHILD_CAP):
                delta = subtract(target, graph_counts(item.graph))
                if delta == ZERO:
                    closed.append(item)
                elif remaining == 2 and delta in DIRECT:
                    opened.append(item)
        menus.append((closed, opened))
    drawings = {}
    replies = []
    observations = None
    for arm, indices in arms.items():
        maximum = FIRST_CAP if remaining == 2 else SECOND_CAP
        rows = []
        already = set(seen_by_arm[arm])
        already.update(seeds[i]["smiles"] for i in indices)
        for menu, cap in enumerate((maximum, OPEN_CAP)):
            terminal = menu == 0
            streams = [menus[i][menu] for i in indices]
            n = 0
            limit = cap + max(2, cap // 6)
            for band in zip_longest(*streams):
                for item in band:
                    if item is None or n == limit:
                        continue
                    identity = id(item)
                    if identity not in drawings:
                        drawings[identity] = to_smiles(item.graph)
                    drawing = drawings[identity]
                    if drawing is None or drawing in already:
                        continue
                    already.add(drawing)
                    formula = query["formula"] if terminal else hill(dict(zip(ELEMENTS, graph_counts(item.graph), strict=True)))
                    rows.append(dict(**q, smiles=drawing, formula=formula, terminal=terminal, lane=arm,
                                     move=item.move, proxy=item.proxy, order=n))
                    n += 1
                if n == limit:
                    break
        origins = [Parent(seeds[i]["smiles"], seeds[i]["mkey"], 1. / seeds[i]["rank"], wires[i])
                   for i in indices if wires[i] is not None] if remaining == 2 else []
        if len(origins) > 1:
            if observations is None:
                observations = _observations(data, query["spectra"])
            cross = bridge_proposals(origins, query["formula"], observations, limit=BRIDGE_CAP + 2,
                                     three_parent=False, seen=already)
            rows.extend(dict(**q, smiles=item.smiles, formula=query["formula"], terminal=True, lane=arm,
                             move=item.kind, proxy=item.score, order=rank)
                        for rank, item in enumerate(cross))
        replies.extend(rows)
    return replies, usage.process()


def _slates(data: Path, path: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.Series, Path]:
    from scripts.editsearch.c3_neighbor_w1 import GUARD

    seal = path / "slates.json"
    meta = read_json(seal)
    if meta["config"]["format"] != "c3-neighbor-slates-v1":
        raise ValueError("expected sealed neighbor slates")
    require_digest(data / C3 / "manifest.json", meta["inputs"]["c3"])
    q = pl.read_parquet(require_digest(path / "queries.parquet", meta["outputs"]["queries.parquet"]))
    seeds = pl.read_parquet(require_digest(path / "seeds.parquet", meta["outputs"]["seeds.parquet"]))
    guard = require_digest(data / C3 / "guard_keys.parquet", meta["inputs"]["guard"])
    outer = require_digest(data / GUARD / "outer-keys.parquet", meta["config"]["w1"]["guard"]["outer_keys"])
    veto = pl.concat([pl.read_parquet(guard)["mkey"], pl.read_parquet(outer)["metric_key"].rename("mkey")]).unique()
    if seeds["mkey"].is_in(veto.implode()).any():
        raise ValueError("found a protected parent in the frozen slates")
    return q, _sources(seeds), veto, seal


def _batch(pairs: pl.DataFrame, workers: int) -> pl.DataFrame:
    unique = pairs["smiles"].unique().sort()
    keys = metric_keys(unique, workers).astype(str)
    return pairs.join(pl.DataFrame({"smiles": unique, "mkey": keys}), on="smiles", how="left", validate="m:1")


def _issue(rows: list[dict], seen: pl.DataFrame, workers: int) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=STATE)
    nominees = pl.DataFrame(rows).cast({"proxy": pl.Float64})
    # A binned issue queue spends exact-key work only where a slot remains.
    # Crossovers receive a quarter of the closed slots when both menus fill.
    # An empty lane leaves its slots available to the other lane.
    nominees = nominees.with_columns(cross=pl.col("move") == "cross2").with_columns(
        issue=pl.when("cross").then(pl.col("order") * 4 + 3).otherwise(pl.col("order") + pl.col("order") // 3),
        limit=pl.when(~pl.col("terminal")).then(pl.lit(OPEN_CAP)).otherwise(
            pl.when(pl.col("lane") == "first").then(pl.lit(FIRST_CAP)).otherwise(pl.lit(SECOND_CAP))))
    ids = [*KEY, "lane", "terminal"]
    nominees = (nominees.sort(*ids, "issue", "smiles")
                .with_columns(ordinal=pl.col("smiles").cum_count().over(ids)))
    seen_key = [*KEY, "mkey", *(["lane"] if "lane" in seen.columns else [])]
    blocked = seen.select(*seen_key).unique()
    retained = []
    pending = nominees.filter(pl.col("ordinal") <= pl.col("limit"))
    for window in range(0, 25, 8):
        if not len(pending):
            break
        valid = (_batch(pending, workers).filter(pl.col("mkey").str.contains(r"^[A-Z]{14}$"))
                 .join(blocked, on=seen_key, how="anti"))
        retained.append(valid)
        found = (pl.concat(retained).sort(*ids, "issue", "smiles", descending=[False, False, False, True, False, False])
                 .unique([*KEY, "lane", "mkey"], keep="first", maintain_order=True)
                 .with_columns(order=pl.col("mkey").cum_count().over(ids).cast(pl.Int64)))
        full = found.filter(pl.col("order") == pl.col("limit")).select(*ids)
        pending = (nominees.filter((pl.col("ordinal") > pl.col("limit") + window)
                                   & (pl.col("ordinal") <= pl.col("limit") + window + 8))
                   .join(full, on=ids, how="anti"))
    if not retained:
        return pl.DataFrame(schema=STATE)
    return (found.filter(pl.col("order") <= pl.col("limit")).with_columns(ik14=pl.col("mkey"))
            .select(*STATE).cast(STATE).sort(*KEY, "lane", "terminal", "order"))


def _arm(frontier: pl.DataFrame, label: str, stage: int) -> pl.DataFrame:
    return (frontier.filter(pl.col("terminal") & (pl.col("lane") == label)).select(
        *KEY, pl.lit(label).alias("arm"), "ik14", rank="order", round=pl.lit(stage).cast(pl.Int64), move="move")
        .cast(ARMS))


def _sealed(path: Path, expected: dict, name: str) -> pl.DataFrame:
    return pl.read_parquet(require_digest(path / name, expected["outputs"][name]))


def _choices(first: pl.DataFrame, protected: pl.Series, scores: pl.DataFrame | None) -> pl.DataFrame:
    viable = first.filter((pl.col("move") != "cross2") & ~pl.col("mkey").is_in(protected.implode()))
    by = [*KEY, "order", "mkey"]
    # A branch whose formula has not closed has exactly one move left. It is
    # retained on the same order for both arms because the verifier is only
    # admitted on observed-formula candidates.
    closed = viable.filter("terminal")
    opened = viable.filter(~pl.col("terminal")).sort(*by).group_by(KEY, maintain_order=True).head(OPEN_CAP // 2)
    control = closed.sort(*by).group_by(KEY, maintain_order=True).head(BEAM_WIDTH)
    layers = [pl.concat([control, opened]).with_columns(branch=pl.lit("proxy"))]
    if scores is not None:
        joined = closed.join(scores.select(*KEY, "mkey", "spectral", "explained"), on=[*KEY, "mkey"],
                             how="left", validate="1:1")
        finite = joined.filter(pl.all_horizontal(pl.col("spectral", "explained").is_finite()))
        rank = [pl.col(name).rank(method="average").over(KEY) for name in ("spectral", "explained")]
        good = finite.with_columns(guidance=.75 * rank[0] + .25 * rank[1]).select(*KEY, "mkey", "guidance")
        elite = (joined.join(good, on=[*KEY, "mkey"], how="left", validate="1:1")
                 .sort(*KEY, "guidance", "order", "mkey", descending=[False, False, True, False, False], nulls_last=True)
                 .group_by(KEY, maintain_order=True).head(BEAM_WIDTH).select(*first.columns))
        layers.append(pl.concat([elite, opened]).with_columns(branch=pl.lit("guided")))
    return pl.concat(layers)


def _tasks(queries, seeds, wires, previous, selected, data):
    by_bag = seeds.partition_by(KEY, as_dict=True)
    history = previous.partition_by(KEY, as_dict=True) if previous is not None else {}
    choices = selected.partition_by(KEY, as_dict=True) if selected is not None else {}
    for query in queries.iter_rows(named=True):
        key = tuple(query[col] for col in KEY)
        if key not in by_bag:
            continue
        if selected is None:
            rows = by_bag[key].to_dicts()
            branches = {"first": list(range(len(rows)))}
        else:
            if key not in choices:
                continue
            part = choices[key].with_columns(rank=pl.int_range(1, pl.len() + 1).over("branch"))
            distinct = part.unique("mkey", maintain_order=True).with_row_index("pos")
            order = part.select("mkey", "branch").join(distinct.select("mkey", "pos"), on="mkey", validate="m:1",
                                                        maintain_order="left")
            rows = distinct.to_dicts()
            branches = {k[0]: v["pos"].to_list() for k, v in order.partition_by("branch", as_dict=True).items()}
        seen = history[key]["smiles"].to_list() if key in history else []
        guides = by_bag[key]["smiles"] if selected is None else by_bag[key]["smiles"].head(BEAM_WIDTH)
        yield data, query, rows, branches, [wires[row["smiles"]] for row in rows], [wires[s] for s in guides], seen


def propose(data: Path, slates: Path, out: Path, first: Path | None, score_root: Path | None,
            proxy: Path | None = None) -> None:
    from scripts.editsearch.c3_evolve import _sealed_directory

    queries, seeds, veto, seal = _slates(data, slates)
    previous, selected, first_arm, proxy_frontier = None, None, None, None
    binding = {"slates": seal}
    if first is not None:
        incoming = first / "draws.json"
        initial = read_json(incoming)
        if (initial["config"]["format"] != FORMAT or initial["config"]["phase"] != "first"
                or initial["inputs"]["slates"] != receipt.file_digest(seal)):
            raise ValueError("round-one membership is outside the frozen slates")
        previous = _sealed(first, initial, "frontier.parquet")
        first_arm = _sealed(first, initial, "arms.parquet")
        binding["first"] = incoming
        scores = None
        if score_root is not None:
            report = score_root / "scores.json"
            info = read_json(report)
            if (info["config"]["scope"] != "neighbor" or info["config"].get("independent") is not True
                    or info["inputs"]["draws"] != receipt.file_digest(incoming)
                    or info["outputs"]["candidates.parquet"] != initial["outputs"]["candidates.parquet"]):
                raise ValueError("round-one scores do not cover this frozen ledger")
            require_digest(score_root / "candidates.parquet", initial["outputs"]["candidates.parquet"])
            scores = _sealed(score_root, info, "scores.parquet")
            binding["first_scores"] = report
        selected = _choices(previous, veto, scores)
        if proxy is not None:
            if scores is None:
                raise ValueError("proxy reuse only applies to the scored comparison")
            proxy_path = proxy / "draws.json"
            prior = read_json(proxy_path)
            config = prior["config"]
            if (config["format"] != FORMAT or config["phase"] != "second"
                    or "first_scores" in prior["inputs"]
                    or prior["inputs"]["slates"] != receipt.file_digest(seal)
                    or prior["inputs"]["first"] != receipt.file_digest(incoming)
                    or prior["source"].get("scripts.editsearch.c3_neighbor_beam") !=
                    receipt.source_digests().get("scripts.editsearch.c3_neighbor_beam")):
                raise ValueError("proxy continuation was issued with different inputs or beam code")
            proxy_frontier = _sealed(proxy, prior, "frontier.parquet")
            if not proxy_frontier["lane"].eq("proxy").all():
                raise ValueError("proxy ledger contains non-proxy frontier rows")
            selected = selected.filter(branch="guided")
            binding["proxy"] = proxy_path
    elif score_root is not None or proxy is not None:
        raise ValueError("round-one data are required for verifier continuation")

    with usage.Scope() as scope:
        workers = min(grant(), 4)
        if selected is None:
            drawings = seeds["smiles"].unique().to_list()
        else:
            guides = seeds.group_by(KEY, maintain_order=True).head(BEAM_WIDTH)["smiles"]
            drawings = pl.concat([guides, selected["smiles"]]).unique().to_list()
        wires = prepare_parents(drawings, min(workers, 2))
        tasks = _tasks(queries, seeds, wires, previous, selected, data)
        stats = usage.Workers()
        products = []
        with mp.get_context("forkserver").Pool(workers, initializer=_init) as pool:
            for rows, used in pool.imap_unordered(_products, tasks, chunksize=1):
                products.extend(rows)
                stats.add(used)
        print(f"{len(drawings):,} founder drawings, {len(products):,} bounded raw nominations", flush=True)
        seen = pl.concat([seeds.select(*KEY, "mkey"), previous.select(*KEY, "mkey")]) if previous is not None else seeds
        frontier = _issue(products, seen, workers)
        if first_arm is None:
            arms = _arm(frontier, "first", 1)
            terminal = frontier.filter("terminal")
        else:
            frontier = frontier.with_columns(ik14=pl.lit("@") + pl.col("smiles"))
            if proxy_frontier is not None:
                frontier = pl.concat([proxy_frontier, frontier])
            lanes = ("proxy", "guided") if score_root is not None else ("proxy",)
            arm_rows = []
            for label in lanes:
                counts = first_arm.group_by(KEY).len().rename({"len": "n"})
                additions = (_arm(frontier, label, 2).join(counts, on=KEY, how="left", validate="m:1")
                             .with_columns(rank=pl.col("rank") + pl.col("n").fill_null(0)).drop("n"))
                arm_rows.append(pl.concat([first_arm.with_columns(arm=pl.lit(label)), additions]))
            arms = pl.concat([first_arm, *arm_rows])
            terminal = pl.concat([previous.filter("terminal"), frontier.filter("terminal")])
        terminal = terminal.select(*DRAWING).unique([*KEY, "ik14"], maintain_order=True).sort(*KEY, "ik14")
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        frontier.write_parquet(dest / "frontier.parquet")
        arms.sort(*KEY, "arm", "rank").write_parquet(dest / "arms.parquet")
        terminal.write_parquet(dest / "candidates.parquet")
        info = receipt.receipt(binding, {"format": FORMAT, "phase": "first" if first is None else "second",
                                          "formula": "single observed query formula", "first_cap": FIRST_CAP,
                                          "second_cap": SECOND_CAP, "open_cap": OPEN_CAP, "beam_width": BEAM_WIDTH,
                                          "child_cap": CHILD_CAP, "bridge_cap": BRIDGE_CAP,
                                          "scope": scope.report(), "workers": stats.report()})
        info["outputs"] = {p.name: receipt.file_digest(p) for p in dest.glob("*.parquet")}
        receipt.write(dest / "draws.json", info)
    print(f"{len(terminal):,} terminal drawings, {len(frontier):,} new frontier rows", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--slates", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    sub = ap.add_subparsers(dest="phase", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--first", type=Path)
    generate.add_argument("--scores", type=Path)
    generate.add_argument("--proxy", type=Path)
    read = sub.add_parser("read")
    read.add_argument("--ledger", type=Path, required=True)
    read.add_argument("--scores", type=Path)
    read.add_argument("--first", type=Path)
    a = ap.parse_args()
    if a.phase == "generate":
        propose(a.data.resolve(), a.slates.resolve(), a.out, a.first, a.scores, a.proxy)
    else:
        from scripts.editsearch.c3_neighbor_beam_read import audit

        audit(a.data.resolve(), a.slates.resolve(), a.ledger, a.out, scores=a.scores, first=a.first)


if __name__ == "__main__":
    main()
