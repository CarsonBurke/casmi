"""Compare fixed-budget clean-z synthesis from fitted formulas and atom-site views."""
from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from itertools import batched, islice, zip_longest
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.absent.evolve import Parent, prepare_parents
from casmi.absent.live_beam import BeamPolicy, BeamRequest, _observed, nominate_batch
from casmi.aligned.feedback_contract import read_json
from casmi.analogs import TOL_DA
from casmi.compile_cache import grant
from casmi.generate.delta import COMPOSED, DIRECT, ZERO, counts, subtract
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_k5_scaffold import FORMAT as SCAFFOLD_FORMAT
from scripts.editsearch.c3_macro_inputs import _guarded_catalogue
from scripts.editsearch.c3_neighbor_beam import _init, _slates
from scripts.editsearch.c3_shift_inputs import exact_mass, shift_pairs
from scripts.editsearch.c3_site_benchmark import (
    C3,
    POOLS,
    Donor,
    Geometry,
    _admission,
    _baselines,
    _late,
    _output,
)

FORMAT = "c3-formula-site-portfolio-v1"
GUARDED = Path("tmp/c3_macro_20261125/slates")
ONE_PORT = Path("tmp/c3_site_20261125/slate")
BASELINE = Path("tmp/c3_formula_portfolio_20261125/slate")
PMI_FORMAT = "c3-k5-pmi-ranks-v1"
FOUNDER_CAP, DB_CAP, LOCAL_CAP, OPEN_CAP, DRAW_CAP, DIRECT_CAP = 20, 4, 10, 2, 25, 8
MENUS = ("prior", "atom", "shuffle")
ARMS = ("equal_prior", "prior", "atom", "shuffle")
TABLES = ("queries", "formulas", "plans", "generated", "issued")
MOVE_SCHEMA = {"qid": pl.Int64, "formula": pl.String, "view": pl.String, "local_rank": pl.UInt8,
               "mkey": pl.String, "smiles": pl.String, "move": pl.String}
FOUNDER_SCHEMA = {"qid": pl.Int64, "formula": pl.String, "position": pl.UInt8, "mkey": pl.String,
                  "founder_formula": pl.String, "smiles": pl.String, "source": pl.String,
                  "donor_rank": pl.Int64, "site_signal": pl.Boolean}
ISSUE_SCHEMA = {"qid": pl.Int64, "arm": pl.String, "rank": pl.UInt8, "mkey": pl.String,
                "smiles": pl.String, "formula": pl.String, "move": pl.String, "source": pl.String}


@dataclass(frozen=True, slots=True)
class Founder:
    key: str
    smiles: str
    formula: str
    rank: int
    donor: Donor | None = None


def _interleave(founders):
    return (item for band in zip_longest(*founders) for item in band if item is not None)


def _unique(founders):
    emitted = set()
    for item in founders:
        key = item.key
        if key not in emitted:
            emitted.add(key)
            yield item


def _cost(target: tuple, founder: Founder) -> int:
    delta = subtract(target, counts(founder.formula))
    if delta == ZERO or delta in DIRECT:
        return 0
    return 1 if delta in COMPOSED else 2


def _plan(formulas, catalogue, analogues, wires):
    offers = []
    for formula, _, _ in formulas:
        target = counts(formula)
        order = sorted(analogues, key=lambda f: (_cost(target, f), f.rank, f.key))
        spectral = [f for f in order if wires[f.smiles] is not None]
        database = [f for f in catalogue.get(formula, ()) if wires[f.smiles] is not None]
        offers.append(_unique(_interleave((spectral, database))))
    plans = [[] for _ in offers]
    queue = ((i, f) for band in zip_longest(*offers) for i, f in enumerate(band) if f is not None)
    for i, founder in islice(queue, FOUNDER_CAP):
        plans[i].append(founder)
    return plans


def _site_views(geometry, founder, formula):
    donor = founder.donor
    if donor is None:
        return None
    q_mz, q_adduct, q_peaks = geometry.ion(donor.query_row)
    r_mz, r_adduct, r_peaks = geometry.ion(donor.lib_row)
    delta = exact_mass(formula) - exact_mass(donor.formula)
    if abs(delta) <= 2 * TOL_DA:
        return None
    compatible, direct, shifted = shift_pairs(q_peaks, r_peaks, delta, q_mz - r_mz, q_adduct, r_adduct)
    if compatible and len(direct) and len(shifted):
        record = geometry.record(donor.smiles)
        real, null, _, _, variable = geometry.evidence(donor, tuple(range(len(record.graph))), direct, shifted, r_adduct)
        if variable or np.ptp(null) > 1e-8:
            return real, null
    return None


def _same_sites(left, right):
    return left.keys() == right.keys() and all(np.array_equal(left[key], right[key]) for key in left)


def _generate(batch, *, menus=MENUS):
    out, diagnostics, atom_rows = [], {}, {}
    policy = BeamPolicy(0., limit=LOCAL_CAP, complete_open=True, open_reserve=OPEN_CAP)
    for view in menus:
        selected, requests, reused = [], [], {}
        for qid, formula, recipe, request in batch:
            if view != "prior" and view not in recipe:
                continue
            if view == "shuffle" and _same_sites(recipe["atom"], recipe["shuffle"]):
                reused[qid, formula] = atom_rows[qid, formula]
            else:
                selected.append((qid, formula))
                requests.append(replace(request, site_evidence=recipe.get(view)))
        fresh = {key: result.nominees for key, result in zip(
            selected, nominate_batch(requests, policy=policy), strict=True)}
        if view == "atom":
            atom_rows = fresh
        for (qid, formula), nominees in (fresh | reused).items():
            diagnostics[qid, formula, view] = len(nominees)
            out.extend((qid, formula, view, rank, x.key, x.smiles, x.move)
                       for rank, x in enumerate(nominees, 1))
    return out, diagnostics, usage.process()


def _ranked_catalogue(path, data, formulas, catalogue, fallback):
    stamp = path / "meta.json"
    meta = read_json(stamp)
    control = data / BASELINE / "proposals.json"
    old_formulas = _output(control.with_name("formulas.parquet"), read_json(control))
    if (meta["config"]["format"] not in (SCAFFOLD_FORMAT, PMI_FORMAT)
            or meta["inputs"]["c3"] != receipt.file_digest(data / C3 / "manifest.json")
            or meta["inputs"]["formulas"] != receipt.file_digest(old_formulas)
            or not formulas.sort("qid", "rank").equals(pl.read_parquet(old_formulas).sort("qid", "rank"))):
        raise ValueError("founder ranks are for a different panel or fitted formula slate")
    table = _output(path / "ranks.parquet", meta)
    ranks = pl.read_parquet(table, columns=["qid", "formula", "mkey", "smiles", "rank", "score"])
    identity = ["formula", "mkey", "smiles"]
    groups = ["qid", "formula"]
    proof = {"manifest": receipt.file_digest(stamp), "ranks": receipt.file_digest(table)}
    allowed = catalogue.select(identity)
    if meta["config"]["format"] == PMI_FORMAT:
        admitted = _output(path / "eligible-catalogue.parquet", meta)
        rows = pl.read_parquet(admitted, columns=[*identity, "isomer_row"])
        if (any(rows.null_count().row(0)) or rows["mkey"].is_duplicated().any()
                or rows.join(catalogue.select(*identity, "isomer_row"), on=[*identity, "isomer_row"], how="anti").height):
            raise ValueError("copy-closed PMI catalogue differs from the allowed physical drawing table")
        allowed = rows.select(identity)
        fallback = rows.sort("isomer_row").group_by("formula", maintain_order=True).head(DB_CAP)
        proof["eligible_catalogue"] = receipt.file_digest(admitted)
    if (any(ranks.null_count().row(0)) or not ranks["score"].is_finite().all()
            or ranks.select(*groups, "mkey").is_duplicated().any()
            or not ranks["rank"].is_between(1, DB_CAP).all()
            or ranks.sort(*groups, "rank").filter(
                pl.col("rank") != pl.col("mkey").cum_count().over(groups)).height
            or ranks.join(formulas.select(groups), on=groups, how="anti").height
            or ranks.join(allowed, on=identity, how="anti").height):
        raise ValueError("malformed or embargoed founder rank membership")
    choices = ranks.sort(*groups, "rank").select("qid", *identity)
    backups = formulas.select(groups).join(fallback.select(identity), on="formula", maintain_order="left_right")
    ranked = (pl.concat([choices, backups]).unique([*groups, "mkey"], maintain_order=True)
              .group_by(groups, maintain_order=True).head(DB_CAP))
    return ranked, proof


def _read_inputs(data, retrieval=None):
    queries, formulas, donors, store, source = _admission(data)
    sealed, _, veto, stamp = _slates(data, data / GUARDED)
    clean = sealed.filter(panel="clean_z").select(queries.columns).sort("qid")
    if not clean.equals(queries) or donors["metric_key"].is_in(veto.implode()).any():
        raise ValueError("inconsistent held scans or candidate embargo")
    scans = queries.select("qid", "spectra").explode("spectra", empty_as_null=False)
    addresses = scans["spectra"].to_numpy()
    if (len(np.unique(addresses)) != len(addresses) or np.any(addresses < 0) or np.any(addresses >= len(store))
            or not np.array_equal(store.mol_id[addresses], scans["qid"].to_numpy())):
        raise ValueError("the signed physical store does not bind every clean-z bridge scan to its owner")
    queries = queries.join(sealed.filter(panel="clean_z").select("qid", guard_formula="formula"),
                           on="qid", validate="1:1", maintain_order="left")
    catalogue, catalogue_seal = _guarded_catalogue(data, veto)
    shortlist = (catalogue.join(formulas.select("formula").unique(), on="formula", how="semi")
                 .sort("isomer_row").group_by("formula", maintain_order=True).head(DB_CAP))
    ranking = None
    if retrieval is not None:
        shortlist, ranking = _ranked_catalogue(retrieval, data, formulas, catalogue, shortlist)
    direct, baseline = _baselines(data, source["c3"])
    return queries, formulas, donors, shortlist, store, direct["direct"], {
        "site_admission": source, "macro_slates": receipt.file_digest(stamp),
        "catalogue": catalogue_seal, "direct": baseline, "retrieval": ranking,
    }


def _batches(queries, formulas, donors, catalogue, store, workers, *, score_sites=True):
    names = sorted(set(donors["smiles"]) | set(catalogue["smiles"]))
    wires = prepare_parents(names, min(2, workers))
    geometry = Geometry(store, wires)
    db = defaultdict(lambda: defaultdict(list))
    if "qid" not in catalogue.columns:
        catalogue = catalogue.with_columns(qid=pl.lit(None, pl.Int64))
    for qid, formula, key, drawing in catalogue.select("qid", "formula", "mkey", "smiles").iter_rows():
        lane = db[qid][formula]
        lane.append(Founder(key, drawing, formula, len(lane) + 1))
    spectral = defaultdict(list)
    columns = ["qid", "rank", "lib_row", "query_row", "smiles", "formula", "metric_key"]
    for qid, rank, ref, qs, drawing, formula, key in donors.select(columns).iter_rows():
        spectral[qid].append(Founder(key, drawing, formula, rank, Donor(rank, ref, qs, drawing, formula)))
    by_query = {qid: frame.select("formula", "posterior", "rank").rows()
                for (qid,), frame in formulas.group_by("qid", maintain_order=True)}
    plans, pending = [], []
    physical = hashlib.sha256()
    for qid, scans in queries.select("qid", "spectra").iter_rows():
        menu = by_query.get(qid, ())
        if not menu or not scans:
            continue
        observations = _observed([(adduct, peaks) for precursor, adduct, peaks
                                  in (geometry.ion(row) for row in scans[:9]) if adduct and np.isfinite(precursor)])
        if not observations:
            continue
        physical.update(qid.to_bytes(8, "little", signed=True))
        physical.update(len(observations).to_bytes(4, "little"))
        for adduct, peaks in observations:
            physical.update(adduct.encode() + b"\0" + len(peaks).to_bytes(4, "little"))
            physical.update(peaks.astype("<f8", copy=False).tobytes())
        for (formula, _, _), founders in zip(menu, _plan(menu, db.get(qid, db[None]), spectral[qid], wires), strict=True):
            if not founders:
                continue
            evidence = defaultdict(dict)
            parents = []
            for position, f in enumerate(founders, 1):
                site = _site_views(geometry, f, formula) if score_sites else None
                plans.append((qid, formula, position, f.key, f.formula, f.smiles,
                              "spectral" if f.donor else "catalogue", f.rank, site is not None))
                parents.append(Parent(f.smiles, f.key, 1. / f.rank, wires[f.smiles]))
                if site is not None:
                    for view, vector in zip(MENUS[1:], site, strict=True):
                        evidence[view][f.key] = vector
            req = BeamRequest(1., formula, observations, parents, ())
            pending.append((qid, formula, dict(evidence), req))
    return pending, pl.DataFrame(plans, schema=FOUNDER_SCHEMA, orient="row"), physical.hexdigest()


def _portfolio(menus, prior):
    frontier = sorted(
        ((candidate, prior[f] / i) for f, lane in menus.items() for i, candidate in enumerate(lane, 1)),
        key=lambda row: (-row[1], row[0][0]),
    )
    return [candidate for candidate, _ in frontier]


def _issue(formulas, generated, direct, diagnostics, *, arms=ARMS):
    weights = {qid: dict(group.select("formula", "posterior").iter_rows())
               for (qid,), group in formulas.group_by("qid", maintain_order=True)}
    gathered = defaultdict(list)
    for qid, formula, view, _, key, drawing, operation in generated.sort(
            "qid", "formula", "view", "local_rank").iter_rows():
        gathered[qid, formula, view].append((key, drawing, formula, operation, "beam"))
    direct = (direct.with_columns(priority=pl.col("source").eq("msg").cast(pl.Int8))
              .sort("qid", "priority", "abs_ppm", "mkey", "smiles"))
    lanes = {qid: group.select("mkey", "smiles", "formula", "operation", "source").rows()
             for (qid,), group in direct.group_by("qid", maintain_order=True)}
    output = []
    for qid in sorted(set(weights) | set(lanes)):
        prior = weights.get(qid, {})
        for arm in arms:
            view = "prior" if arm == "equal_prior" else arm
            menus = {
                f: gathered[qid, f, view if (qid, f, view) in diagnostics else "prior"]
                for f in prior
            }
            if arm == "equal_prior" and menus:
                cap, remainder = divmod(DRAW_CAP, len(menus))
                ordered = [x for i, menu in enumerate(menus.values()) for x in menu[:cap + (i < remainder)]]
            else:
                ordered = _portfolio(menus, prior)
            geometry = {}
            for candidate in ordered:
                geometry.setdefault(candidate[0], candidate)
            unique = list(geometry.values())
            prefix, tail = unique[:DRAW_CAP - DIRECT_CAP], unique[DRAW_CAP - DIRECT_CAP:]
            already = {row[0] for row in prefix}
            extras = []
            for candidate in lanes.get(qid, ()):
                key = candidate[0]
                if key not in already:
                    extras.append(candidate)
                    already.add(key)
                if len(extras) == DIRECT_CAP:
                    break
            ordered = [*prefix, *extras, *(row for row in tail if row[0] not in already)]
            output.extend((qid, arm, rank, *row) for rank, row in enumerate(ordered[:DRAW_CAP], 1))
    return pl.DataFrame(output, schema=ISSUE_SCHEMA, orient="row")


def propose(data: Path, out: Path, part: int, parts: int, *, retrieval=None, prior_only=False) -> None:
    with usage.Scope() as scope:
        queries, formulas, donors, catalogue, store, direct, parents = _read_inputs(data, retrieval)
        menus, arms = (("prior",), ("prior",)) if prior_only else (MENUS, ARMS)
        if not 0 <= part < parts <= len(queries):
            raise ValueError("invalid label-free query shard")
        queries = queries[part::parts]
        qids = queries.select("qid")
        formulas = formulas.join(qids, on="qid", how="semi", maintain_order="left")
        donors = donors.join(qids, on="qid", how="semi", maintain_order="left")
        catalogue = catalogue.join(formulas.select("formula").unique(), on="formula", how="semi",
                                   maintain_order="left")
        if "qid" in catalogue.columns:
            catalogue = catalogue.join(qids, on="qid", how="semi", maintain_order="left")
        workers = min(grant(), 4)
        work, plans, peak_sha = _batches(queries, formulas, donors, catalogue, store, workers,
                                          score_sites=not prior_only)
        digest = receipt.file_digest(direct)
        rows, coverage, stats = [], {}, usage.Workers()
        jobs = batched(work, 16)
        pool_context = get_context("forkserver").Pool(workers, initializer=_init) if workers > 1 else nullcontext()
        if workers == 1:
            _init()
        print({"part": part, "parts": parts, "queries": len(queries), "base_requests": len(work),
               "founder_offers": len(plans), "workers": workers}, flush=True)
        with pool_context as pool:
            worker = partial(_generate, menus=menus)
            results = pool.imap_unordered(worker, jobs, chunksize=1) if pool is not None else map(worker, jobs)
            for batch, (proposals, observed, used) in enumerate(results, 1):
                rows.extend(proposals)
                coverage.update(observed)
                stats.add(used)
                if batch % 16 == 0:
                    print({"part": part, "requests_complete": len(coverage), "candidate_rows": len(rows)}, flush=True)
        generated = pl.DataFrame(rows, schema=MOVE_SCHEMA, orient="row").sort("qid", "formula", "view", "local_rank")
        direct_rows = pl.scan_parquet(direct).join(qids.lazy(), on="qid", how="semi").collect()
        issued = _issue(formulas, generated, direct_rows, coverage, arms=arms)
        if (issued.select("qid", "arm", "mkey").is_duplicated().any()
                or (issued["rank"].max() or 0) > DRAW_CAP
                or (plans.group_by("qid").len()["len"].max() or 0) > FOUNDER_CAP):
            raise ValueError("portfolio exceeded its fixed exact-key or founder budget")
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        tables = {"queries.parquet": queries, "formulas.parquet": formulas, "plans.parquet": plans,
                  "generated.parquet": generated, "issued.parquet": issued}
        for name, table in tables.items():
            table.write_parquet(dest / name)
        info = receipt.receipt({"panel": data / C3 / "manifest.json", "direct": direct,
                                "beam": Path(__file__).parents[2] / "src/casmi/absent/live_beam.py",
                                "runner": Path(__file__),
                                "sites": Path(__file__).with_name("c3_site_benchmark.py")},
                               {"format": FORMAT, "arms": arms, "parents": parents, "direct_digest": digest,
                                "part": part, "parts": parts,
                                "founder_cap": FOUNDER_CAP, "draw_cap": DRAW_CAP, "direct_cap": DIRECT_CAP,
                                "local_cap": LOCAL_CAP, "open_cap": OPEN_CAP, "budget": scope.report(),
                                "proposals": len(generated), "requests": len(coverage), "selected_peaks_sha256": peak_sha,
                                "workers": stats.report()})
        info["outputs"] = {name: receipt.file_digest(dest / name) for name in tables}
        receipt.write(dest / "proposals.json", info)
    print({key: info["config"][key] for key in ("proposals", "requests", "budget")}, flush=True)


def combine(data: Path, shards: list[Path], out: Path) -> None:
    paths = [root / "proposals.json" for root in shards]
    receipts = [read_json(path) for path in paths]
    original = receipts[0]
    policy = ("format", "arms", "parents", "direct_digest", "founder_cap", "draw_cap", "direct_cap",
              "local_cap", "open_cap", "parts")
    config = original["config"]
    c3 = data / C3 / "manifest.json"
    expected_panel = receipt.file_digest(c3)
    parts = len(receipts)
    if (original["inputs"]["panel"] != expected_panel or config["format"] != FORMAT or config["parts"] != parts
            or sorted(entry["config"]["part"] for entry in receipts) != list(range(parts))
            or any(entry["inputs"] != original["inputs"]
                   or any(entry["config"][key] != config[key] for key in policy) for entry in receipts)):
        raise ValueError("portfolio shards have different inputs, code or budgets")
    tables = {name: [] for name in TABLES}
    owner_sets = []
    for root, entry in zip(shards, receipts, strict=True):
        frames = {name: pl.read_parquet(_output(root / f"{name}.parquet", entry)) for name in TABLES}
        current = frames["queries"].select("qid")
        if current["qid"].is_duplicated().any() or any(
                frames[name].join(current, on="qid", how="anti").height for name in TABLES[1:]):
            raise ValueError("a sealed shard contains candidate or founder rows from another shard")
        owner_sets.append((entry["config"]["part"], current["qid"].to_list()))
        for key, frame in frames.items():
            tables[key].append(frame)
    queries = pl.concat(tables["queries"]).sort("qid")
    if (queries["qid"].is_duplicated().any() or dict(queries.group_by("pool").len().iter_rows()) != POOLS
            or any(queries["qid"][part::parts].to_list() != ids for part, ids in owner_sets)):
        raise ValueError("portfolio shards do not partition the full clean-z denominator")
    meta = receipt.receipt({"panel": c3, **{f"shard_{i}": path for i, path in enumerate(paths)}},
                           {**{key: config[key] for key in policy}, "part": -1,
                            "proposals": sum(r["config"]["proposals"] for r in receipts),
                            "requests": sum(r["config"]["requests"] for r in receipts),
                            "shard_scopes": [r["config"]["budget"] for r in receipts]})
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        for name, groups in tables.items():
            pl.concat(groups).sort("qid", maintain_order=True).write_parquet(dest / f"{name}.parquet")
        meta["outputs"] = {path.name: receipt.file_digest(path) for path in sorted(dest.iterdir())}
        receipt.write(dest / "proposals.json", meta)


def _hit_ranks(candidates, truth, arms):
    return candidates.join(truth, left_on=["qid", "mkey", "formula"], right_on=["qid", "truth_key", "truth_formula"],
                           how="semi").group_by("qid").agg(
        pl.col("rank").filter(pl.col("arm") == arm).min().alias(arm) for arm in arms)


def read(data: Path, stage: Path, out: Path) -> None:
    from scripts.editsearch.c3_formula_rank import _families, _intervals

    seal = stage / "proposals.json"
    info = read_json(seal)
    c3 = data / C3 / "manifest.json"
    arms = tuple(info["config"]["arms"])
    menus = ("prior",) if arms == ("prior",) else MENUS
    if (info["config"]["format"] != FORMAT or info["inputs"]["panel"] != receipt.file_digest(c3)
            or arms not in (ARMS, ("prior",)) or info["config"]["draw_cap"] != DRAW_CAP):
        raise ValueError("the clean-z portfolio is outside its sealed formula and issue policy")
    with usage.Scope() as scope:
        tables = {name: pl.read_parquet(_output(stage / f"{name}.parquet", info))
                  for name in ("queries", "formulas", "plans", "generated", "issued")}
        issued = tables["issued"]
        if (issued.select("qid", "arm", "mkey").is_duplicated().any()
                or issued.sort("qid", "arm", "rank").filter(
                    pl.col("rank") != pl.col("mkey").cum_count().over("qid", "arm")).height
                or issued.filter(~pl.col("arm").is_in(arms) | (pl.col("rank") > DRAW_CAP)).height
                or issued.join(tables["queries"].select("qid"), on="qid", how="anti").height
                or tables["generated"].join(tables["formulas"].select("qid", "formula"),
                                             on=["qid", "formula"], how="anti").height):
            raise ValueError("invalid sealed issue rows")
        direct, baseline = _baselines(data, info["inputs"]["panel"])
        if baseline != info["config"]["parents"]["direct"]:
            raise ValueError("archival direct and macro references changed after portfolio issuance")
        old_site = data / ONE_PORT / "proposals.json"
        old_meta = read_json(old_site)
        if (old_meta["inputs"]["c3"] != info["inputs"]["panel"]
                or old_meta["config"]["parents"]["formula_ranks"]
                != info["config"]["parents"]["site_admission"]["formula_ranks"]):
            raise ValueError("mismatched historical one-port comparison")
        old_path = _output(old_site.with_name("proposals.parquet"), old_meta)

        truth, truth_path = _late(data, tables["queries"])
        scaffold, families = _families(c3.with_name("panels.json"), tables["queries"])
        families = families.select("qid", family=pl.when(pl.col("scaffold").str.len_chars() > 0)
                                   .then("scaffold").otherwise("key"))
        selected = tables["formulas"].join(truth, left_on=["qid", "formula"], right_on=["qid", "truth_formula"],
                                           how="semi").select("qid", formula_rank="rank")
        matched = _hit_ranks(issued, truth, arms)
        generated = tables["generated"].join(
            truth, left_on=["qid", "mkey", "formula"], right_on=["qid", "truth_key", "truth_formula"], how="semi")
        new = generated.group_by("qid").agg(
            pl.col("local_rank").filter(pl.col("view") == view).min().alias(f"menu_{view}") for view in menus)
        direct = pl.read_parquet(direct["direct"]).select("qid", "mkey")
        old = pl.read_parquet(old_path).filter(arm="atom").select("qid", "mkey")
        guard = tables["queries"].select("qid", "guard_formula")
        result = (truth.select("qid", "pool", "truth_formula").join(guard, on="qid", validate="1:1")
                  .with_columns(guard_formula_hit=pl.col("guard_formula").eq(pl.col("truth_formula")).fill_null(False))
                  .drop("truth_formula", "guard_formula").join(families, on="qid").join(selected, on="qid", how="left"))
        for frame in (matched, new):
            result = result.join(frame, on="qid", how="left", validate="1:1")
        for name, frame in (("direct", direct), ("one_port", old)):
            hits = frame.join(truth, left_on=["qid", "mkey"], right_on=["qid", "truth_key"], how="semi")
            result = (result.join(hits.select("qid").unique().with_columns(pl.lit(True).alias(name)),
                                  on="qid", how="left", validate="1:1")
                      .with_columns(pl.col(name).fill_null(False)))
        stats = {}
        for (pool,), group in result.group_by("pool"):
            qids = group["qid"]
            routes = (generated.filter(pl.col("qid").is_in(qids.implode()))
                      .group_by("view", "move").agg(pl.col("qid").n_unique().alias("bags")).sort("view", "move"))
            verdicts = {}
            hit_table = group.select("family", *[pl.when(pl.col(arm).is_not_null()).then(1).alias(arm)
                                                   for arm in arms])
            for arm in arms:
                hit = group[arm].is_not_null()
                verdicts[arm] = {"hits": int(hit.sum()), "outside_direct": int((hit & ~group["direct"]).sum()),
                                 "outside_direct_and_site": int((hit & ~group["direct"] & ~group["one_port"]).sum()),
                                 "outside_direct_from_rescued_formula": int(
                                     (hit & ~group["direct"] & ~group["guard_formula_hit"]).sum()),
                                 "filled_per_bag": issued.filter(pl.col("qid").is_in(qids.implode()) &
                                                                 pl.col("arm").eq(arm)).height / len(group),
                                 "paired_vs_shuffle": _intervals(hit_table, arm, "shuffle")["1"]
                                 if arm == "atom" else None}
            supported = {}
            for view in menus:
                hit = group[f"menu_{view}"].is_not_null()
                # An unchanged atom or shuffle request reuses the prior generation.
                if view != "prior":
                    active = tables["plans"].filter("site_signal").select("qid", "formula").unique()
                    fallback = (generated.filter(view="prior").join(active, on=["qid", "formula"], how="anti")
                                .select("qid").unique()["qid"])
                    hit = hit | group["qid"].is_in(fallback.implode())
                supported[view] = int((hit & ~group["direct"]).sum())
            stats[pool] = {"n": len(group), "truth_formula_offered": group["formula_rank"].is_not_null().sum(),
                           "guard_formula_hits": group["guard_formula_hit"].sum(),
                           "exact_menu_outside_direct": supported, "reached_moves": routes.to_dicts(), "arms": verdicts}
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        path = dest / "per_query.parquet"
        result.sort("pool", "qid").write_parquet(path)
        summary = receipt.receipt({"proposals": seal, "truth": truth_path, "scaffold": scaffold, "one_port": old_site},
                                  {"format": FORMAT, "pools": stats, "scope": scope.report()})
        summary["outputs"] = {path.name: receipt.file_digest(path)}
        receipt.write(dest / "read.json", summary)
    print(stats, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("propose", "combine", "read"):
        command = sub.add_parser(mode)
        command.add_argument("--data", type=Path, default=Path("data"))
        command.add_argument("--out", type=Path, required=True)
        if mode == "propose":
            command.add_argument("--part", type=int, default=0)
            command.add_argument("--parts", type=int, default=1)
            command.add_argument("--retrieval", type=Path)
            command.add_argument("--prior-only", action="store_true")
        elif mode == "combine":
            command.add_argument("--shards", type=Path, nargs="+", required=True)
        else:
            command.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "propose":
        propose(args.data.resolve(), args.out.resolve(), args.part, args.parts,
                retrieval=args.retrieval.resolve() if args.retrieval else None, prior_only=args.prior_only)
    elif args.mode == "combine":
        combine(args.data.resolve(), args.shards, args.out.resolve())
    else:
        read(args.data.resolve(), args.stage.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
