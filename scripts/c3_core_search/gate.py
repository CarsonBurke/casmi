"""Seal label-free generated-core selections, then audit held single-anchor witnesses."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem

from casmi import receipt, usage
from casmi.aligned.core_edit import (
    BOND_STR,
    MAX_CORE_ATOMS,
    core_graph_arrays,
    encode_core_edit,
    extract_non_oracle_cores,
    mol_element_counts,
)
from casmi.chem import ELEMENTS, formula_vector, hill, metric_keys, parse_formula
from casmi.compile_cache import grant
from scripts.editsearch.c3_evolve import _sealed_directory

PORTFOLIO = Path("tmp/writer_analog_20261124/c3_portfolio_v4_24k/portfolio")
DECORATOR = Path("tmp/writer_analog_20261124/eval/core_decorator_v1")
PANEL_SIZES = {"np500": 500, "z_np": 204}
WRITER_MISSES = {"np500": 295, "z_np": 179}
ARMS = ("static", "generated", "mixed", "writer_only")
SEARCH_SCORES = ("search_score", "writer_canon")
WIDTH = 8
STATIC_PREFIX = 4
PREDECESSORS = 8
CORES_SCHEMA = {"panel": pl.String, "qid": pl.Int64, "arm": pl.String,
                "rank": pl.UInt8, "smiles": pl.String}
QUERY = ("panel", "qid")


def _formula(counts: np.ndarray) -> str:
    return hill(dict(zip(ELEMENTS, map(int, counts), strict=True)))


def _counts(formula: str) -> np.ndarray:
    count = parse_formula(formula)
    if not count or not set(count).issubset(ELEMENTS):
        raise ValueError(f"unsupported query formula {formula!r}")
    return formula_vector(count)


def _read_plan(archive: Path, include_static: bool) -> tuple[np.ndarray, np.ndarray, dict[int, list[str]]]:
    # The legacy archive also holds retrospective truth_keys; it is never opened here.
    with np.load(archive, allow_pickle=include_static) as source:
        qids = source["qids"].astype(np.int64)
        formulas = (source["formulas"].astype(np.int16) if include_static
                    else np.zeros((len(qids), len(ELEMENTS)), dtype=np.int16))
        static: dict[int, list[str]] = {}
        if include_static:
            for qi, core in zip(source["pair_qi"], source["core_smis"], strict=True):
                if not 0 <= qi < len(qids):
                    raise ValueError("the static bank contains an out-of-roster index")
                static.setdefault(int(qids[qi]), []).append(str(core))
    if (formulas.shape != (len(qids), len(ELEMENTS)) or np.any(formulas < 0)
            or any(len(value) > WIDTH or len(set(value)) != len(value) for value in static.values())):
        raise ValueError("invalid frozen core bank")
    return qids, formulas, static


def _predecessors(ranked: pl.DataFrame, queries: pl.DataFrame) -> dict:
    fields = [*QUERY, "key", "smiles", "formula", "writer_rank", "core_rank", *SEARCH_SCORES]
    rows = ranked.select(fields).cast({"qid": pl.Int64})
    if rows.select(*QUERY, "key").is_duplicated().any() or rows.select(
            *QUERY, "key", "smiles", "formula").null_count().sum_horizontal().item():
        raise ValueError("the ranked slate contains incomplete or duplicate candidate keys")
    if rows.join(queries.select(QUERY), on=QUERY, how="anti").height:
        raise ValueError("the ranked slate contains unknown queries")

    # Compare two orderings on the exact same finite and formula-compatible slate.
    formulas = {_f: _formula(_counts(_f)) for _f in rows["formula"].unique()}
    rows = (rows.with_columns(pl.col("formula").replace_strict(formulas))
            .join(queries, on=[*QUERY, "formula"], how="semi")
            .filter(pl.all_horizontal(pl.col(SEARCH_SCORES).is_finite())))
    result = {}
    for score in SEARCH_SCORES:
        by = (*QUERY, score, "key")
        descending = [False, False, True, False]
        ordered = rows.sort(by, descending=descending)
        cuts = [ordered.filter(pl.col(source).is_not_null()).group_by(QUERY, maintain_order=True).head(PREDECESSORS)
                for source in ("writer_rank", "core_rank")]
        picked = pl.concat(cuts).unique([*QUERY, "key"], maintain_order=True).sort(by, descending=descending)
        result[score] = {(str(panel), int(qid)): list(enumerate(frame["smiles"], start=1))
                         for (panel, qid), frame in picked.group_by(QUERY, maintain_order=True)}
    return result


def _bank(task) -> list[tuple[str, int, str, int, str]]:
    panel, qid, formula, static, predecessors, by_writer = task
    generated = [row[0] for row in extract_non_oracle_cores(predecessors, formula, max_cores=2 * WIDTH)]
    by_writer_cores = generated if by_writer == predecessors else [
        row[0] for row in extract_non_oracle_cores(by_writer, formula, max_cores=WIDTH)
    ]
    prior = set(static)
    novel = [core for core in generated if core not in prior]
    mixed = [*static[:STATIC_PREFIX], *novel, *static[STATIC_PREFIX:]][:WIDTH]
    return [(panel, qid, arm, rank, core)
            for arm, cores in zip(ARMS, (static, generated[:WIDTH], mixed, by_writer_cores[:WIDTH]), strict=True)
            for rank, core in enumerate(cores, start=1)]


def _parallel(fn, tasks, workers):
    if workers < 1:
        raise ValueError("the CPU worker grant must be positive")
    with ProcessPoolExecutor(max_workers=min(workers, grant()), mp_context=get_context("forkserver")) as pool:
        yield from pool.map(fn, tasks)


def select(ranked: Path, out: Path, data: Path, formula_roster: Path | None, workers: int) -> None:
    """Seal ordered cores using only molecular candidates, measured scores and supplied formulas."""
    if out.exists():
        raise FileExistsError(out)
    inputs = {"ranked": ranked}
    with usage.Scope() as scope:
        plans = {}
        queries = []
        for panel, count in PANEL_SIZES.items():
            archive = data / DECORATOR / f"{panel}_cores.npz"
            qids, formulas, static = _read_plan(archive, formula_roster is None)
            if len(qids) != count or len(np.unique(qids)) != count:
                raise ValueError(f"{panel}: the frozen roster changed")
            inputs[f"{panel}_static_archive"] = archive
            plans[panel] = (qids, formulas, static)
            queries.extend((panel, int(qid), _formula(formula))
                           for qid, formula in zip(qids, formulas, strict=True))
        queries = pl.DataFrame(queries, schema={"panel": pl.String, "qid": pl.Int64, "formula": pl.String},
                               orient="row")
        if formula_roster is not None:
            inputs["formula_roster"] = formula_roster
            alternate = pl.read_parquet(formula_roster, columns=[*QUERY, "formula"]).cast(queries.schema)
            if (alternate.select(QUERY).is_duplicated().any()
                    or alternate.join(queries, on=QUERY, how="anti").height):
                raise ValueError("the blind formula file repeats or adds query IDs")
            values = {_f: _formula(_counts(_f)) for _f in alternate["formula"].drop_nulls().unique()}
            alternate = alternate.with_columns(pl.col("formula").replace_strict(values, default=None))
            queries = queries.select(QUERY).join(alternate, on=QUERY, how="left", validate="1:1",
                                                 maintain_order="left")
            for panel, (qids, _, static) in plans.items():
                formulas = np.stack([_counts(f) if f is not None else np.zeros(len(ELEMENTS), np.int16)
                                     for f in queries.filter(panel=panel)["formula"]])
                plans[panel] = qids, formulas, static
        predecessors = _predecessors(pl.read_parquet(ranked), queries)
        tasks = [(panel, int(qid), formula, static.get(int(qid), []),
                  *(predecessors[score].get((panel, int(qid)), []) for score in SEARCH_SCORES))
                 for panel, (qids, formulas, static) in plans.items()
                 for qid, formula in zip(qids, formulas, strict=True)]
        cores = pl.DataFrame(
            (row for part in _parallel(_bank, tasks, workers) for row in part),
            schema=CORES_SCHEMA, orient="row",
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        with _sealed_directory(out) as stage:
            outputs = ["queries.parquet", "cores.parquet"]
            queries.write_parquet(stage / outputs[0])
            cores.write_parquet(stage / outputs[1])
            for panel, (qids, formulas, _) in plans.items():
                name = f"{panel}_plan.npz"
                np.savez(stage / name, qids=qids, formulas=formulas)
                outputs.append(name)
            sealed = receipt.receipt(inputs, {
                "format": "c3-core-search-selection-v1",
                "formula_scope": "supplied" if formula_roster is None else "independent_roster",
                "static_source": "frozen_v1_bank" if formula_roster is None else None,
                "width": WIDTH, "static_prefix": STATIC_PREFIX, "predecessors_per_generator": PREDECESSORS,
                "selected_predecessors": {score: sum(map(len, groups.values()))
                                          for score, groups in predecessors.items()},
                "usage": scope.report(),
            })
            sealed["outputs"] = {name: receipt.file_digest(stage / name) for name in outputs}
            receipt.write(stage / "selection.json", sealed)


def _checked_selection(directory: Path) -> tuple[dict, pl.DataFrame, pl.DataFrame]:
    seal = json.loads((directory / "selection.json").read_text())
    if seal["config"]["format"] != "c3-core-search-selection-v1":
        raise ValueError("the selection is from an unsupported protocol")
    for name, digest in seal["outputs"].items():
        if receipt.file_digest(directory / name) != digest:
            raise ValueError(f"sealed selection changed: {name}")
    return seal, pl.read_parquet(directory / "queries.parquet"), pl.read_parquet(directory / "cores.parquet")


def _topology(target: Chem.Mol, core: Chem.Mol) -> tuple[bool, bool]:
    """Match the decoder boundary preconditions before checking exact reconstruction."""
    if core.GetNumAtoms() >= target.GetNumAtoms():
        return False, False
    matches = target.GetSubstructMatches(core, uniquify=True, maxMatches=6)
    for match in matches:
        inside = set(match)
        outside = set(range(target.GetNumAtoms())) - inside
        single_anchor = True
        while outside and single_anchor:
            stack = [outside.pop()]
            cut_count = 0
            allowed_cuts = True
            while stack:
                node = target.GetAtomWithIdx(stack.pop())
                for bond in node.GetBonds():
                    neighbor = bond.GetOtherAtomIdx(node.GetIdx())
                    if neighbor in inside:
                        cut_count += 1
                        allowed_cuts &= bond.GetBondType() in BOND_STR and not bond.GetIsAromatic()
                    elif neighbor in outside:
                        outside.remove(neighbor)
                        stack.append(neighbor)
            single_anchor = cut_count == 1 and allowed_cuts
        if single_anchor:
            return True, True
    return bool(matches), False


METRICS = ("subgraph_rem", "single_anchor_rem", "exact_rem")


def _witness(task) -> list[dict]:
    qid, panel, smiles, formula, writer_miss, core_miss, cores = task
    target = Chem.MolFromSmiles(smiles)
    if target is None:
        raise ValueError(f"{panel}/{qid}: held drawing does not parse")
    target_size = target.GetNumHeavyAtoms()
    formula_matches = formula is not None and np.array_equal(_counts(formula), mol_element_counts(target))
    witnessed = {}
    rows = []
    for arm in ARMS:
        arm_cores = cores.get(arm, [])
        for core_smiles in arm_cores:
            if core_smiles in witnessed:
                continue
            core = Chem.MolFromSmiles(core_smiles)
            if core is None:
                raise ValueError(f"{panel}/{qid}: a sealed core does not parse")
            subgraph, single_anchor = _topology(target, core)
            exact = formula_matches and single_anchor and encode_core_edit(target, core) is not None
            remainder = target_size - core.GetNumHeavyAtoms()
            witnessed[core_smiles] = tuple(remainder if flag else None for flag in (subgraph, single_anchor, exact))
        minima = {name: min((witnessed[core][i] for core in arm_cores if witnessed[core][i] is not None), default=None)
                  for i, name in enumerate(METRICS)}
        rows.append({"panel": panel, "qid": qid, "arm": arm, "cores": len(arm_cores),
                     "writer_miss": writer_miss, "both_miss": writer_miss and core_miss,
                     "target_heavy": target_size, "formula_matches": formula_matches, **minima})
    return rows


def _median(values: pl.Series) -> float | None:
    return float(values.median()) if values.drop_nulls().len() else None


def _summarize(per_query: pl.DataFrame) -> dict:
    out = {}
    for panel, found in per_query.group_by("panel", maintain_order=True):
        scopes = {"all": found, "writer_miss": found.filter("writer_miss"),
                  "both_miss": found.filter("both_miss")}
        out[panel[0]] = {}
        for name, layer in scopes.items():
            references = {arm: layer.filter(arm=arm).select("qid", reference=pl.col("exact_rem"))
                          for arm in ("static", "writer_only")}
            arms = {}
            for (arm,), rows in layer.group_by("arm", maintain_order=True):
                result = {
                    "queries": len(rows), "queries_with_cores": rows.filter(pl.col("cores") > 0).height,
                    "queries_with_correct_formula": rows.filter("formula_matches").height,
                    "target_median_heavy": _median(rows["target_heavy"]),
                    **{metric: {"hits": len(rows) - rows[metric].null_count(), "median_rem": _median(rows[metric])}
                       for metric in METRICS},
                }
                for ref, baseline in references.items():
                    comp = rows.join(baseline, on="qid", validate="1:1")
                    match = pl.col("exact_rem").is_not_null()
                    already = pl.col("reference").is_not_null()
                    common = comp.filter(match & already)
                    result[f"exact_vs_{ref}"] = {
                        "gained": comp.filter(match & ~already).height, "lost": comp.filter(~match & already).height,
                        "common": len(common), "common_median_delta_rem": _median(common["exact_rem"] - common["reference"]),
                    }
                arms[arm] = result
            out[panel[0]][name] = arms
    return out


def audit(selection: Path, out: Path, data: Path, workers: int) -> None:
    """Price existing sealed choices on the full held rosters and both retrospective miss masks."""
    if out.exists():
        raise FileExistsError(out)
    inputs = {"selection": selection / "selection.json"}
    with usage.Scope() as scope:
        sealed, queries, cores = _checked_selection(selection)
        banks = {(str(panel), int(qid)): {str(arm): arm_rows.sort("rank")["smiles"].to_list()
                                        for (arm,), arm_rows in rows.group_by("arm")}
                 for (panel, qid), rows in cores.group_by(QUERY)}
        tasks = []
        for panel in PANEL_SIZES:
            archived = "clean_z" if panel == "z_np" else panel
            mfile = data / PORTFOLIO / f"{archived}_meta.parquet"
            rfile = mfile.with_name(f"{archived}_w0p00_reach.parquet")
            cfile = data / DECORATOR / f"{panel}_cands.parquet"
            inputs.update({f"{panel}_held_keys": mfile, f"{panel}_writer_reach": rfile,
                           f"{panel}_hop1_reach": cfile})
            meta = pl.read_parquet(mfile, columns=["qid", "pool", "key", "smiles"]).cast({"qid": pl.Int64})
            if panel == "z_np":
                meta = meta.filter(pool=panel)
            reach = pl.read_parquet(rfile, columns=["qid", "rank_cond"]).cast({"qid": pl.Int64})
            meta = meta.join(reach, on="qid", how="inner", validate="1:1")
            planned = queries.filter(panel=panel).select("qid", "formula")
            if (not meta.select("qid").sort("qid").equals(planned.select("qid").sort("qid"))
                    or meta["rank_cond"].null_count() != WRITER_MISSES[panel]):
                raise ValueError(f"{panel}: historical reach or held query keys changed")
            scoring_keys = metric_keys(meta["smiles"].to_list(), min(workers, grant())).astype(str)
            mismatch = meta["qid"].filter(pl.Series(scoring_keys != meta["key"].to_numpy()))
            if len(mismatch):
                raise ValueError(f"{panel}: {len(mismatch)} held drawings changed competition keys: {mismatch.to_list()[:8]}")
            hit = set(pl.read_parquet(cfile, columns=["qid", "ik14"]).cast({"qid": pl.Int64})
                      .join(meta.select("qid", "key"), on="qid", validate="m:1")
                      .filter(pl.col("ik14") == pl.col("key"))["qid"])
            labelled = meta.join(planned, on="qid", validate="1:1")
            tasks.extend((int(qid), panel, smiles, formula, rank is None, qid not in hit,
                          banks.get((panel, int(qid)), {}))
                         for qid, smiles, formula, rank in labelled.select("qid", "smiles", "formula", "rank_cond").iter_rows())
        rows = [row for part in _parallel(_witness, tasks, workers) for row in part]
        per_query = pl.DataFrame(rows, schema_overrides={name: pl.Int64 for name in METRICS})
        out.parent.mkdir(parents=True, exist_ok=True)
        with _sealed_directory(out) as stage:
            per_query.write_parquet(stage / "per-query.parquet")
            report = receipt.receipt(inputs, sealed["config"] | {
                "format": "c3-core-search-audit-v1", "usage": scope.report(),
            })
            report["outputs"] = {"per-query.parquet": receipt.file_digest(stage / "per-query.parquet")}
            report["results"] = _summarize(per_query)
            receipt.write(stage / "audit.json", report)
    print(json.dumps({panel: {arm: summary["exact_rem"] for arm, summary in sets["both_miss"].items()}
                      for panel, sets in report["results"].items()}), flush=True)


def pack(selection: Path, out: Path, arm: str) -> None:
    """Materialize preselected decoder graphs without any truth or audit inputs."""
    _, _, cores = _checked_selection(selection)
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as stage:
        outputs = {}
        for panel in PANEL_SIZES:
            with np.load(selection / f"{panel}_plan.npz", allow_pickle=False) as roster:
                qids, formulas = roster["qids"], roster["formulas"]
            selected = cores.filter(panel=panel, arm=arm).sort("qid", "rank")
            if selected.is_empty():
                raise ValueError(f"{panel}: the selected arm has no cores")
            raw = selected["smiles"].to_list()
            unique = {smiles: core_graph_arrays(Chem.MolFromSmiles(smiles), MAX_CORE_ATOMS)
                      for smiles in dict.fromkeys(raw)}
            graph = {key: np.stack([unique[smiles][key] for smiles in raw])
                     for key in next(iter(unique.values()))}
            qi = {int(qid): i for i, qid in enumerate(qids)}
            path = stage / f"{panel}_cores.npz"
            np.savez(path, qids=qids, formulas=formulas, core_smis=np.asarray(raw),
                     pair_qi=selected["qid"].replace_strict(qi, return_dtype=pl.Int32).to_numpy(), **graph)
            outputs[path.name] = receipt.file_digest(path)
        sealed = receipt.receipt({"selection": selection / "selection.json"},
                                 {"format": "c3-core-search-pack-v1", "arm": arm})
        receipt.write(stage / "pack.json", sealed | {"outputs": outputs})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("select")
    prep.add_argument("--ranked", type=Path, required=True)
    prep.add_argument("--formula-roster", type=Path)
    audit_cmd = stages.add_parser("audit")
    pack_cmd = stages.add_parser("pack")
    for sub in (audit_cmd, pack_cmd):
        sub.add_argument("--selection", type=Path, required=True)
    for sub in (prep, audit_cmd, pack_cmd):
        sub.add_argument("--out", type=Path, required=True)
    for sub in (prep, audit_cmd):
        sub.add_argument("--data", type=Path, default=Path("data"))
        sub.add_argument("--workers", type=int, default=4)
    pack_cmd.add_argument("--arm", choices=ARMS, default="mixed")
    opts = vars(parser.parse_args())
    stage = opts.pop("stage")
    {"select": select, "audit": audit, "pack": pack}[stage](**opts)


if __name__ == "__main__":
    main()
