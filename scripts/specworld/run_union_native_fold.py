"""Plan and score one complete V4 fold with native GPU sessions.

The plan consumes a complete nomination and the sealed preparation manifests
in the immediate child directories of --prepared-root. It reads the owner
projections and receipts, with no candidate-by-acquisition expansion. The
score phase runs the selected warm scorers in serial subprocesses.
Each nomination part gets the selected session receipts for assembly.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from casmi import receipt
from casmi.cache import locked
from casmi.specworld.data import check_unsealed
from scripts.specworld.nominate_union_v7_fold import FORMAT as NOMINATION
from scripts.specworld.nominate_union_v7_fold import FORMULA_LIMIT
from scripts.specworld.nominate_union_v7_fold import TRAINING_SAMPLING as SAMPLING
from scripts.specworld.prepare_union_native_shard import MAX_TERMS, fold_candidate_width
from scripts.specworld.score_union_forward_v4 import PAIRED_REQUEST, RECIPIENT_SHA, SESSION
from scripts.specworld.score_union_physics_v5 import H1_ROOT, _pinned, _ref, _signed

FORMAT = "casmi-specworld-union-native-fold-v1"
PREPARED = "casmi-union-native-prefix-v1"
PRODUCERS = ("physics-v5", "forward-v4.0")


def _read(path: Path) -> dict:
    return json.loads(check_unsealed(path).read_text())


def _nomination_parts(manifest: dict, fold: int) -> dict[int, dict]:
    if (manifest["format"] != NOMINATION or manifest["scope"]["excluded_fold"] != fold
            or manifest["paired_queries"] is None or not manifest["parts"]):
        raise ValueError("expected a complete signed paired V4 nomination")
    fold_candidate_width(manifest)
    position = 0
    parts = {}
    for number, part in enumerate(manifest["parts"]):
        source = part["source_part"]
        if source["number"] != number or source["query_start"] != position or source["query_stop"] <= position:
            raise ValueError("complete fold nomination must have consecutive, bounded owner parts")
        position = source["query_stop"]
        parts[number] = part
    if position != manifest["queries"]:
        raise ValueError("nomination does not cover the complete fold owner roster")
    return parts


def _prepared_paths(root: Path, fold: int, nomination: dict) -> dict[int, tuple[Path, dict]]:
    tables = {}
    for path in sorted(root.glob("*/manifest.json")):
        spec = _read(path)
        if (spec["format"] != PREPARED or spec["fold"] != fold or spec["cap"] != nomination["limit"]
                or spec.get("formula_limit", FORMULA_LIMIT) != nomination["formula_limit"]
                or spec["checkpoint_scope"] != "fold_paired"
                or spec.get("training_sampling") != nomination.get("training_sampling")
                or spec["part"] in tables):
            raise ValueError(f"invalid or duplicate signed Top32+8 or exact K128 preparation manifest: {path}")
        tables[spec["part"]] = (path, spec)
    return tables


def _owner_roster(data: Path, fold: int) -> tuple[pl.DataFrame, dict]:
    root = check_unsealed(data / H1_ROOT / "formula-recipients")
    roster = _pinned(root / "manifest.json", RECIPIENT_SHA)
    name = f"fold{fold}.parquet"
    expected = _read(roster)["outputs"][name]
    path = _signed(root, {"path": name, **expected["digest"]})
    owners = pl.read_parquet(path, columns=["qid"])
    if (len(owners) != expected["owners"] or not owners["qid"].is_sorted()
            or owners["qid"].null_count() or owners["qid"].is_duplicated().any()):
        raise ValueError("invalid signed owner roster for complete native fold")
    return owners, expected["digest"]


def _same_ref(root: Path, ref: dict) -> dict:
    return {**ref, "path": str(check_unsealed(root / ref["path"]))}


def _real_requests(path: Path, part: dict, fold: int, producers: tuple[str, ...]) -> tuple[dict, Path, dict]:
    wanted = part["requests"]
    if not set(producers).issubset(wanted) or set(wanted).difference(PRODUCERS):
        raise ValueError("each shard must bind one request per selected likelihood producer")
    requests, checkpoints, common = {}, {}, None
    for producer in producers:
        request = _signed(path.parent, wanted[producer])
        proof = _read(request)
        if (proof["format"] != PAIRED_REQUEST or proof["fold"] != fold
                or proof["checkpoint_scope"] != "fold_paired" or proof["producer"] != producer):
            raise ValueError(f"part has an unrelated native producer request: {request}")
        requests[producer] = _ref(request)
        checkpoints[producer] = _same_ref(request.parent, proof["checkpoint"])
        geometry = {k: _same_ref(request.parent, proof[k]) for k in
                    ("slate", "query_owners", "drawing_map", "fit_proof")}
        graph = proof["packed_graph"]
        if graph["kind"] != "cache_view":
            raise ValueError("complete fold plans require the shared fragment-store generation")
        geometry["packed_graph"] = {**graph, "rows": _same_ref(request.parent, graph["rows"])}
        if common is not None and common != geometry:
            raise ValueError("likelihood requests address different exact candidate or acquisition geometry")
        common = geometry
    invariants = {"checkpoints": checkpoints, "fit_proof": common["fit_proof"],
                  "fragment_generation": common["packed_graph"]["generation"]}
    return requests, _signed(path.parent, common["query_owners"]), invariants


def plan(data: Path, nomination: Path, prepared_root: Path, fold: int, out: Path, *, physics_only: bool = False) -> dict:
    data, nomination, prepared_root, out = map(check_unsealed, (data, nomination, prepared_root, out))
    if fold not in range(4) or out.exists():
        raise ValueError("expect one V4 fold and a fresh plan directory")
    nominal = check_unsealed(nomination / "manifest.json")
    nom = _read(nominal)
    expected = _nomination_parts(nom, fold)
    candidate_width = fold_candidate_width(nom)
    products = _prepared_paths(prepared_root, fold, nom)
    if products.keys() != expected.keys():
        raise ValueError(f"prepared parts differ from nomination coverage: missing {sorted(expected.keys() - products.keys())}, "
                         f"extra {sorted(products.keys() - expected.keys())}")
    owners, physical = _owner_roster(data, fold)
    if len(owners) != nom["queries"]:
        raise ValueError("nomination and signed full-fold owner roster differ")
    nominal_digest = receipt.file_digest(nominal)
    producers = ("physics-v5",) if physics_only else PRODUCERS
    sessions = {producer: [] for producer in producers}
    parts = []
    bound = None
    for number, source in expected.items():
        path, product = products[number]
        part_root = check_unsealed(nomination / source["folder"])
        source_path = check_unsealed(part_root / "nominations.parquet")
        part_path = check_unsealed(part_root / "part.json")
        roles = product["inputs"]
        owner_range = source["source_part"]
        count = owner_range["query_stop"] - owner_range["query_start"]
        if (roles.get(str(nominal)) != nominal_digest or roles.get(str(source_path)) != source["output"]
                or roles.get(str(part_path)) != receipt.file_digest(part_path) or _read(part_path) != source
                or product["spectra"]["queries"] != physical
                or product["owners"] != count or product["rows"] != source["offers"]
                or not product["parts"]):
            raise ValueError(f"prepared part {number} does not bind its exact nomination and roster")
        first = owner_range["query_start"]
        for sub in product["parts"]:
            width = sub["owners"]
            if (width <= 0 or not 0 < sub["rows"] <= width * candidate_width
                    or not sub["rows"] <= sub["physical_terms"] <= MAX_TERMS):
                raise ValueError(f"prepared part {number} exceeds the signed candidate or physical-term bounds")
            requests, qids_path, invariants = _real_requests(path, sub, fold, producers)
            if bound is not None and invariants != bound:
                raise ValueError(f"prepared part {number} changed the fold checkpoint or fragment generation")
            bound = invariants
            qids = pl.read_parquet(qids_path, columns=["qid"])
            if not owners.slice(first, width).equals(qids):
                raise ValueError(f"prepared part {number} changed, duplicated, or omitted signed owner ordinals")
            first += width
            for producer, ref in requests.items():
                sessions[producer].append(ref)
        totals = {name: sum(sub[name] for sub in product["parts"]) for name in ("owners", "rows", "physical_terms")}
        if first != owner_range["query_stop"] or any(product[name] != value for name, value in totals.items()):
            raise ValueError(f"prepared part {number} has an incomplete or inconsistent physical split")
        parts.append({"number": number, "prepared": _ref(path), "requests": len(product["parts"]), **totals})
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        stage = Path(tmp) / "plan"
        stage.mkdir()
        bindings = {}
        for producer in producers:
            path = stage / f"{producer}.json"
            receipt.write(path, {"format": SESSION, "requests": sessions[producer]})
            bindings[producer] = {"path": path.name, **receipt.file_digest(path)}
        seal = {"format": FORMAT, "fold": fold, "cap": nom["limit"], "formula_limit": nom["formula_limit"],
                "training_sampling": nom.get("training_sampling"), "nomination": _ref(nominal), "parts": parts,
                "sessions": bindings, "invariants": bound, "source": receipt.source_digests()}
        receipt.write(stage / "manifest.json", seal)
        stage.rename(out)
    return seal


def _producer_session(data: Path, path: Path, out: Path) -> dict:
    manifest = out / "manifest.json"
    if not manifest.exists():
        cmd = [sys.executable, "-m", "scripts.specworld.score_union_forward_v4",
               "--data", str(data), "--session", str(path), "--out", str(out)]
        if out.exists():
            cmd.append("--resume-session")
        subprocess.run(cmd, check=True)
    return _read(manifest)


def score(data: Path, plan_path: Path, out: Path) -> dict:
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("full-fold scoring requires mlq and gpuscope admission")
    data, plan_path, out = map(check_unsealed, (data, plan_path, out))
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.parent / f".{out.name}.lock"):
        return _score_fold(data, plan_path, out)


def _score_fold(data: Path, plan_path: Path, out: Path) -> dict:
    spec = _read(plan_path)
    selected = set(spec.get("sessions", ()))
    if (spec["format"] != FORMAT or spec["fold"] not in range(4)
            or selected not in ({"physics-v5"}, set(PRODUCERS))
            or set(spec["invariants"]["checkpoints"]) != selected
            or not spec["parts"]):
        raise ValueError("expected one signed complete V4 fold plan")
    paths = {producer: _signed(plan_path.parent, spec["sessions"][producer])
             for producer in PRODUCERS if producer in selected}
    nominal = _signed(plan_path.parent, spec["nomination"])
    nomination = _read(nominal)
    expected = _nomination_parts(nomination, spec["fold"])
    if ((spec.get("cap", SAMPLING["tail_last_rank"]), spec.get("formula_limit", FORMULA_LIMIT),
         spec["training_sampling"])
            != (nomination["limit"], nomination["formula_limit"], nomination.get("training_sampling"))):
        raise ValueError("score plan changed the signed candidate budget or formula prefix")
    if [part["number"] for part in spec["parts"]] != list(expected):
        raise ValueError("score plan changed the complete ordered nomination part set")
    for part in spec["parts"]:
        _signed(plan_path.parent, part["prepared"])
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists():
        completed = _read(manifest)
        if ((completed["format"], completed["fold"], completed["plan"]) != (FORMAT, spec["fold"], _ref(plan_path))
                or [part["number"] for part in completed["parts"]] != list(expected)):
            raise ValueError("score destination already binds another fold plan")
        if set(completed["sessions"]) != selected:
            raise ValueError("score destination completed a different set of producer sessions")
        for producer in paths:
            _signed(out, completed["sessions"][producer])
        for part in completed["parts"]:
            if set(part["producers"]) != selected:
                raise ValueError("completed part binds a different set of producer views")
            for ref in part["producers"].values():
                _signed(out, ref)
        return completed
    if (origin := out / "plan.json").exists():
        if _read(origin) != _ref(plan_path):
            raise ValueError("partial score destination already binds another fold plan")
    else:
        receipt.write(origin, _ref(plan_path))
    finished, views = {}, {part["number"]: {} for part in spec["parts"]}
    for producer, path in paths.items():
        requests = _read(path)["requests"]
        result = _producer_session(data, path, out / producer)
        done = result["parts"]
        if (result["format"] != SESSION or result["producer_fold"] != [producer, spec["fold"], True]
                or result["plan"] != _ref(path)
                or len(done) != sum(part["requests"] for part in spec["parts"])
                or [row["request"] for row in done] != requests):
            raise ValueError(f"{producer} session does not bind the planned complete shard order")
        first = 0
        for part in spec["parts"]:
            number = part["number"]
            stop = first + part["requests"]
            folder = out / "parts" / f"{number:06d}" / producer
            folder.mkdir(parents=True, exist_ok=True)
            view = folder / "manifest.json"
            receipt.write(view, {**result, "parts": done[first:stop]})
            views[number][producer] = _ref(view)
            first = stop
        finished[producer] = _ref(out / producer / "manifest.json")
    seal = {"format": FORMAT, "fold": spec["fold"], "plan": _ref(plan_path), "sessions": finished,
            "parts": [{"number": i, "producers": view} for i, view in views.items()]}
    receipt.write(manifest, seal)
    return seal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("plan")
    build.add_argument("--nomination", type=Path, required=True)
    build.add_argument("--prepared-root", type=Path, required=True)
    build.add_argument("--fold", type=int, choices=range(4), required=True)
    build.add_argument("--physics-only", action="store_true")
    execute = modes.add_parser("score")
    execute.add_argument("--plan-path", type=Path, required=True)
    for command in (build, execute):
        command.add_argument("--out", type=Path, required=True)
    args = vars(parser.parse_args())
    action = {"plan": plan, "score": score}[args.pop("mode")]
    print(json.dumps(action(**args), indent=2), flush=True)


if __name__ == "__main__":
    main()
