"""Extract the signed V4 fit-only AR seed proxy, preserving native draw order."""

from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.e2s.graphs import Graphs, MolTensors
from casmi.forward.refit import signed
from casmi.specworld.data import check_unsealed
from casmi.specworld.generator_ar import kekule_graph
from scripts.specworld.analog_stage1 import V4_CORPUS
from scripts.specworld.discrete_data import DEFAULT_KEKULE, DiscreteData
from scripts.specworld.evaluate_generator import FORMAT as ROLLOUT_FORMAT
from scripts.specworld.evaluate_generator import LEDGER, STAMP
from scripts.specworld.flow_data import FlowData, _digest
from scripts.specworld.seed_analog_roles import MAX_DISTANCE, near_alignment, packed_tensors
from scripts.specworld.train_generator import ATOMIC_NUMBERS, HYDROGEN

ROOT = Path("data/tmp/specworld_gen_ar_20261127")
FORMAT = "casmi-specworld-seed-engine-roles-v1"
SOURCE = "ar-fit-in-sample"
NEAR_FORMAT = "casmi-specworld-ar-fit-near-seeds-v1"
PAIR_ARRAYS = ("member_off", "atom_off", "edge_off", "atom", "edge", "target_to_seed", "distance")
GUARD_FIELDS = (
    "zero_exposure", "corpus", "copy_closure", "copy_components", "gate_partition",
    "flow_gradient_owners_sha256", "flow_held_keys_sha256", "held_copy_roots_sha256", "max_scans",
)
DRAW_COLUMNS = ("split", "qid", "draw", "valid", "issued", "ik14", "key", "smiles", "formula")


def _verify(path, proof, files, role):
    path = signed(check_unsealed(path), proof)
    files[role] = path
    return path


def fit_draws(path, expected_rows):
    """Use only physically disjoint row groups bearing the fit tag."""
    ledger = pq.ParquetFile(path)
    split_column = ledger.schema.names.index("split")
    fit_groups = []
    for i in range(ledger.num_row_groups):
        group = ledger.metadata.row_group(i)
        split = group.column(split_column).statistics
        if split is None or not split.has_min_max or split.null_count != 0:
            raise ValueError("signed ledger lacks complete row-group split statistics")
        if split.min <= "fit" <= split.max:
            if split.min == split.max == "fit":
                fit_groups.append(i)
            else:
                raise ValueError("fit draws share a row group with a held role")
    if sum(ledger.metadata.row_group(i).num_rows for i in fit_groups) != expected_rows:
        raise ValueError("exclusive fit groups do not cover every signed fit attempt")
    rows = pl.from_arrow(ledger.read_row_groups(fit_groups, columns=DRAW_COLUMNS))
    if not (rows["split"] == "fit").all(ignore_nulls=False):
        raise ValueError("fit group data disagrees with its signed footer")
    return rows


def _signed_roster(roster, flow, targets):
    members = flow.graph_data.source.members.select(
        owner=pl.col("mol_id").cast(pl.Int64),
        scans=pl.col("spectra").list.head(flow.max_scans).cast(pl.List(pl.Int64)),
        formula="formula", key="key",
    ).with_row_index("member")
    matched = roster.join(members, on=["owner", "scans", "formula", "key"], how="left", validate="1:1",
                          maintain_order="left")
    if (matched["member"].null_count() or matched["qid"].n_unique() != matched.height
            or not (matched["qid"] == matched["owner"]).all()):
        raise ValueError("AR query roster differs from native signed owner/acquisition roles")
    train = matched.filter(split="fit")
    selection = matched.filter(split="source-calibration")
    if (len(train) + len(selection) != len(matched)
            or not np.isin(train["member"], targets).all()
            or not np.isin(selection["member"], flow.selection).all()):
        raise ValueError("AR replay query roles cross the live fit and held partition")
    return train.select("split", "qid", "owner", "member", "scans", truth_formula="formula", truth_key="key")


def _issued_draws(draws, queries, count, cap, blocked, held):
    identities = queries.select("qid", "truth_formula")
    order = draws["draw"].to_numpy().reshape(-1, count)
    owner_rows = draws["qid"].to_numpy().reshape(-1, count)
    if (not np.all(order == np.arange(count))
            or not np.array_equal(owner_rows, np.broadcast_to(queries["qid"].to_numpy()[:, None], owner_rows.shape))):
        raise ValueError("the AR fit tape no longer preserves native query or draw order")

    issued = draws.filter("issued").join(identities, on="qid", validate="m:1", maintain_order="left")
    if issued.filter(
        ~pl.col("valid").fill_null(False)
        | pl.any_horizontal(pl.col("key", "ik14").str.len_chars().ne(14).fill_null(True))
        | pl.col("smiles").str.len_chars().eq(0).fill_null(True)
        | pl.col("formula").ne(pl.col("truth_formula")).fill_null(True)
        | pl.col("key").is_in(blocked)
    ).height:
        raise ValueError("invalid, blocked or wrong-formula draw in the issued AR fit tape")
    groups = issued.group_by("qid").agg(n=pl.len(), keys=pl.col("key").n_unique())
    if groups.filter((pl.col("n") != pl.col("keys")) | (pl.col("n") > cap)).height:
        raise ValueError("AR fit emission violates native unique-key issuance")
    eligible = issued.filter(~pl.col("key").is_in(held)).drop("truth_formula")
    return eligible.join(queries, on=["split", "qid"], validate="m:1", maintain_order="left"), len(issued)


def load_ar_seed_rows(archive, checkpoint, flow):
    """Return V4-clean fit roles plus in-sample AR issues, never held candidate content."""
    stamp = check_unsealed(archive / STAMP)
    proof = json.loads(stamp.read_text())
    cfg, inputs, outputs = (proof[name] for name in ("config", "inputs", "outputs"))
    if (cfg["format"] != ROLLOUT_FORMAT or cfg["generator"] != "ar" or cfg["draws"] != 48
            or cfg["issue_cap"] != 24 or cfg["deduplicated_against_judge_catalogue"] is not False
            or "judge_plan" in inputs):
        raise ValueError("expected the native fixed-budget AR rollout export")
    files = {"source_rollout_receipt": stamp}
    fit = json.loads(_verify(checkpoint.with_name("train.json"), inputs["generator_fit"], files,
                             "generator_fit").read_text())
    if (fit["format"] != "casmi-specworld-ar-v1" or fit["plateau_reached"] is not True
            or fit["fit_binding"] != cfg["fit_binding"]
            or fit["outputs"]["generator_checkpoint"] != inputs["generator_checkpoint"]):
        raise ValueError("AR samples do not bind to a completed signed generator fit")
    _verify(checkpoint, inputs["generator_checkpoint"], files, "generator_checkpoint")
    cond = fit["conditioner"]
    role_file = _verify(Path(cond["roles"]) / "roles.json", inputs["ar_roles"], files, "ar_roles")
    conditioner = _verify(Path(cond["path"]), inputs["ar_conditioner"], files, "ar_conditioner")
    if receipt.file_digest(role_file) != cond["roles_digest"] or inputs["ar_conditioner"] != cond["digest"]:
        raise ValueError("AR conditioner provenance differs between fit and sample")
    roles = json.loads(role_file.read_text())
    binding = roles["fit_binding"]
    cond_report = check_unsealed(conditioner.with_suffix(".json"))
    cond_proof = json.loads(cond_report.read_text())
    files["ar_conditioner_report"] = cond_report
    if (roles != fit["fit_binding"] or cond_proof["fit_binding"] != binding
            or cond_proof["role_binding"] != roles["role_binding"]
            or any(binding[name] != flow.binding[name] for name in GUARD_FIELDS)
            or roles["role_binding"]["conditioner_gradient_owners_sha256"] != _digest(flow.owners[flow.fit])
            or roles["role_binding"]["held_owners_sha256"] != _digest(flow.owners[flow.held])):
        raise ValueError("AR fit/conditioner and current V4 guard define different exposure populations")

    members = _verify(role_file.with_name("owner.npy"), roles["files"]["owner"], files, "ar_role_owners")
    tokens = _verify(role_file.with_name("offsets.npy"), roles["files"]["offsets"], files, "ar_token_offsets")
    if not np.array_equal(np.load(members, mmap_mode="r", allow_pickle=False), flow.owners):
        raise ValueError("AR member ordinals have changed")
    offsets = np.load(tokens, mmap_mode="r", allow_pickle=False)
    targets = flow.fit[offsets[0, flow.fit + 1] > offsets[0, flow.fit]]
    if _digest(flow.owners[targets]) != roles["role_binding"]["fit_owners_sha256"]:
        raise ValueError("AR checkpoint's supervised target population has changed")

    corpus = _verify(V4_CORPUS / "manifest.json", inputs["v4_corpus"], files, "v4_corpus")
    blocked = _verify(corpus.with_name("blocked-keys.parquet"), inputs["blocked_keys"], files, "blocked_keys")
    if json.loads(corpus.read_text())["outputs"]["blocked-keys.parquet"] != inputs["blocked_keys"]:
        raise ValueError("AR blocked keys differ from the signed corpus")
    query_path = _verify(archive / "training-queries.parquet", outputs["training_queries"], files, "source_queries")
    ledger = _verify(archive / LEDGER, outputs["generator_rollouts"], files, "source_ledger")
    roster = pl.read_parquet(query_path)
    queries = _signed_roster(roster, flow, targets)
    if len(queries) != cfg["fit_queries"] or len(roster) - len(queries) != cfg["calibration_queries"]:
        raise ValueError("AR fit and explicitly held query populations differ from the receipt")
    draws = fit_draws(ledger, len(queries) * cfg["draws"])
    rows, n_issued = _issued_draws(draws, queries, cfg["draws"], cfg["issue_cap"],
                                 pl.read_parquet(blocked, columns=["metric_key"])["metric_key"].to_list(),
                                 np.unique(flow.keys[flow.held]).tolist())
    stats = {
        "fit_queries": len(queries), "fit_draws": len(draws), "native_fit_issues": n_issued,
        "excluded_held_key_issues": n_issued - len(rows),
        "eligible_seed_issues": len(rows), "eligible_seed_owners": rows["owner"].n_unique(),
        "exact_seed_issues": rows.filter(pl.col("key") == pl.col("truth_key")).height,
        "unique_seed_smiles": rows["smiles"].n_unique(), "held_source_calibration_queries": cfg["calibration_queries"],
    }
    return queries, rows, files, stats


def _v4_guard(data):
    return {name: data.binding[name] for name in GUARD_FIELDS}


def _intake(args, out):
    flow = FlowData(analogs=False)
    queries, issues, files, stats = load_ar_seed_rows(args.archive, args.checkpoint, flow)
    query_path, issue_path = out / "queries.parquet", out / "ar-issues.parquet"
    queries.write_parquet(query_path)
    issues.write_parquet(issue_path)
    proof = receipt.receipt(files, {
        "format": FORMAT, "source": SOURCE, "serving_c3_replay": False, "out_of_fold": False,
        "v4_guard": _v4_guard(flow),
    })
    proof["outputs"] = {"queries": receipt.file_digest(query_path), "ar_issues": receipt.file_digest(issue_path)}
    return proof, stats


def _cached_seed(columns, row, formula):
    atom_off, edge_off = columns["atom_off"], columns["bond_off"]
    atom = columns["atom"][slice(*atom_off[row:row + 2])]
    count = len(atom)
    if not count or (atom[:, 1] > 4).any() or (np.abs(atom[:, 2]) > 2).any():
        return None
    atoms = np.bincount(atom[:, 0], minlength=len(formula))
    atoms[HYDROGEN] += atom[:, 1].sum()
    if not np.array_equal(atoms, formula):
        return None
    left, right, label = columns["bond"][slice(*edge_off[row:row + 2])].T
    bonds = np.zeros((count, count), np.uint8)
    bonds[left, right] = bonds[right, left] = label
    if np.any(label == 4):
        try:
            bonds = kekule_graph(ATOMIC_NUMBERS[atom[:, 0]], atom[:, 2], atom[:, 1], bonds)
        except (ValueError, RuntimeError):
            return None
    return MolTensors(atom[:, 0], atom[:, 2], atom[:, 1], bonds)


def _certify(target, seed, witness):
    """Check the reported distance against the exported element-preserving bijection."""
    mapping = witness.target_to_donor
    if (len(target) != len(seed) or not np.array_equal(np.sort(mapping), np.arange(len(target)))
            or not np.array_equal(target.element, seed.element[mapping])):
        raise ValueError("AR seed coupling is not an element-preserving bijection")
    changed = (np.count_nonzero(target.hs != seed.hs[mapping]) + np.count_nonzero(target.charge != seed.charge[mapping])
               + np.count_nonzero(np.triu(target.bonds != seed.bonds[np.ix_(mapping, mapping)], k=1)))
    if not 0 <= witness.lower <= changed == witness.upper <= MAX_DISTANCE:
        raise ValueError("AR seed distance disagrees with its exported graph variables")
    return mapping


def _pack_owner(data, columns, member, issues, rows, rounds):
    if not data.kekule.member_supported[member]:
        return [], len(rows)
    target = packed_tensors(data, member)
    formula = data.graph_data.counts[member]
    kept, unsupported = [], 0
    for issue, row in zip(issues, rows, strict=True):
        seed = _cached_seed(columns, row, formula)
        if seed is None:
            unsupported += 1
            continue
        witness = near_alignment(target, seed, rounds=rounds)
        if witness is None:
            continue
        mapping = _certify(target, seed, witness)
        atom = np.column_stack((seed.element, seed.hs, seed.charge)).astype(np.int8)
        left, right = np.nonzero(np.triu(seed.bonds, 1))
        edge = np.column_stack((left, right, seed.bonds[left, right])).astype(np.uint8)
        kept.append((issue, witness.lower, witness.upper, mapping, atom, edge))
    return kept, unsupported


def _pack_near(args, out):
    data = DiscreteData(check_unsealed(args.kekule))
    intake = check_unsealed(args.from_intake)
    stamp = check_unsealed(intake / "manifest.json")
    intake_proof = json.loads(stamp.read_text())
    config = intake_proof["config"]
    if (config["format"] != FORMAT or config["source"] != SOURCE or config["out_of_fold"] is not False
            or config["serving_c3_replay"] is not False or config["v4_guard"] != _v4_guard(data)):
        raise ValueError("near pairs require the matching qualified in-sample AR intake")
    issue_path = signed(check_unsealed(intake / "ar-issues.parquet"), intake_proof["outputs"]["ar_issues"])
    issues = pl.read_parquet(issue_path).sort("member", "draw")
    if (not np.isin(issues["member"], data.fit).all()
            or not (issues["split"] == "fit").all(ignore_nulls=False)
            or not issues["issued"].all(ignore_nulls=False)
            or issues.filter(pl.col("key").is_in(np.unique(data.keys[data.held]).tolist())).height):
        raise ValueError("AR issues leave the signed fit route or include held metric keys")

    graphs = Graphs()
    grants = min(grant(), args.workers)
    rows = graphs.rows(issues["smiles"], workers=grants)
    members = issues["member"].to_numpy()
    offsets = np.r_[0, np.flatnonzero(members[1:] != members[:-1]) + 1, len(members)]
    with ThreadPoolExecutor(max_workers=grants) as pool:
        futures = [
            pool.submit(_pack_owner, data, graphs.cols, int(members[a]), range(a, b), rows[a:b], args.rounds)
            for a, b in zip(offsets[:-1], offsets[1:], strict=True) if a != b
        ]
        results = [future.result() for future in futures]
    packed = [pair for kept, _ in results for pair in kept]
    unsupported = sum(unsupported for _, unsupported in results)
    kept_indices = np.asarray([pair[0] for pair in packed], np.int64)
    distance = np.asarray([pair[1:3] for pair in packed], np.int16).reshape(-1, 2)
    pairs = issues[kept_indices].with_columns(lower=pl.Series(distance[:, 0]), upper=pl.Series(distance[:, 1]))
    pairs_path = out / "pairs.parquet"
    pairs.write_parquet(pairs_path)
    member_counts = np.bincount(members[kept_indices], minlength=len(data.owners))
    atom_rows = [pair[4] for pair in packed]
    edge_rows = [pair[5] for pair in packed]
    arrays = {
        "member_off": np.r_[0, member_counts.cumsum()], "distance": distance,
        "atom_off": np.r_[0, np.cumsum([len(a) for a in atom_rows], dtype=np.int64)],
        "edge_off": np.r_[0, np.cumsum([len(a) for a in edge_rows], dtype=np.int64)],
        "atom": np.concatenate(atom_rows) if packed else np.empty((0, 3), np.int8),
        "edge": np.concatenate(edge_rows) if packed else np.empty((0, 3), np.uint8),
        "target_to_seed": np.concatenate([pair[3] for pair in packed]) if packed else np.empty(0, np.int16),
    }
    files = {
        "ar_intake": stamp, "ar_issues": issue_path, "kekule": args.kekule / "manifest.json",
        "alignment_source": Path(near_alignment.__code__.co_filename),
    }
    proof = receipt.receipt(files, {
        "format": NEAR_FORMAT, "source": SOURCE, "out_of_fold": False, "serving_c3_replay": False,
        "rounds": args.rounds, "max_distance": MAX_DISTANCE, "graph_cache_generation": graphs.cache.generation(),
        "v4_guard": _v4_guard(data), "kekule_labels": data.kekule_binding,
    })
    proof["outputs"] = {"pairs": receipt.file_digest(pairs_path)}
    for name, array in arrays.items():
        path = out / f"{name}.npy"
        np.save(path, array, allow_pickle=False)
        proof["outputs"][name] = receipt.file_digest(path)
    stats = {"issues": len(issues), "unsupported": unsupported, "near_pairs": len(pairs),
             "near_owners": int(np.count_nonzero(member_counts)),
             "exact_key_near_pairs": pairs.filter(pl.col("truth_key") == pl.col("key")).height,
             "witnessed_distances": np.bincount(distance[:, 1], minlength=MAX_DISTANCE + 1).tolist()}
    return proof, stats


@dataclass(frozen=True)
class EngineNearRoles:
    """Signed same-formula AR seed graphs and fit-only coupling witnesses."""

    member_off: np.ndarray
    atom_off: np.ndarray
    edge_off: np.ndarray
    atom: np.ndarray
    edge: np.ndarray
    target_to_seed: np.ndarray
    distance: np.ndarray
    binding: dict

    def for_target(self, member):
        return slice(*self.member_off[member:member + 2])

    def alignment(self, pair):
        return self.target_to_seed[slice(*self.atom_off[pair:pair + 2])]

    def seed(self, pair):
        atoms = self.atom[slice(*self.atom_off[pair:pair + 2])]
        left, right, order = self.edge[slice(*self.edge_off[pair:pair + 2])].T
        bonds = np.zeros((len(atoms), len(atoms)), np.uint8)
        bonds[left, right] = bonds[right, left] = order
        return MolTensors(atoms[:, 0], atoms[:, 2], atoms[:, 1], bonds)

    @classmethod
    def open(cls, path, data):
        path = check_unsealed(path)
        proof = json.loads(check_unsealed(path / "manifest.json").read_text())
        cfg = proof["config"]
        if (cfg["format"] != NEAR_FORMAT or cfg["source"] != SOURCE or cfg["v4_guard"] != _v4_guard(data)
                or cfg["out_of_fold"] is not False or cfg["serving_c3_replay"] is not False
                or cfg["max_distance"] != MAX_DISTANCE
                or cfg["kekule_labels"] != data.kekule_binding):
            raise ValueError("AR near-pair tape addresses a different seed source or graph population")
        arrays = [np.load(signed(check_unsealed(path / f"{name}.npy"), proof["outputs"][name]),
                          mmap_mode="r", allow_pickle=False) for name in PAIR_ARRAYS]
        result = cls(*arrays, proof)
        active = np.flatnonzero(np.diff(result.member_off))
        if (len(result.member_off) != len(data.owners) + 1 or not np.isin(active, data.fit).all()
                or result.member_off[0] != 0 or result.member_off[-1] != len(result.distance)
                or len(result.atom_off) != len(result.distance) + 1 or result.atom_off[-1] != len(result.atom)
                or len(result.edge_off) != len(result.distance) + 1 or result.edge_off[-1] != len(result.edge)
                or len(result.target_to_seed) != len(result.atom)
                or any((np.diff(offsets) < 0).any()
                       for offsets in (result.member_off, result.atom_off, result.edge_off))):
            raise ValueError("AR near-pair tape addresses members outside the V4 gradient roster")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "rollouts")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "fit/best.pt")
    parser.add_argument("--from-intake", type=Path)
    parser.add_argument("--kekule", type=Path, default=DEFAULT_KEKULE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 0 or args.workers < 1:
        parser.error("nonnegative coupling restarts and at least one worker are required")
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, tempfile.TemporaryDirectory(dir=out.parent) as stage:
        result = Path(stage) / "result"
        result.mkdir()
        proof, stats = (_pack_near if args.from_intake is not None else _intake)(args, result)
        proof["stats"], proof["scope"] = stats, scope.report()
        receipt.write(result / "manifest.json", proof)
        result.rename(out)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
