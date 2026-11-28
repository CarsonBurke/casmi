"""Train a residual editor against a signed V4 shared-module provider.

The JSON plan binds format, provider, fit, and three upstream model files.
Each binding has path and digest keys. The provider lives in scripts.specworld
and exports open_editor_data(upstream, config, device). Its encode(queries)
method uses the query rows supplied by the driver and returns EditorInputs.
For fit, the provider also supplies the DB context and its three frozen
shared modules. The driver builds and scores one joint candidate bag.
Held inference receives acquisition rows and frozen blind formula menus.
Held truth keys enter only the final paired read.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.aligned.specrefine.admission import GUARD, PACK
from casmi.aligned.specrefine.eval import paired_difference
from casmi.checkpoint import save_atomic, to_cpu
from casmi.cuda_graph import use_expandable_segments
from casmi.inverse.annotate import formula_counts
from casmi.specworld.contracts import (
    EditProposal,
    JudgeOut,
    MolBatch,
    MolState,
    PhysicsOut,
    SpecAnalogState,
    SpecWorldConfig,
)

if TYPE_CHECKING:
    from casmi.specworld.editor import EditorActions
    from casmi.specworld.judge import ComplexJudge
    from casmi.specworld.physics import HybridFragPhysics, PhysicsChemistry
    from casmi.specworld.trunk import MolTrunk

FORMAT = "casmi-specworld-editor-v1"
PLAN_FORMAT = "casmi-specworld-editor-plan-v1"
BASELINE = Path("data/tmp/specrefine_rl_20261127/eval")
W1_BAGS = Path("data/tmp/lead_ideas_20261126/frontier_w1_bags.parquet")
PANELS = {"w1": 439, "np500": 500, "z_np": 204}
PREFIXES = (16, 48)
SCAN_CAP = 9
FIT_SCHEMA = {
    "qid": pl.Int64,
    "owner": pl.Int64,
    "scans": pl.List(pl.Int64),
    "seed_owners": pl.List(pl.Int64),
    "seed_scans": pl.List(pl.List(pl.Int64)),
}
UPSTREAM = ("trunk", "physics", "judge")


@dataclass(frozen=True)
class EditorQuery:
    qid: int
    panel: str
    scans: tuple[int, ...]
    formulas: tuple[str, ...]
    seed_owners: tuple[int, ...] = ()
    seed_scans: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class EditorFrontier:
    batch: MolBatch
    state: MolState
    chemistry: PhysicsChemistry
    keys: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class EditorInputs:
    qids: tuple[int, ...]
    spec: SpecAnalogState
    seed: MolState
    physics: PhysicsOut
    actions: EditorActions
    seed_analog_index: torch.Tensor | None = None
    analog_atom_index: torch.Tensor | None = None
    frontier: EditorFrontier | None = None


@dataclass(frozen=True)
class JointVerification:
    batch: MolBatch
    output: JudgeOut
    keys: tuple[tuple[str, ...], ...]


class EditorData(Protocol):
    mol_trunk: MolTrunk
    frag_physics: HybridFragPhysics
    judge: ComplexJudge

    def encode(self, queries: Sequence[EditorQuery]) -> EditorInputs: ...


def unsealed(path: Path) -> Path:
    """Reject any sealed path before opening it, including through a symlink."""
    def check(address: Path) -> None:
        if any(part.lower().startswith("h2_frozen_") for part in address.parts):
            raise ValueError("editor plans cannot address sealed H2 artifacts")

    check(path)
    resolved = path.resolve()
    check(resolved)
    return resolved


def bind(entry, *, expected: Path | None = None) -> Path:
    path = unsealed(Path(entry["path"]))
    if expected is not None and path != unsealed(expected):
        raise ValueError(f"unexpected registered input {path}")
    if receipt.file_digest(path) != entry["digest"]:
        raise ValueError(f"input digest changed for {path}")
    return path


@dataclass(frozen=True)
class Plan:
    path: Path
    inputs: dict[str, Path]
    config: SpecWorldConfig
    provider: str


def load_plan(path: Path) -> Plan:
    path = unsealed(path)
    plan = json.loads(path.read_text())
    if plan["format"] != PLAN_FORMAT or set(plan["upstream"]) != set(UPSTREAM):
        raise ValueError("editor plan must bind the shared trunk, physics and judge")
    provider = plan["provider"]["module"]
    if not provider.startswith("scripts.specworld.") or any(not p.isidentifier() for p in provider.split(".")):
        raise ValueError("editor provider must be an in-tree SpecWorld module")
    found = importlib.util.find_spec(provider)
    if found is None or found.origin is None:
        raise ValueError(f"editor provider unavailable: {provider}")
    inputs = {
        **{name: bind(entry) for name, entry in plan["upstream"].items()},
        "provider": bind(plan["provider"], expected=Path(found.origin)),
        "plan": path,
        "fit": bind(plan["fit"]),
    }
    cfg = SpecWorldConfig(**plan["config"])
    if not 16 <= cfg.top_k_gen <= 24:
        raise ValueError("editor plans must preserve the 16–24 offer cap")
    return Plan(path, inputs, cfg, provider)


def verified_fit(path: Path, members: pl.DataFrame):
    """Bind every query and analog acquisition to its signed measured owner."""
    schema = pl.read_parquet_schema(path)
    if set(schema) != set(FIT_SCHEMA):
        raise ValueError("fit queries must contain only the registered measured fields")
    fit = pl.read_parquet(path).cast(FIT_SCHEMA).sort("qid")
    if fit.is_empty() or fit["qid"].n_unique() != len(fit) or any(fit.null_count().row(0)):
        raise ValueError("fit ledger must have unique complete query roles")
    if fit.filter(
        (pl.col("scans").list.len() == 0) | (pl.col("seed_owners").list.len() == 0)
        | (pl.col("seed_owners").list.len() != pl.col("seed_scans").list.len())
        | pl.col("seed_owners").list.contains(pl.col("owner"))
        | (pl.col("scans").list.n_unique() != pl.col("scans").list.len())
        | (pl.col("seed_owners").list.n_unique() != pl.col("seed_owners").list.len())
    ).height:
        raise ValueError("fit query needs unique measured, leave-self-out donor roles")
    owners = members.select(
        pl.col("mol_id").cast(pl.Int64).alias("owner"),
        pl.col("spectra").cast(pl.List(pl.Int64)).alias("signed_scans"), "formula", "key",
    )
    query = fit.join(owners, on="owner", how="left", validate="m:1")
    donors = fit.select("qid", "seed_owners", "seed_scans").explode("seed_owners", "seed_scans", empty_as_null=False).rename(
        {"seed_owners": "owner", "seed_scans": "scans"},
    ).join(owners, on="owner", how="left", validate="m:1")
    for lane, rows in (("fit", query), ("donor", donors)):
        if rows.filter(
            pl.col("key").is_null() | pl.col("signed_scans").is_null() | pl.col("scans").is_null()
            | (pl.col("scans").list.len() == 0) | (pl.col("scans").list.set_difference("signed_scans").list.len() > 0)
        ).height:
            raise ValueError(f"{lane} acquisition is outside its signed V4 measured owner")
    if donors.join(query.select("qid", query_key="key"), on="qid", validate="m:1").filter(
        pl.col("key") == pl.col("query_key")
    ).height:
        raise ValueError("training analog donor shares the query's metric key")
    return [
        (EditorQuery(q, "fit", tuple(scans), (formula,), tuple(seeds), tuple(map(tuple, seed_scans))), key)
        for q, scans, formula, seeds, seed_scans, key in query.select(
            "qid", "scans", "formula", "seed_owners", "seed_scans", "key",
        ).iter_rows()
    ]


def open_fit(plan: Plan):
    from scripts.specworld.physics_data import open_signed_fit

    signed = open_signed_fit()
    return verified_fit(plan.inputs["fit"], signed.members), signed.binding


def w1_acquisitions(qids: pl.Series):
    from casmi.e2s.evaluate import SPLIT_QUERIES
    from casmi.queries import read_queries

    pack_queries, pack_scans = PACK / "queries.parquet", PACK / "spectra.parquet"
    owners = read_queries(SPLIT_QUERIES).select("qid", "mol_id").filter(pl.col("qid").is_in(qids.implode()))
    packed = pl.read_parquet(pack_queries, columns=["set", "mol_id", "spectra"]).filter(set="eval")
    view = owners.join(packed.drop("set"), on="mol_id", validate="1:1", how="left").sort("qid")
    physical_ids = pl.read_parquet(pack_scans, columns=["spec_id"])["spec_id"].to_numpy()
    expected = [physical_ids[scans[:SCAN_CAP]].tolist() for scans in view["spectra"].to_list()]
    actual = pl.read_parquet(W1_BAGS, columns=["qid", "spectra"]).filter(pl.col("qid").is_in(qids.implode())).sort("qid")
    if actual["qid"].to_list() != view["qid"].to_list() or actual["spectra"].to_list() != expected:
        raise ValueError("W1 signed acquisitions differ from those used by the SFT arm")
    return actual, {"queries": W1_BAGS, "query_roster": SPLIT_QUERIES,
                    "sft_pack_queries": pack_queries, "sft_pack_scans": pack_scans}


def blind_panel(name: str):
    """Reconstruct the SFT formula menus and signed physical acquisitions without labels."""
    root = BASELINE / name / "sft"
    control = root / "blind_top3_prefix.parquet"
    if name == "w1":
        tape_path = root / "w1_rescue_draws.npz"
        from scripts.specrefine.eval_blind import w1

        prefix = pl.read_parquet(control).filter(pl.col("disjoint") & (pl.col("cohort") == "parent_absent")).sort("qid")
        acquisition, input_paths = w1_acquisitions(prefix["qid"])
        with np.load(tape_path, allow_pickle=True) as tape:
            raw = tape["slice_formula_strs"][list(w1.TOP3_SLICES)].T
            qids = tape["qids"]
            formulas = {int(q): list(dict.fromkeys(map(str, f))) for q, f in zip(qids, raw, strict=True)}
        labels = root / "w1_rescue_meta.parquet"
    else:
        from scripts.specrefine.eval_blind import signed_panel

        tape_path = root / "draws.npz"
        prefix = pl.read_parquet(control).sort("qid")
        acquisition = signed_panel(name)
        with np.load(tape_path, allow_pickle=False) as tape:
            formulas = {int(q): list(dict.fromkeys(f for f in row if f)) for q, row in
                        zip(tape["qids"], tape["formulas"].T, strict=True)}
        menu_path = root.parent / "menu.parquet"
        menu = {int(q): list(dict.fromkeys(f or ())) for q, f in pl.read_parquet(menu_path).iter_rows()}
        if {q: entries for q, entries in formulas.items() if entries} != menu:
            raise ValueError(f"{name}: SFT formula tape differs from the frozen blind menu")
        labels = GUARD / "truths.parquet"
        input_paths = {"queries": GUARD / "queries.parquet", "roster": GUARD / "panels.json", "menu": menu_path}

    acquisition = acquisition.with_columns(pl.col("qid").cast(prefix.schema["qid"]))
    selected = prefix.join(acquisition, on="qid", how="left", validate="1:1", maintain_order="left")
    if len(selected) != PANELS[name] or selected["spectra"].null_count():
        raise ValueError(f"{name}: frozen SFT and acquisition rosters disagree")
    queries = [
        EditorQuery(int(q), name, tuple(scans[:SCAN_CAP]), tuple(formulas[int(q)]))
        for q, scans in selected.select("qid", "spectra").iter_rows()
    ]
    return queries, prefix, labels, input_paths | {
        "sft_draws": tape_path, "sft_prefix": control, "sft_bindings": root / "blind.json",
    }


def blind_truth(name, path, ids):
    if name == "w1":
        labels = pl.read_parquet(path, columns=["qid", "truth_key"]).select("qid", pl.col("truth_key").alias("key"))
    else:
        from scripts.specrefine.eval_blind import signed_panel

        labels = signed_panel(name, labels=True).select("qid", pl.col("mkey").alias("key"))
    observed = dict(labels.iter_rows())
    keys = [observed[int(q)] for q in ids]
    if any(not isinstance(key, str) or len(key) != 14 for key in keys):
        raise ValueError(f"{name}: invalid evaluation key")
    return np.asarray(keys, dtype="U14")


def target_tensor(queries: Sequence[EditorQuery], device):
    width = max(1, max(len(q.formulas) for q in queries))
    names = [formula for query in queries for formula in (*query.formulas, *("",) * (width - len(query.formulas)))]
    return torch.as_tensor(formula_counts(names).reshape(len(queries), width, -1), device=device)


def sample(editor, data: EditorData, queries: Sequence[EditorQuery], draws: int, generator):
    with torch.no_grad():
        inputs = data.encode(queries)
    if tuple(q.qid for q in queries) != inputs.qids:
        raise ValueError("editor provider changed query identities or order")
    target = target_tensor(queries, inputs.seed.h_atom.device)
    return inputs, editor.sample(
        inputs.spec, inputs.seed, inputs.physics, target, actions=inputs.actions, draws=draws,
        seed_analog_index=inputs.seed_analog_index, analog_atom_index=inputs.analog_atom_index, generator=generator,
    )


def proposal_keys(rollout, proposal: EditProposal, row: int):
    known = {
        smiles: key.decode() if isinstance(key, bytes) else key
        for smiles, key in zip(rollout.smiles[row], rollout.keys[row], strict=True) if key
    }
    return [known[smiles] for smiles, valid in zip(proposal.smiles[row], proposal.valid[row].tolist(), strict=True)
            if valid]


@torch.no_grad()
def verify_rollout(queries: Sequence[EditorQuery], data: EditorData, inputs: EditorInputs, rollout, cap: int):
    from casmi.specworld.editor import score_proposals

    frontier = inputs.frontier
    if frontier is None:
        raise ValueError("editor fit needs the shared DB bag for ComplexJudge")
    valid = frontier.batch.cand_valid.cpu().tolist()
    incumbent = []
    for keys, row_valid in zip(frontier.keys, valid, strict=True):
        row = [key for key, active in zip(keys, row_valid, strict=True) if active]
        if len(set(row)) != len(row) or any(len(key) != 14 for key in row):
            raise ValueError("joint DB contains duplicate or invalid keys")
        incumbent.append(set(row))
    offer = rollout.proposals(cap, incumbent)
    result = score_proposals(
        inputs.spec, offer, [query.formulas for query in queries], frontier.batch, frontier.state, frontier.chemistry,
        mol_trunk=data.mol_trunk, physics=data.frag_physics, judge=data.judge,
    )
    result.batch.validate()
    b, k = result.batch.cand_valid.shape
    result.judge.validate(b, k, result.judge.diff_indices.shape[1])
    db_width = frontier.batch.cand_valid.shape[1]
    if not torch.equal(result.batch.cand_valid[:, db_width:], offer.valid):
        raise ValueError("joint judge discarded an issued generated candidate")
    if torch.any(result.batch.source_feat[:, db_width:] != 0):
        raise ValueError("generated candidates carried a DB prior")
    keys, indices = [], []
    for i, db_keys in enumerate(frontier.keys):
        generated = proposal_keys(rollout, offer, i)
        keys.append((*db_keys, *generated, *(("",) * (cap - len(generated)))))
        positions = {key: db_width + j for j, key in enumerate(generated)}
        indices.append([positions.get(key, -1) for key in rollout.keys[i]])
    mapping = torch.tensor(indices, dtype=torch.long, device=rollout.log_probs.device)
    return JointVerification(result.batch, result.judge, tuple(keys)), mapping


def rescore_rollout(editor, inputs: EditorInputs, targets: torch.Tensor, rollout):
    """Re-score fixed behavior action IDs under the updated editor."""
    logits = editor.action_logits(
        inputs.spec, inputs.seed, inputs.physics, targets, actions=inputs.actions,
        seed_analog_index=inputs.seed_analog_index, analog_atom_index=inputs.analog_atom_index,
    )
    log_probs = logits.masked_fill(~rollout.valid.any(-1, keepdim=True), 0).log_softmax(-1)
    return log_probs.gather(1, rollout.indices.clamp_min(0)).masked_fill(~rollout.valid, 0)


def train(args, plan, scope):
    from casmi.specworld.editor import SpecWorldEditor
    from casmi.specworld.editor_reward import asymmetric_rewards, editor_policy_credit, ripo_surrogate

    fit, v4 = open_fit(plan)
    if len(fit) < args.batch_size:
        raise ValueError("signed fit contains fewer rows than one minibatch")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    order = np.random.default_rng(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    upstream = {name: plan.inputs[name] for name in UPSTREAM}
    backend = importlib.import_module(plan.provider).open_editor_data(upstream, plan.config, device)
    for module in (backend.mol_trunk, backend.frag_physics, backend.judge):
        module.eval().requires_grad_(False)
    editor = SpecWorldEditor(plan.config).to(device)
    optimizer = torch.optim.AdamW(editor.parameters(), lr=args.lr, fused=True)
    start = time.monotonic()
    losses = []
    step = 0
    for _ in range(args.epochs):
        permutation = order.permutation(len(fit))
        for offset in range(0, len(fit), args.batch_size):
            indices = permutation[offset:offset + args.batch_size]
            queries, truth = zip(*(fit[i] for i in indices), strict=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                inputs, rollout = sample(editor, backend, queries, args.draws, generator)
                checked, draw_to_bag = verify_rollout(queries, backend, inputs, rollout, plan.config.top_k_gen)
            reward = asymmetric_rewards(rollout.keys, rollout.valid, rollout.valid, truth)
            credit = editor_policy_credit(
                reward, active=rollout.valid, judge=checked.output, draw_to_bag=draw_to_bag, draw_keys=rollout.keys,
                bag_keys=checked.keys, candidate_valid=checked.batch.cand_valid, judge_weight=args.judge_weight,
            )
            targets = target_tensor(queries, rollout.log_probs.device)
            behavior_log_probs = rollout.log_probs.detach()
            for policy_pass in range(args.policy_passes):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    log_probs = rollout.log_probs if policy_pass == 0 else rescore_rollout(editor, inputs, targets, rollout)
                    surrogate = ripo_surrogate(log_probs, behavior_log_probs, credit, args.ripo_delta)
                    loss = -surrogate.sum(dim=-1).mean()
                torch._assert_async(torch.isfinite(loss), "nonfinite editor policy loss")
                loss.backward()
                optimizer.step()
                losses.append(loss.detach())
            step += 1
            if step % 50 == 0 or step == args.steps:
                print(json.dumps({"step": step, "loss": float(torch.stack(losses).mean())}), flush=True)
                losses.clear()
            if step >= args.steps:
                break
        if step >= args.steps:
            break
    args.out.mkdir(parents=True, exist_ok=False)
    record = receipt.receipt(plan.inputs, {"format": FORMAT, "config": asdict(plan.config), "steps": step,
                                            "fit_roles": v4, "draws": args.draws, "lr": args.lr,
                                            "judge_weight": args.judge_weight, "seed": args.seed,
                                            "objective": "maxrl-ripo", "maxrl_order": args.draws - 1,
                                            "ripo_delta": args.ripo_delta, "policy_passes": args.policy_passes})
    checkpoint = args.out / "editor.pt"
    save_atomic(to_cpu({"format": FORMAT, "model": editor.state_dict(), "run": record}), checkpoint)
    receipt.write(args.out / "fit.json", record | {
        "checkpoint": receipt.file_digest(checkpoint), "wall_s": time.monotonic() - start,
        "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30, "usage": scope.report(),
    })


def read_panel(editor, backend, name, cfg, batch_size, generator, rng):
    queries, prefix, labels, inputs = blind_panel(name)
    raw = [[""] * max(PREFIXES) for _ in queries]
    issued = [[] for _ in queries]
    menu_keys = [set() for _ in queries]
    active = [i for i, query in enumerate(queries) if query.formulas and query.scans]
    for offset in range(0, len(active), batch_size):
        slots = active[offset:offset + batch_size]
        group = [queries[i] for i in slots]
        encoded, rollout = sample(editor, backend, group, max(PREFIXES), generator)
        proposals = rollout.proposals(cfg.top_k_gen)
        for local, (i, row, valid) in enumerate(zip(slots, rollout.keys, rollout.valid.cpu().tolist(), strict=True)):
            raw[i] = [key if use else "" for key, use in zip(row, valid, strict=True)]
            issued[i] = proposal_keys(rollout, proposals, local)
            menu_keys[i] = {action.key for action in encoded.actions.rows[local]}
    truth = blind_truth(name, labels, prefix["qid"])
    raw_keys = np.asarray(raw, dtype="U14")
    result = {
        f"recall_{k}": paired_difference(prefix[f"recall_{k}"].to_numpy(), (raw_keys[:, :k] == truth[:, None]).any(-1), rng)
        for k in PREFIXES
    }
    result["menu_ceiling"] = float(np.mean([key in menu for key, menu in zip(truth, menu_keys, strict=True)]))
    result["pre_novelty_issued_recall"] = float(np.mean([key in offered for key, offered in zip(truth, issued, strict=True)]))
    result["pre_novelty_mean_unique_issued"] = float(np.mean([len(keys) for keys in issued]))
    return {"n": len(queries), **result}, inputs | {"labels": labels}


def evaluate(args, plan, scope):
    from casmi.specworld.editor import SpecWorldEditor

    path = unsealed(args.checkpoint)
    fit_receipt = json.loads(unsealed(path.with_name("fit.json")).read_text())
    if fit_receipt["checkpoint"] != receipt.file_digest(path):
        raise ValueError("editor checkpoint changed after its signed fit")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint["run"]
    expected = {k: receipt.file_digest(p) for k, p in plan.inputs.items()}
    if (checkpoint["format"] != FORMAT or settings["inputs"] != expected
            or settings["config"]["config"] != asdict(plan.config)):
        raise ValueError("editor checkpoint and evaluation plan use different upstream inputs")
    device = torch.device("cuda")
    upstream = {name: plan.inputs[name] for name in UPSTREAM}
    backend = importlib.import_module(plan.provider).open_editor_data(upstream, plan.config, device)
    editor = SpecWorldEditor(plan.config).to(device).eval()
    editor.load_state_dict(checkpoint["model"])
    rng = np.random.default_rng(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    result, bindings = {}, {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for panel in PANELS:
            result[panel], bindings[panel] = read_panel(editor, backend, panel, plan.config, args.batch_size, generator, rng)
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = {f"{panel}_{key}": path for panel, files in bindings.items() for key, path in files.items()}
    record = receipt.receipt(plan.inputs | inputs | {"checkpoint": path}, {
        "format": FORMAT, "raw_draws": PREFIXES, "issued_cap": plan.config.top_k_gen,
        "physical_scan_cap": SCAN_CAP, "seed": args.seed,
    })
    receipt.write(args.out / "report.json", record | {"metrics": result, "usage": scope.report()})
    print(json.dumps(result, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("check", "train", "eval"):
        parser_mode = sub.add_parser(mode)
        parser_mode.add_argument("--plan", type=Path, required=True)
        if mode != "check":
            parser_mode.add_argument("--out", type=Path, required=True)
            parser_mode.add_argument("--batch-size", type=int, default=4)
            parser_mode.add_argument("--seed", type=int, default=2603)
    fit = sub.choices["train"]
    fit.add_argument("--steps", type=int, default=1000)
    fit.add_argument("--epochs", type=int, default=1)
    fit.add_argument("--draws", type=int, default=16)
    fit.add_argument("--lr", type=float, default=2.5e-4)
    fit.add_argument("--policy-passes", type=int, default=2, help="optimizer passes per fixed rollout group")
    fit.add_argument("--ripo-delta", type=float, default=.05, help="RIPO Eq. 11 clipping parameter")
    fit.add_argument("--judge-weight", type=float, default=.05)
    sub.choices["eval"].add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args(argv)
    plan = load_plan(args.plan)
    if args.mode == "check":
        episodes, v4 = open_fit(plan)
        print(json.dumps({"fit_rows": len(episodes), "v4": v4, "panels": {
            name: len(blind_panel(name)[0]) for name in PANELS
        }}), flush=True)
        return
    args.out = unsealed(args.out)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.mode == "train":
        if min(args.steps, args.epochs) < 1 or not 0 < args.lr < float("inf") or not 0 < args.judge_weight <= 1:
            parser.error("steps, epochs, learning rate and judge weight must be positive")
        if args.draws < 2:
            parser.error("centered MaxRL needs at least two independent draws per query")
        if args.policy_passes < 2 or not 0 < args.ripo_delta < float("inf"):
            parser.error("RIPO requires at least two policy passes and a finite positive clipping parameter")
    if "MLQ_JOB_ID" not in os.environ:
        parser.error("training and evaluation require an admitted mlq GPU job")
    use_expandable_segments()
    with usage.Scope() as scope:
        if args.mode == "train":
            train(args, plan, scope)
        else:
            evaluate(args, plan, scope)


if __name__ == "__main__":
    main()
