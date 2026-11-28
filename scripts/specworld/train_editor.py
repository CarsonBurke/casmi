"""Fit and read the supervised single-pass generator against a signed V4 provider.

The JSON plan binds the provider, measured fit ledger, and compatible shared
modules. Acquisitions and blind menus reach the provider; held truth keys enter
only after each panel's blind draws are complete.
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

FORMAT = "casmi-specworld-generator-v1"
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
UPSTREAM = ("trunk", "physics", "judge", "joint")


@dataclass(frozen=True)
class EditorQuery:
    qid: int
    panel: str
    scans: tuple[int, ...]
    formulas: tuple[str, ...]
    seed_owners: tuple[int, ...] = ()
    seed_scans: tuple[tuple[int, ...], ...] = ()
    owner: int | None = None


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
    roles = set(plan["upstream"])
    if plan["format"] != PLAN_FORMAT or roles not in ({"trunk", "physics", "judge"}, {"joint"}):
        raise ValueError("editor plan must bind either a joint checkpoint or the shared trunk, physics and judge")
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
        **{f"data:{name}": bind(entry) for name, entry in plan.get("data", {}).items()},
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
        (EditorQuery(q, "fit", tuple(scans), (formula,), tuple(seeds), tuple(map(tuple, seed_scans)), owner), key)
        for q, owner, scans, formula, seeds, seed_scans, key in query.select(
            "qid", "owner", "scans", "formula", "seed_owners", "seed_scans", "key",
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


def encode_inputs(data: EditorData, queries: Sequence[EditorQuery]) -> EditorInputs:
    with torch.no_grad():
        inputs = data.encode(queries)
    if tuple(query.qid for query in queries) != inputs.qids:
        raise ValueError("editor provider changed query identities or order")
    return inputs


def open_backend(plan: Plan, device: torch.device) -> EditorData:
    upstream = {name: plan.inputs[name] for name in UPSTREAM if name in plan.inputs}
    data = {name.removeprefix("data:"): source for name, source in plan.inputs.items() if name.startswith("data:")}
    options = {"data": data} if data else {}
    backend = importlib.import_module(plan.provider).open_editor_data(upstream, plan.config, device, **options)
    for name in ("mol_trunk", "spec_trunk", "frag_physics", "judge"):
        module = getattr(backend, name, None)
        if module is not None:
            module.eval().requires_grad_(False)
    return backend


def load_trained_generator(path: Path, plan: Plan, device: torch.device):
    from casmi.specworld.editor import SpecWorldGenerator

    path = unsealed(path)
    fit_receipt = json.loads(unsealed(path.with_name("fit.json")).read_text())
    if fit_receipt["checkpoint"] != receipt.file_digest(path):
        raise ValueError("generator checkpoint changed after its signed fit")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint["run"]
    expected = {name: receipt.file_digest(source) for name, source in plan.inputs.items()}
    if (checkpoint["format"] != FORMAT or settings["inputs"] != expected
            or settings["config"]["config"] != asdict(plan.config)):
        raise ValueError("generator checkpoint and evaluation plan use different upstream inputs")
    editor = SpecWorldGenerator(plan.config).to(device).eval()
    editor.load_state_dict(checkpoint["model"])
    return editor


def supervised_batch(editor, backend: EditorData, queries: Sequence[EditorQuery], truth: Sequence[str]):
    from casmi.specworld.editor import supervised_edit_loss

    inputs = encode_inputs(backend, queries)
    targets = target_tensor(queries, inputs.seed.h_atom.device)
    logits = editor.action_logits(
        inputs.spec, inputs.seed, inputs.physics, targets, actions=inputs.actions,
        seed_analog_index=inputs.seed_analog_index, analog_atom_index=inputs.analog_atom_index,
    )
    return supervised_edit_loss(logits, inputs.actions, truth)


def reachable_fit(backend: EditorData, episodes: list[tuple[EditorQuery, str]]):
    """Use signed menu reachability when a provider can verify it without encoding."""
    support = getattr(backend, "supervised_support", None)
    if support is None:
        return episodes, None
    reachable = np.asarray(support(episodes))
    if reachable.shape != (len(episodes),) or reachable.dtype != np.bool_:
        raise ValueError("generator support must be a boolean for every signed fit episode")
    selected = [episode for episode, use in zip(episodes, reachable, strict=True) if use]
    if not selected:
        raise ValueError("no signed fit targets were reachable in the prepared action menus")
    return selected, len(selected)


def train(args, plan: Plan, scope):
    from casmi.specworld.editor import SpecWorldGenerator

    fit, v4 = open_fit(plan)
    if len(fit) < args.batch_size:
        raise ValueError("signed fit contains fewer rows than one minibatch")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    order = np.random.default_rng(args.seed)
    backend = open_backend(plan, device)
    n_signed = len(fit)
    fit, n_reachable = reachable_fit(backend, fit)
    print(json.dumps({"fit_queries_signed": n_signed, "fit_queries_menu_reachable": n_reachable,
                      "fit_queries_eligible": len(fit)}), flush=True)
    editor = SpecWorldGenerator(plan.config).to(device)
    optimizer = torch.optim.AdamW(editor.parameters(), lr=args.lr, fused=True)
    start = time.monotonic()
    steps = updates = total = covered = 0
    losses: list[torch.Tensor] = []
    for _ in range(args.epochs):
        permutation = order.permutation(len(fit))
        for offset in range(0, len(fit), args.batch_size):
            indices = permutation[offset:offset + args.batch_size]
            queries, truths = zip(*(fit[i] for i in indices), strict=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, supported = supervised_batch(editor, backend, queries, truths)
            torch._assert_async(torch.isfinite(loss), "nonfinite exact-key supervision loss")
            n_supported = int(supported.sum())
            if n_reachable is not None and n_supported != len(queries):
                raise ValueError("prepared menu reachability disagrees with the legal action mask")
            if n_supported:
                loss.backward()
                optimizer.step()
                updates += 1
                losses.append(loss.detach())
            covered += n_supported
            total += len(queries)
            steps += 1
            if steps == 1 or steps % 50 == 0 or steps == args.steps:
                print(json.dumps({"step": steps, "optimizer_updates": updates, "covered": covered, "seen": total,
                                  "loss": float(torch.stack(losses).mean()) if losses else None}), flush=True)
                losses.clear()
            if steps >= args.steps:
                break
        if steps >= args.steps:
            break
    if not covered:
        raise ValueError("no signed fit targets were reachable in the action menus")

    settings = {"format": FORMAT, "config": asdict(plan.config), "steps": steps, "optimizer_updates": updates,
                "fit_roles": v4, "fit_queries_signed": n_signed, "fit_queries_menu_reachable": n_reachable,
                "fit_queries_eligible": len(fit), "fit_queries_seen": total, "fit_queries_covered": covered,
                "lr": args.lr, "seed": args.seed, "objective": "marginal_exact_key_nll"}
    measurement = {"wall_s": time.monotonic() - start, "peak_vram_gib": torch.cuda.max_memory_reserved() / 2**30,
                   "usage": scope.report()}
    record = receipt.receipt(plan.inputs, settings)
    if args.mode == "profile":
        args.out.mkdir(parents=True, exist_ok=False)
        receipt.write(args.out / "profile.json", record | measurement)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    checkpoint = args.out / "editor.pt"
    save_atomic(to_cpu({"format": FORMAT, "model": editor.state_dict(), "run": record}), checkpoint)
    receipt.write(args.out / "fit.json", record | measurement | {"checkpoint": receipt.file_digest(checkpoint)})


def held_draws(editor, backend, queries, generator):
    encoded = encode_inputs(backend, queries)
    logits = editor.action_logits(
        encoded.spec, encoded.seed, encoded.physics, target_tensor(queries, encoded.seed.h_atom.device),
        actions=encoded.actions, seed_analog_index=encoded.seed_analog_index,
        analog_atom_index=encoded.analog_atom_index,
    )
    draws = editor.sample_from_logits(logits, encoded.actions, max(PREFIXES), generator=generator)
    offers = editor.propose_from_logits(logits, encoded.actions, generator=generator)
    finite = logits.isfinite().cpu().tolist()
    keys = [{a.smiles: a.key for a, allowed in zip(row, mask[:len(row)], strict=True) if allowed}
            for row, mask in zip(encoded.actions.rows, finite, strict=True)]
    picked = [[known[smi] for smi, active in zip(row, valid, strict=True) if active]
              for known, row, valid in zip(keys, offers.smiles, offers.valid.cpu().tolist(), strict=True)]
    return draws, picked, [set(row.values()) for row in keys]


def read_panel(editor, backend, name, batch_size, generator, rng):
    queries, prefix, labels, inputs = blind_panel(name)
    raw = [[""] * max(PREFIXES) for _ in queries]
    issued = [[] for _ in queries]
    menu_keys = [set() for _ in queries]
    active = [i for i, query in enumerate(queries) if query.formulas and query.scans]
    started = time.monotonic()
    for offset in range(0, len(active), batch_size):
        slots = active[offset:offset + batch_size]
        group = [queries[i] for i in slots]
        rollout, proposals, support = held_draws(editor, backend, group, generator)
        for i, row, valid, proposed, menu in zip(
            slots, rollout.keys, rollout.valid.cpu().tolist(), proposals, support, strict=True,
        ):
            raw[i] = [key if use else "" for key, use in zip(row, valid, strict=True)]
            issued[i] = proposed
            menu_keys[i] = menu
    inference_ms = 1e3 * (time.monotonic() - started) / len(queries)
    truth = blind_truth(name, labels, prefix["qid"])
    raw_keys = np.asarray(raw, dtype="U14")
    result = {
        f"recall_{k}": paired_difference(prefix[f"recall_{k}"].to_numpy(), (raw_keys[:, :k] == truth[:, None]).any(-1), rng)
        for k in PREFIXES
    }
    result["menu_ceiling"] = float(np.mean([key in menu for key, menu in zip(truth, menu_keys, strict=True)]))
    result["pre_novelty_issued_recall"] = float(np.mean([key in offered for key, offered in zip(truth, issued, strict=True)]))
    result["pre_novelty_mean_unique_issued"] = float(np.mean([len(keys) for keys in issued]))
    result["filled_raw_draw_rate"] = float((raw_keys != "").mean())
    result["inference_ms_per_query"] = inference_ms
    return {"n": len(queries), **result}, inputs | {"labels": labels}


def evaluate(args, plan: Plan, scope):
    path = unsealed(args.checkpoint)
    device = torch.device("cuda")
    editor = load_trained_generator(path, plan, device)
    backend = open_backend(plan, device)
    rng = np.random.default_rng(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    result, bindings = {}, {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for panel in PANELS:
            result[panel], bindings[panel] = read_panel(editor, backend, panel, args.batch_size, generator, rng)
            print(json.dumps({panel: result[panel]}), flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = {f"{panel}_{key}": path for panel, files in bindings.items() for key, path in files.items()}
    record = receipt.receipt(plan.inputs | inputs | {"checkpoint": path}, {
        "format": FORMAT, "raw_draws": PREFIXES, "issued_cap": plan.config.top_k_gen,
        "physical_scan_cap": SCAN_CAP, "seed": args.seed,
    })
    receipt.write(args.out / "report.json", record | {"metrics": result, "usage": scope.report()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("check", "profile", "train", "eval"):
        parser_mode = sub.add_parser(mode)
        parser_mode.add_argument("--plan", type=Path, required=True)
        if mode != "check":
            parser_mode.add_argument("--out", type=Path, required=True)
            parser_mode.add_argument("--batch-size", type=int, default=4)
            parser_mode.add_argument("--seed", type=int, default=2603)
        if mode in ("profile", "train"):
            parser_mode.add_argument("--steps", type=int, default=32 if mode == "profile" else 1000)
            parser_mode.add_argument("--epochs", type=int, default=1)
            parser_mode.add_argument("--lr", type=float, default=2.5e-4)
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
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.mode in ("profile", "train") and (min(args.steps, args.epochs) < 1 or not 0 < args.lr < float("inf")):
        parser.error("steps, epochs and learning rate must be finite and positive")
    if "MLQ_JOB_ID" not in os.environ:
        parser.error("training and evaluation require an admitted mlq GPU job")
    use_expandable_segments()
    with usage.Scope() as scope:
        if args.mode in ("profile", "train"):
            train(args, plan, scope)
        else:
            evaluate(args, plan, scope)


if __name__ == "__main__":
    main()
