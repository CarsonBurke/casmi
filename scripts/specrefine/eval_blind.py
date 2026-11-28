"""Run the fixed-draw writer comparison on W1, NP500 and the separate z_np panel."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import receipt  # noqa: E402
from casmi.aligned.analog_store import AnalogStore  # noqa: E402
from casmi.aligned.pack import FormulaIndex, WriterPack  # noqa: E402
from casmi.aligned.score import _cuda, write_candidates  # noqa: E402
from casmi.aligned.specrefine.admission import ANALOG, CHECKPOINT, GUARD, PACK, WRITER  # noqa: E402
from casmi.aligned.specrefine.eval import (  # noqa: E402
    paired_difference,
    prefix_metrics,
    resolve_draws,
    round_robin,
)
from casmi.chem import ELEMENTS  # noqa: E402
from casmi.compile_cache import pool_size  # noqa: E402
from casmi.inverse.annotate import formula_counts  # noqa: E402
from casmi.metric import grouped_rr  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from scripts.aligned import w1_c3_rescue as w1  # noqa: E402
from scripts.aligned import z_np_c3_writer as z_np  # noqa: E402
from scripts.aligned.eval_formula_head import eval_panel  # noqa: E402
from scripts.aligned.stage1_guided_decode import (  # noqa: E402
    NP500_SPECTRA,
    _external_acquired,
    _load_analog_list,
    decode_panel,
)

ROUTING = WRITER / "eval/analog_v5_24k/formula_head/w1_misses_formula_routing.parquet"
W1_BAGS = w1.DEFAULT_FR_W1.with_name("frontier_w1_bags.parquet")
FORMULAS = z_np.FORMULA / "formulas.parquet"
W1_WIDTH = 6
NP_QUOTAS = ((17, 2), (11, 3), (11, 3))
W1_ARMS = ("sft", "grpo")


def signed_panel(name, labels=False):
    path = GUARD / ("truths.parquet" if labels else "queries.parquet")
    manifest = json.loads((GUARD / "panels.json").read_text())
    z_np.require(path, manifest["outputs"][path.name])
    rows = pl.scan_parquet(path).filter(panel="np500" if name == "np500" else "clean_z", pool=name)
    cols = ("qid", "mkey", "smiles") if labels else ("qid", "spectra")
    out = rows.select(*cols).sort("qid").collect()
    if out.height != (500 if name == "np500" else 204) or out["qid"].n_unique() != out.height:
        raise ValueError(f"the signed {name} roster changed")
    return out


def w1_args(args, arm, *, scorer=False):
    return SimpleNamespace(
        run=CHECKPOINT.parent if scorer else args.control if arm == "sft" else args.treatment,
        pack=PACK, analog_store=ANALOG, teacher_ckpt=w1.DEFAULT_TEACHER_CKPT, eb_w1=w1.DEFAULT_EB_W1,
        fr_w1=w1.DEFAULT_FR_W1, formula_routing=ROUTING, routing_mode="k128_plus_fh_slot3",
        out=args.out / "w1" / arm, draws_per_slice=W1_WIDTH, q_batch=args.q_batch, n_ctrl=250,
        workers=pool_size(args.workers), blind_only=True, selftest=False,
    )


def draw_w1(args):
    for arm in args.arms:
        cfg = w1_args(args, arm)
        stamp = {
            "checkpoint": cfg.run / "best.pt", "router": ROUTING, "roster": cfg.eb_w1, "k128": cfg.fr_w1,
            "pack": PACK / "fit_guard.json", "analogs": ANALOG / "eval_analogs/eval.parquet",
            "teacher": cfg.teacher_ckpt, "implementation": Path(w1.__file__),
        }
        receipt.require(cfg.out / "blind.json", receipt.receipt(stamp, {"draws_per_slice": W1_WIDTH, "blind": True}))
        w1.stage_decode(cfg)


def np_menu(name, pack, roster, source, scans, bank, neighbors, path):
    if name == "z_np":
        meta = json.loads((z_np.FORMULA / "portfolio.json").read_text())
        z_np.require(FORMULAS, meta["outputs"]["formulas.parquet"])
        menu = pl.read_parquet(FORMULAS).filter(
            (pl.col("menu") == "fitted") & (pl.col("formula_rank") <= 3),
        ).select("qid", "formula_rank", "formula").join(roster.select("qid"), on="qid", how="semi")
    else:
        with torch.inference_mode():
            route, _, device = _cuda(CHECKPOINT.parent)
            _, _, top, _ = eval_panel(
                route, pack, source, FormulaIndex(PACK), SpectrumStore(NP500_SPECTRA).adducts.names,
                roster["qid"].to_numpy(), np.zeros((len(roster), len(ELEMENTS)), dtype=np.int16),
                scans, [name] * len(roster), bank, neighbors, return_top_k=3, device=device,
            )
        menu = pl.DataFrame(
            [(qid, rank, formula) for qid, choices in zip(roster["qid"], top, strict=True)
             for rank, (formula, _) in enumerate(choices, 1)],
            schema=["qid", "formula_rank", "formula"], orient="row",
        )
    menus = menu.sort("formula_rank").group_by("qid").agg("formula").sort("qid")
    menus.write_parquet(path)
    return menus


def draw_np(args, name):
    roster = signed_panel(name)
    pack = WriterPack(PACK)
    bank = AnalogStore(ANALOG)
    if name == "np500":
        ids = [np.asarray(rows, dtype=np.int64)[:9] for rows in roster["spectra"]]
        source, scans = _external_acquired(SpectrumStore(NP500_SPECTRA), ids, pack.vocab, peaks=182)
        neighbors = _load_analog_list(ANALOG, "np500", "mixed", roster["qid"].to_numpy())
    else:
        source = pack
        active = roster.filter(pl.col("spectra").list.len() > 0)
        mapped, _, analogs = z_np.measured_inputs(pack, active)
        scans = [mapped.get(q, np.empty(0, dtype=np.int64))[:9] for q in roster["qid"]]
        neighbors = [analogs.get(q, (np.empty(0, dtype=np.int32), np.empty((0, 2), dtype=np.float32)))
                     for q in roster["qid"]]
    if not all(bank.clean_lib[ids[ids >= 0]].all() for ids, _ in neighbors):
        raise ValueError("blind recipe includes a neighbor outside the clean bank")
    root = args.out / name
    root.mkdir(parents=True, exist_ok=True)
    menu_path = root / "menu.parquet"
    menu_receipt = root / "menu.json"
    if menu_receipt.exists():
        z_np.require(menu_path, json.loads(menu_receipt.read_bytes())["menu"])
        menus = pl.read_parquet(menu_path)
    else:
        if "sft" not in args.arms:
            raise ValueError("the common formula menu must be frozen before drawing from GRPO")
        menus = np_menu(name, pack, roster, source, scans, bank, neighbors, menu_path)
        stamp = {
            "roster": GUARD / "queries.parquet",
            "router": CHECKPOINT if name == "np500" else FORMULAS,
            "pack": PACK / "fit_guard.json",
            "analogs": ANALOG / "eval_analogs" / f"{'np500' if name == 'np500' else 'clean_z'}.parquet",
        }
        receipt.write(menu_receipt, receipt.receipt(stamp, {"ranks": 3}) | {
            "menu": receipt.file_digest(menu_path),
        })
    if menus.join(roster.select("qid"), on="qid", how="anti").height:
        raise ValueError("frozen formula menu contains queries outside the signed roster")
    menus = roster.select("qid").join(menus, on="qid", how="left", validate="1:1", maintain_order="left")
    qids = menus["qid"].to_numpy()
    menu = [m if m is not None else [] for m in menus["formula"].to_list()]
    active = np.asarray([i for i, (m, rows) in enumerate(zip(menu, scans, strict=True)) if m and len(rows)])
    if not len(active):
        raise ValueError(f"no readable blind prompts for {name}")
    rows = [scans[i] for i in active]
    ctx = [neighbors[i] for i in active]
    quotas = [width * rounds for width, rounds in NP_QUOTAS]
    routes = np.arange(sum(quotas)) % len(quotas)
    if np.bincount(routes).tolist() != quotas:
        raise ValueError("invalid fixed-budget formula allocation")
    for arm in args.arms:
        run = args.control if arm == "sft" else args.treatment
        out = root / arm
        receipt.require(out / "blind.json", receipt.receipt({
            "checkpoint": run / "best.pt", "roster": GUARD / "queries.parquet",
            "menu": menu_path, "pack": PACK / "fit_guard.json",
            "analogs": ANALOG / "eval_analogs" / f"{'np500' if name == 'np500' else 'clean_z'}.parquet",
        }, {"quotas": quotas, "q_batch": args.q_batch, "grouped_cross": True}))
        model, _, _ = _cuda(run)
        workspace = {}
        all_ids = np.full((len(qids), len(routes), model.config.max_len), pack.vocab.pad, dtype=np.uint8)
        done = np.zeros((len(qids), len(routes)), dtype=bool)
        formulas = np.full((3, len(qids)), "", dtype="<U80")
        for rank, ((width, _), quota) in enumerate(zip(NP_QUOTAS, quotas, strict=True)):
            proposed = [m[min(rank, len(m) - 1)] if m else "" for m in menu]
            formulas[rank] = proposed
            tag = f"f{rank + 1}"
            with torch.inference_mode():
                decode_panel(
                    model, pack.vocab, source, pack, qids[active], formula_counts([proposed[i] for i in active]),
                    rows, [0.0], quota, width, args.q_batch, out, tag, workspace,
                    an_store=bank, an_list=ctx, seed=rank * 10007, grouped_cross=True,
                )
            with np.load(out / f"{tag}_w0p00.npz", allow_pickle=False) as part:
                slots = np.flatnonzero(routes == rank)
                all_ids[np.ix_(active, slots)] = part["ids"]
                done[np.ix_(active, slots)] = part["done"]
        for key, entry in workspace.items():
            if isinstance(key, tuple) and key[0] == "gws":
                entry.close()
        np.savez(out / "draws.npz", qids=qids, ids=all_ids, done=done, formulas=formulas, routes=routes)


def read_arm(args, name, arm):
    pack = WriterPack(PACK)
    out = args.out / name / arm
    is_w1 = name == "w1"
    file = out / ("w1_rescue_draws.npz" if is_w1 else "draws.npz")
    with np.load(file, allow_pickle=is_w1) as tape:
        ids, done, qids = tape["ids"], tape["done"], tape["qids"]
        width = int(tape["draws_per_slice"]) if is_w1 else None
        routes = None if is_w1 else tape["routes"]
        formulas = tape["slice_formula_strs" if is_w1 else "formulas"].astype(str)
        scores = tape["score_cond"] if is_w1 else None
    ids[~done] = pack.vocab.pad
    if is_w1:
        roster = pl.read_parquet(out / "w1_rescue_meta.parquet").join(
            pl.read_parquet(W1_BAGS, columns=["qid", "guarded", "any_candidate_identity_donor"]),
            on="qid", validate="1:1", maintain_order="left",
        ).with_columns(disjoint=pl.col("guarded") & ~pl.col("any_candidate_identity_donor"))
        if roster.group_by("cohort").len().sort("cohort")["len"].to_list() != [111, 531, 250]:
            raise ValueError("W1 roster does not match the 892 query protocol")
        if roster.filter((pl.col("cohort") == "parent_absent") & pl.col("disjoint")).height != 439:
            raise ValueError("W1 disjoint parent-miss roster changed")
        labels = roster.select("qid", pl.col("truth_key").str.slice(0, 14).alias("mkey"))
        plans = (("blind_top1", w1.TOP1_SLICES), ("blind_top3", w1.TOP3_SLICES))
        budgets = (16, 48)
    else:
        labels = signed_panel(name, labels=True)
        roster = labels.select("qid").with_columns(cohort=pl.lit(name), disjoint=pl.lit(True))
        plans = (("blind_top3", None),)
        budgets = (16, 48, 100)
    if labels["qid"].to_list() != qids.tolist() or labels["mkey"].null_count():
        raise ValueError("raw tape and truth ledger disagree")
    truth = labels["mkey"].to_numpy().astype(str)
    uid, table = resolve_draws(pack.vocab, ids, pool_size(args.workers))
    key_lookup = np.asarray([r[0] for r in table])
    mol_formula = formula_counts([r[2] for r in table])
    parsed = np.asarray([bool(r[2]) for r in table])
    prompt_formula = formula_counts(formulas.ravel().tolist()).reshape(*formulas.shape, -1)
    for menu, slots in plans:
        order = round_robin(slots, width, max(budgets)) if is_w1 else np.arange(max(budgets))
        unique = uid[:, order]
        keys = key_lookup[unique]
        expected = prompt_formula[order // width if is_w1 else routes].transpose(1, 0, 2)
        valid = ((mol_formula[unique] == expected).all(-1) & parsed[unique] & done[:, order])
        metrics = prefix_metrics(keys, valid, truth, budgets)
        roster.select("qid", "cohort", "disjoint").with_columns(
            [pl.Series(k, v) for k, v in metrics.items()],
        ).write_parquet(out / f"{menu}_prefix.parquet")
        if is_w1:
            for budget in budgets:
                proposals = []
                for q, ids_q, ok, sc in zip(qids, unique[:, :budget], (valid & (keys != ""))[:, :budget],
                                            scores[:, order[:budget]], strict=True):
                    best = {}
                    for uid_i, lp in zip(ids_q[ok], sc[ok], strict=True):
                        key, smi, formula = table[uid_i]
                        if key not in best or lp > best[key][0]:
                            best[key] = (float(lp), smi, formula)
                    head = sorted(best.items(), key=lambda row: (-row[1][0], row[0]))[:16]
                    proposals.extend((q, key, smi, formula, lp) for key, (lp, smi, formula) in head)
                path = out / str(budget)
                path.mkdir(exist_ok=True)
                roster.write_parquet(path / "w1_rescue_meta.parquet")
                frame = pl.DataFrame(proposals, schema=["qid", "ik14", "smiles", "formula", "gen_score"], orient="row")
                frame.write_parquet(path / f"{menu}_top48.parquet")
                store = path / "rescore_cands" / menu
                build = write_candidates(store, frame.drop("gen_score"), pack.vocab.tokens,
                                         random=0, workers=pool_size(args.workers), formulas=True, spelled=True)
                (store / "build.json").write_text(json.dumps(build) + "\n")


def w1_gated(args):
    """Score additions against the same SFT reference and K128 base for both generators."""
    frozen = WRITER / "eval/analog_v5_24k/panels/analog_mixed/w1_all_q.parquet"
    frontier = pl.read_parquet(w1.DEFAULT_FR_W1, columns=["qid", "ik14", "key"])
    ranked = frontier.join(
        pl.read_parquet(frozen, columns=["qid", "ik14", "q"]), on=["qid", "ik14"], how="left",
    ).with_columns(pl.col("key").str.slice(0, 14)).group_by("qid", "key").agg(pl.col("q").max())
    by_q = {int(q): dict(rows.select("key", "q").iter_rows()) for (q,), rows in ranked.group_by("qid")}
    base = pl.read_parquet(W1_BAGS).filter("guarded")
    disjoint = base.filter(~pl.col("any_candidate_identity_donor"))
    result = {}
    controls_pass = True
    for arm in ("sft", "grpo"):
        for budget in (16, 48):
            root = args.out / "w1" / arm / str(budget)
            roster = pl.read_parquet(root / "w1_rescue_meta.parquet")
            for menu in ("blind_top1", "blind_top3"):
                canon = pl.read_parquet(root / f"{menu}_canon.parquet").filter(pl.col("writer_canon").is_finite())
                generated = {int(q): dict(rows.select("ik14", "writer_canon").iter_rows())
                             for (q,), rows in canon.group_by("qid")}
                delta = []
                for q, key, p_absent in roster.select("qid", "truth_key", "p_absent").iter_rows():
                    original = {k: s for k, s in by_q.get(q, {}).items() if k and s is not None and np.isfinite(s)}
                    merged = original.copy()
                    if p_absent >= 0.45:
                        top = max(original.values(), default=-np.inf)
                        merged.update({k: s for k, s in generated.get(q, {}).items() if s > top})
                    delta.append(rr(merged, key[:14]) - rr(original, key[:14]))
                per_query = roster.select("qid", "cohort", "disjoint").with_columns(delta=pl.Series(delta))
                for scope, size in (("strict", len(base)), ("disjoint", len(disjoint))):
                    scoped = per_query if scope == "strict" else per_query.filter("disjoint")
                    ctr = scoped.filter(cohort="present_ctrl")
                    misses = scoped.filter(pl.col("cohort") != "present_ctrl")
                    gain = float(misses["delta"].sum()) / size
                    displacement = float(ctr["delta"].mean()) * (size - len(misses)) / size
                    tag = f"{menu}/{budget}/{scope}/{arm}"
                    harmed = ctr.filter(pl.col("delta") < -1e-9)
                    harm = float(harmed["delta"].sum()) / len(ctr)
                    result[tag] = {"gain": gain, "displacement": displacement, "net_mrr": gain + displacement,
                                   "present_harm": harm, "present_hurt": len(harmed), "present_n": len(ctr)}
                    if arm == "grpo":
                        sft = result[tag.removesuffix("grpo") + "sft"]
                        controls_pass &= harm >= sft["present_harm"] and len(harmed) <= sft["present_hurt"]
    return result, controls_pass


def rr(scores, truth):
    if truth not in scores:
        return 0.0
    return float(grouped_rr(np.array([0]), np.array([key == truth for key in scores]),
                            np.array(list(scores.values())))[0])


def fixed_portfolio_hits(args):
    """Resolve archived V4 and CoreDecorator hits in their 16-draw prefixes."""
    from scripts.aligned.eval_core_decorator import _worker_canon_queries

    out = args.out / "w1"
    roster = pl.read_parquet(out / "sft/w1_rescue_meta.parquet").filter(cohort="parent_absent")
    qids = roster["qid"].to_numpy()
    truth = [key[:14] for key in roster["truth_key"]]
    vocab = WriterPack(PACK).vocab
    core = WRITER / "eval/core_decorator_v2_2tier"
    with (np.load(core / "w1_pa_cores.npz", allow_pickle=True) as bank,
          np.load(core / "w1_pa_draws.npz", allow_pickle=False) as draws):
        if not np.array_equal(bank["qids"], qids):
            raise ValueError("CoreDecorator tape differs from the W1 parent-miss roster")
        pair = bank["pair_qi"]
        boundaries = np.searchsorted(pair, np.arange(len(qids) + 1))
        core_text, formula = bank["core_smis"], bank["formulas"]
        ids, done = draws["ids"], draws["done"]
        items = []
        for i, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
            schedule = [(core_text[p], ids[p, :2], done[p, :2]) for p in range(a, min(b, a + 8))]
            items.append((qids[i], formula[i], schedule))
        tasks = [(items[i:i + 8], vocab.tokens) for i in range(0, len(items), 8)]
        with ProcessPoolExecutor(pool_size(args.workers), mp.get_context("forkserver")) as pool:
            core_hits = {(int(row[0]), row[1]) for batch, _, _, _ in pool.map(_worker_canon_queries, tasks)
                         for row in batch}
    archive = WRITER / "w1_c3_rescue_v4_24k/w1_rescue_draws.npz"
    with np.load(archive, allow_pickle=False) as draws:
        j = np.searchsorted(draws["qids"], qids)
        if not np.array_equal(draws["qids"][j], qids):
            raise ValueError("V4 tape differs from the W1 parent-miss roster")
        order = round_robin(w1.TOP3_SLICES, int(draws["draws_per_slice"]), 16)
        ids, done = draws["ids"][np.ix_(j, order)], draws["done"][np.ix_(j, order)]
    ids[~done] = vocab.pad
    u, table = resolve_draws(vocab, ids, pool_size(args.workers))
    return pl.DataFrame({
        "qid": qids,
        "fixed_hit": [((q, k) in core_hits or any(table[i][0] == k for i in row))
                      for q, k, row in zip(qids, truth, u, strict=True)],
    })


def fixed_portfolio(args):
    """Compare SFT-to-GRPO substitution within 16+16+16 raw draws, on W1 parent misses."""
    out = args.out / "w1"
    incumbent = fixed_portfolio_hits(args)
    result = {}
    for arm in ("sft", "grpo"):
        hits = pl.read_parquet(out / arm / "blind_top3_prefix.parquet").join(incumbent, on="qid", validate="1:1")
        hits = hits.with_columns(hit=pl.col("recall_16") | pl.col("fixed_hit"))
        result[arm] = {scope: {"hits": int(part["hit"].sum()), "n": len(part)}
                       for scope, part in (("strict", hits), ("disjoint", hits.filter("disjoint")))}
    return result


def portfolio_read(args):
    root = args.out / "w1"
    core = WRITER / "eval/core_decorator_v2_2tier"
    paths = {
        **{arm: root / arm / "blind_top3_prefix.parquet" for arm in W1_ARMS},
        "roster": root / "sft/w1_rescue_meta.parquet",
        "v4": WRITER / "w1_c3_rescue_v4_24k/w1_rescue_draws.npz",
        "core": core / "w1_pa_cores.npz",
        "edits": core / "w1_pa_draws.npz",
    }
    inputs = {role: receipt.file_digest(path) for role, path in paths.items()}
    target = root / "portfolio_48_raw.json"
    if target.exists():
        saved = json.loads(target.read_bytes())
        if saved["inputs"] != inputs:
            raise ValueError("the fixed-budget portfolio inputs changed")
        return saved["report"]
    values = fixed_portfolio(args)
    receipt.write(target, {"inputs": inputs, "report": values})
    return values


def report(args):
    with (
        np.load(args.out / "w1/sft/w1_rescue_draws.npz", allow_pickle=True) as sft,
        np.load(args.out / "w1/grpo/w1_rescue_draws.npz", allow_pickle=True) as grpo,
    ):
        if any(not np.array_equal(sft[k], grpo[k]) for k in ("qids", "slice_formula_strs", "draws_per_slice")):
            raise ValueError("W1 control and treatment used different blind prompts or draw allocations")
    rng = np.random.default_rng(0)
    out = {}
    gate = []
    for name in ("w1", "np500", "z_np"):
        menus = ("blind_top1", "blind_top3") if name == "w1" else ("blind_top3",)
        for menu in menus:
            sft, grpo = [pl.read_parquet(args.out / name / arm / f"{menu}_prefix.parquet")
                         for arm in ("sft", "grpo")]
            ledger = sft.join(grpo, on=["qid", "cohort", "disjoint"], suffix="_grpo", validate="1:1")
            if ledger.height != sft.height or sft.height != grpo.height:
                raise ValueError("the paired rosters differ")
            for cohort in sft["cohort"].unique().sort():
                base = ledger.filter(cohort=cohort)
                for scope in (("strict", "disjoint") if name == "w1" else ("all",)):
                    cells = base.filter("disjoint") if scope == "disjoint" else base
                    metrics = {
                        k: paired_difference(cells[k].to_numpy(), cells[f"{k}_grpo"].to_numpy(), rng)
                        for k in sft.columns[3:]
                    }
                    out[f"{name}/{menu}/{cohort}/{scope}"] = {"n": len(cells), **metrics}
                    if (name, menu, cohort, scope) in (
                        ("w1", "blind_top3", "parent_absent", "disjoint"),
                        ("np500", "blind_top3", "np500", "all"),
                    ):
                        gate.extend(metrics[f"recall_{k}"]["paired_95_ci"][0] > 0 and metrics[f"unique_formula_{k}"]["delta"] > 0
                                    for k in (16, 48))
    if len(gate) != 4:
        raise ValueError("the promotion gate requires both raw budgets on W1 disjoint and NP500")
    out["recall_and_unique_gate"] = all(gate)
    if args.prefix_only:
        out["writer_gated_mrr"], out["present_displacement_gate"] = None, None
    else:
        out["writer_gated_mrr"], out["present_displacement_gate"] = w1_gated(args)
    out["portfolio_48_raw"] = portfolio_read(args)
    out["promote"] = out["recall_and_unique_gate"] and out["present_displacement_gate"] is True
    receipt.write(args.out / "paired_prefix.json", out)
    print(json.dumps(out, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("w1-draw", "np500-draw", "z_np-draw", "prep", "w1-rescore", "w1-portfolio", "report"))
    ap.add_argument("--treatment", type=Path, required=True)
    ap.add_argument("--control", type=Path, default=CHECKPOINT.parent)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", choices=W1_ARMS, nargs="+", default=W1_ARMS)
    ap.add_argument("--panels", choices=("w1", "np500", "z_np"), nargs="+", default=("w1", "np500", "z_np"))
    ap.add_argument("--q-batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prefix-only", action="store_true", help="report recall and portfolio, leaving displacement unset")
    args = ap.parse_args()
    if args.stage == "w1-draw":
        draw_w1(args)
    elif args.stage.endswith("-draw"):
        draw_np(args, args.stage.removesuffix("-draw"))
    elif args.stage == "prep":
        for name in args.panels:
            for arm in args.arms:
                read_arm(args, name, arm)
    elif args.stage == "w1-rescore":
        for arm in args.arms:
            for budget in (16, 48):
                cfg = w1_args(args, arm, scorer=True)
                cfg.out /= str(budget)
                w1.stage_rescore(cfg)
    elif args.stage == "w1-portfolio":
        print(json.dumps(portfolio_read(args), indent=2), flush=True)
    else:
        report(args)


if __name__ == "__main__":
    main()
