"""Score candidates with E2S's chain-rule likelihood ratio and its pairwise tournament.

    python -m casmi.e2s.score --ckpt runs/e2s/j0/best.pt --out data/tmp/e2s_20261109/j0/score

The table: the frozen A3 shortlist rows of truth-present formula groups (`casmi.studies.fgate_standalone.rows`),
or `--table`. A candidate is scored in the steps of its partition (`casmi.e2s.flow.partition`, the checkpoint's
`parts`; nested: the chain rule over its blocks, each predicted from the ones before it); the log-probabilities
of its own values at each step's scored entries are summed. The passes, each saved when it completes (a rerun
skips those done; by default all the checkpoint has the heads for):

  cond    with the query's spectra;
  uncond  the spectrum dropped: once per structure (a function of the structure and its steps alone), shared by
          its rows in every group;
  swap    with another query's spectra (`casmi.e2s.data.swap_donors`: formula-matched where one exists, else
          mass-matched): the shortcut control. A likelihood ratio that ranks as well under swapped spectra is not
          reading the spectrum.
  tour    the tournament: a query's `--top` rows by `e2s_lr`, every two of one formula against each other
          (`casmi.e2s.data.ContrastBatches`). For a pair (a, b), b coupled to a's atoms, the region of the atoms
          where they differ is hidden in a, and D[a, b] is the sum over the differing entries of log p(a's
          value) - log p(b's value), with the spectrum minus without. The rest of the two is the same, so the
          hidden copy of a is also that of b: D[b, a] = -D[a, b], and D is the two candidates' likelihood-ratio
          difference under an order that places their shared part first (the region's entries predicted in one
          step). Any coupling gives such a D; a worse one hides more.
  judge, judge_swap
          a checkpoint with the judge's heads (`E2SConfig.judge`): each candidate whole, once
          (`casmi.e2s.data.JudgeBatches`), with the query's spectra and with the swap pass's; the judge's logit.

Columns of `scores.parquet` (null: no graph, or more atoms than the checkpoint's largest bucket): `pll_cond`,
`pll_uncond`, `pll_swap` (nats, bond and node entries), their `_bond` parts, the ratios `e2s_lr` = pll_cond -
pll_uncond, `e2s_lr_bond`, `e2s_swap_lr` = pll_swap - pll_uncond, and from the tournament `e2s_tour` (a row's
mean D against the rows it met; null if it met none) and `e2s_tour_lr`, the ordering that combines the two:
`e2s_lr`, except that the rows of a formula that met each other exchange their `e2s_lr` values into `e2s_tour`
order (ties in `e2s_lr` order). So rows keep their chain-rule place against other formulas and below the top.
`--top-by e2s_judge` holds the tournament among the judge's top rows instead and reorders its logits
(`e2s_tour_judge`). The judge's passes give `e2s_judge` and `e2s_judge_swap`.

A query is read through its spectra that training would use (`casmi.e2s.data.training_spectra`), through all of
them if it has none (`score.json`: `queries_without_usable_spectra`), and through `select_spectra`'s pick if it
has more than a slot holds (`queries_over_slot_spectra`).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from casmi.cuda_graph import GraphedStep, StaticBatch, compile_static, use_expandable_segments
from casmi.e2s.data import (
    COND,
    ROLES,
    ROLES_BEFORE_JUDGE,
    ROOT,
    UNCOND,
    ContrastBatches,
    E2SShape,
    JudgeBatches,
    ScoreBatches,
    by_bucket,
    score_table,
    swap_donors,
    training_spectra,
)
from casmi.e2s.flow import FlowConfig, log_likelihood, n_entries
from casmi.e2s.graphs import Graphs, check_reading
from casmi.e2s.model import E2SConfig, E2SModel
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from casmi.training import Waited

PASSES = ("cond", "uncond", "swap", "tour", "judge", "judge_swap")
SUMS = ("ll_bond", "ll_node", "bonds", "nodes")
CONTRAST = ("d_cond", "d_uncond", "n_cond", "n_uncond")
JUDGED = ("judge", "copies")


def copy_sums(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Per copy, `SUMS`: the log-likelihood of its clean values at its masked pair and node entries, and how many
    of each it has; (C, 4) float64."""
    ll = log_likelihood(out["bond"], out["hs"], out["charge"], batch["pair_out"], batch["atom_out"])
    return torch.stack([ll[name].double() for name in ("bond", "node", "bonds", "nodes")], 1)


def judge_sums(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Per copy, `JUDGED`: the judge's logit, and one; (C, 2) float64."""
    judge = out["judge"].double()
    return torch.stack([judge, torch.ones_like(judge)], 1)


def model_inputs(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A batch without its alternative targets: the keys every batch has, so the compiled model sees one kind."""
    return {k: v for k, v in batch.items() if k not in ("pair_alt", "atom_alt")}


def contrast_sums(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Per copy of a pair (`casmi.e2s.data.ContrastBatches`), `CONTRAST`: the log-likelihood of its own values
    minus that of the alternative ones at its scored entries, and their number, each in the column of the copy's
    role; (C, 4) float64."""
    own = log_likelihood(out["bond"], out["hs"], out["charge"], batch["pair_out"], batch["atom_out"])
    alt = log_likelihood(out["bond"], out["hs"], out["charge"], batch["pair_alt"], batch["atom_alt"])
    d = (own["bond"] + own["node"] - alt["bond"] - alt["node"]).double()
    n = (own["bonds"] + own["nodes"]).double()
    cond = (batch["c_role"] != UNCOND).double()
    return torch.stack([d * cond, d * (1 - cond), n * cond, n * (1 - cond)], 1)


# What a model has that a checkpoint without the judge's heads or the self-conditioning input lacks.
NEW_WEIGHTS = ("candidate.atom_err.", "candidate.pair_err.", "candidate.judge.", "candidate.prev.")


def load_weights(model: E2SModel, weights: dict[str, torch.Tensor], roles: tuple[str, ...] | list[str] = ROLES,
                 new: tuple[str, ...] = ()) -> None:
    """Loads a checkpoint's `weights` (trained with copy roles `roles`: its config's, `ROLES_BEFORE_JUDGE` if it
    has none) into `model`. Role vectors go by name; a role the checkpoint lacks starts as its conditional one
    (the roles added since all see the spectrum). The model's weights under the prefixes `new` may be absent
    from the checkpoint and stay as initialised; anything else absent or unknown is an error."""
    weights, key = dict(weights), "candidate.role.weight"
    weights[key] = torch.stack([weights[key][roles.index(name if name in roles else "cond")] for name in ROLES])
    missing, unexpected = model.load_state_dict(weights, strict=False)
    stray = [k for k in missing if not k.startswith(new)] if new else missing
    if stray or unexpected:
        raise SystemExit(f"checkpoint weights do not fit the model: missing {stray}, unexpected {unexpected}")


def top_pairs(table: pl.DataFrame, score: np.ndarray, top: int) -> np.ndarray:
    """The tournament's pairs, (P, 2) rows of `table` (`qid`, `formula`; `score` per row, NaN: not scored): of
    each query's `top` rows by score, every two of one formula, the earlier row first."""
    t = table.select("qid", "formula").with_row_index("row").with_columns(score=pl.Series(score).fill_nan(None))
    t = t.drop_nulls("score").filter(pl.col("score").rank("ordinal", descending=True).over("qid") <= top)
    classes = t.group_by("qid", "formula", maintain_order=True).agg("row").filter(pl.col("row").list.len() > 1)
    pairs = [p for rows in classes["row"].to_list() for p in combinations(rows, 2)]
    return np.array(pairs, np.int64).reshape(-1, 2)


def tournament(pairs: np.ndarray, d: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """From `top_pairs` and their D (`d[p]` = D[pairs[p, 0], pairs[p, 1]]): per row, its mean D against the rows it
    met (NaN: none), and the combined ordering: `score`, the rows of a class (a query's formula among its top
    rows: they all met) exchanging their scores into mean-D order, ties in score order."""
    total, met = np.zeros(len(score)), np.zeros(len(score), np.int64)
    np.add.at(total, pairs[:, 0], d)
    np.add.at(total, pairs[:, 1], -d)
    np.add.at(met, pairs.ravel(), 1)
    tour = np.where(met > 0, total / np.maximum(met, 1), np.nan)
    # A class by its first row: every other row of it is paired with that one, as the later row.
    label = np.arange(len(score))
    np.minimum.at(label, pairs[:, 1], pairs[:, 0])
    rows = np.flatnonzero(met)
    combined = score.copy()
    combined[rows[np.lexsort((-score[rows], -tour[rows], label[rows]))]] = score[rows[np.lexsort((-score[rows], label[rows]))]]
    return tour, combined


def compiled(model: torch.nn.Module, variants: int, mode: str = "default"):
    """`compile_static(model)` with room for `variants` specialisations of its forward (one per batch shape and
    gradient mode). Past Dynamo's recompile limit a call would otherwise run uncompiled without a word; here
    that is an error."""
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, variants)
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    return compile_static(model, mode)


class SharedPool:
    """The graph memory pool of whichever of `steps` captured first, for the ones captured after it (None until
    one has): the graphs of a run's shapes never run concurrently, and none waits for a shape that may not occur."""

    def __init__(self):
        self.steps: list[GraphedStep] = []

    def __call__(self) -> tuple | None:
        return next((s.graph.pool() for s in self.steps if s.graph is not None), None)

    def captured(self) -> bool:
        return self() is not None


class ScoreStep(GraphedStep):
    """Adds each copy's `sums` (`copy_sums`, `contrast_sums`) to its row of `totals` (rows + 1, 4; float64, the
    last row takes the copies that score nothing), on the device: no host round trip per batch. `lit`: of every
    slot, the copies that read the spectrum, its first (`casmi.e2s.model.E2SModel.forward`: none of them, and
    the spectrum path is not run)."""

    def __init__(self, fwd, batch: StaticBatch, totals: torch.Tensor, lit: int, sums=copy_sums, warmup: int = 1,
                 **graph):
        super().__init__(batch, warmup, **graph)
        self.fwd, self.totals, self.lit, self.sums = fwd, totals, lit, sums

    def _body(self) -> None:
        v = self.batch.views
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.fwd(model_inputs(v), self.lit)
        row = torch.where(v["c_row"] < 0, len(self.totals) - 1, v["c_row"].long())
        self.totals.index_add_(0, row, self.sums(out, v) * v["c_weight"][:, None])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--table", type=Path, help="candidates (qid, ik14, smiles, formula); default: the frozen A3 rows")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--slots", type=int, default=8, help="query slots per batch at the smallest bucket")
    ap.add_argument("--candidates", type=int, default=16, help="candidates per slot")
    ap.add_argument("--passes", nargs="+", choices=PASSES, help="default: all the checkpoint has the heads for")
    ap.add_argument("--top", type=int, default=16, help="rows of a query the tournament is held among")
    ap.add_argument("--top-by", default="e2s_lr", choices=("e2s_lr", "e2s_judge"), help="the score they are the top of")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N queries of the table (smoke runs)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    start = time.monotonic()
    use_expandable_segments()
    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)

    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    check_reading(state.get("split_binding", {}).get("graph"), str(args.ckpt))  # trained on the graphs scored here
    cfg = state["config"]
    flow = FlowConfig(**cfg["flow"])
    model = E2SModel(E2SConfig(**cfg["model"])).to(device).eval()
    load_weights(model, state["model"], cfg.get("roles", ROLES_BEFORE_JUDGE))
    judged = [name for name in PASSES if name.startswith("judge")]
    if args.passes is None:
        args.passes = [name for name in PASSES if cfg["model"].get("judge") or name not in judged]
    elif not cfg["model"].get("judge") and set(args.passes) & set(judged):
        raise SystemExit(f"{args.ckpt} has no judge")
    small = min(s["atoms"] for s in cfg["shapes"])
    shapes = [E2SShape(max(1, args.slots * small**2 // s["atoms"] ** 2), args.candidates * flow.parts, s["atoms"],
                       s["spectra"], s["peaks"], s["cross"]) for s in sorted(cfg["shapes"], key=lambda s: s["atoms"])]
    assert shapes[0].copies % 2 == 0, "a tournament pair is two copies"

    if args.table is None:
        from casmi.studies.fgate_standalone import rows
        table = rows()
    else:
        table = pl.read_parquet(args.table)
    queries = read_queries(args.queries)
    if args.limit:
        table = table.filter(pl.col("qid").is_in(table["qid"].unique(maintain_order=True).head(args.limit).implode()))
    graphs = Graphs()
    table = score_table(table, graphs, shapes[-1].atoms, args.workers)
    n_atoms = table["n_atoms"].to_numpy()
    spectra = SpectrumStore()
    usable = training_spectra(spectra, SimpleNamespace(**cfg))
    present = queries.filter(pl.col("qid").is_in(table["qid"].unique().implode()))
    unusable = sum(not usable[ids].any() for ids in present["spectra"].to_list())
    donors = swap_donors(present, args.seed)
    # The structure each row's unconditional term is read from: the first row of its SMILES.
    first = table.select(pl.col("row").first().over("smiles"))["row"].to_numpy()

    totals = torch.zeros(table.height + 1, len(SUMS), device=device, dtype=torch.float64)
    # Per shape: the chain rule's copies with the spectrum and without it, the tournament's, the judge's.
    fwd = compiled(model, 4 * len(shapes))
    pool = SharedPool()
    static = [StaticBatch(shape, device) for shape in shapes]
    steps = {role: [ScoreStep(fwd, batch, totals, shape.copies if role == COND else 0, pool=pool)
                    for shape, batch in zip(shapes, static, strict=True)] for role in (COND, UNCOND)}
    pool.steps += steps[COND] + steps[UNCOND]
    # What each pass cost, kept with its result: a rerun skips the passes done.
    record = args.out / "perf.json"
    perf = json.loads(record.read_text()) if record.exists() else {}

    @torch.no_grad()
    def run(name: str, steps: list[ScoreStep], datasets, copies) -> np.ndarray:
        """Pass `name`: the totals of `steps` (one per shape) over `datasets(shape, part)` of each shape's part
        of the table. `copies`: of the totals, how many copies were run."""
        path = args.out / f"{name}.npy"
        if path.exists():
            return np.load(path)
        totals = steps[0].totals
        totals.zero_()
        t0, waited, batches = time.monotonic(), 0.0, 0
        for (shape, part), step in zip(by_bucket(table, shapes), steps, strict=True):
            ds = datasets(shape, part)
            assert ds.lit == step.lit, f"{name}: the copies that read the spectrum"
            loader = Waited(DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=False,
                                       **({"prefetch_factor": 2} if args.workers else {})))
            for i, item in enumerate(loader):
                step(item["buf"])
                if i % 200 == 0:
                    print(f"{name} {shape.atoms} atoms: batch {i}/{len(ds)}, {time.monotonic() - t0:.0f} s", flush=True)
            waited += loader.take()
            batches += len(ds)
        result = totals[:-1].cpu().numpy()
        seconds = time.monotonic() - t0
        perf[name] = {"batches": batches, "seconds": seconds, "loader_wait": waited / max(seconds, 1e-9),
                      "copies_per_s": copies(result) / max(seconds, 1e-9),
                      "gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
                      "captured": [s.graph is not None for s in steps]}
        print(name, json.dumps(perf[name]), flush=True)
        record.write_text(json.dumps(perf, indent=1) + "\n")
        tmp = args.out / f"tmp_{name}.npy"
        np.save(tmp, result)
        tmp.replace(path)
        return result

    def chain(name: str) -> np.ndarray:
        once = pl.col("row") == pl.Series(first)  # the unconditional pass: each structure's first row only

        role = UNCOND if name == "uncond" else COND

        def datasets(shape: E2SShape, part: pl.DataFrame) -> ScoreBatches:
            return ScoreBatches(part.filter(once) if name == "uncond" else part, queries, graphs, spectra, shape, flow,
                                role, donors if name == "swap" else None, args.seed, usable)

        return run(name, steps[role], datasets, lambda sums: float(sums[:, 2:].any(1).sum()) * flow.parts)

    done = {name: chain(name) for name in ("cond", "uncond", "swap") if name in args.passes}
    if "uncond" in done:
        done["uncond"] = done["uncond"][first]
    scored = n_atoms > 0
    for name, sums in done.items():
        # Every entry of a scored row scored in exactly one step; nothing scored on the others.
        entries = sums[:, 2] + sums[:, 3]
        assert (entries[scored] == n_entries(n_atoms[scored])).all() and not entries[~scored].any(), f"{name}: entries"
    columns = {}
    for name, sums in done.items():
        columns[f"pll_{name}"] = np.where(scored, sums[:, 0] + sums[:, 1], np.nan)
        columns[f"pll_{name}_bond"] = np.where(scored, sums[:, 0], np.nan)
    if "uncond" in done:
        for name, column in (("cond", "e2s_lr"), ("swap", "e2s_swap_lr")):
            if name in done:
                columns[column] = columns[f"pll_{name}"] - columns["pll_uncond"]
                columns[f"{column}_bond"] = columns[f"pll_{name}_bond"] - columns["pll_uncond_bond"]
    if set(args.passes) & set(judged):
        # A candidate is one copy: slots of as many candidates, in batches of the chain rule's size.
        j_totals = torch.zeros(table.height + 1, len(JUDGED), device=device, dtype=torch.float64)
        whole = {shape: replace(shape, queries=shape.queries * flow.parts, copies=args.candidates) for shape in shapes}
        j_steps = [ScoreStep(fwd, StaticBatch(whole[shape], device), j_totals, args.candidates, judge_sums, pool=pool)
                   for shape in shapes]
        pool.steps += j_steps
        for name in judged:
            if name in args.passes:
                sums = run(name, j_steps, lambda shape, part, name=name: JudgeBatches(
                    part, queries, graphs, spectra, whole[shape], flow, donors if name == "judge_swap" else None,
                    args.seed, usable), lambda sums: float(sums[:, 1].sum()))
                assert (sums[:, 1] == scored).all(), f"{name}: one copy per scored row"
                columns[f"e2s_{name}"] = np.where(scored, sums[:, 0], np.nan)
    duel = {}
    if "tour" in args.passes:
        if args.top_by not in columns:
            raise SystemExit(f"the tournament is held among the top rows by {args.top_by}: it needs that score's passes")
        # The pairs are a function of the passes before, which a rerun reads back as they were saved.
        pairs = top_pairs(table, columns[args.top_by], args.top)
        d_totals = torch.zeros(len(pairs) + 1, len(CONTRAST), device=device, dtype=torch.float64)
        duels = [ScoreStep(fwd, StaticBatch(replace(shape, alt=True), device), d_totals, shape.copies // 2,
                           contrast_sums, pool=pool) for shape in shapes]
        pool.steps += duels
        sums = run("tour", duels, lambda shape, part: ContrastBatches(
            part, pairs, queries, graphs, spectra, replace(shape, alt=True), flow, args.seed, usable),
            lambda sums: 2.0 * float((sums[:, 2] > 0).sum()))
        assert (sums[:, 2] == sums[:, 3]).all(), "tour: a pair's two copies score the same entries"
        columns["e2s_tour"], columns[args.top_by.replace("e2s_", "e2s_tour_")] = tournament(
            pairs, sums[:, 0] - sums[:, 1], columns[args.top_by])
        duel = {"top": args.top, "by": args.top_by, "pairs": len(pairs), "pairs_without_contrast": int((sums[:, 2] == 0).sum()),
                "rows_met": int(len(np.unique(pairs))), "entries_per_pair": float(sums[:, 2].mean()) if len(pairs) else 0.0}
    out = table.select("qid", "ik14", "smiles", "formula", "n_atoms").with_columns(
        pl.Series(name, values).fill_nan(None) for name, values in columns.items())
    out.write_parquet(args.out / "scores.parquet")
    # `best.pt` says which weights it holds (raw or EMA); a `last.pt` holds the raw ones.
    summary = {"ckpt": str(args.ckpt.resolve()), "step": state["step"], "weights": state.get("weights", "raw"), "rows": table.height,
               "scored_rows": int(scored.sum()), "queries": table["qid"].n_unique(),
               "scored_queries": table.filter(pl.Series(scored))["qid"].n_unique(),
               "structures": int(len(np.unique(first))),
               # Queries with more spectra than a slot holds are scored on `casmi.e2s.data.select_spectra`'s pick.
               "queries_over_slot_spectra": present.filter(pl.col("spectra").list.len() > shapes[0].spectra).height,
               "queries_without_usable_spectra": unusable, "tournament": duel, "shapes": [s.record() for s in shapes], "perf": perf,
               "seconds": time.monotonic() - start}
    (args.out / "score.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
