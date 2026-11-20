"""The first head read: `casmi.aligned.head.TokenHead` over c2's per-token reads, cross-fit on the eval lists.

    PYTHONPATH=src python scripts/c2rank/head.py train OUT PART # GPU (mlq): a part's arms x folds, held-out scores
    PYTHONPATH=src python scripts/c2rank/head.py read OUT       # CPU: standalone readouts, placement ledgers
    PYTHONPATH=src python scripts/c2rank/head.py export OUT DEST  # CPU: the single-scan side's arms for physics
    PYTHONPATH=src python scripts/c2rank/head.py oof OUT       # CPU: every arm's raw out-of-fold eval scores (OUT/oof)
    PYTHONPATH=src python scripts/c2rank/head.py folds         # CPU: the folds as files (TABLE, SCAN folds.parquet)

Interface for other arms: the rows are `c2tables/v1/eval/pairs.parquet` (one key-rep drawing per (qid, metric key),
truth formula and W1's first formula); per-pair head inputs are that table's `tok.npy`/`tok_off.npy` (`PairTable`).
An arm scored elsewhere enters `read` as OUT/arms/NAME.parquet (qid, drawing_id, score: higher is better) and gets
every readout below (RR cells, pairwise bands, placement replay and its displacement by band).

Lists: a query's truth-formula rows of `c2tables/v1/eval` (key-rep drawings, listed and written), one row softmax per
query. Folds: 5, by the truth formula (a fold's formulas are unseen in training). Each arm trains on four folds and
scores every row (W1-formula rows too, for the placement replay) of the fifth.
Arms:
- head: the token head, row loss on the truth.
- head+prov: the same, each pair also given its provenance (0 catalogue, 1 listed-generated, 2 c2's own sample).
- placebo, placebo+prov: trained on a matched decoy target in place of the truth (per query, the non-true row of the
  truth's provenance nearest the truth's c2 rank), read against the real truths: what a head gains without reading
  which structure is right.
- head+prov+kgcol: head+prov plus the kgroups column term (one structure over its group's same-library bags).
- kg-row, kg-row+col, kg-col: trained on kgroups alone (c2 training molecules; no c2 samples among the rivals), once,
  and read on every eval query.
- judge, judge+prov: `casmi.aligned.head.Judge` (token head + a set transformer over each list).
- judge+analog, judge+analog0 (+ judge+prov+analog, diagnostic): the judge with rerank's library-analog channel
  (`casmi.analog_channel`; acquisition-conditioned, and with zero conditions as the paired control). Seeds are per
  fit and shared with the channel-free judge; the channel draws from its own.
- judge-q0, judge-q0+analog: the writer-free judge (no c2 term), alone (spectrum-blind control) and with analogs.
- judge+f0front, judge+f0raw, judge+f0: rerank's centred-f0 table channel (frontier bit / raw / raw + centre).
Provenance (+prov arms) is diagnostic only (see ARMS).
Fixed schedule (no early stopping on the held-out fold): EPOCHS over the lead source's lists (eval queries where they
are a source), each step a batch from every source, losses summed.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
TABLE = ROOT / "data/aligned/c2tables/v1/eval"
EVAL = ROOT / "data/eval_lists/v1"
FOLDS, EPOCHS, QUERIES, LR = 5, 8, 64, 1e-3


def provenance() -> pl.Expr:
    return (pl.when(pl.col("source") == "written").then(2).when(pl.col("generated").fill_null(False)).then(1).otherwise(0)
            .cast(pl.Int64).alias("prov"))


def fold_of(formula: str) -> pl.Expr:
    """A truth formula's fold (any table: the same formula is in the same fold)."""
    return (pl.col(formula).hash(0) % FOLDS).cast(pl.Int64).alias("fold")


def frame() -> pl.DataFrame:
    pairs = pl.read_parquet(TABLE / "pairs.parquet").with_row_index("pair")
    # by the truth formula (from the queries: a query with W1-formula rows alone still gets a fold to be scored in)
    return with_folds(pairs.with_columns(provenance()), TABLE / "folds.parquet", ("qid",))


def with_folds(pairs: pl.DataFrame, path: Path, keys: tuple[str, ...]) -> pl.DataFrame:
    folds = pl.read_parquet(path, columns=[*keys, "fold"])
    bound = pairs.join(folds, on=keys, how="left", validate="m:1", maintain_order="left")
    if bound["fold"].null_count() or not bound["fold"].is_between(0, FOLDS - 1).all():
        raise ValueError(f"Missing or invalid fold in {path}")
    return bound


def decoys(p: pl.DataFrame) -> np.ndarray:
    """Per query with a truth among its truth-formula rows: the matched decoy's pair (same provenance as the truth,
    nearest c2 rank by q)."""
    g = p.filter("truth_formula").with_columns(rank=pl.col("q_cond").rank("ordinal", descending=True).over("qid"))
    t = g.filter("is_true").group_by("qid").agg(pl.col("prov").first().alias("tprov"), pl.col("rank").min().alias("trank"))
    c = g.filter(~pl.col("is_true")).join(t, on="qid").filter(pl.col("prov") == pl.col("tprov"))
    c = c.with_columns(d=(pl.col("rank") - pl.col("trank")).abs()).sort("qid", "d", "pair").unique("qid", keep="first")
    return c["pair"].to_numpy()


KG = ROOT / "data/aligned/c2tables/v1/kgroups5k"
SCAN = ROOT / "data/aligned/c2tables/v1/s2scan"  # physics' S2 single-scan base requests: scored out of fold, never trained
# sides scored out of fold and never trained (fold of the pair's formula), with the keys their scores carry: physics'
# S2 single-scan requests and T1's 2x2 measured pairs (rethink 2026-11-20)
SIDES = {"s2scan": ("row", "spectrum_row"), "t1": ("bag", "qid", "ik14")}
S2 = ROOT / "data/e2s/ksel/s2.parquet"
KG_ROWS, KG_COLS = 512, 512  # kgroups row lists (bags) and column lists a step


def lists(key: np.ndarray, keep: np.ndarray) -> list[np.ndarray]:
    """The pairs of each value of `key` among `keep`, one array per list (in key order)."""
    at = np.flatnonzero(keep)
    k = key[at]
    order = np.argsort(k, kind="stable")
    cuts = np.flatnonzero(np.r_[True, k[order][1:] != k[order][:-1], True])
    return [at[order[x:y]] for x, y in zip(cuts[:-1], cuts[1:], strict=True)]


def kg_lists() -> tuple[pl.DataFrame, list[np.ndarray], list[np.ndarray], np.ndarray]:
    """kgroups pairs; row lists (a bag over its group's candidates: target its member's truth) and column lists
    (a member's truth structure over its group's bags of the truth bag's library: target the member's own bag; at
    least two bags); and the column target per pair."""
    k = pl.read_parquet(KG / "pairs.parquet").with_row_index("pair")
    # S2 (ksel's held-out groups) trains in no arm: no list of an S2 member's formula, so S2 reads are formula-unseen
    s2 = pl.read_parquet(S2, columns=["group"]).join(
        pl.read_parquet(ROOT / "data/e2s/kgroups/members.parquet", columns=["group", "formula"]), on="group")
    k = k.with_columns(s2=pl.col("formula").is_in(s2["formula"].unique().implode()))
    # provenance as on the eval side: generated (reach edits) 1, else 0; kgroups holds no sample of c2's
    k = k.with_columns(prov=pl.when(pl.col("kind").is_in([4, 5])).then(1).otherwise(0).cast(pl.Int64))
    rows = lists(k["bag"].to_numpy(), ~k["s2"].to_numpy())
    truth = k.filter("is_true", ~pl.col("s2")).select("group", "lib", "metric_key", own="bag")
    col = k.filter(~pl.col("s2")).join(truth, on=["group", "lib", "metric_key"], how="inner").with_columns(t=pl.col("bag") == pl.col("own"))
    col = col.filter(pl.len().over("group", "lib", "metric_key") >= 2)
    gid = col.select(g=pl.struct("group", "lib", "metric_key").rank("dense"))["g"].to_numpy()
    pair = col["pair"].cast(pl.Int64).to_numpy()
    order = np.argsort(gid, kind="stable")
    cuts = np.flatnonzero(np.r_[True, gid[order][1:] != gid[order][:-1], True])
    cols = [pair[order[x:y]] for x, y in zip(cuts[:-1], cuts[1:], strict=True)]
    ctarget = np.zeros(k.height, bool)
    ctarget[pair[col["t"].to_numpy()]] = True
    return k, rows, cols, ctarget


# arm: provenance input, placebo target, sources (eval_row: eval queries of the training folds; kg_row, kg_col)
ARMS = {
    "head": (False, False, ("eval_row",)),
    "head+prov": (True, False, ("eval_row",)),
    "placebo": (False, True, ("eval_row",)),
    "placebo+prov": (True, True, ("eval_row",)),
    "head+prov+kgcol": (True, False, ("eval_row", "kg_col")),
    "kg-row": (False, False, ("kg_row",)),
    "kg-row+col": (False, False, ("kg_row", "kg_col")),
    "kg-col": (False, False, ("kg_col",)),
    "judge": (False, False, ("eval_row",)),
    "judge+prov": (True, False, ("eval_row",)),
    "judge+analog": (False, False, ("eval_row",)),
    "judge+prov+analog": (True, False, ("eval_row",)),
    "judge+analog0": (False, False, ("eval_row",)),
    "judge-q0": (False, False, ("eval_row",)),
    "judge-q0+analog": (False, False, ("eval_row",)),
    "judge+f0front": (False, False, ("eval_row",)),
    "judge+f0raw": (False, False, ("eval_row",)),
    "judge+f0": (False, False, ("eval_row",)),
    "judge@1/4": (False, False, ("eval_row",)),
    "judge@1/2": (False, False, ("eval_row",)),
    "judge+analog64": (False, False, ("eval_row",)),
    "judge+analog128": (False, False, ("eval_row",)),
    "judge+hn": (False, False, ("eval_row", "hn_row")),
    "judge+hn-mined": (False, False, ("eval_row", "hn_row")),
    "judge+hn-random": (False, False, ("eval_row", "hn_row")),
}
# +hn: the judge also trained on Astra's signed mining side (`c2tables/v1/hn1`, TRAIN bags formula-embargoed from eval,
# S2 and the fresh panel; its official folds): the base rows, base + mined rivals, base + an equal count of random
# rivals (the control). A bag is a row list, target its truth; no provenance input. `judge` is the no-hn reference.
HN = ROOT / "data/aligned/c2tables/v1/hn1"
HARDNEG_FOLDS = ROOT / "data/tmp/hardneg_20261120/judge/curriculum/v1/folds.parquet"
HN_ROWS = 16  # hn bags a step (~one pass over the training bags an epoch)
# judge@F: the judge trained on a share F of each fold's training queries (a fixed draw per fold), the same epochs:
# a learning curve with `judge` as its full point, read on the same held-out folds
# Provenance (+prov) is a diagnostic input only: in the archives behind eval_lists, true nominations were removed and
# their labels reinserted, so a row's kind is label-correlated by construction (Astra, binding). Primary arms carry
# no provenance; a +prov arm beside its masked twin shows how much of a gain rides on it. (kgroups' kind is too: a
# truth is never a reach edit, so head+prov+kgcol is doubly diagnostic.)
# +f0front / +f0raw / +f0: rerank's centred-f0 table channel (`casmi.aligned.f0_centre.f0_channel`): the frontier bit
# alone (control), raw + support + frontier (centre zeroed), and raw + shrunk centre + support + frontier.
F0 = ROOT / "data/tmp/f0_centre_20261119/frontier/features.parquet"  # published by rerank's job 21852
# -q0: writer-free judge (`Judge(writer_free=True)`: every c2 term masked); without a channel it is spectrum-blind (a
# structure-and-provenance control), with the analog channel its spectrum evidence is the library's alone
# +analog: rerank's library-analog channel with each donor's acquisition conditions (library, instrument, adduct,
# CE differences: `casmi.analog_conditions`); +analog0: the same channel with zero conditions (the paired control)
ANALOG = ROOT / "data/tmp/judge_analog_20261119/eval"  # rerank's library-analog bank (`casmi.analog_channel`)
# +analog64 / +analog128: the same donor rows, conditions and query input with the query and donor peaks capped at 64
# and 128 after the same 1% cleaning (2,651 of 21,931 alignments change): the peak-cap arm on identical rows
ANALOG_CAPS = {"64": ROOT / "data/tmp/judge_analog_20261119/eval64", "128": ROOT / "data/tmp/judge_analog_20261119/eval128"}


PARTS = ("base", "analog", "q0", "f0", "curve", "hn", "peaks")  # train jobs: the analog arms apart (each a GPU slice); files carry the part's name


def part_of(arm: str) -> str:
    if "-q0" in arm:
        return "q0"
    if "@" in arm:
        return "curve"
    if "+hn" in arm:
        return "hn"
    if arm.endswith(("+analog64", "+analog128")):
        return "peaks"
    if "+f0" in arm:
        return "f0"
    return "analog" if arm.endswith(("+analog", "+analog0")) else "base"


def train(out: Path, part: str) -> None:
    import torch

    from casmi import usage
    from casmi.aligned.f0_centre import f0_channel
    from casmi.aligned.head import Judge, PairTable, TokenHead, list_loss
    from casmi.aligned.score import Candidates
    from casmi.analog_channel import AnalogBank, PairAnalogChannel
    from casmi.receipt import file_digest

    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    part_arms = {arm: spec for arm, spec in ARMS.items() if part_of(arm) == part}
    resume_path = out / f"resume.{part}.json"
    recovered = {}
    if resume_path.exists():
        resume = json.loads(resume_path.read_text())
        for name, digest in resume["bindings"].items():
            if file_digest(Path(name)) != digest:
                raise ValueError(f"Recovered fits used a different {name}")
        recovered = {(row["arm"], row["fold"]): row for row in resume["fits"]}

    def table_of(root: Path, c: np.ndarray) -> tuple[PairTable, np.ndarray]:
        store = Candidates(root / "cands")
        tok, off = np.load(root / "tok.npy"), np.load(root / "tok_off.npy")
        ok = np.isfinite(np.add.reduceat(tok.astype(np.float32), off[:-1], axis=0)).all(1)
        return PairTable.of(tok, off, store.tok, store.off, store.sp[c], dev), ok

    with usage.Scope() as scope:
        p = frame()
        store = Candidates(TABLE / "cands")
        table, read_ok = table_of(TABLE, store.rows(p["drawing_id"].cast(pl.String)))
        vocab = len(store.vocab)
        kind = torch.from_numpy(p["prov"].to_numpy()).to(dev)
        tf = p["truth_formula"].to_numpy() & read_ok  # an unread pair would read as a perfect candidate: never trained on
        true = p["is_true"].to_numpy() & tf
        if any(placebo for _, placebo, _ in part_arms.values()):
            decoy = np.zeros(len(p), bool)
            decoy[decoys(p)] = True
        qid, fold = p["qid"].to_numpy(), p["fold"].to_numpy()
        if part in ("analog", "q0", "peaks"):
            bank = AnalogBank(ANALOG, EVAL / "queries.parquet")
            if part == "analog":
                bank0 = AnalogBank(ANALOG, EVAL / "queries.parquet", graphs=bank.graphs, conditioned=False)
        qlists = lists(qid, tf)
        qfold = np.array([fold[r[0]] for r in qlists])
        scoring = lists(qid * 2 + p["truth_formula"].to_numpy(), np.ones(len(p), bool))
        kg_counts = dict(kg_pairs=0, kg_row_lists=0, kg_col_lists=0)
        if part == "base":
            k, kg_rows, kg_cols, ctarget = kg_lists()
            kg_table, kg_ok = table_of(KG, k["c"].to_numpy())
            kg_true = k["is_true"].to_numpy() & kg_ok
            kg_kind = torch.from_numpy(k["prov"].to_numpy()).to(dev)
            kg_rows = [r[kg_ok[r]] for r in kg_rows]
            kg_cols = [r[kg_ok[r]] for r in kg_cols]
            kg_rows = [r for r in kg_rows if kg_true[r].any()]
            kg_cols = [r for r in kg_cols if len(r) >= 2 and ctarget[r].any()]
            kg_counts = dict(kg_pairs=k.height, kg_row_lists=len(kg_rows), kg_col_lists=len(kg_cols))
        if part == "hn":
            hn = pl.read_parquet(HN / "pairs.parquet").join(
                pl.read_parquet(HARDNEG_FOLDS, columns=["bag", "fold"]).with_columns(pl.col("bag").cast(pl.Int64)), on="bag",
                how="left", maintain_order="left")
            assert hn["fold"].null_count() == 0
            hn_table, hn_ok = table_of(HN, hn["c"].to_numpy())
            hn_true = hn["is_true"].to_numpy() & hn_ok
            hn_kind = torch.zeros(hn.height, dtype=torch.long, device=dev)
            hn_fold = hn["fold"].to_numpy()
        def step_loss(head, tab, kinds, batch, target):
            r = np.concatenate(batch)
            grp = np.repeat(np.arange(len(batch)), [len(x) for x in batch])
            s = call(head, tab, kinds, torch.from_numpy(r), torch.from_numpy(grp).to(dev))
            return list_loss(s, torch.from_numpy(grp).to(dev), torch.from_numpy(target[r]).to(dev), len(batch))

        def call(head, tab, kinds, ids, group):
            """`ids` the pairs on the host (channels read them there: no device-to-host sync)."""
            pairs = ids.to(dev, non_blocking=True)
            if isinstance(head, Judge):
                return head(*tab.gather(pairs), pairs=len(pairs), group=group, kind=kinds[pairs], ids=ids)
            return head(*tab.gather(pairs), pairs=len(pairs), kind=kinds[pairs])

        def score(head, scored: list[np.ndarray], tab=table, kinds=kind):
            """Scores of whole lists (a judge reads a list at once), a few at a time."""
            got = []
            with torch.no_grad():
                for a in range(0, len(scored), 32):
                    part = scored[a:a + 32]
                    grp = torch.from_numpy(np.repeat(np.arange(len(part)), [len(x) for x in part])).to(dev)
                    got.append(call(head, tab, kinds, torch.from_numpy(np.concatenate(part)), grp).float().cpu().numpy())
            return np.concatenate(got)

        # the scored-only sides: one list per bag (its drawings), catalogue provenance
        sides = {}
        for name in SIDES:
            root = ROOT / "data/aligned/c2tables/v1" / name
            sc = pl.read_parquet(root / "pairs.parquet")
            if name == "s2scan":
                sc = with_folds(sc, root / "folds.parquet", ("row", "spectrum_row", "formula"))
            else:
                sc = sc.with_columns(fold_of("formula"))
            tab, ok = table_of(root, sc["c"].to_numpy())
            sides[name] = (sc, tab, ok, torch.zeros(sc.height, dtype=torch.long, device=dev), sc["fold"].to_numpy(),
                           lists(sc["bag"].to_numpy(), np.ones(sc.height, bool)), [])
        (out / "models").mkdir(exist_ok=True)

        scores, log = [], []
        gpu = 0.0
        for arm, (prov, placebo, sources) in part_arms.items():
            target = decoy if placebo else true
            folded = "eval_row" in sources
            for f in range(FOLDS if folded else 1):
                tic = time.perf_counter()
                analog = arm.endswith(("+analog", "+analog0", "+analog64", "+analog128"))
                # per fit seeds, the same for an arm with and without a channel (the channel draws from its own)
                torch.manual_seed(f)
                if arm.startswith("judge"):
                    channels = []
                    if analog:
                        with torch.random.fork_rng(devices=[]):
                            torch.manual_seed(1000 + f)
                            cap = arm.removeprefix("judge+analog")
                            use = (AnalogBank(ANALOG_CAPS[cap], EVAL / "queries.parquet", graphs=bank.graphs) if cap in ANALOG_CAPS
                                   else bank0 if arm.endswith("0") else bank)
                            channels = [PairAnalogChannel(use, qid)]
                    if "+f0" in arm:
                        channels = [f0_channel(F0, p.select("qid", "drawing_id"), centred=arm.endswith("+f0"),
                                               frontier_only=arm.endswith("front")).to(dev)]
                    head = Judge(vocab, kinds=3 if prov else 0, channels=channels, writer_free="-q0" in arm).to(dev)
                else:
                    head = TokenHead(vocab, kinds=3 if prov else 0).to(dev)
                checkpoint = out / "models" / f"{arm}.f{f}.pt"
                previous = recovered.get((arm, f))
                if previous is not None:
                    if file_digest(checkpoint) != previous["checkpoint"]:
                        raise ValueError(f"Recovered checkpoint changed: {checkpoint}")
                    head.load_state_dict(torch.load(checkpoint, map_location=dev, weights_only=True))
                    steps = previous["steps"]
                    log.append({key: value for key, value in previous.items() if key in ("arm", "fold", "epoch")
                                or key.startswith("loss_")} | {"recovered": True})
                else:
                    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=1e-4)
                    rng = np.random.default_rng(f)
                    src = {}
                    if folded:
                        train_lists = [r for r, g in zip(qlists, qfold, strict=True) if g != f and target[r].any()]
                        if "@" in arm:
                            a, b = arm.split("@")[1].split("/")
                            keep = np.random.default_rng(100 + f).permutation(len(train_lists))[:len(train_lists) * int(a) // int(b)]
                            train_lists = [train_lists[i] for i in np.sort(keep)]
                        src["eval_row"] = (train_lists, QUERIES, table, kind, target)
                    if "kg_row" in sources:
                        src["kg_row"] = (kg_rows, KG_ROWS, kg_table, kg_kind, kg_true)
                    if "kg_col" in sources:
                        src["kg_col"] = (kg_cols, KG_COLS, kg_table, kg_kind, ctarget)
                    if "hn_row" in sources:
                        mask = hn[arm.split("-")[1] if "-" in arm else "base"].to_numpy() & hn_ok
                        bags = [r for r in lists(hn["bag"].to_numpy(), mask) if hn_fold[r[0]] != f and hn_true[r].any() and len(r) >= 2]
                        src["hn_row"] = (bags, HN_ROWS, hn_table, hn_kind, hn_true)
                    lead = next(iter(src))
                    steps = 0
                    for epoch in range(EPOCHS):
                        perms = {n: rng.permutation(len(v[0])) for n, v in src.items()}
                        n_steps = -(-len(src[lead][0]) // src[lead][1])
                        total = {n: torch.zeros((), device=dev) for n in src}
                        for i in range(n_steps):
                            loss = 0.0
                            for n, (ls, size, tab, kinds, tgt) in src.items():
                                idx = np.take(perms[n], np.arange(i * size, (i + 1) * size), mode="wrap")
                                component_loss = step_loss(head, tab, kinds, [ls[j] for j in idx], tgt)
                                total[n] += component_loss.detach()
                                loss = loss + component_loss
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            opt.step()
                            steps += 1
                        log.append({"arm": arm, "fold": f, "epoch": epoch, **{f"loss_{n}": float(v) / n_steps for n, v in total.items()}})
                head.eval()
                # held-out lists as trained: a query's truth-formula rows, and apart its W1-formula rows
                held = [r for r in scoring if not folded or fold[r[0]] == f]
                te = np.concatenate(held)
                scores.append(pl.DataFrame({"pair": te.astype(np.uint32), "arm": arm, "score": score(head, held)}))
                # a spectrum's drawings share a formula, so a list is in one fold
                # (a channel is bound to the eval table's rows: no reads of other sides)
                for _, tab, _, kinds, sfold, slists, got in sides.values():
                    mine = [] if analog or "+f0" in arm else [r for r in slists if not folded or sfold[r[0]] == f]
                    if mine:
                        te = np.concatenate(mine)
                        got.append(pl.DataFrame({"pair": te.astype(np.uint32), "arm": arm, "score": score(head, mine, tab, kinds)}))
                if previous is None:
                    torch.save(head.state_dict(), checkpoint)
                torch.cuda.synchronize()
                gpu += time.perf_counter() - tic
                print(json.dumps(log[-1] | {"steps": steps, "s": time.perf_counter() - tic}), flush=True)
        for name, (sc, _, ok, *_, got) in sides.items():
            if got:
                keys = sc.with_row_index("pair").select(pl.col("pair").cast(pl.UInt32), *SIDES[name], read_ok=pl.Series(ok))
                pl.concat(got).join(keys, on="pair", maintain_order="left").write_parquet(out / f"{name}_scores.{part}.parquet")
        pl.DataFrame(log).write_parquet(out / f"train_log.{part}.parquet")
        score_path = out / f"scores.{part}.parquet"
        staged = score_path.with_suffix(".new")
        pl.concat(scores).write_parquet(staged)
        staged.replace(score_path)
        report = {"pairs": len(p), **kg_counts,
                  "eval_lists": len(qlists), "recovered_fits": len(recovered), **{f"{n}_pairs": v[0].height for n, v in sides.items()}, **{f"{n}_unread": int((~v[2]).sum()) for n, v in sides.items()}, "train_s": gpu, "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}
    report |= {"seconds": time.monotonic() - start, "scope": scope.report(), "main": usage.process()}
    (out / f"train.{part}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


SLICE = ROOT / "data/tmp/c2rank_20261119/headroom/bothwrong.parquet"  # named slice: rep_separates + unknown_partial
ASTRA = ROOT / ".worktrees/astra-toys/scripts/toys/challenge_f0_evaluate.py"
BANDS = [(">=.7", .7, 2.0), (".5-.7", .5, .7), ("<.5", -1.0, .5)]


def readouts(p: pl.DataFrame, arms: dict[str, np.ndarray], q: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Standalone within-group reads of every arm on the truth-formula lists: RR (one row per metric key, NaN
    unscored) on the full lists and on their listed rows, and the pairwise share of rivals the truth beats per
    provenance x Tanimoto band (each query weighs 1 within a cell)."""
    from casmi.metric import grouped_rr

    tf = p["truth_formula"].to_numpy()
    g = p.filter(pl.Series(tf))
    qid, listed = g["qid"].to_numpy(), (g["source"] == "listed").to_numpy()
    true, keys = g["is_true"].to_numpy(), g["metric_key"].cast(pl.String).to_list()
    rr, pair = [], []
    for name, score in arms.items():
        s = score[tf]
        for lists, keep in (("full", np.ones(len(g), bool)), ("listed", listed)):
            qq = qid[keep]
            starts = np.flatnonzero(np.r_[True, qq[1:] != qq[:-1]])
            r = grouped_rr(starts, true[keep], s[keep], [k for k, m in zip(keys, keep, strict=True) if m])
            rr.append(pl.DataFrame({"qid": qq[starts], "arm": name, "lists": lists, "rr": r}))
        t = np.where(true, s, -np.inf)
        best = pl.DataFrame({"qid": qid, "t": t}).group_by("qid").agg(pl.col("t").max())
        x = (g.select("qid", "prov", "tanimoto", "is_true").with_columns(s=pl.Series(s)).filter(~pl.col("is_true"))
             .join(best, on="qid").filter(pl.col("t").is_finite(), pl.col("s").is_not_nan())
             .join(q.select("qid", "analog", "deposit"), on="qid", how="left"))
        for band, lo, hi in BANDS:
            y = x.filter(pl.col("tanimoto") >= lo, pl.col("tanimoto") < hi).with_columns(w=1 / pl.len().over("qid", "prov"))
            # all queries, then apart by the query's analog cells (rerank's channel: resolved shift match; deposit)
            for cell, by in (("all", None), ("analog", "analog"), ("deposit", "deposit")):
                pair.append(y.group_by(["prov"] if by is None else ["prov", by]).agg(
                    queries=pl.col("qid").n_unique(), rivals=pl.len(),
                    beats=((pl.col("s") > pl.col("t")) * pl.col("w")).sum() / pl.col("w").sum())
                    .select("prov", "queries", "rivals", "beats", qcell=pl.lit(cell) if by is None else pl.format(f"{by}={{}}", by))
                    .with_columns(arm=pl.lit(name), band=pl.lit(band)))
    # every query counts: one without truth-formula rows (or an unscored truth) is a miss
    rr = (pl.concat(rr).select("arm", "lists").unique().join(q, how="cross")
          .join(pl.concat(rr), on=["arm", "lists", "qid"], how="left").with_columns(pl.col("rr").fill_null(0.0)))
    return rr, pl.concat(pair)


def analog_cells() -> pl.DataFrame:
    """Per query, its analog bank cells: analog = resolved (a donor with a usable shift match) / unresolved (donors,
    none resolved); deposit = same (a donor from the query's library) / cross (donors, none of its library). A query
    without donors is "none" in both."""
    from casmi.analog_conditions import CONDITION_FIELDS

    d = pl.read_parquet(ANALOG / "donors.parquet", columns=["qid", "shift_usable"])
    same = np.load(ANALOG / "conditions.npy", mmap_mode="r")[:, CONDITION_FIELDS.index("same_library")] > 0
    return (d.with_columns(same=pl.Series(same)).group_by("qid")
            .agg(analog=pl.when(pl.col("shift_usable").any()).then(pl.lit("resolved")).otherwise(pl.lit("unresolved")),
                 deposit=pl.when(pl.col("same").any()).then(pl.lit("same")).otherwise(pl.lit("cross"))))


def summarise(rr: pl.DataFrame) -> pl.DataFrame:
    """Mean RR per arm x lists x cell, unweighted and judge-weighted (with N_eff); missing truths count 0."""
    rr = rr.with_columns(pl.col("rr").fill_nan(0.0))
    top10 = rr.select("qid", "judge_weight").unique("qid").sort("judge_weight", descending=True).head(10)["qid"]
    rr = rr.with_columns(w10=pl.when(pl.col("qid").is_in(top10.implode())).then(0.0).otherwise(pl.col("judge_weight")))
    cells = {"all": pl.lit(True), "named slice": pl.col("slice")}
    # the truth's Tanimoto to its nearest spectral-library structure (`nn_lib`, own key excluded), macro's bands;
    # C3 below .7 is where hidden writing and judging are weighted
    for name, lo, hi in (("nn>=.85", .85, 9.0), ("nn .7-.85", .7, .85), ("nn .5-.7", .5, .7), ("nn<.5", -1.0, .5)):
        cells[name] = (pl.col("nn_lib") >= lo) & (pl.col("nn_lib") < hi)
        for cls in ("C1", "C2", "C3"):
            cells[f"{cls} {name}"] = cells[name] & (pl.col("cls") == cls)
    cells["C3 nn<.7"] = (pl.col("cls") == "C3") & (pl.col("nn_lib") < .7)
    for col in ("analog", "deposit"):
        for v in rr[col].unique().sort().to_list():
            cells[f"{col}={v}"] = pl.col(col) == v
    for pool in ("e180", "np", "pub"):
        cells[pool] = pl.col("pool") == pool
        for cls in ("C1", "C2", "C3"):
            cells[f"{pool} {cls}"] = (pl.col("pool") == pool) & (pl.col("cls") == cls)
    out = []
    for cell, m in cells.items():
        x = rr.filter(m)
        out.append(x.group_by("arm", "lists").agg(
            n=pl.len(), rr=pl.col("rr").mean(),
            judge=(pl.col("rr") * pl.col("judge_weight")).sum() / pl.col("judge_weight").sum(),
            n_eff=pl.col("judge_weight").sum() ** 2 / (pl.col("judge_weight") ** 2).sum(),
            judge_no_top10=(pl.col("rr") * pl.col("w10")).sum() / pl.col("w10").sum()).with_columns(cell=pl.lit(cell)))
    return pl.concat(out).sort("cell", "lists", "arm")


def displaced(d: Path, p: pl.DataFrame, arm: str = "F_only") -> list[dict]:
    """Astra's allocation (displacement/chem): on each query the arm's F_only order harms against the shipped .510,
    the RR drop split evenly over the identities newly ahead of the truth, each banded by its Morgan Tanimoto to
    the truth (unresolved: a rival outside this table's rows). Unweighted and judge-weighted sums over all queries."""
    native = pl.read_parquet(ROOT / "data/tmp/toys_20261119/astra/challenge_f0_placement/displacement/chem/native_issued25.parquet",
                             columns=["qid", "metric_key", "issued_rank"])
    q = pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "key", "judge_weight"]).with_columns(pl.col("judge_weight").fill_null(0.0))
    mine = pl.read_parquet(d / "issued25.parquet").filter(pl.col("arm") == arm).select("qid", "issued_keys")
    tan = p.filter("truth_formula").select("qid", "metric_key", "tanimoto").unique(["qid", "metric_key"])
    nat = {k: dict(zip(g["metric_key"].to_list(), g["issued_rank"].to_list(), strict=True)) for (k,), g in native.group_by("qid")}
    rows = []
    for qid, keys, key, w in mine.join(q, on="qid").select("qid", "issued_keys", "key", "judge_weight").iter_rows():
        old = nat.get(qid, {})
        r_old = old.get(key)
        rr_old = 1 / r_old if r_old is not None and r_old <= 25 else 0.0
        r_new = keys.index(key) + 1 if key in keys else None
        rr_new = 1 / r_new if r_new is not None else 0.0
        if rr_new >= rr_old:
            continue
        ahead_old = {k for k, r in old.items() if r_old is not None and r < r_old}
        ahead = [k for k in (keys[: r_new - 1] if r_new else keys) if k not in ahead_old]
        for k in ahead:
            rows.append({"qid": qid, "metric_key": k, "loss": (rr_old - rr_new) / len(ahead), "w": w})
    x = pl.DataFrame(rows, schema={"qid": pl.UInt32, "metric_key": pl.String, "loss": pl.Float64, "w": pl.Float64})
    x = x.join(tan, on=["qid", "metric_key"], how="left").with_columns(
        band=pl.when(pl.col("tanimoto").is_null()).then(pl.lit("unresolved")).when(pl.col("tanimoto") >= .7).then(pl.lit(">=.7"))
        .when(pl.col("tanimoto") >= .5).then(pl.lit(".5-.7")).otherwise(pl.lit("<.5")))
    wsum = q["judge_weight"].sum()
    return (x.group_by("band").agg(pairs=pl.len(), queries=pl.col("qid").n_unique(), loss=pl.col("loss").sum() / q.height,
                                   judge_loss=(pl.col("loss") * pl.col("w")).sum() / wsum).sort("band").to_dicts())


def read(out: Path) -> None:
    import subprocess

    from casmi import usage

    start = time.monotonic()
    with usage.Scope() as scope:
        p = frame().with_columns(pl.read_parquet(TABLE / "tanimoto.parquet")["tanimoto"])
        tok, off = np.load(TABLE / "tok.npy"), np.load(TABLE / "tok_off.npy")
        sums = np.add.reduceat(tok.astype(np.float64), off[:-1], axis=0)
        read_ok = np.isfinite(sums).all(1)
        q_c2, prior = -sums[:, 0], -sums[:, 1]  # log likelihoods
        sc = pl.concat([pl.read_parquet(f) for f in sorted(out.glob("scores.*.parquet"))])
        arms = {"c2 q": q_c2, "c2 pmi": q_c2 - prior,
                "W1": p["w1_score"].fill_null(np.nan).to_numpy(), "W1+2c2": p["weight2_score"].fill_null(np.nan).to_numpy()}
        for arm in [a for a in ARMS if a in set(sc["arm"].unique().to_list())]:
            a = sc.filter(pl.col("arm") == arm)
            v = np.full(len(p), np.nan)
            v[a["pair"].to_numpy()] = a["score"].to_numpy()
            v[~read_ok] = np.nan
            arms[arm] = v
            if "-q0" not in arm:  # (a writer-free arm stays free of c2's terms)
                arms[f"{arm} -prior"] = v - prior
        # external arms (e.g. the physics adapter): OUT/arms/NAME.parquet with (qid, drawing_id, score), read like any
        # other arm; a pair the file lacks is unscored
        for f in sorted((out / "arms").glob("*.parquet")):
            x = p.select("qid", "drawing_id").join(pl.read_parquet(f, columns=["qid", "drawing_id", "score"]),
                                                   on=["qid", "drawing_id"], how="left", maintain_order="left")
            arms[f.stem] = x["score"].fill_null(np.nan).to_numpy().astype(np.float64)
        q = pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "pool", "cls", "judge_weight", "nn_lib"])
        named = pl.read_parquet(SLICE).filter(pl.col("bucket").is_in(["rep_separates", "unknown_partial"]))["qid"]
        q = q.with_columns(slice=pl.col("qid").is_in(named.cast(pl.UInt32).implode()), judge_weight=pl.col("judge_weight").fill_null(0.0))
        q = q.join(analog_cells(), on="qid", how="left").with_columns(pl.col("analog", "deposit").fill_null("none"))
        rr, pair = readouts(p, arms, q)
        rr.write_parquet(out / "rr.parquet")
        pair.write_parquet(out / "pairwise.parquet")
        summary = summarise(rr)
        summary.write_parquet(out / "summary.parquet")
        # placement replay: each arm's scores as the f0 ledger of Astra's evaluator; its F_only arm is insertion by
        # the score alone into the incumbent (.498) list, read against the shipped .510 insert.
        views = pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "spectra"]).select("qid", n=pl.col("spectra").list.len())
        every = pl.scan_parquet(EVAL / "rows.parquet").select("qid", "drawing_id", "metric_key", "formula").unique(["qid", "drawing_id"]).collect()
        place, bands = {}, {}
        for name in [a for a in arms if not a.startswith("W1")]:
            # every drawing of a key takes its representative's score (the evaluator reads a key at its best drawing)
            led = every.join(p.select("qid", "metric_key", "formula", s=pl.Series(arms[name])),
                             on=["qid", "metric_key", "formula"], how="left")
            led = led.join(views, on="qid").select("qid", "drawing_id", f0_sum=pl.col("s").fill_null(np.nan),
                                                   n_views=pl.col("n").cast(pl.UInt32), n_scored=pl.col("n").cast(pl.UInt32))
            d = out / "placement" / name.replace(" ", "_").replace("+", "p")
            d.mkdir(parents=True, exist_ok=True)
            led.write_parquet(d / "ledger.parquet")
            run = subprocess.run([sys.executable, str(ASTRA), "evaluate", "--data", str(ROOT / "data"), "--scores",
                                  str(d / "ledger.parquet"), "--out", str(d)], capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(f"placement replay of {name} failed:\n{run.stderr[-4000:]}")
            h = pl.read_parquet(d / "summary.parquet").filter(pl.col("arm") == "F_only", (pl.col("cell") == "all") | pl.col("cell").str.starts_with("pool="))
            bands[name] = displaced(d, p)
            place[name] = h.select("cell", "weight", "rr", "over_shipped_insert", "gross_gain_shipped_insert",
                                   "displaced_credit_shipped_insert", "effective_n").to_dicts()
    with pl.Config(tbl_rows=400, tbl_width_chars=220, tbl_cols=12):
        print(summary.filter(pl.col("cell").is_in(["all", "named slice", "C3 nn<.7", "e180", "np", "pub", "pub C2", "np C2", "pub C3", "np C3"])))
        print(summary.filter(pl.col("cell").str.contains("nn"), pl.col("lists") == "full"))
        print(pair.filter(pl.col("band").is_in([">=.7", "<.5"]), pl.col("qcell") == "all").sort("band", "prov", "arm"))
        judges = [a for a in arms if a.startswith("judge") and not a.endswith("-prior")]
        print(summary.filter(pl.col("cell").str.starts_with("analog=") | pl.col("cell").str.starts_with("deposit="),
                             pl.col("arm").is_in(judges), pl.col("lists") == "full"))
        print(pair.filter(pl.col("band") == ">=.7", pl.col("qcell").str.starts_with("deposit="), pl.col("arm").is_in(judges))
              .sort("qcell", "prov", "arm"))
        # own-write cell (c2's samples): the writer-free judge beside the default one, every band
        print(pair.filter(pl.col("prov") == 2, pl.col("qcell") == "all", pl.col("arm").is_in([*judges, "c2 q", "c2 pmi"]))
              .sort("band", "arm"))
    report = {"placement": place, "displaced_by_band": bands, "seconds": time.monotonic() - start, "scope": scope.report(), "main": usage.process()}
    (out / "read.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["placement"], indent=1))


T1 = ROOT / "data/tmp/rethink_20261120/t1_pairs.parquet"


def t1_read(out: Path) -> pl.DataFrame:
    """T1's 2x2 readouts (rethink 2026-11-20) for c2 q, c2 pmi and every trained arm, from the `t1` side: per measured
    pair, row_A (AA > AB: what serving needs), row_B (BB > BA), col_A (AA > BA) and inter (AA + BB > AB + BA), ties .5;
    means per split x pool, split x cls and split x band, each query weighing 1 within a cell (as T1)."""
    side = ROOT / "data/aligned/c2tables/v1/t1"
    sc = pl.read_parquet(side / "pairs.parquet")
    tok, off = np.load(side / "tok.npy"), np.load(side / "tok_off.npy")
    sums = np.add.reduceat(tok.astype(np.float64), off[:-1], axis=0)
    long = [sc.select("bag", "qid", "ik14", arm=pl.lit("c2 q"), score=pl.Series(-sums[:, 0])),
            sc.select("bag", "qid", "ik14", arm=pl.lit("c2 pmi"), score=pl.Series(sums[:, 1] - sums[:, 0]))]
    for f in sorted(out.glob("t1_scores.*.parquet")):
        long.append(pl.read_parquet(f).filter("read_ok").select(
            "bag", "qid", "ik14", "arm", pl.col("score").cast(pl.Float64)))
    long = pl.concat(long).with_columns(pl.col("score").fill_nan(None))
    t = pl.read_parquet(T1, columns=["qid", "bid", "bid0", "A", "B", "tf", "split", "band", "pool", "cls"]).with_columns(
        pl.col("bid", "bid0").cast(pl.Int64))
    for name, bag, g in (("AA", "bid0", "A"), ("AB", "bid0", "B"), ("BA", "bid", "A"), ("BB", "bid", "B")):
        cell = long.rename({"score": name, "bag": bag, "ik14": g})
        t = t.join(cell, on=[bag, "qid", g], how="left") if name == "AA" else t.join(cell, on=[bag, "qid", g, "arm"], how="left")

    def gt(a: pl.Expr, b: pl.Expr) -> pl.Expr:
        return pl.when(a > b).then(1.0).when(a == b).then(0.5).otherwise(0.0)

    t = t.drop_nulls(["AA", "AB", "BA", "BB"]).with_columns(
        row_A=gt(pl.col("AA"), pl.col("AB")), row_B=gt(pl.col("BB"), pl.col("BA")), col_A=gt(pl.col("AA"), pl.col("BA")),
        inter=gt(pl.col("AA") + pl.col("BB"), pl.col("AB") + pl.col("BA")))
    out_ = []
    for by in (["split", "pool"], ["split", "cls"], ["split", "band"]):
        w = pl.lit(1.0) / pl.len().over("arm", *by, "qid")
        out_.append(t.with_columns(w=w).group_by("arm", *by).agg(
            pairs=pl.len(), queries=pl.col("qid").n_unique(), formulas=pl.col("tf").n_unique(),
            **{m: (pl.col(m) * pl.col("w")).sum() / pl.col("w").sum() for m in ("inter", "col_A", "row_A", "row_B")})
            .rename({by[1]: "cell"}).with_columns(by=pl.lit(by[1])))
    return pl.concat(out_).sort("by", "split", "cell", "arm")


def folds() -> None:
    """The folds as a file other arms bind to: TABLE/folds.parquet (qid, formula, fold) and SCAN/folds.parquet (row,
    spectrum_row, formula, fold); fold = hash(truth formula) % FOLDS as `train` assigns them."""
    q = pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "formula"])
    q.select("qid", "formula", fold_of("formula")).sort("qid").write_parquet(TABLE / "folds.parquet")
    sc = pl.read_parquet(SCAN / "pairs.parquet", columns=["row", "spectrum_row", "formula"])
    sc.with_columns(fold_of("formula")).write_parquet(SCAN / "folds.parquet")


def oof(out: Path, dest: Path | None = None) -> dict:
    """Every trained arm's raw eval scores as files Astra's placement test binds to: dest/ARM.parquet ('/' as '_'; qid,
    drawing_id, metric_key, formula, truth_formula, fold, score; higher is better; null where the pair was not scored
    or c2 could not read it) over every row of the eval table, and dest/manifest.json. A folded arm's score for a row
    comes from the model whose held-out fold is the row's query's fold (`fold`, TABLE/folds.parquet; W1-formula rows
    too); an arm without eval sources (kg-) trained once on kgroups (no eval query; `folded` false). +prov arms read
    provenance, a label-correlated input on these rows: diagnostic only (`provenance_input`)."""
    tok, off = np.load(TABLE / "tok.npy", mmap_mode="r"), np.load(TABLE / "tok_off.npy")
    read_ok = np.isfinite(np.add.reduceat(np.asarray(tok, np.float64), off[:-1], axis=0)).all(1)
    arm_info = {arm: ("eval_row" in sources, prov) for arm, (prov, _, sources) in ARMS.items()}
    return write_oof(out, dest or out / "oof", arm_info, read_ok, (TABLE / "tok.npy",))


def write_oof(out: Path, dest: Path, arm_info: dict[str, tuple[bool, bool]],
              read_ok: np.ndarray | None = None, bindings: tuple[Path, ...] = ()) -> dict:
    """Export scores in the frozen eval row order, optionally masking unread writer terms."""
    from casmi.receipt import file_digest

    dest.mkdir(parents=True, exist_ok=True)
    p = frame()
    keys = p.select("qid", "drawing_id", "metric_key", "formula", "truth_formula", "fold")
    trained = sorted(out.glob("scores.*.parquet"))
    arms = {}
    for f in trained:
        for (arm,), a in pl.read_parquet(f).group_by("arm"):
            assert arm not in arms, f"{arm} is in two score files"
            v = np.full(len(p), np.nan)
            v[a["pair"].to_numpy()] = a["score"].to_numpy()
            if read_ok is not None:
                v[~read_ok] = np.nan
            name = arm.replace("/", "_")  # judge@1/4 -> judge@1_4.parquet
            keys.with_columns(score=pl.Series(v).fill_nan(None)).write_parquet(dest / f"{name}.parquet")
            folded, provenance = arm_info[arm]
            arms[arm] = {"path": f"{name}.parquet", "from": f.name, "scored": int(np.isfinite(v).sum()),
                         "folded": folded, "provenance_input": provenance}
    report = {"rows": len(p), "arms": dict(sorted(arms.items())),
              "bindings": {str(x): file_digest(x) for x in (TABLE / "pairs.parquet", TABLE / "folds.parquet",
                                                             *bindings, *trained)}}
    if read_ok is not None:
        report["read_ok"] = int(read_ok.sum())
    (dest / "manifest.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def export(out: Path, dest: Path) -> None:
    """The single-scan side's scores as base arms for physics (`SCAN`): dest/NAME.parquet (row, spectrum_row, score;
    higher is better; null where unread), one per arm: c2-q (c2's summed log likelihood, frozen), c2-pmi (minus the
    formula-only prior) and, once `train` has run into `out`, each head arm out of fold (folded arms: the model whose
    held-out fold holds the formula; kgroups arms: trained without any S2 formula)."""
    from casmi.receipt import file_digest

    dest.mkdir(parents=True, exist_ok=True)
    sc = pl.read_parquet(SCAN / "pairs.parquet")
    tok, off = np.load(SCAN / "tok.npy"), np.load(SCAN / "tok_off.npy")
    sums = np.add.reduceat(tok.astype(np.float64), off[:-1], axis=0)  # NaN where unread
    keys = sc.select("row", "spectrum_row")
    arms = {"c2-q": -sums[:, 0], "c2-pmi": sums[:, 1] - sums[:, 0]}
    written = {}
    for name, v in arms.items():
        keys.with_columns(score=pl.Series(v).fill_nan(None)).sort("row", "spectrum_row").write_parquet(dest / f"{name}.parquet")
        written[name] = int(np.isfinite(v).sum())
    trained = sorted(out.glob("s2scan_scores.*.parquet"))
    if trained:
        s = pl.concat([pl.read_parquet(f) for f in trained])
        for arm, part in s.group_by("arm"):
            t = keys.join(part.filter("read_ok").select("row", "spectrum_row", "score"), on=["row", "spectrum_row"], how="left")
            t.sort("row", "spectrum_row").write_parquet(dest / f"{arm[0]}.parquet")
            written[arm[0]] = int(t["score"].count())
    # the folds file binds the out-of-fold claim: a folded arm's model for a row never trained on its fold
    bound = [SCAN / "pairs.parquet", SCAN / "tok.npy", SCAN / "folds.parquet", TABLE / "folds.parquet", *trained]
    report = {"arms": written, "pairs": sc.height, "bindings": {str(x): file_digest(x) for x in bound}}
    (dest / "manifest.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "oof":
        print(json.dumps(oof(Path(sys.argv[2])), indent=1))
    elif sys.argv[1] == "export":
        export(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "folds":
        folds()
    elif sys.argv[1] == "t1":
        r = t1_read(Path(sys.argv[2]))
        r.write_parquet(Path(sys.argv[2]) / "t1.parquet")
        with pl.Config(tbl_rows=500, tbl_width_chars=220, tbl_cols=14):
            print(r)
    elif sys.argv[1] == "train":
        assert sys.argv[3] in PARTS, f"train OUT PART, PART one of {PARTS}"
        train(Path(sys.argv[2]), sys.argv[3])
    else:
        {"train": train, "read": read}[sys.argv[1]](Path(sys.argv[2]))
