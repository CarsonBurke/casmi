"""Cross-fit a ranking residual over the exact movable .510 slots.

The anchor is the same for all arms. The structure and analog arms read spelling
tokens from the candidate store without opening the writer token-likelihood
table. The writer-conditioned control adds the archived q and PMI summaries.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.aligned.head import Channel, Judge, PairTable, TableChannel
from casmi.aligned.score import Candidates
from casmi.analog_channel import AnalogBank, PairAnalogChannel
from casmi.receipt import file_digest
from scripts.c2rank import head as c2rank

PLACEMENT = c2rank.ROOT / "data/tmp/toys_20261119/astra/challenge_c2_510/placement"
PAIR_KEYS = ("qid", "drawing_id", "metric_key")
ARMS = ("slot-structure-q0", "slot-analog-q0", "slot-analog-q")
THRESHOLD_ARMS = ("slot2-structure", "slot2-f0-raw", "slot2-f0-centred")
CONTACT_ARMS = ("slot-contacts-control", "slot-contacts-full")
CONTACT_COLUMNS = tuple(f"coverage_{kind}_{stat}" for stat in ("mean", "rank")
                        for kind in ("any", "intact", "transfer", "loss"))
F0_NATIVE = c2rank.EVAL / "f0_step4737"
BATCH = 32
PENALTY = 0.1
ANALOG_WIDTH = 48
WRITER_COLUMNS = ("c2_q", "c2_pmi")


class AbsentChannel(Channel):
    """Keep paired fits at the same width and initialization when evidence is withheld."""

    def __init__(self, width: int):
        super().__init__()
        self.width = width

    def forward(self, ids: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        return hidden.new_zeros((len(ids), self.width))


def roster(path: Path, binding: dict) -> pl.DataFrame:
    """Return only the physically bound movable rows, in incumbent order."""
    pairs_path = c2rank.TABLE / "pairs.parquet"
    folds_path = c2rank.TABLE / "folds.parquet"
    for file, key in ((path, "slot_inputs"), (pairs_path, "pairs"), (folds_path, "folds")):
        if file_digest(file)["sha256"] != binding[f"{key}_sha256"]:
            raise ValueError(f"Placement binding changed for {file}")
    pairs = pl.read_parquet(pairs_path, columns=PAIR_KEYS).with_row_index("pair")
    movable = (pl.scan_parquet(path).with_row_index("slot_row")
               .filter(pl.col("eligible") & pl.col("compatible"))
               .select("slot_row", *PAIR_KEYS, "old_rank").collect())
    movable = movable.join(pairs, on=PAIR_KEYS, how="inner", validate="1:1", maintain_order="left")
    if not movable.select("qid", "old_rank").equals(movable.select("qid", "old_rank").sort("qid", "old_rank")):
        raise ValueError("Movable slots are not ordered by query and incumbent rank")
    return c2rank.with_folds(movable, folds_path, ("qid",))


def slot_values(slot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Monotone incumbent logits and the exact value of each absolute rank."""
    return -np.log(slot).astype(np.float32), np.where(slot <= 25, 1.0 / slot, 0.0).astype(np.float32)


def swap_weights(value: np.ndarray, truth_local: int) -> np.ndarray:
    """The exact absolute RR@25 change from swapping each slot with the truth's incumbent slot."""
    weight = np.abs(value - value[truth_local])
    total = weight.sum()
    return weight / total if total else weight


def loss(residual: torch.Tensor, anchor: torch.Tensor, group: torch.Tensor, truth: torch.Tensor,
         weight: torch.Tensor) -> torch.Tensor:
    logits = anchor + residual
    pair_loss = F.softplus(logits - logits[truth][group]) * weight
    # Equal query weight after normalizing swap weights. Shrink residuals in logit units toward the incumbent.
    return pair_loss.sum() / len(truth) + PENALTY * residual.square().mean()


def threshold_loss(residual, anchor, group, truth, offsets, value, shape):
    """Train against the current score needed to reach each paying absolute slot."""
    logits = (anchor + residual).float()
    local = torch.arange(len(logits), device=logits.device) - offsets[group]
    rivals = logits.new_full(shape, -torch.inf)
    rivals[group, local] = logits
    rivals[torch.arange(len(truth), device=truth.device), truth - offsets] = -torch.inf
    threshold = rivals.sort(dim=1, descending=True, stable=True).values
    utility = logits.new_zeros(shape)
    utility[group, local] = value
    # RR(rank) is the sum of the drops across all thresholds the truth clears.
    drop = utility - F.pad(utility[:, 1:], (0, 1))
    temperature = 0.25
    misses = temperature * F.softplus((threshold - logits[truth, None]) / temperature)
    return (drop * misses).sum() / len(truth) + PENALTY * residual.square().mean()


def f0_evidence(rows: pl.DataFrame, arms: tuple[str, ...], device):
    keys = rows.select("qid", "drawing_id")
    direct_path = F0_NATIVE / "scores.parquet"
    binding_path = F0_NATIVE / "binding.json"
    receipt = json.loads(binding_path.read_text())
    if receipt["files"]["scores.parquet"] != file_digest(direct_path):
        raise ValueError("The archived f0 ledger changed")
    direct = pl.read_parquet(direct_path, columns=["qid", "drawing_id", "f0_sum", "n_views"])
    direct = keys.join(direct, on=["qid", "drawing_id"], how="left", validate="1:1", maintain_order="left")
    raw = direct.select(x=pl.col("f0_sum") / pl.col("n_views"))
    channels = {"slot2-structure": [AbsentChannel(2), AbsentChannel(2)]}
    if any("-f0-" in arm for arm in arms):
        raw_channel = TableChannel(raw.to_numpy() / 32.0).to(device)
        channels["slot2-f0-raw"] = [raw_channel, AbsentChannel(2)]
        if "slot2-f0-centred" in arms:
            features = pl.read_parquet(c2rank.F0, columns=["qid", "drawing_id", "f0_centre", "f0_centre_views"])
            centre = keys.join(features, on=["qid", "drawing_id"], how="left", validate="1:1", maintain_order="left")
            centre = centre.select(x=pl.when(pl.col("f0_centre_views") > 0).then(pl.col("f0_centre")))
            channels["slot2-f0-centred"] = [raw_channel, TableChannel(centre.to_numpy() / 32.0).to(device)]
    return channels


def contact_evidence(rows: pl.DataFrame, root: Path, device):
    """Bind physics2's full-roster coverage table without dropping unsupported rows."""
    path = root / "features.parquet"
    receipt = json.loads((root / "usage.json").read_text())
    if (receipt["method"] != "full-stored-rank-coverage-v1" or receipt["profile_per_pool"]
            or receipt["features"] != file_digest(path) or receipt["rows"] != len(rows)):
        raise ValueError("Fragment coverage does not bind the full placement roster")
    keys = ("qid", "drawing_id")
    features = pl.read_parquet(path, columns=[*keys, *CONTACT_COLUMNS])
    bound = rows.select(keys).join(features.with_columns(bound=pl.lit(True)), on=keys, how="left",
                                  validate="1:1", maintain_order="left")
    if bound["bound"].null_count() or features.height != len(rows):
        raise ValueError("Fragment coverage rows differ from the movable placement roster")
    channel = TableChannel(bound.select(CONTACT_COLUMNS).to_numpy()).to(device)
    return {"slot-contacts-control": [AbsentChannel(channel.width)], "slot-contacts-full": [channel]}


def batches(indices: np.ndarray, lists: list[np.ndarray]):
    for start in range(0, len(indices), BATCH):
        selected = indices[start:start + BATCH]
        batch = [lists[i] for i in selected]
        size = np.array([len(rows) for rows in batch])
        offsets = np.r_[0, size.cumsum()[:-1]]
        shape = len(size), int(size.max())
        yield selected, np.concatenate(batch), offsets, np.repeat(np.arange(len(size)), size), shape


def train(out: Path, arms: tuple[str, ...], *, contacts: Path | None = None) -> None:
    path = PLACEMENT / "slot_inputs.parquet"
    binding_path = PLACEMENT / "binding.json"
    binding = json.loads(binding_path.read_text())
    start = time.monotonic()
    dev = torch.device("cuda")
    use_f0 = all(arm in THRESHOLD_ARMS for arm in arms)
    use_contacts = all(arm in CONTACT_ARMS for arm in arms)
    use_thresholds = use_f0 or use_contacts
    if not (use_thresholds or all(arm in ARMS for arm in arms)):
        raise ValueError("Use separate runs for fixed-swap, F0 and fragment coverage arms")
    if use_contacts != (contacts is not None):
        raise ValueError("Supply --contacts when fitting the fragment coverage arms")
    with usage.Scope(whole=True) as scope:
        rows = roster(path, binding)
        qid, fold = rows["qid"].to_numpy(), rows["fold"].to_numpy()
        lists = c2rank.lists(qid, np.ones(len(rows), dtype=bool))
        list_fold = np.array([fold[indices[0]] for indices in lists])
        store = Candidates(c2rank.TABLE / "cands")
        candidates = store.rows(rows["drawing_id"].cast(pl.String))
        if not store.canonical[candidates].all():
            raise ValueError("A movable row is missing its canonical spelling")
        spelling = store.sp[candidates]
        table = PairTable.from_spellings(store.tok, store.off, spelling, dev)
        lengths = store.off[spelling + 1] - store.off[spelling] - 1

        truth_path = c2rank.EVAL / "queries.parquet"
        truth_keys = pl.read_parquet(truth_path, columns=["qid", "key"])
        is_true = (rows.select("qid", "metric_key").join(truth_keys, on="qid", how="left", validate="m:1",
                                                         maintain_order="left")
                   .select((pl.col("metric_key") == pl.col("key")).fill_null(False)).to_series().to_numpy())
        logits, value = slot_values(rows["old_rank"].to_numpy())
        weight = np.zeros(len(rows), np.float32)
        target = np.full(len(lists), -1, dtype=np.int64)
        for i, indices in enumerate(lists):
            present = np.flatnonzero(is_true[indices])
            if len(present) > 1:
                raise ValueError("More than one truth key in one movable roster")
            if len(present):
                w = swap_weights(value[indices], present.item())
                if w.any():
                    weight[indices] = w
                    target[i] = present.item()
        anchor = torch.from_numpy(logits).to(dev)
        weights = torch.from_numpy(value if use_thresholds else weight).to(dev)

        analog = AnalogBank(c2rank.ANALOG, truth_path) if any(arm.startswith("slot-analog") for arm in arms) else None
        evidence = f0_evidence(rows, arms, dev) if use_f0 else {}
        if use_contacts:
            evidence = contact_evidence(rows, contacts, dev)
        writer = AbsentChannel(len(WRITER_COLUMNS) + 1)
        if "slot-analog-q" in arms:
            features = pl.read_parquet(path, columns=WRITER_COLUMNS)[rows["slot_row"].to_numpy()].to_numpy()
            writer = TableChannel(features / 32.0).to(dev)
        reports = []
        out.mkdir(parents=True, exist_ok=True)
        models = out / "models"
        models.mkdir(exist_ok=True)
        score_tables = []
        for arm in arms:
            score = np.full(len(rows), np.nan, dtype=np.float32)
            for f in range(c2rank.FOLDS):
                tic = time.monotonic()
                torch.manual_seed(f)
                if use_thresholds:
                    channels = evidence[arm]
                else:
                    analog_channel = AbsentChannel(ANALOG_WIDTH + 1)
                    if arm != "slot-structure-q0":
                        with torch.random.fork_rng(devices=[]):
                            torch.manual_seed(1000 + f)
                            analog_channel = PairAnalogChannel(analog, qid, width=ANALOG_WIDTH)
                    writer_channel = writer if arm == "slot-analog-q" else AbsentChannel(writer.width)
                    channels = [analog_channel, writer_channel]
                judge = Judge(len(store.vocab), channels=channels, writer_free=True).to(dev)
                optimizer = torch.optim.AdamW(judge.parameters(), lr=c2rank.LR, weight_decay=1e-4, fused=True)
                rng = np.random.default_rng(f)
                fit = np.flatnonzero((list_fold != f) & (target >= 0))
                holdout = np.flatnonzero(list_fold == f)
                if len(fit) == 0 or len(holdout) == 0:
                    raise ValueError(f"Empty training or evaluation subset for fold {f}")

                def predict(indices, group, shape):
                    host_ids = torch.from_numpy(indices)
                    ids = host_ids.to(dev, non_blocking=True)
                    group = torch.from_numpy(group).to(dev, non_blocking=True)
                    tokens = table.gather(ids, targets=int(lengths[indices].sum()))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        correction = judge(*tokens, pairs=len(ids), group=group, ids=host_ids, list_shape=shape)
                    return correction, ids, group

                for _ in range(c2rank.EPOCHS):
                    sequence = rng.permutation(fit)
                    for selected, batch, offsets, group, shape in batches(sequence, lists):
                        t = torch.from_numpy(offsets + target[selected]).to(dev, non_blocking=True)
                        residual, ids, group = predict(batch, group, shape)
                        if use_thresholds:
                            start_at = torch.from_numpy(offsets).to(dev, non_blocking=True)
                            objective = threshold_loss(residual, anchor[ids], group, t, start_at, weights[ids], shape)
                        else:
                            objective = loss(residual, anchor[ids], group, t, weights[ids])
                        optimizer.zero_grad(set_to_none=True)
                        objective.backward()
                        optimizer.step()

                judge.eval()
                with torch.no_grad():
                    for _, batch, _, group, shape in batches(holdout, lists):
                        residual, ids, _ = predict(batch, group, shape)
                        score[batch] = (anchor[ids] + residual).cpu().numpy()
                torch.save(judge.state_dict(), models / f"{arm}.f{f}.pt")
                report = {"arm": arm, "fold": f, "fit_queries": len(fit), "heldout_queries": len(holdout),
                          "seconds": time.monotonic() - tic}
                reports.append(report)
                print(json.dumps(report), flush=True)
            if not np.isfinite(score).all():
                raise ValueError(f"Missing or nonfinite OOF score for {arm}")
            score_tables.append(rows.select("pair", arm=pl.lit(arm), score=pl.Series(score)))
        staged = out / "scores.placement.new"
        pl.concat(score_tables).write_parquet(staged)
        staged.replace(out / "scores.placement.parquet")
    report = {"folds": reports, "bindings": {"placement": file_digest(binding_path),
              "queries": file_digest(truth_path), "script": file_digest(Path(__file__))},
              "movable_rows": len(rows), "query_count": len(lists), "fit_queries": int((target >= 0).sum()),
              "scope": scope.report(), "main": usage.process(), "seconds": time.monotonic() - start,
              "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}
    if use_contacts:
        report["bindings"]["contacts"] = file_digest(contacts / "usage.json")
    if use_f0:
        report["bindings"]["f0_direct"] = file_digest(F0_NATIVE / "scores.parquet")
        if "slot2-f0-centred" in arms:
            report["bindings"]["f0_centre"] = file_digest(c2rank.F0)
    (out / "train.placement.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    all_arms = (*ARMS, *THRESHOLD_ARMS, *CONTACT_ARMS)
    parser.add_argument("--arm", choices=all_arms, nargs="+", default=ARMS)
    parser.add_argument("--contacts", type=Path)
    parser.add_argument("--export", action="store_true", help="Export existing scores without fitting")
    args = parser.parse_args()
    if args.export:
        info = {arm: (True, False) for arm in all_arms}
        print(json.dumps(c2rank.write_oof(args.out, args.out / "oof", info, bindings=(
            PLACEMENT / "slot_inputs.parquet", args.out / "train.placement.json")), indent=2))
    else:
        train(args.out, tuple(dict.fromkeys(args.arm)), contacts=args.contacts)
