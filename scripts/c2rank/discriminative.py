"""Price the matched FP32 continuation on signed writer bags and score buckets."""

import argparse
from dataclasses import replace
import json
import os
from functools import partial
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.aligned.pack import WriterPack
from casmi.aligned.score import BUCKETS, ScoreShape, _pack
from casmi.aligned.wdata import Bucket, Shape, _acquired, annotate, bucket_of, copy_peaks
from casmi.aligned.writer import Writer, config_of, teacher_sums
from casmi.denovo.model import count_features
from casmi.denovo.tokens import Vocab
from casmi.receipt import file_digest

ROOT = Path("data/tmp/c2rank_20261119/discriminative")
ORIGIN = Path("runs/aligned/c2/step3000.pt")
PACK = Path("data/aligned/wpack2")
LISTS = 16
UPDATES = 512


def load(device, path=ORIGIN, *, peaks=64):
    torch.set_float32_matmul_precision("highest")
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    config = config_of(state["config"])
    if peaks is not None:
        config = replace(config, peaks=peaks)
    model = Writer(config, Vocab(tuple(state["vocab"])))
    model.load_state_dict(state["model"])
    return model.to(device), tuple(state["vocab"])


def encode(model, formula, evidence):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=formula.is_cuda):
        return model.encode(formula, **evidence)


def read(model, groups, formula, memory, mask):
    """Share differentiable FP32 cross projections across spellings and length buckets."""
    with torch.autocast("cuda", enabled=False):
        memory = memory.float()
        states = []
        for tokens, owner in groups:
            remaining = model.heavy(formula)[owner, None] - model.token_atoms[tokens[:, :-1]].cumsum(1)
            positions = torch.arange(tokens.shape[1] - 1, device=tokens.device)
            x = model.token(tokens[:, :-1]) + model.position(positions) + model.remaining(
                count_features(remaining))
            states.append((x, tokens[:, 1:], owner, mask[owner]))
        for block in model.decoder:
            k, v = block.project_memory(memory)
            states = [(block(x, (k[owner], v[owner]), present), targets, owner, present)
                      for x, targets, owner, present in states]
        return torch.cat([teacher_sums(model.output(model.decoder_norm(x)), targets, model.config.pad)
                          for x, targets, _, _ in states])


def place(tensors, device):
    return {k: torch.as_tensor(v, device=device) for k, v in tensors.items()}


class Cohort:
    def __init__(self, path, pack):
        self.bags = pl.read_parquet(path / "bags.parquet")
        self.pairs = pl.read_parquet(path / "pairs.parquet")
        self.edges = np.searchsorted(self.pairs["bag"].to_numpy(), np.arange(len(self.bags) + 1))
        self.spellings = self.pairs["spelling"].to_numpy()
        self.store = SimpleNamespace(**{name: np.load(path / f"sp_{name}.npy", mmap_mode="r")
                                        for name in ("tok", "off")})
        self.spectra = self.bags["pack_rows"].to_list()
        self.formulas = pack.m_formula[self.bags["mol"].to_numpy()]
        self.pack = pack
        self.sizes = np.diff(self.store.off)[self.spellings]
        if not (self.pairs["origin"].gather(self.edges[:-1]).to_numpy() == "truth").all():
            raise ValueError("Expected one first-row truth per signed bag")
        if self.sizes.max() > BUCKETS[-1].length:
            raise ValueError("Spelling exceeds the served token extent")

    def batch(self, bag_ids, model, device):
        c = model.config
        _, v = Shape(Bucket(2, len(bag_ids), 0), c).empty(c.pad)
        del v["tokens"]
        acquired = (self.pack.peak_off, self.pack.p_mz, self.pack.p_w,
                    self.pack.s_adduct, self.pack.s_ce, self.pack.s_pmz)
        v["formula"][:] = self.formulas[bag_ids]
        for i, b in enumerate(bag_ids):
            scans = np.asarray(self.spectra[b][:c.spectra], dtype=np.int64)
            copy_peaks(i, scans, c.peaks // len(scans), *acquired, *_acquired(v))
            annotate(v, i, v["formula"][i], self.pack.adduct_deltas)
        evidence = place(v, device)
        formula = evidence.pop("formula")
        return formula, evidence

    def paths(self, bag_ids, model, device, rivals):
        counts = np.diff(self.edges)[bag_ids] if rivals else np.ones(len(bag_ids), dtype=np.int64)
        rows = np.concatenate([np.arange(self.edges[b], self.edges[b] + n)
                               for b, n in zip(bag_ids, counts, strict=True)])
        owner = np.repeat(np.arange(len(bag_ids)), counts)
        candidate = np.concatenate([np.arange(n) for n in counts])
        assignment = bucket_of(self.sizes[rows], BUCKETS)
        order = np.argsort(assignment, kind="stable")
        groups = []
        for i, bucket in enumerate(BUCKETS):
            selected = order[assignment[order] == i]
            if not len(selected):
                continue
            tokens = np.full((len(selected), bucket.length), model.config.pad, np.int64)
            for target, spelling in zip(tokens, self.spellings[rows[selected]], strict=True):
                seq = self.store.tok[self.store.off[spelling]:self.store.off[spelling + 1]]
                target[:len(seq)] = seq
            groups.append((torch.as_tensor(tokens, device=device), torch.as_tensor(owner[selected], device=device)))
        return (groups, torch.as_tensor(owner[order], device=device),
                torch.as_tensor(candidate[order], device=device), int(counts.max()),
                int(self.sizes[rows].sum() - len(rows)))


def objective(sums, owner, candidate, bags, width):
    nll, count = sums.unbind(1)
    truth = candidate == 0
    positive = (nll * truth).sum()
    if width > 1:
        logits = nll.new_full((bags, width), -torch.inf).index_put((owner, candidate), -nll)
        positive = positive + (logits.logsumexp(1) - logits[:, 0]).sum()
    return positive / (count * truth).sum()


def timing(call, repeats):
    starts, ends = [], []
    torch.cuda.synchronize()
    wall = time.perf_counter()
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        starts.append(start)
        ends.append(end)
    torch.cuda.synchronize()
    return {"wall_s": time.perf_counter() - wall,
            "cuda_ms": [a.elapsed_time(b) for a, b in zip(starts, ends, strict=True)]}


def load_cohort(device):
    model, vocabulary = load(device)
    pack = WriterPack(PACK)
    tokens = tuple(json.loads((ROOT / "fit_v1/vocab.json").read_text())["tokens"])
    if not vocabulary == pack.vocab.tokens == tokens:
        raise ValueError("Writer vocabulary mismatch")
    cohort = Cohort(ROOT / "fit_v1", pack)
    order = np.random.default_rng(0).permutation(len(cohort.bags)).reshape(-1, LISTS)
    return model, cohort, order


def update(model, optimizer, formula, evidence, groups, owner, candidate, bags, width):
    optimizer.zero_grad(set_to_none=True)
    memory, mask = encode(model, formula, evidence)
    sums = read(model, groups, formula, memory, mask)
    loss = objective(sums, owner, candidate, bags, width)
    loss.backward()
    optimizer.step()
    return loss.detach()


def fit(arm, output):
    if output.exists():
        raise FileExistsError(output)
    audit = json.loads((ROOT / "embargo_audit.json").read_text())
    binding = ROOT / "fit_v1/binding.json"
    if (file_digest(binding)["sha256"] != audit["fit_sha256"] or
            file_digest(ORIGIN)["sha256"] != audit["checkpoint_sha256"]):
        raise ValueError("Fit or origin changed after the embargo audit")
    for name, digest in json.loads(binding.read_text())["files"].items():
        if file_digest(binding.with_name(name)) != digest:
            raise ValueError(f"Audited fit file has changed: {name}")
    device = torch.device("cuda")
    model, cohort, order = load_cohort(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0, fused=True)
    batches = []
    for ids in order:
        formula, evidence = cohort.batch(ids, model, device)
        groups, owner, candidate, width, _ = cohort.paths(ids, model, device, rivals=arm == "listwise")
        batches.append(partial(update, model, optimizer, formula, evidence, groups, owner,
                               candidate, len(ids), width))
    reports = []
    for step in range(1, UPDATES + 1):
        optimizer.param_groups[0]["lr"] = 3e-5 * min(step / 32, (UPDATES + 1 - step) / (UPDATES - 31))
        loss = batches[(step - 1) % len(batches)]()
        reports.append(loss)
        if step % len(batches) == 0:
            mean = torch.stack(reports).mean().item()
            if not np.isfinite(mean):
                raise ValueError(f"Non-finite loss at step {step}")
            print(json.dumps({"arm": arm, "step": step, "loss": mean}), flush=True)
            reports.clear()
    state = torch.load(ORIGIN, map_location="cpu", mmap=True, weights_only=False)
    state = {"model": model.state_dict(), "config": state["config"] | {"peaks": 64},
             "vocab": state["vocab"], "step": UPDATES,
             "continuation": {"arm": arm, "binding": audit["fit_sha256"],
                              "origin": audit["checkpoint_sha256"]}}
    temp = output.with_suffix(".partial")
    torch.save(state, temp)
    os.replace(temp, output)
    return {"arm": arm, "checkpoint": file_digest(output),
            "device_peak_bytes": torch.cuda.max_memory_allocated()}


def profile():
    device = torch.device("cuda")
    model, cohort, order = load_cohort(device)
    pack = cohort.pack
    train, score = {}, {}
    for rivals in (False, True):
        model.train()
        arm = []
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0, fused=True)
        for batch_id in (0, 15, 31, 47, 63):
            bag_ids = order[batch_id]
            before = time.perf_counter()
            formula, evidence = cohort.batch(bag_ids, model, device)
            groups, owner, candidate, width, active = cohort.paths(bag_ids, model, device, rivals)
            prep = time.perf_counter() - before

            step = partial(update, model, optimizer, formula, evidence, groups, owner,
                           candidate, len(bag_ids), width)
            if not step().isfinite().item():
                raise ValueError("Non-finite profile loss")
            torch.cuda.reset_peak_memory_stats()
            sample = timing(step, 3)
            arm.append(sample | {"batch": batch_id, "prep_s": prep, "paths": len(owner),
                                 "targets": active, "shapes": [list(t.shape) for t, _ in groups],
                                 "device_peak_bytes": torch.cuda.max_memory_allocated()})
        train["listwise" if rivals else "mle"] = arm
        del optimizer
        model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode():
        for b, buf, rows in _pack(pack, model.config, cohort.store, cohort.spellings, cohort.edges,
                                  cohort.spectra, cohort.formulas, cohort.pairs["bag"].to_numpy()):
            if b in score or len(rows) != BUCKETS[b].rows:
                continue
            v = place(ScoreShape(BUCKETS[b], model.config).views(buf.numpy()), device)
            formula = v.pop("formula")
            groups = [(v.pop("tokens").long(), v.pop("owner").long())]

            def forward():
                return read(model, groups, formula, *encode(model, formula, v))

            if not forward().isfinite().all().item():
                raise ValueError("Non-finite profile read")
            torch.cuda.reset_peak_memory_stats()
            score[b] = timing(forward, 5) | {"paths": len(rows), "length": BUCKETS[b].length,
                                              "device_peak_bytes": torch.cuda.max_memory_allocated()}
            if len(score) == len(BUCKETS):
                break
    return {"train": train, "score": score, "steps_per_arm": UPDATES,
            "fit_paths_by_bucket": np.bincount(bucket_of(cohort.sizes, BUCKETS),
                                               minlength=len(BUCKETS)).tolist(),
            "per_update_median_ms": {a: statistics.median(t for r in v for t in r["cuda_ms"])
                                     for a, v in train.items()},
            "gpu": torch.cuda.get_device_name(), "matmul": torch.get_float32_matmul_precision()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    stage = ap.add_mutually_exclusive_group(required=True)
    stage.add_argument("--profile", type=Path)
    stage.add_argument("--fit", choices=("mle", "listwise"))
    args = ap.parse_args()
    checkpoint = ROOT / f"{args.fit}.pt" if args.fit else None
    receipt = ROOT / f"{args.fit}.json" if args.fit else args.profile
    start = time.perf_counter()
    with usage.Scope() as scope:
        result = fit(args.fit, checkpoint) if args.fit else profile()
    result |= {"wall_s": time.perf_counter() - start, "usage": scope.report()}
    with receipt.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
