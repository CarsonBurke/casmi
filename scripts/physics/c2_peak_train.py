"""Fit paired peak grafts over the served c2 writer and issue signed exact-slot scores."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.aligned.pack import WriterPack
from casmi.aligned.peak_graft import PeakGraft
from casmi.aligned.peak_marks import PeakMarkModel
from casmi.aligned.score import SLOTS, Scorer
from casmi.aligned.wdata import hypothesis_rows
from casmi.denovo.tokens import Vocab
from casmi.inverse.annotate import formula_counts
from casmi.receipt import file_digest
from scripts.c2rank import discriminative as base, discriminative_read as reader
from scripts.c2rank.discriminative_audit import FIT_SHA, ORIGIN_SHA
from scripts.physics.c2_peak_inputs import FIT, QUERIES, PeakInputStore, fit_bags
from scripts.physics.c2_peak_marks import ROOT as MARK_ROOT, load_mark_contexts

OUT = Path("data/tmp/physics_20261119/c2_peak_graft/input_raw")
ARMS = ("c2-peak-full", "c2-peak-release")
MARKS = MARK_ROOT / "peak_marks.json"
ORIGIN = Path("data/kaggle/casmi-writer-c2-insert/run/best.pt")
UPDATES = 256
SCHEMA = "c2-peak-graft-v1"
PROFILE_GROUPS = 3


def write_json(path, payload):
    with path.open("x") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def require_digest(path, expected):
    actual = file_digest(path)
    if actual != expected:
        raise ValueError(f"Binding mismatch for {path}")
    return actual


def writer(device):
    model, vocabulary = base.load(device, ORIGIN, peaks=None)
    if model.config.peaks != 118 or model.config.board:
        raise ValueError("The compatibility trunk must match the released 118-slot writer")
    return model.eval().requires_grad_(False), vocabulary


def bags_order(fit):
    ids = np.random.default_rng(0).permutation(fit["bag"].to_numpy())
    return [ids[a:a + base.LISTS] for a in range(0, len(ids), base.LISTS)]


def physical_batches(bags):
    return [tuple(map(int, b)) for b in bags]


class Peaks:
    """Transform a physical scan once per process and gather its marks into ordered bags."""

    def __init__(self, out, scans):
        self.store = PeakInputStore.from_prepared(out)
        self.mark = PeakMarkModel.load(MARKS)
        self.context = load_mark_contexts(scans)
        self.cache = {}

    def scan(self, row, quota):
        key = row, quota
        if key not in self.cache:
            mz, intensity = self.store.peaks(row, released_quota=quota)
            scan = self.context[row]
            if len(mz):
                _, mark = self.mark.score(mz, intensity, pmz=scan.pmz, group=scan.context)
                relative = intensity / intensity.max()
            else:
                relative, mark = intensity, intensity
            self.cache[key] = mz, relative.astype(np.float32, copy=False), mark
        return self.cache[key]

    def batch(self, bags, device, *, released):
        mz_parts, relative_parts, slot_parts, mark_parts = [], [], [], []
        lengths = []
        for bag in bags:
            count = 0
            quota = 118 // len(bag) if released and bag else None
            for slot, row in enumerate(bag):
                mz, relative, mark = self.scan(row, quota)
                mz_parts.append(mz)
                relative_parts.append(relative)
                slot_parts.append(np.full(len(mz), slot, np.int64))
                mark_parts.append(mark)
                count += len(mz)
            lengths.append(count)

        def tensor(parts, dtype):
            flat = np.concatenate(parts) if parts else np.empty(0, dtype)
            return torch.as_tensor(flat, device=device)

        return {"mz": tensor(mz_parts, np.float32), "intensity": tensor(relative_parts, np.float32),
                "scan_slot": tensor(slot_parts, np.int64), "mark_log_ratio": tensor(mark_parts, np.float32),
                "bag_offsets": np.r_[0, np.cumsum(lengths, dtype=np.int64)]}


def bound_stage(out):
    inputs = json.loads((out / "peak_input.json").read_text())
    if inputs["policy"] not in ("all_clean_raw", "all_stored"):
        raise ValueError("Unrecognized physical input policy")
    for role in ("fit", "eval"):
        require_digest(out / f"{role}_peak_extent.parquet", inputs["coverage"][role]["extent"])
    require_digest(QUERIES, inputs["queries"])
    if inputs["fit_binding"]["sha256"] != FIT_SHA:
        raise ValueError("Prepared inputs do not bind the frozen continuation fit")
    mark = json.loads(MARKS.read_text())
    if (mark["receipt"]["fit_binding"] != inputs["fit_binding"] or
            mark["receipt"]["embargo"] != inputs["embargo"] or mark["restored"] != inputs.get("tails")):
        raise ValueError("Mark calibration used a different acquisition or embargo policy")
    return inputs


@dataclass
class TrainingBatch:
    formula: torch.Tensor
    evidence: dict
    groups: list
    owner: torch.Tensor
    candidate: torch.Tensor
    width: int
    targets: int
    scans: list

    @classmethod
    def of(cls, cohort, model, ids, physical, device):
        formula, evidence = cohort.batch(ids, model, device)
        groups, owner, candidate, width, targets = cohort.paths(ids, model, device, rivals=True)
        return cls(formula, evidence, groups, owner, candidate, width, targets,
                   [physical[int(i)] for i in ids])

    def on(self, device):
        return TrainingBatch(self.formula.to(device), base.place(self.evidence, device),
                             [(t.to(device), o.to(device)) for t, o in self.groups],
                             self.owner.to(device), self.candidate.to(device), self.width, self.targets, self.scans)


def parity(model, graft, batch, peaks, *, check_archive_precision):
    """Same token scores under the same legacy operations in both arms."""
    # Exact parity needs a canonical spelling in each length bucket. Scoring
    # every rival here would repeat the fit-sized decoder on the CPU.
    groups = [(tokens[:1], owner[:1]) for tokens, owner in batch.groups]
    with torch.no_grad():
        memory, mask = base.encode(model, batch.formula, batch.evidence)
        fresh, valid = forward(graft, batch, peaks, (memory, mask))
        if not torch.equal(memory, fresh) or not torch.equal(mask, valid):
            raise AssertionError("Zero graft changed released memory")
        device = batch.formula.device.type
        with torch.autocast(device, dtype=torch.bfloat16, enabled=check_archive_precision):
            released = [Scorer(model, prior=False)(tokens, owner, batch.formula, batch.evidence)[:, 0]
                        for tokens, owner in groups]
            direct = [model.read(tokens, owner, batch.formula, fresh, valid)[:, 0]
                      for tokens, owner in groups]
        for ref, score in zip(released, direct, strict=True):
            if not torch.equal(ref, score):
                raise AssertionError("Zero graft changed released scorer nats")
        ref = base.read(model, groups, batch.formula, memory, mask)
        trial = base.read(model, groups, batch.formula, fresh, valid)
        if not torch.equal(ref, trial):
            raise AssertionError("Zero graft changed matched scorer nats")
    return int(len(ref))


def prepare_fit(out, available):
    fit, proof = fit_bags()
    if proof["embargo"] != available["embargo"] or proof["fit_binding"] != available["fit_binding"]:
        raise ValueError("Prepared fit and training guards differ")
    if file_digest(ORIGIN)["sha256"] != ORIGIN_SHA:
        raise ValueError("The served checkpoint changed")
    if not fit["bag"].equals(pl.read_parquet(out / "fit_peak_extent.parquet")["bag"]):
        raise ValueError("Prepared peak policy does not exactly cover the admitted fit")
    model, vocab = writer(torch.device("cpu"))
    pack = WriterPack(base.PACK)
    if pack.vocab.tokens != vocab:
        raise ValueError("Fit spelling vocabulary does not match released c2")
    cohort = base.Cohort(FIT, pack)
    physical = dict(zip(fit["bag"], physical_batches(fit["spectra"]), strict=True))
    scans = np.unique([s for bag in physical.values() for s in bag])
    packets = [TrainingBatch.of(cohort, model, ids, physical, torch.device("cpu")) for ids in bags_order(fit)]
    store = Peaks(out, scans)
    sizes = np.array([sum(store.store.count(s) for bag in item.scans for s in bag) for item in packets])
    order = np.argsort(sizes)
    profile_ids = order[np.linspace(len(order) / 5, len(order) - 1, PROFILE_GROUPS).astype(int)].tolist()
    # Keep the canonical paths and physical offsets on the host. Profile input is
    # a declared subset of the exact fit batches, selected by active peak volume.
    torch.save(packets, out / "fit_batches.pt")
    torch.save([packets[i] for i in profile_ids], out / "profile_batches.pt")
    graft = PeakGraft(model.config).eval()
    verified = {}
    for arm in ARMS:
        verified[arm] = sum(parity(model, graft, packets[i],
                                   store.batch(packets[i].scans, "cpu", released=arm == ARMS[1]),
                                   check_archive_precision=False) for i in profile_ids)
    return {"schema": SCHEMA, "verified_paths": verified, "fit": proof,
            "peak_input": file_digest(out / "peak_input.json"), "marks": file_digest(MARKS),
            "profile_ids": profile_ids, "profile_peaks": sizes[profile_ids].tolist(),
            "fit_batches": file_digest(out / "fit_batches.pt"),
            "profile_batches": file_digest(out / "profile_batches.pt")}


def load_ready(out, available, profile=False):
    ready = json.loads((out / "parity.json").read_text())
    if ready["schema"] != SCHEMA or ready["fit"]["embargo"] != available["embargo"]:
        raise ValueError("Model parity proof is stale")
    name = "profile_batches" if profile else "fit_batches"
    require_digest(out / "peak_input.json", ready["peak_input"])
    require_digest(MARKS, ready["marks"])
    if file_digest(ORIGIN)["sha256"] != ORIGIN_SHA:
        raise ValueError("The served checkpoint changed")
    path = out / f"{name}.pt"
    require_digest(path, ready[name])
    return ready, torch.load(path, map_location="cpu", weights_only=False)


def forward(graft, item, packed, legacy, *, stable_read=False):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=item.formula.is_cuda):
        return graft(*legacy, item.evidence["s_pmz"], **packed, stable_read=stable_read)


def batch_recipe(model, store, item, device, released):
    item = item.on(device)
    packed = store.batch(item.scans, device, released=released)
    with torch.no_grad():
        legacy = base.encode(model, item.formula, item.evidence)
    return item, packed, legacy


def step(model, graft, optimizer, recipe):
    item, packed, legacy = recipe
    optimizer.zero_grad(set_to_none=True)
    scores = base.read(model, item.groups, item.formula, *forward(graft, item, packed, legacy))
    loss = base.objective(scores, item.owner, item.candidate, len(item.formula), item.width)
    loss.backward()
    optimizer.step()
    return loss.detach()


def fit_arm(out, available, arm, device):
    ready, packets = load_ready(out, available)
    model, _ = writer(device)
    torch.manual_seed(0)
    graft = PeakGraft(model.config).to(device).train()
    store = Peaks(out, np.unique([s for b in packets for bag in b.scans for s in bag]))
    released = arm == ARMS[1]
    recipes = [batch_recipe(model, store, item, device, released) for item in packets]
    optimizer = torch.optim.AdamW(graft.parameters(), lr=0.0, fused=True)
    start = perf_counter()
    losses = []
    for i in range(UPDATES):
        optimizer.param_groups[0]["lr"] = 3e-4 * min((i + 1) / 16, (UPDATES - i) / (UPDATES - 15))
        losses.append(step(model, graft, optimizer, recipes[i % len(recipes)]))
        if (i + 1) % 64 == 0:
            mean = torch.stack(losses[-64:]).mean().item()
            if not np.isfinite(mean):
                raise ValueError(f"Nonfinite loss at {i + 1}")
            print(json.dumps({"arm": arm, "step": i + 1, "loss": mean}), flush=True)
    values = torch.stack(losses).cpu().tolist()
    path = out / f"{arm}.pt"
    with path.open("xb") as handle:
        torch.save({"schema": SCHEMA, "origin": ORIGIN_SHA, "quota": 118, "arm": arm,
                    "adapter": graft.state_dict(), "ready": ready}, handle)
    return {"arm": arm, "fit": ready["fit"], "steps": UPDATES,
            "elapsed_fit_s": perf_counter() - start, "loss": values, "checkpoint": file_digest(path)}


@torch.inference_mode()
def score_arm(out, available, arm, device):
    reader.bound_inputs()
    stable = json.loads((out / "read_profile.json").read_text())
    require_digest(out / "profile.json", stable["initial_profile"])
    if not stable["approved_to_continue"]:
        raise ValueError("Repriced reads require lead approval")
    ready, _ = load_ready(out, available, profile=True)
    shot = out / f"{arm}.pt"
    fit = json.loads((out / f"{arm}_fit.json").read_text())
    require_digest(shot, fit["checkpoint"])
    saved = torch.load(shot, map_location="cpu", weights_only=True)
    if (saved["schema"], saved["origin"], saved["quota"], saved["arm"], saved["ready"]) != (
            SCHEMA, ORIGIN_SHA, 118, arm, ready):
        raise ValueError("The checkpoint does not bind the exact signed fit")
    model, vocabulary = writer(device)
    graft = PeakGraft(model.config).to(device).eval()
    graft.load_state_dict(saved["adapter"], strict=True)
    bags = pl.read_parquet(QUERIES, columns=["q_spectra"])["q_spectra"]
    if (bags.list.len() > model.config.spectra).any():
        raise ValueError("Signed query exceeds the released acquisition extent")
    physical = Peaks(out, np.unique(bags.explode(empty_as_null=False).to_numpy()))
    released = arm == ARMS[1]

    def memory_for(formula, evidence, bags, _hypothesis):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            legacy = model.encode(formula, **evidence)
            return graft(*legacy, evidence["s_pmz"], **physical.batch(bags, device, released=released),
                         stable_read=True)

    rows, batches = reader.read_w1(model, Vocab(vocabulary), device, memory_for=memory_for)
    slots = reader.slot_scores(rows.with_columns(reader.score_order(rows, "q_fp32")))
    binding = json.loads(reader.MANIFEST.read_text())
    scored_paths = int(rows["q_fp32"].is_not_null().sum())
    if len(slots) != binding["exact_slot_replay"] or scored_paths != sum(binding["read_paths"]):
        raise ValueError("The peak arm changed exact-slot or W1 spelling coverage")
    path = out / f"{arm}_slots.parquet"
    slots.select(*reader.SLOT_KEYS, "score", arm=pl.lit(arm)).write_parquet(path)
    return {"arm": arm, "peak_policy": "released" if released else available["policy"].replace("_raw", ""),
            "extents": available["coverage"]["eval"]["extent"],
            "files": {path.name: file_digest(path)}, "checkpoint": fit["checkpoint"],
            "fit": ready["fit"], "batches": batches, "slots": len(slots),
            "scored_paths": scored_paths, "attention": "length-bucketed-math"}


def profile(out, available, device):
    began = perf_counter()
    _, packets = load_ready(out, available, profile=True)
    model, _ = writer(device)
    store = Peaks(out, np.unique([s for b in packets for bag in b.scans for s in bag]))
    result = {}
    for arm in ARMS:
        torch.manual_seed(0)
        graft = PeakGraft(model.config).to(device)
        optimizer = torch.optim.AdamW(graft.parameters(), lr=3e-4, fused=True)
        rows = []
        for original in packets:
            item, packed, legacy = recipe = batch_recipe(model, store, original, device, arm == ARMS[1])
            if not rows:
                parity(model, graft, item, packed, check_archive_precision=True)
            # Repeated timing is a profile on the signed full path, with real list widths.
            step(model, graft, optimizer, recipe)
            train = base.timing(lambda: step(model, graft, optimizer, recipe), 3)
            with torch.no_grad():
                legacy_read = base.timing(
                    lambda: base.read(model, item.groups, item.formula, *base.encode(model, item.formula,
                                                                                     item.evidence)), 3)
                modified_read = base.timing(
                    lambda: base.read(model, item.groups, item.formula,
                                      *forward(graft, item, packed,
                                               base.encode(model, item.formula, item.evidence))), 3)
            rows.append({"peaks": int(packed["bag_offsets"][-1]), "train": train,
                         "reference_read": legacy_read, "arm_read": modified_read})
        result[arm] = rows
    historic = json.loads((base.ROOT / "origin118_read.json").read_text())["wall_s"]
    projected = {}
    for arm, rows in result.items():
        train = UPDATES * max(np.median(row["train"]["cuda_ms"]) for row in rows) / 1000
        relative = max(np.median(row["arm_read"]["cuda_ms"]) / np.median(row["reference_read"]["cuda_ms"])
                       for row in rows)
        projected[arm] = {"fit_gpu_s_upper": float(train + 16), "read_gpu_s_upper": float(historic * max(relative, 1) + 24)}
    budget = sum(x["fit_gpu_s_upper"] + x["read_gpu_s_upper"] for x in projected.values()) + 25
    return {"samples": result, "projected": projected, "gpu_s_upper": budget,
            "parity": file_digest(out / "parity.json"), "peak_input": file_digest(out / "peak_input.json"),
            "wall_s": perf_counter() - began,
            "approved_to_continue": bool(budget <= 720)}


def native_memory_profile(out, model, vocabulary, device):
    # Span the native length distribution, including its longest real bag, at
    # the exact scoring memory-owner extent. Formula hypotheses come from W1.
    extent = pl.read_parquet(out / "eval_peak_extent.parquet").filter(pl.col("all_peaks") > 0).sort("all_peaks")
    pick = np.linspace(0, len(extent) - 1, SLOTS, dtype=np.int64)
    qids = extent["qid"].gather(pick)
    queries = (pl.scan_parquet(QUERIES).filter(pl.col("qid").is_in(qids.implode()))
               .select("qid", "q_spectra"))
    hypotheses = (pl.scan_parquet(reader.LISTS / "rows.parquet")
                  .filter((pl.col("source") == "listed") & pl.col("q_cond").is_finite()
                          & pl.col("qid").is_in(qids.implode()))
                  .select("qid", "formula", "w1_score")
                  .sort("w1_score", descending=True).unique("qid", keep="first"))
    native = queries.join(hypotheses, on="qid", how="inner", validate="1:1").sort("qid").collect()
    if len(native) != SLOTS:
        raise ValueError("Native memory profile changed signed support")
    bags = native["q_spectra"].to_list()
    acquired, remapped = reader.acquisitions(bags, Vocab(vocabulary))
    formula = formula_counts(native["formula"].to_list())
    v = hypothesis_rows(acquired, model.config, remapped, formula)
    memory = base.encode(model, torch.as_tensor(formula, device=device), base.place(v, device))
    return bags, torch.as_tensor(v["s_pmz"], device=device), memory


@torch.inference_mode()
def read_profile(out, available, device):
    start = perf_counter()
    _, packets = load_ready(out, available, profile=True)
    model, vocabulary = writer(device)
    bags, precursor, native_memory = native_memory_profile(out, model, vocabulary, device)
    scans = [s for b in packets for bag in b.scans for s in bag]
    scans.extend(s for bag in bags for s in bag)
    store = Peaks(out, np.unique(scans))
    baseline = json.loads((out / "profile.json").read_text())
    result = {}
    for arm in ARMS:
        graft = PeakGraft(model.config).to(device).eval()
        shot = out / f"{arm}.pt"
        require_digest(shot, json.loads((out / f"{arm}_fit.json").read_text())["checkpoint"])
        graft.load_state_dict(torch.load(shot, map_location="cpu", weights_only=True)["adapter"], strict=True)
        sampled = []
        for packet in packets:
            item, packed, _ = batch_recipe(model, store, packet, device, arm == ARMS[1])

            def score():
                memory = forward(graft, item, packed, base.encode(model, item.formula, item.evidence), stable_read=True)
                return base.read(model, item.groups, item.formula, *memory)

            if not torch.isfinite(score()).all():
                raise ValueError("Stable scoring emitted a nonfinite native likelihood")
            sampled.append(base.timing(score, 3))
        packed = store.batch(bags, device, released=arm == ARMS[1])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            native, _ = graft(*native_memory, precursor, **packed, stable_read=True)
        if not torch.isfinite(native).all():
            raise ValueError("Stable scoring emitted nonfinite native memory at the scoring width")
        ratios = [np.median(new["cuda_ms"]) / np.median(old["reference_read"]["cuda_ms"])
                  for new, old in zip(sampled, baseline["samples"][arm], strict=True)]
        historic = json.loads((base.ROOT / "origin118_read.json").read_text())["wall_s"]
        result[arm] = {"timings": sampled, "native_owners": len(bags),
                       "native_peak_max": int(np.diff(packed["bag_offsets"]).max()),
                       "read_gpu_s_upper": float(historic * max(1, max(ratios)) + 24)}
    # Count all leases already occupied, including the failed 100 s scoring lease.
    occupied = 11 + 39 + 38 + 100
    estimate = occupied + 20 + sum(entry["read_gpu_s_upper"] for entry in result.values())
    return {"projected": result, "gpu_s_upper": estimate, "prior_occupied_gpu_s": occupied,
            "approved_to_continue": bool(estimate <= 720), "wall_s": perf_counter() - start,
            "initial_profile": file_digest(out / "profile.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare-fit", "profile", "read-profile", "fit", "read"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if (args.stage in ("fit", "read")) != (args.arm is not None):
        parser.error("fit/read require exactly one --arm")
    available = bound_stage(args.out)
    start = perf_counter()
    with usage.Scope(interval=.05) as scope:
        torch.set_num_threads(2)
        if args.stage == "prepare-fit":
            output = prepare_fit(args.out, available)
            name = "parity"
        else:
            device = torch.device("cuda")
            torch.cuda.reset_peak_memory_stats(device)
            if args.stage == "profile":
                output, name = profile(args.out, available, device), "profile"
            elif args.stage == "read-profile":
                output, name = read_profile(args.out, available, device), "read_profile"
            else:
                profile_receipt = json.loads((args.out / "profile.json").read_text())
                if not profile_receipt["approved_to_continue"]:
                    raise ValueError("Measured cost requires lead approval")
                require_digest(args.out / "parity.json", profile_receipt["parity"])
                require_digest(args.out / "peak_input.json", profile_receipt["peak_input"])
                function = fit_arm if args.stage == "fit" else score_arm
                output = function(args.out, available, args.arm, device)
                name = f"{args.arm}_{args.stage}"
            output["device_peak_bytes"] = torch.cuda.max_memory_allocated(device)
    output |= {"usage": scope.report(), "main": usage.process(), "wall_s": perf_counter() - start}
    write_json(args.out / f"{name}.json", output)
    print(json.dumps({k: v for k, v in output.items() if k not in ("samples", "loss")}), flush=True)


if __name__ == "__main__":
    main()
