"""Fit the V4 natural-product Writer with frozen spectrum and posterior encoders."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.aligned.np_writer import NaturalProductWriter
from casmi.aligned.pack import ROLE_TRAIN, WriterPack
from casmi.aligned.wdata import BUCKETS as WRITER_BUCKETS
from casmi.aligned.wdata import Batches, Bucket, Shape, query_batches
from casmi.aligned.writer import config_of, context_fields, evidence_fields, teacher_sums
from casmi.aligned.wtrain import Recipe, _load_eval_analogs, write_grads
from casmi.checkpoint import save_atomic
from casmi.compile_cache import grant
from casmi.cuda_graph import GraphedStep, StaticBatch, compiled, prewarm, use_expandable_segments
from casmi.specworld.contracts import SpecAnalogBatch
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import FitThroughput, training_device
from casmi.training import EMA, Rewind, make_optimizers, set_lr_scale
from scripts.aligned.writer_v5_v4_roles import open_roles
from scripts.specworld import discrete_posterior as posterior
from scripts.specworld.evaluate_clean_writer import _open_fit
from scripts.specworld.flow_data import FlowData, _copy_roots
from scripts.frag_physics.roster import Inputs

ROOT = Path("data/tmp/np_denovo_20261128")
CLEAN = Path("data/tmp/writer_v5_v4_20261128")
POSTERIOR = Path("data/tmp/specworld_gen_v3_20261127/posterior-fit")
FORMAT = "casmi-np-denovo-v1"
SEED = 821
BUCKETS = tuple(replace(bucket, alone=0) for bucket in WRITER_BUCKETS)
DEV_BUCKETS = tuple(replace(bucket, queries=64) for bucket in BUCKETS)
PRIOR_MODULES = ("token", "position", "remaining", "decoder", "decoder_norm", "output")
TRAIN_MODULES = (*PRIOR_MODULES, "ctx_attn", "posterior_projection", "posterior_position", "posterior_norm")
DOSES = (12_000_000, 36_000_000)
SHARED_SPECTRAL_EPOCH = 5


class DroppedContextBucket(Bucket):
    @property
    def ctx_rows(self):
        return self.queries // 2


FIT_BUCKETS = tuple(DroppedContextBucket(b.length, b.queries, b.alone) for b in BUCKETS)


def _parameter_name(name):
    return name.split(".", 1)[0]


def open_writer(pack, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        _, checkpoint, _ = _open_fit(Inputs(), CLEAN / "fit")
        native = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        if tuple(native["vocab"]) != pack.vocab.tokens:
            raise ValueError("clean V5 checkpoint uses another Writer vocabulary")
        config = config_of(native["config"])
        model = NaturalProductWriter(config, pack.vocab)
        transferred = {k: v for k, v in native["model"].items() if _parameter_name(k) not in TRAIN_MODULES}
        load = model.load_state_dict(transferred, strict=False)
        if load.unexpected_keys or any(_parameter_name(k) not in TRAIN_MODULES for k in load.missing_keys):
            raise ValueError("clean V5 has an incompatible spectrum encoder")
    model.eval()
    return model.to(device), receipt.file_digest(checkpoint)


def open_posterior():
    flow = FlowData(analogs=False)
    checkpoint, manifest = posterior._checkpoint(POSTERIOR, flow)
    return posterior._model(checkpoint, manifest), manifest, flow


class ScanBank:
    """Reuse the resident V4 scan columns in their signed physical order."""

    def __init__(self, pack, flow, device):
        meta = json.loads((posterior.PACK / "pack.json").read_text())
        source = flow.graph_data.source.binding
        if any(meta["binding"][name] != source[name] for name in (
                "corpus", "raw_peak_receipt", "raw_ce", "packed_rows", "adduct_vocab")):
            raise ValueError("posterior scan bank belongs to another V4 corpus")

        def file(name):
            path = posterior.PACK / f"{name}.npy"
            if receipt.file_digest(path) != meta["files"][name]:
                raise ValueError(f"posterior scan column changed: {name}")
            return np.load(path, mmap_mode="r", allow_pickle=False)

        physical = file("scan_ids")
        if physical[0] != -1 or not np.array_equal(physical[1:], np.sort(flow.scans)):
            raise ValueError("posterior bank does not match the admitted scan tape")
        writer_ids = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
        if len(writer_ids) != len(pack.s_role):
            raise ValueError("writer scan projection differs from the signed fit role")
        use = (pack.s_role & ROLE_TRAIN) != 0
        held = pack.queries.filter(set="s1")
        for rows in held["spectra"].to_list():
            use[rows] = True
        fit_members = np.zeros(len(flow.owners), dtype=bool)
        fit_members[flow.fit] = True
        held_ids = held["spectra"].explode(empty_as_null=False).to_numpy()
        held_physical = writer_ids[held_ids]
        held_members = flow.scan_member[held_physical]
        roots, _ = _copy_roots(flow)
        fit_scans = flow.scans[fit_members[flow.scan_member[flow.scans]]]
        if ((held_members < 0).any()
                or np.intersect1d(flow.keys[flow.fit], flow.keys[held_members]).size
                or np.intersect1d(roots[fit_scans], roots[held_physical]).size):
            raise ValueError("the Writer selection role was exposed to the frozen posterior")
        wanted = writer_ids[use]
        ranks = np.searchsorted(physical, wanted)
        if (np.any(ranks >= len(physical)) or not np.array_equal(physical[ranks], wanted)
                or not np.array_equal(file("owner")[ranks], flow.scan_member[wanted])):
            raise ValueError("a Writer fit/selection scan is missing from V4")
        mapped = np.zeros(len(writer_ids) + 1, dtype=np.int32)
        mapped[np.flatnonzero(use) + 1] = ranks
        self.index = torch.from_numpy(mapped).to(device)

        def upload(name):
            values = file(name)
            if name in {"mz", "weight"}:
                values = values[:, :posterior.PEAKS]
            return torch.from_numpy(values.copy(order="C")).to(device)

        self.mz, self.weight, self.adduct, self.ce, self.pmz, self.polarity = (
            upload(name) for name in ("mz", "weight", "adduct", "ce", "pmz", "polarity")
        )
        self.lanes = torch.arange(posterior.SCANS, device=device).repeat_interleave(posterior.PEAKS)

    def batch(self, scan_rows):
        views = self.index[scan_rows[:, :posterior.SCANS] + 1]
        mz = self.mz[views].flatten(1)
        weight = self.weight[views].float()
        weight = (weight / weight.sum(-1, keepdim=True).clamp_min(1e-8)).flatten(1)
        return SpecAnalogBatch(mz, weight, self.lanes.expand_as(mz), weight > 0,
                               self.adduct[views].long(), self.ce[views],
                               self.pmz[views], self.polarity[views].long())


class WriterStep(GraphedStep):
    """Capture the full conditioned loss, standing gradients and optimizer update."""

    def __init__(self, model, loss, shape, device, pool, optimizer=None, ema=None):
        super().__init__(StaticBatch(shape, device), warmup=2, pool=pool)
        self.loss, self.optimizer, self.ema = loss, optimizer, ema
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.totals = torch.zeros(2, device=device, dtype=torch.float64)

    def _body(self):
        sums = self.loss(self.batch.views)
        if self.optimizer is not None:
            write_grads(self.params, sums[0] / sums[1].clamp_min(1))
            for opt in self.optimizer:
                opt.step()
            self.ema.update()
        self.totals.add_(sums.detach())


def spectral_loss(writer, conditioner, bank):
    fields = (*evidence_fields(writer.config), *context_fields(writer.config))

    def objective(batch):
        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            with torch.no_grad():
                _, probability = conditioner(bank.batch(batch["scan_rows"]), batch["formula"])
            logits = writer.conditioned_logits(batch["tokens"][:, :-1], batch["formula"],
                                               {name: batch[name] for name in fields}, probability)
        return teacher_sums(logits, batch["tokens"][:, 1:].long(), writer.config.pad).sum(0)

    return objective


def selection_batches(model, pack, donor_path):
    role = pack.queries.filter(set="s1")
    qid = role["qid"].to_list()
    store, selections = _load_eval_analogs(donor_path, "s1")
    if set(qid) != selections.keys():
        raise ValueError("selection analog tape differs from signed Writer selection")
    batches = query_batches(
        pack, model.config, [np.asarray(s, np.int64) for s in role["spectra"]],
        role["mol"].to_numpy(), DEV_BUCKETS, analogs=(store, [selections[q] for q in qid]),
        analog_adduct_lines=model.adduct_line.cpu().numpy(), scan_rows=True,
    )
    if sum(len(part) for _, _, part in batches) != len(qid):
        raise ValueError("selection owner unavailable to the supported Writer grammar")
    return [(bucket, buf) for bucket, buf, _ in batches]


def fit(args, scope):
    from scripts.specworld.np_denovo_donors import open_far_analogs

    began = time.perf_counter()
    native_roles = CLEAN / "roles-fit"
    open_roles(native_roles)
    donor_path = args.donors / "analog"
    donors = open_far_analogs(native_roles, donor_path)
    pack = WriterPack(native_roles / "pack")
    device = training_device()
    model, clean_checkpoint = open_writer(pack, device)
    conditioner, frozen, flow = open_posterior()
    bank = ScanBank(pack, flow, device)
    del flow
    conditioner.to(device)
    custody_wall_s = time.perf_counter() - began
    role_binding = {
        "native_roles": receipt.file_digest(native_roles / "roles.json"),
        "clean_writer": clean_checkpoint, "donors": donors,
        "posterior": frozen["outputs"]["posterior_checkpoint"],
    }
    if args.prior:
        from scripts.specworld.np_denovo_roles import open_roles as open_formula_roles

        open_formula_roles(args.formula_roles, writer_roles=native_roles)
        role_digest = receipt.file_digest(args.formula_roles / "roles.json")
        prior_stamp = json.loads((args.prior.parent / "prior.json").read_text())
        prior = torch.load(args.prior, map_location="cpu", mmap=True, weights_only=True)
        if (prior.get("format") != FORMAT or prior.get("phase") != "prior"
                or prior["clean_writer"] != clean_checkpoint
                or tuple(prior["vocab"]) != pack.vocab.tokens or not prior.get("dose_complete")
                or prior.get("tokens") not in DOSES or prior.get("roles") != role_digest
                or prior_stamp.get("checkpoints", {}).get(str(prior["tokens"])) != receipt.file_digest(args.prior)):
            raise ValueError("spectral fit requires an admitted complete graph-only dose")
        allowed = {n for n, _ in model.named_parameters() if _parameter_name(n) in PRIOR_MODULES}
        if set(prior["trained"]) != allowed:
            raise ValueError("prior checkpoint trained another decoder")
        model.load_state_dict(prior["trained"], strict=False)
        role_binding["prior"] = {"checkpoint": receipt.file_digest(args.prior), "roles": role_digest,
                                 "population": prior["population"], "tokens": prior["tokens"]}
        del prior
    binding = {"format": FORMAT, "phase": "spectral", "roles": role_binding,
               "config": asdict(model.config), "vocab": pack.vocab.tokens, "seed": SEED}
    for name, param in model.named_parameters():
        param.requires_grad_(_parameter_name(name) in TRAIN_MODULES)
        if param.requires_grad:
            param.grad = torch.zeros_like(param)

    recipe = Recipe(lr=3e-4, muon_lr=.003, warmup=300, ema_steps=500)
    params = [p for p in model.parameters() if p.requires_grad]
    opts = make_optimizers(model, [p for p in model.hidden_matrices() if p.requires_grad], recipe)
    ema = EMA(params, 1 - 1 / recipe.ema_steps)
    last = args.out / "last.pt"
    report_path = args.out / ("profile.json" if args.mode == "profile" else "fit.json")
    if report_path.exists():
        released = json.loads(report_path.read_text())
        if any(released.get(k) != v for k, v in (binding | {"vocab": list(binding["vocab"])}).items()):
            raise ValueError("existing spectral run binds another recipe or role")
        if released.get("plateau"):
            if released["checkpoint"] != receipt.file_digest(args.out / "best.pt"):
                raise ValueError("published spectral checkpoint changed")
            return
    step, best, plateau_anchor, stale = 0, math.inf, math.inf, 0
    reads = []
    if last.exists():
        old = torch.load(last, map_location=device, weights_only=True)
        if old["binding"] != binding:
            raise ValueError("spectral resume binding changed")
        model.load_state_dict(old["model"])
        for opt, state in zip(opts, old["optimizer"], strict=True):
            opt.load_state_dict(state)
        ema.load_state_dict(old["ema"])
        step, best, plateau_anchor, stale, reads = (old[k] for k in
                                                  ("step", "best", "plateau_anchor", "stale", "reads"))
        del old

    def stream(start):
        return Batches(pack.path, model.config, FIT_BUCKETS, SEED, start=start, analog_store=donor_path,
                       ce_drop_p=.35, single_scan_p=.15, aug_rate=.65, owner_epochs=True,
                       analog_adduct_lines=model.adduct_line.cpu().numpy(), scan_rows=True,
                       certified_analogs=True)

    data = stream(step)
    owner_epoch = data.prepare_owner_epoch(pack)
    steps_per_epoch = owner_epoch.steps
    train_steps = []
    pool = torch.cuda.graph_pool_handle()
    warm_data = {}
    for i in range(step, step + steps_per_epoch):
        bucket, buf = data.batch(i)
        warm_data.setdefault(bucket, buf)
        if len(warm_data) == np.count_nonzero(owner_epoch.bucket_steps):
            break
    del data
    objective = compiled(spectral_loss(model, conditioner, bank), variants=2 * len(BUCKETS), dynamic=False)
    for bucket in FIT_BUCKETS:
        train_steps.append(WriterStep(model, objective, Shape(bucket, model.config, True),
                                      device, lambda: pool, opts, ema))
    rewind = Rewind(params, opts, [ema])
    prewarm([(train_steps[b], buf) for b, buf in sorted(warm_data.items())])
    rewind.restore()
    del rewind, warm_data

    dev = selection_batches(model, pack, donor_path)
    dev_steps = [WriterStep(model, objective, Shape(b, model.config, True), device, lambda: pool)
                 for b in DEV_BUCKETS]

    @torch.no_grad()
    def read():
        for node in dev_steps:
            node.totals.zero_()
        for b, buf in dev:
            dev_steps[b](buf)
        sums = torch.stack([node.totals for node in dev_steps]).sum(0).cpu().numpy()
        loss = float(sums[0] / sums[1])
        if not math.isfinite(loss):
            raise FloatingPointError("non-finite Writer held likelihood")
        return loss

    with torch.no_grad():
        examples = {b: buf for b, buf in reversed(dev)}
        prewarm([(dev_steps[b], buf) for b, buf in sorted(examples.items())])
    warmup_wall_s = time.perf_counter() - began - custody_wall_s
    print(json.dumps({"custody_wall_s": custody_wall_s, "capture_wall_s": warmup_wall_s}), flush=True)
    loaded = torch.utils.data.DataLoader(
        stream(step), batch_size=None, num_workers=args.workers, prefetch_factor=3, pin_memory=True,
        multiprocessing_context="forkserver",
    )
    loader_started = time.perf_counter()
    cursor = iter(loaded)
    first_batch = next(cursor)
    first_batch_wall_s = time.perf_counter() - loader_started
    horizon = step + (128 if args.mode == "profile" else args.epochs * steps_per_epoch)
    first_epoch_wall = None
    plateau = False
    read_elapsed = 0.
    update_elapsed = 0.
    loader_elapsed = 0.
    windows = []
    with FitThroughput() as throughput:
        for start in range(step, horizon, steps_per_epoch):
            stop = min(start + steps_per_epoch, horizon)
            start_wall = time.perf_counter()
            window_start = time.monotonic()
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            interval_loader_s = 0.
            while step < stop:
                fetch = time.perf_counter()
                b, buf = first_batch if first_batch is not None else next(cursor)
                first_batch = None
                interval_loader_s += time.perf_counter() - fetch
                set_lr_scale(opts, min(1., (step + 1) / recipe.warmup))
                train_steps[b](buf)
                step += 1
            end.record()
            end.synchronize()
            update_wall_s = time.perf_counter() - start_wall
            update_elapsed += update_wall_s
            loader_elapsed += interval_loader_s
            windows.append((window_start, update_wall_s, stop - start, begin.elapsed_time(end)))
            throughput.record_interval(start_wall, begin, end, stop - start)
            if first_epoch_wall is None and stop - start == steps_per_epoch:
                first_epoch_wall = time.perf_counter() - start_wall
            held_started = time.perf_counter()
            with ema.applied():
                loss = read()
                if loss < best and args.mode != "profile":
                    save_atomic(binding | {"model": model.state_dict(), "step": step, "held_loss": loss},
                                args.out / "best.pt")
                if step == SHARED_SPECTRAL_EPOCH * steps_per_epoch and args.mode != "profile":
                    save_atomic(binding | {"model": model.state_dict(), "step": step, "held_loss": loss},
                                args.out / "shared-dose.pt")
            best = min(best, loss)
            if loss < plateau_anchor - .002:
                plateau_anchor, stale = loss, 0
            else:
                stale += 1
            plateau = step >= 5 * steps_per_epoch and stale >= 4
            held_wall_s = time.perf_counter() - held_started
            read_elapsed += held_wall_s
            row = {"step": step, "held_loss": loss, "plateau": plateau,
                   "update_wall_s": update_wall_s, "held_wall_s": held_wall_s,
                   "loader_wait_s": interval_loader_s}
            reads.append(row)
            print(json.dumps(row), flush=True)
            if args.mode != "profile" and not plateau:
                save_atomic({"binding": binding, "model": model.state_dict(),
                             "optimizer": [o.state_dict() for o in opts], "ema": ema.state_dict(),
                             "step": step, "best": best, "plateau_anchor": plateau_anchor,
                             "stale": stale, "reads": reads}, last)
            if plateau:
                break
        metrics = throughput.report(owner_epoch.visits_before(step), owner_epoch.owners,
                                    profile=args.mode == "profile", completed_v4_epoch=step >= steps_per_epoch)
        warm = throughput.packed_report(windows)
    warm_ms = metrics["warm_wall_ms"]
    projected = steps_per_epoch * warm_ms / 1000
    metrics.update(warm, steps_per_epoch=steps_per_epoch, first_epoch_wall_s=first_epoch_wall,
                   projected_epoch_s=projected, unsupported=owner_epoch.unsupported_owners,
                   throughput_target_met=(first_epoch_wall or projected) <= 720
                   and (warm["warm_gpu_busy_pct"] or 0.) >= 70)
    report = binding | {"steps": step, "reads": reads, "best_loss": best, "plateau": plateau,
                        "performance": metrics, "scope": scope.report(),
                        "wall_s_by_stage": {"custody": custody_wall_s, "capture": warmup_wall_s,
                                            "loader_startup": first_batch_wall_s,
                                            "loader_wait_within_updates": loader_elapsed,
                                            "updates": update_elapsed, "held": read_elapsed,
                                            "total": time.perf_counter() - began}}
    if plateau:
        report["checkpoint"] = receipt.file_digest(args.out / "best.pt")
        report["shared_dose_checkpoint"] = receipt.file_digest(args.out / "shared-dose.pt")
    receipt.write(report_path, report)
    print(json.dumps({key: report[key] for key in ("steps", "plateau", "performance", "wall_s_by_stage")}),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "fit"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--donors", type=Path, default=ROOT)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--formula-roles", type=Path, default=ROOT / "roles")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=2, help="complete measured passes per queue attempt")
    args = parser.parse_args()
    if not os.getenv("MLQ_JOB_ID") or not 0 < args.workers < grant() or args.epochs < 1:
        parser.error("requires a GPU queue scope and one granted CPU besides loader workers")
    for name in ("out", "donors", "prior", "formula_roles"):
        if (value := getattr(args, name)) is not None:
            setattr(args, name, check_unsealed(value))
    use_expandable_segments()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lease").open("a") as lease, usage.Scope(whole=True) as scope:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args, scope)


if __name__ == "__main__":
    main()
