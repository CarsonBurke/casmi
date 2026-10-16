"""Full-exposure adapter training and full-denominator candidate evaluation."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler

from casmi.action_evidence.data import load_groups, sha256, write_json
from casmi.action_evidence.device import require_cuda_bf16
from casmi.action_evidence.materialize import PEAK_CAP, ObservationStore
from casmi.action_evidence.model import ActionEvidence, EvidenceConfig
from casmi.checkpoint import save_atomic


class FrozenStore:
    def __init__(self, packet: Path):
        self.packet = packet
        self.manifest = json.loads((packet / "frozen/manifest.json").read_text())
        if self.manifest["packet_sha256"] != sha256(packet / "manifest.json"):
            raise ValueError("frozen states belong to another population")
        smiles = pl.read_parquet(packet / "molecules.parquet")["smiles"].to_list()
        self.index = {s: i for i, s in enumerate(smiles)}
        self.arrays = {name: np.load(packet / "frozen" / f"{name}.npy", mmap_mode="r")
                       for name in ("frozen", "lo", "hi", "formulas", "masses", "counts", "status")}
        self.fragments, self.dimension = self.arrays["frozen"].shape[1:]
        population = json.loads((packet / "manifest.json").read_text())
        self.base = None
        if "base_frozen_packet" in population:
            base = Path(population["base_frozen_packet"])
            if sha256(base / "frozen/manifest.json") != population["base_frozen_sha256"]:
                raise ValueError("immutable base chemistry cache changed")
            self.base = FrozenStore(base)
            if (self.fragments != self.base.fragments or self.dimension != self.base.dimension
                    or self.manifest["checkpoint_sha256"] != self.base.manifest["checkpoint_sha256"]):
                raise ValueError("repair cache must retain the base encoder, dimensions and support budget")

    def contains(self, smiles):
        return smiles in self.index or (self.base is not None and self.base.contains(smiles))

    def count(self, smiles):
        if smiles in self.index:
            return int(self.arrays["counts"][self.index[smiles]])
        return self.base.count(smiles) if self.base is not None else 0

    def verify(self):
        if self.base is not None:
            self.base.verify()
        for name, expected in self.manifest["files"].items():
            if sha256(self.packet / "frozen" / name) != expected:
                raise ValueError(f"frozen state bytes changed: {name}")

    def molecule(self, smiles, include_member=True, include_frozen=True):
        if smiles not in self.index:
            return self.base.molecule(smiles, include_member, include_frozen) if self.base is not None else None
        i = self.index[smiles]
        count = int(self.arrays["counts"][i])
        if not count:
            return None
        lo, hi = self.arrays["lo"][i, :count], self.arrays["hi"][i, :count]
        result = {"lo": lo, "hi": hi,
                "formulas": self.arrays["formulas"][i, :count], "masses": self.arrays["masses"][i, :count],
                }
        if include_frozen:
            result["frozen"] = np.array(self.arrays["frozen"][i, :count])
        if include_member:
            bits = np.arange(128, dtype=np.uint64)
            member = np.where(bits[None] < 64, (lo[:, None] >> np.minimum(bits, 63)[None]) & 1,
                              (hi[:, None] >> np.maximum(bits.astype(np.int64) - 64, 0).astype(np.uint64)[None]) & 1)
            result["member"] = member.astype(bool)
        return result


def distinct_candidates(rows):
    seen, result = set(), []
    for row in rows:
        key = row["metric_key"]
        if key is not None and key not in seen:
            result.append(row)
            seen.add(key)
    return result


def features(store, observations, query_id, candidates, spec_ids, candidates_cap, acquisitions_cap, broken=False,
             baseline=None, acquisition_start=0):
    k, r, f, d = candidates_cap, acquisitions_cap, store.fragments, store.dimension
    out = {"frozen": np.zeros((k, f, d), np.float16),
           "lo": np.zeros((k, f), np.int64), "hi": np.zeros((k, f), np.int64),
           "evidence": np.zeros((k, r, f, 8), np.float32), "valid": np.zeros((k, f), bool),
           "acquisition_valid": np.zeros(r, bool), "candidate_valid": np.zeros(k, bool)}
    out.update({"peaks": np.zeros((r, PEAK_CAP, 4), np.float32), "peak_valid": np.zeros((r, PEAK_CAP), bool),
                "ion": np.zeros((k, r, f, PEAK_CAP), np.uint8),
                "mass_error": np.zeros((k, r, f, PEAK_CAP), np.float16)})
    out["acquisition_valid"][:len(spec_ids)] = observations.valid(query_id, spec_ids)
    if baseline is not None:
        likelihood, supported = baseline.lookup(query_id, candidates, spec_ids, acquisition_start)
        if likelihood.shape != (len(candidates), len(spec_ids)) or supported.shape != likelihood.shape:
            raise ValueError("baseline occurrence shape differs")
        if not np.isfinite(likelihood[supported]).all():
            raise ValueError("supported baseline likelihood is nonfinite")
        out["baseline_ll"] = np.zeros((k, r), np.float32)
        out["baseline_valid"] = np.zeros((k, r), bool)
        out["baseline_ll"][:len(candidates), :len(spec_ids)] = np.where(supported, likelihood, 0)
        out["baseline_valid"][:len(candidates), :len(spec_ids)] = supported
        out["candidate_valid"] = out["baseline_valid"].any(-1)
    for a, spec_id in enumerate(spec_ids):
        i = observations.spectrum_index[spec_id]
        out["peaks"][a] = observations.peaks[i]
        out["peak_valid"][a] = observations.peak_valid[i]
    for c, row in enumerate(candidates):
        mol = store.molecule(row["smiles"], include_member=False)
        if mol is None:
            continue
        count = len(mol["frozen"])
        observation = np.asarray(observations.get(query_id, row["smiles"], spec_ids)[:, :count], np.float32)
        for a, spec_id in enumerate(spec_ids):
            edges = observations.assignments(query_id, row["smiles"], spec_id)
            fragment_indices = edges["fragment"].astype(np.int64)
            if broken:
            # Trained correspondence-break control. This tests reliance on chemical
            # observation correspondence, not specifically the relation mechanism.
                key = f"action-evidence-correspondence-v1:{query_id}:{spec_id}".encode()
                order = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8])).permutation(count)
                observation[a] = observation[a, order]
                inverse = np.empty(count, np.int64)
                inverse[order] = np.arange(count)
                fragment_indices = inverse[fragment_indices]
            out["ion"][c, a, fragment_indices, edges["peak"]] = edges["ion"] + 1
            out["mass_error"][c, a, fragment_indices, edges["peak"]] = edges["error"]
        out["frozen"][c, :count] = mol["frozen"]
        out["lo"][c, :count] = mol["lo"].view(np.int64)
        out["hi"][c, :count] = mol["hi"].view(np.int64)
        out["evidence"][c, :len(spec_ids), :count] = observation
        out["valid"][c, :count] = True
        if baseline is None:
            out["candidate_valid"][c] = out["acquisition_valid"].any()
    return out


class Episodes(Dataset):
    def __init__(self, packet, spectra_path, broken, baseline_path=None, training_view=None):
        self.store = FrozenStore(packet)
        self.observations = ObservationStore(packet)
        self.baseline = load_baseline(baseline_path, packet) if baseline_path is not None else None
        queries, groups = load_groups(packet)
        self.training_view = training_view
        if training_view is not None:
            training_view.verify()
            expected = {q["query_id"] for q in queries if q["split"] == "train"}
            if set(training_view.groups) != expected:
                raise ValueError("training view must retain every training query and no evaluation query")
        manifest = json.loads((packet / "manifest.json").read_text())
        self.k, self.r = manifest["negative_count"] + 1, manifest["acquisition_window"]
        if training_view is not None:
            selected_capacity = max((len(distinct_candidates(rows)) for rows in training_view.groups.values()), default=0)
            if not 0 < selected_capacity <= self.k:
                raise ValueError("training candidates exceed the population's declared candidate capacity")
            self.k = selected_capacity
        self.broken = broken
        self.episodes, self.skipped = [], {"truth_unrepresentable": 0, "no_rival": 0}
        for query in queries:
            if query["split"] != "train":
                continue
            rows = distinct_candidates((training_view.groups if training_view is not None else groups)[query["query_id"]])
            if len(rows) > self.k:
                raise ValueError("training candidates exceed the population's declared candidate capacity")
            positives = [i for i, row in enumerate(rows) if row["metric_key"] == query["truth_key"]]
            if not positives or not self.store.count(rows[positives[0]]["smiles"]):
                self.skipped["truth_unrepresentable"] += 1
                continue
            if sum(self.store.count(row["smiles"]) > 0 for row in rows) < 2:
                self.skipped["no_rival"] += 1
                continue
            usable = []
            for start in range(0, len(query["spectra"]), self.r):
                specs = query["spectra"][start:start + self.r]
                if self.baseline is not None:
                    _, support = self.baseline.lookup(query["query_id"], rows, specs, start)
                    if not support[positives[0]].any() or support.any(-1).sum() < 2:
                        continue
                usable.append((start, specs))
            if self.baseline is not None and not usable:
                self.skipped["baseline_no_eligible_window"] = self.skipped.get("baseline_no_eligible_window", 0) + 1
            for start, specs in usable:
                self.episodes.append((query["query_id"], rows, specs, positives[0], 1 / len(usable), start))
        self.identities = len({episode[0] for episode in self.episodes})

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, index):
        query_id, rows, specs, target, weight, start = self.episodes[index]
        result = features(self.store, self.observations, query_id, rows, specs, self.k, self.r, self.broken,
                          self.baseline, start)
        result["target"] = np.int64(target)
        result["weight"] = np.float32(weight)
        return result


def load_baseline(path, packet):
    from casmi.action_evidence.baseline import BaselineScores
    return BaselineScores(Path(path), packet)


def baseline_binding(baseline):
    if sha256(baseline.manifest_path) != baseline.manifest_sha256:
        raise ValueError("baseline marker changed after lookup loading")
    return {"path": str(baseline.directory.resolve()), "complete_sha256": baseline.manifest_sha256}


def anchored_mean(delta, local, batch):
    support = batch["baseline_valid"]
    baseline = torch.where(support, batch["baseline_ll"].detach(), 0)
    residual_support = support & batch["acquisition_valid"][:, None, :] & batch["valid"].any(-1)[..., None]
    delta = torch.where(residual_support, delta, 0)
    local = torch.where(residual_support[..., None], local, 0)
    weight = support.float() / support.sum(-1, keepdim=True).clamp_min(1)
    scores = ((baseline + delta) * weight).sum(-1)
    return scores.masked_fill(~support.any(-1), -torch.inf), (local * weight[..., None]).sum(2)


def candidate_scores(model, batch):
    if model is None:
        zero = torch.zeros_like(batch["baseline_ll"])
        local = zero[..., None].expand(*zero.shape, batch["valid"].shape[-1])
        return anchored_mean(zero, local, batch)
    frozen, evidence = batch["frozen"], batch["evidence"]
    b, k, r, f, _ = evidence.shape
    d = frozen.shape[-1]
    # Atom masks are cached once per molecule. Compute exact bounded-set relations
    # on device once per candidate, sharing them across all acquisitions. Storing
    # these dense matrices for every molecule would dwarf the frozen state cache.
    bits = torch.arange(128, device=frozen.device)
    word = torch.where(bits < 64, batch["lo"][..., None], batch["hi"][..., None])
    member = ((word >> (bits % 64)) & 1).float()
    with torch.autocast("cuda", enabled=False):
        overlap = member @ member.transpose(-1, -2)
        size = member.sum(-1)
        union = size[..., :, None] + size[..., None, :] - overlap
        n_atoms = member.amax(-2).sum(-1)
        relation = torch.stack([overlap / union.clamp_min(1),
                                (overlap == torch.minimum(size[..., :, None], size[..., None, :])).float(),
                                ((overlap == 0) & (union == n_atoms[..., None, None])).float()], -1)
    out = model(frozen[:, :, None].expand(-1, -1, r, -1, -1).reshape(b * k * r, f, d),
                evidence.reshape(b * k * r, f, 8),
                relation[:, :, None].expand(-1, -1, r, -1, -1, -1).reshape(b * k * r, f, f, 3),
                batch["valid"][:, :, None].expand(-1, -1, r, -1).reshape(b * k * r, f),
                batch["peaks"][:, None].expand(-1, k, -1, -1, -1).reshape(b * k * r, PEAK_CAP, 4),
                batch["peak_valid"][:, None].expand(-1, k, -1, -1).reshape(b * k * r, PEAK_CAP),
                batch["ion"].reshape(b * k * r, f, PEAK_CAP),
                batch["mass_error"].reshape(b * k * r, f, PEAK_CAP))
    if model.cfg.residual:
        return anchored_mean(out["score"].view(b, k, r), out["local"].view(b, k, r, f), batch)
    valid_acq = batch["acquisition_valid"].float()
    weight = valid_acq[:, None, :] / valid_acq.sum(-1)[:, None, None].clamp_min(1)
    scores = (out["score"].view(b, k, r) * weight).sum(-1)
    local = (out["local"].view(b, k, r, f) * weight[..., None]).sum(2)
    return scores.masked_fill(~batch["candidate_valid"], -torch.inf), local


def training_epoch_metrics(epoch, objective_sum, query_windows, optimizer_steps, elapsed_seconds, previous):
    """Describe completed training exposure; never select a checkpoint from these values."""
    if query_windows <= 0 or optimizer_steps <= 0 or elapsed_seconds <= 0:
        raise ValueError("epoch metrics require positive completed exposure and elapsed time")
    return {"epoch": epoch, "loss": objective_sum / query_windows,
            "query_windows": query_windows, "optimizer_steps": optimizer_steps,
            "cumulative_optimizer_steps": sum(row["optimizer_steps"] for row in previous) + optimizer_steps,
            "epoch_compute_seconds": elapsed_seconds,
            "query_windows_per_second": query_windows / elapsed_seconds}


def train(packet: Path, spectra_path: Path, config_path: Path, out: Path, variant: str, session_minutes: float = 0.,
          baseline_path: Path | None = None, training_view_path: Path | None = None):
    if session_minutes < 0:
        raise ValueError("session minutes cannot be negative")
    config = json.loads(config_path.read_text())
    if variant not in {"relational", "no-pairwise-bias", "correspondence-broken", "structure-only",
                       "residual-full", "residual-summary-only"}:
        raise ValueError("unknown training variant; baseline requires no training")
    residual = variant.startswith("residual-")
    if residual != (baseline_path is not None):
        raise ValueError("residual variants require an explicit baseline; absolute variants do not")
    training_view = None
    if training_view_path is not None:
        if not residual:
            raise ValueError("training views currently require a residual variant and its explicit baseline")
        from casmi.action_evidence.rival_selection import TrainingView

        training_view = TrainingView.load(training_view_path, packet, baseline_path)
    require_cuda_bf16()
    dataset = Episodes(packet, spectra_path, variant == "correspondence-broken", baseline_path, training_view)
    if training_view is not None and dataset.identities != len(training_view.groups):
        raise ValueError("training view lost an identity through chemistry or acquisition support")
    dataset.store.verify()
    dataset.observations.verify()
    if not len(dataset):
        raise ValueError("no eligible complete training episodes")
    cfg = EvidenceConfig(frozen_dim=dataset.store.dimension, relations=variant != "no-pairwise-bias",
                         structure_only=variant == "structure-only", residual=residual,
                         peak_messages=variant != "residual-summary-only", **config["model"])
    torch.manual_seed(0)  # One matched initialization across contrasts; no seed sweep.
    model = ActionEvidence(cfg).cuda()
    compiled = torch.compile(lambda batch: candidate_scores(model, batch), mode="reduce-overhead", fullgraph=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"], fused=True)
    sampler_generator = torch.Generator().manual_seed(0)
    sampler = RandomSampler(dataset, generator=sampler_generator)
    loader = DataLoader(dataset, batch_size=config["query_windows_per_batch"], sampler=sampler,
                        num_workers=config["workers"], pin_memory=True, drop_last=False,
                        persistent_workers=config["workers"] > 0,
                        generator=torch.Generator().manual_seed(1))
    receipt = {"recipe": config, "variant": variant, "episodes_per_epoch": len(dataset),
               "skipped_training": dataset.skipped, "population_sha256": sha256(packet / "manifest.json"),
               "frozen_sha256": sha256(packet / "frozen/manifest.json"), "selection": "fixed-exposure-final",
               "frozen_encoder_checkpoint_sha256": dataset.store.manifest["checkpoint_sha256"],
               "observations_sha256": sha256(packet / "observations/manifest.json"),
               "model": asdict(cfg), "epochs": [], "evaluation_truth_inserted": False}
    receipt["training_metric_identities"] = dataset.identities
    if training_view is not None:
        receipt["training_view"] = training_view.binding
        receipt["training_view_statistics"] = training_view.stats
        receipt["training_candidate_capacity"] = dataset.k
    receipt["weighting"] = "equal metric identity; each identity's acquisition windows sum to one"
    receipt["training_curve"] = {
        "loss": "online identity-weighted candidate cross entropy; changing model within each epoch",
        "timing": "synchronized loader, transfer, compile, forward/backward, optimizer and finite checks; excludes checkpoint publication",
        "selection": "all configured epochs complete; final checkpoint only; no evaluation labels used"}
    receipt["code"] = {str(path): sha256(path) for path in Path(__file__).parent.glob("*.py")}
    receipt["config_sha256"] = sha256(config_path)
    if residual:
        receipt["baseline"] = {**baseline_binding(dataset.baseline), "coefficient": 1.,
            "residual_initialization": "exact-zero final projection weight and bias",
            "support": "baseline occurrence support; unsupported residual contributes zero",
            "evaluation_scope": "previously inspected128 queries; exploratory dev64/test64 roles"}
    plan = {key: value for key, value in receipt.items() if key != "epochs"}
    plan["resume_contract"] = "atomic complete-epoch model/optimizer/CPU-CUDA-RNG/independent-sampler state"
    if (out / "plan.json").exists():
        if json.loads((out / "plan.json").read_text()) != plan:
            raise ValueError("training resume requires the exact immutable recipe, code and sources")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("unbound existing training files; preserve them and choose a fresh run")
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "plan.json", plan)
    if (out / "final.pt").exists():
        completed = torch.load(out / "final.pt", map_location="cuda", weights_only=False)
        model.load_state_dict(completed["model"])
        if not torch.isfinite(torch.stack(torch._foreach_norm(list(model.parameters())))).all().item():
            raise ValueError("nonfinite completed checkpoint; publication refused")
        publish_training_completion(out, plan, completed)
        return
    start_epoch = 0
    if (out / "last.pt").exists():
        previous = torch.load(out / "last.pt", map_location="cuda", weights_only=False)
        if previous["plan_sha256"] != sha256(out / "plan.json"):
            raise ValueError("last checkpoint does not match the immutable run plan")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        sampler_generator.set_state(previous["sampler_rng"].cpu())
        torch.set_rng_state(previous["cpu_rng"].cpu())
        torch.cuda.set_rng_state(previous["cuda_rng"].cpu(), device="cuda")
        receipt = previous["receipt"]
        start_epoch = int(previous["completed_epochs"])
        if start_epoch != len(receipt["epochs"]) or not 0 <= start_epoch <= config["epochs"]:
            raise ValueError("invalid complete-epoch resume cursor")
    started = time.monotonic()
    for epoch in range(start_epoch, config["epochs"]):
        epoch_started, optimizer_steps = time.monotonic(), 0
        total = torch.zeros(2, device="cuda")
        for raw in loader:
            batch = {name: value.cuda(non_blocking=True) for name, value in raw.items()}
            torch.compiler.cudagraph_mark_step_begin()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores, _ = compiled(batch)
                per_window = F.cross_entropy(scores, batch["target"], reduction="none")
                loss = (per_window * batch["weight"]).mean() * (len(dataset) / dataset.identities)
            torch._assert_async(torch.isfinite(loss), "nonfinite action-evidence training loss")
            loss.backward()
            optimizer.step()
            optimizer_steps += 1
            total += torch.stack([loss.detach() * len(batch["target"]), loss.new_tensor(len(batch["target"]))])
        values = total.cpu().tolist()
        params = list(model.parameters())
        gradients = [p.grad for p in params if p.grad is not None]
        with torch.no_grad():
            parameter_norms = torch.stack(torch._foreach_norm(params))
            gradient_norms = torch.stack(torch._foreach_norm(gradients))
            if not (torch.isfinite(parameter_norms).all() & torch.isfinite(gradient_norms).all()).item():
                raise ValueError("nonfinite parameters or gradients; checkpoint publication refused")
        receipt["epochs"].append(training_epoch_metrics(
            epoch + 1, values[0], int(values[1]), optimizer_steps,
            time.monotonic() - epoch_started, receipt["epochs"]))
        if dataset.baseline is not None:
            baseline_binding(dataset.baseline)
        if dataset.training_view is not None:
            dataset.training_view.verify()
        save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "sampler_rng": sampler_generator.get_state(), "cpu_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state(device="cuda"),
                     "completed_epochs": epoch + 1, "config": asdict(cfg), "receipt": receipt,
                     "plan_sha256": sha256(out / "plan.json")}, out / "last.pt")
        write_json(out / "receipt.json", receipt)
        if session_minutes and time.monotonic() - started >= session_minutes * 60 and epoch + 1 < config["epochs"]:
            write_json(out / "session.json", {"status": "resumable_epoch_boundary", "completed_epochs": epoch + 1,
                                              "planned_epochs": config["epochs"],
                                              "checkpoint_sha256": sha256(out / "last.pt")})
            return
    completed = {"model": model.state_dict(), "config": asdict(cfg), "receipt": receipt,
                 "plan_sha256": sha256(out / "plan.json")}
    save_atomic(completed, out / "final.pt")
    publish_training_completion(out, plan, completed)


def publish_training_completion(out, plan, completed):
    """Recover the atomic final-checkpoint → metadata publication gap without retraining."""
    if completed["plan_sha256"] != sha256(out / "plan.json"):
        raise ValueError("completed checkpoint belongs to another run plan")
    receipt = completed["receipt"]
    if "training_view" in receipt:
        from casmi.action_evidence.rival_selection import verify_training_view_binding

        verify_training_view_binding(receipt["training_view"])
    if "baseline" in receipt and sha256(Path(receipt["baseline"]["path"]) / "complete.json") != receipt["baseline"]["complete_sha256"]:
        raise ValueError("baseline marker changed before training completion")
    if completed["config"] != receipt["model"]:
        raise ValueError("completed checkpoint architecture differs from its training receipt")
    if any(receipt.get(key) != value for key, value in plan.items() if key != "resume_contract"):
        raise ValueError("completed checkpoint receipt differs from its immutable plan")
    epochs = plan["recipe"]["epochs"]
    if [row["epoch"] for row in receipt["epochs"]] != list(range(1, epochs + 1)):
        raise ValueError("cannot publish an incomplete fixed-exposure training recipe")
    write_json(out / "receipt.json", receipt)
    completion = {"checkpoint_sha256": sha256(out / "final.pt"),
                  "receipt_sha256": sha256(out / "receipt.json")}
    if (out / "checkpoint.json").exists() and json.loads((out / "checkpoint.json").read_text()) != completion:
        raise ValueError("published completion binding changed")
    write_json(out / "checkpoint.json", completion)
    write_json(out / "session.json", {"status": "complete", "completed_epochs": epochs})


def ranking_metrics(queries, rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["query_id"], []).append(row)
    values = []
    for query in queries:
        if query["split"] == "train":
            continue
        ranked = sorted(grouped.get(query["query_id"], []),
                        key=lambda row: (-row["action_score"], row["metric_key"]))
        keys = [row["metric_key"] for row in ranked]
        truth = query["truth_key"]
        rank = keys.index(truth) + 1 if truth in keys else None
        # An unrepresentable truth cannot receive a fortunate arbitrary tie rank.
        supported_truth = any(row["metric_key"] == truth and row["supported"] for row in ranked)
        values.append({"query_id": query["query_id"], "cell": query["cell"],
                       "rr": 1 / rank if rank and supported_truth else 0., "pool_recall": truth in keys,
                       "rr25": 1 / rank if rank and rank <= 25 and supported_truth else 0.,
                       "top1": bool(rank == 1 and supported_truth), "supported_truth": supported_truth})
    return values


def score(packet: Path, spectra_path: Path, checkpoint: Path, out: Path, baseline_path: Path | None = None):
    require_cuda_bf16()
    if out.exists():
        raise FileExistsError(out)
    state = torch.load(checkpoint, map_location="cuda", weights_only=False)
    if "training_view" in state["receipt"]:
        from casmi.action_evidence.rival_selection import verify_training_view_binding

        verify_training_view_binding(state["receipt"]["training_view"])
    residual = state["config"].get("residual", False)
    baseline = None
    if residual:
        binding = state["receipt"]["baseline"]
        baseline_path = Path(baseline_path or binding["path"]).resolve()
        if (str(baseline_path) != binding["path"]
                or sha256(baseline_path / "complete.json") != binding["complete_sha256"]):
            raise ValueError("checkpoint baseline binding differs")
        baseline = load_baseline(baseline_path, packet)
        if baseline_binding(baseline)["complete_sha256"] != binding["complete_sha256"]:
            raise ValueError("loaded baseline differs from checkpoint binding")
    elif baseline_path is not None:
        raise ValueError("absolute checkpoint cannot acquire a baseline implicitly")
    model = ActionEvidence(EvidenceConfig(**state["config"])).cuda()
    model.load_state_dict(state["model"])
    model.eval()
    _score(packet, out, model, state["receipt"], sha256(checkpoint), baseline, baseline_path)


def score_baseline(packet: Path, out: Path, baseline_path: Path):
    """No neural inference: use the identical compiled FP32 occurrence reduction."""
    require_cuda_bf16()
    if out.exists():
        raise FileExistsError(out)
    baseline = load_baseline(baseline_path, packet)
    _score(packet, out, None, None, None, baseline, baseline_path)


def _score(packet, out, model, training_receipt, checkpoint_sha256, baseline=None, baseline_path=None):
    compiled = torch.compile(lambda batch: candidate_scores(model, batch), mode="reduce-overhead", fullgraph=True)
    store, observations = FrozenStore(packet), ObservationStore(packet)
    if training_receipt is not None and store.manifest["checkpoint_sha256"] != training_receipt["frozen_encoder_checkpoint_sha256"]:
        raise ValueError("scoring chemistry states came from another encoder")
    store.verify()
    observations.verify()
    queries, groups = load_groups(packet)
    out.mkdir(parents=True)
    rows, local_values = [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for query in queries:
            if query["split"] == "train":
                continue
            candidates = distinct_candidates(groups[query["query_id"]])
            for start in range(0, len(candidates), 8):
                part = candidates[start:start + 8]
                summed, local_sum, n_acq = np.zeros(8), np.zeros((8, store.fragments)), np.zeros(8, np.int64)
                for a in range(0, len(query["spectra"]), 4):
                    specs = query["spectra"][a:a + 4]
                    raw = features(store, observations, query["query_id"], part, specs, 8, 4,
                                   training_receipt is not None and training_receipt["variant"] == "correspondence-broken",
                                   baseline, a)
                    batch = {name: torch.as_tensor(value[None], device="cuda") for name, value in raw.items()}
                    scores, local = compiled(batch)
                    host_scores, host_local = scores[0].float().cpu().numpy(), local[0].float().cpu().numpy()
                    active = raw["candidate_valid"]
                    if not np.isfinite(host_scores[active]).all() or not np.isfinite(host_local[active]).all():
                        raise ValueError("nonfinite candidate evidence; scoring publication refused")
                    valid_count = (raw["baseline_valid"].sum(-1) if baseline is not None else
                                   np.full(8, int(raw["acquisition_valid"].sum())))
                    accumulate_occurrences(summed, local_sum, n_acq, host_scores, host_local, valid_count)
                for c, row in enumerate(part):
                    supported = bool(n_acq[c] > 0 and (baseline is not None or store.count(row["smiles"]) > 0))
                    rows.append({**row, "action_score": float(summed[c] / n_acq[c]) if supported else -float("inf"),
                                 "supported": supported, "eligible_acquisitions": int(n_acq[c]),
                                 "total_acquisitions": len(query["spectra"])})
                    local_values.append(local_sum[c] / max(n_acq[c], 1))
    pl.DataFrame(rows).write_parquet(out / "scores.parquet")
    np.save(out / "local.npy", np.asarray(local_values, np.float32))
    per_query = ranking_metrics(queries, rows)
    pl.DataFrame(per_query).write_parquet(out / "per_query.parquet")
    write_json(out / "receipt.json", {"checkpoint_sha256": checkpoint_sha256,
                                      "variant": training_receipt["variant"] if training_receipt else "baseline",
                                      "baseline": ({**baseline_binding(baseline),
                                          "accumulation": "shared compiled FP32 occurrence means; candidate-specific support"}
                                                   if baseline is not None else None),
                                      "packet_sha256": sha256(packet / "manifest.json"),
                                      "queries": len(per_query),
                                      "unweighted_mrr": float(np.mean([x["rr"] for x in per_query])),
                                      "unweighted_mrr25": float(np.mean([x["rr25"] for x in per_query])),
                                      "cells": cell_metrics(per_query),
                                      "scores_sha256": sha256(out / "scores.parquet"),
                                      "local_sha256": sha256(out / "local.npy"),
                                      "pool_recall": float(np.mean([x["pool_recall"] for x in per_query])),
                                      "claim_scope": ("exploratory inspected128-query baseline/residual comparison"
                                                      if baseline is not None else "conditional fixed-pool discriminative evaluation")})


def accumulate_occurrences(summed, local_sum, counts, scores, local, valid_count):
    """Weight each candidate's window mean by its own supported occurrences."""
    summed += np.where(valid_count > 0, scores, 0) * valid_count
    local_sum += np.where(valid_count[:, None] > 0, local, 0) * valid_count[:, None]
    counts += valid_count


def cell_metrics(rows):
    cells = sorted({r["cell"] for r in rows})
    return {cell: {"queries": sum(r["cell"] == cell for r in rows),
                   "mrr25": float(np.mean([r["rr25"] for r in rows if r["cell"] == cell])),
                   "top1": float(np.mean([r["top1"] for r in rows if r["cell"] == cell])),
                   "pool_recall": float(np.mean([r["pool_recall"] for r in rows if r["cell"] == cell]))}
            for cell in cells}


def compare(treatment: Path, control: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    receipts = [json.loads((p / "receipt.json").read_text()) for p in (treatment, control)]
    if receipts[0]["packet_sha256"] != receipts[1]["packet_sha256"]:
        raise ValueError("comparison requires identical frozen populations")
    frames = [pl.read_parquet(p / "per_query.parquet") for p in (treatment, control)]
    joined = frames[0].join(frames[1], on=["query_id", "cell"], suffix="_control", validate="1:1")
    if joined.height != frames[0].height or joined.height != frames[1].height:
        raise ValueError("comparison must retain identical query denominators")
    delta = joined.with_columns((pl.col("rr25") - pl.col("rr25_control")).alias("delta_rr25"),
                                (pl.col("top1").cast(pl.Int8) - pl.col("top1_control").cast(pl.Int8)).alias("delta_top1"))
    cells = sorted(delta["cell"].unique().to_list())
    rng = np.random.default_rng(0)
    draws, summaries = [], {}
    for cell in cells:
        part = delta.filter(pl.col("cell") == cell)
        values = part["delta_rr25"].to_numpy()
        draws.append(values[rng.integers(0, len(values), size=(2000, len(values)))].mean(1))
        summaries[cell] = {"queries": len(values), "delta_mrr25": float(values.mean()),
                           "rescues_top1": part.filter(pl.col("delta_top1") > 0).height,
                           "losses_top1": part.filter(pl.col("delta_top1") < 0).height}
    macro_draws = np.stack(draws).mean(0)
    out.mkdir(parents=True)
    delta.write_parquet(out / "paired_queries.parquet")
    write_json(out / "comparison.json", {"population_sha256": receipts[0]["packet_sha256"],
                                         "treatment_checkpoint": receipts[0]["checkpoint_sha256"],
                                         "control_checkpoint": receipts[1]["checkpoint_sha256"],
                                         "cells": summaries,
                                         "unweighted_delta_mrr25": float(delta["delta_rr25"].mean()),
                                         "cell_macro_delta_mrr25": float(np.mean([s["delta_mrr25"] for s in summaries.values()])),
                                         "cell_macro_paired_90pct": np.quantile(macro_draws, [.05, .95]).tolist(),
                                         "scope": "conditional fixed-pool; equal cell weights diagnostic, not competition mixture"})
