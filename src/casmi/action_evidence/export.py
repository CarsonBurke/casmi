"""One-time CUDA export of atom-distinct pretrained forward fragment states."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from casmi import chem, molstore, transformer
from casmi import fragments as fragment_module
from casmi.action_evidence.chemistry import selected_fragments
from casmi.action_evidence.data import load_groups, sha256, write_json
from casmi.action_evidence.device import require_cuda_bf16
from casmi.action_evidence.export_state import ExportJournal
from casmi.forward import data as forward_data
from casmi.forward import model as forward_model
from casmi.forward import pooling
from casmi.forward import score as forward_score
from casmi.forward import train as forward_train
from casmi.forward.data import COSTS, BatchShape, Collator, MoleculeSource, item_costs, pack_greedy
from casmi.forward.model import INDEX_FIELDS
from casmi.forward.score import load_model
from casmi.forward.train import collate_fitting
from casmi.molstore import MolStore
from casmi.spectra import AdductVocab


class BoundedMolStore:
    """Select query-independent fragments BEFORE frozen projection, preserving IDs.

    Forward fragment_states computes each slot independently given shared atom
    states. Choosing slots here avoids computing thousands of discarded fragment
    MLP states; the full molecular graph and formula table remain unchanged.
    """
    def __init__(self, store: MolStore, limit: int):
        self.store, self.limit = store, limit
        self.frag_off = np.r_[0, np.cumsum(np.minimum(np.diff(store.frag_off), limit))]

    def __getattr__(self, name):
        return getattr(self.store, name)

    def __len__(self):
        return len(self.store)

    def chosen(self, index):
        lo, hi, cuts, _, _ = self.store.fragments(index)
        return selected_fragments(lo, hi, cuts, self.limit)

    def fragments(self, index):
        chosen = self.chosen(index)
        return tuple(value[chosen] for value in self.store.fragments(index))


def export_estimate(molecules: int, fragments: int, dimension: int = 256) -> dict:
    per_fragment = 2 * dimension + 16 + 2 * 16 + 8 + 4
    return {"molecules": molecules, "max_fragments": fragments, "frozen_dim": dimension,
            "array_bytes_upper_bound": molecules * (fragments * per_fragment + 6),
            "array_files": 9, "excludes_molstore_and_packet_bytes": True}


def export(packet: Path, checkpoint: Path, provenance: Path, spectra_path: Path, fragments: int,
           workers: int, allow_conditional: bool = False, molecules_per_batch: int = 256) -> None:
    load_groups(packet)
    population_sha = sha256(packet / "manifest.json")
    provenance_sha = sha256(provenance)
    if fragments < 1 or molecules_per_batch < 1:
        raise ValueError("positive fragment and molecule batch budgets required")
    require_cuda_bf16()
    from casmi.action_evidence.preparation import verify_chemistry

    raw_store = verify_chemistry(packet)
    chemistry_sha = sha256(packet / "chemistry_manifest.json")
    manifest = json.loads((packet / "manifest.json").read_text())
    source = json.loads(provenance.read_text())
    if source["checkpoint_sha256"] != sha256(checkpoint):
        raise ValueError("encoder checkpoint/provenance mismatch")
    if not source.get("training_sources") or "supervised_metric_keys" not in source:
        raise ValueError("encoder provenance must enumerate training sources and supervised metric identities")
    overlap = set(source["supervised_metric_keys"]) & set(manifest["excluded_metric_keys"])
    if overlap and not allow_conditional:
        raise ValueError("encoder trained on excluded identities; refit or declare conditional comparison")
    destination = packet / "frozen"
    if (destination / "manifest.json").exists():
        raise FileExistsError("frozen export is already complete")
    destination.mkdir(exist_ok=True)
    smiles = pl.read_parquet(packet / "molecules.parquet")["smiles"].to_list()
    store = BoundedMolStore(raw_store, fragments)
    # The chemistry-only method needs no spectra. Reuse the checked graph collator
    # with empty acquisition lists, avoiding pointless mass matching for every
    # molecule. The minimal adduct vocabulary is used only by Collator.__init__.
    spectra = SimpleNamespace(adducts=AdductVocab(["[M+H]+"]))
    eligible = np.flatnonzero(store.status != 2)
    if not len(eligible):
        raise ValueError("no representable chemistry")
    model, train_cfg = load_model(checkpoint, torch.device("cuda"))
    model.requires_grad_(False)
    n = len(smiles)
    plan = {"population_sha256": population_sha, "chemistry_sha256": chemistry_sha,
            "checkpoint_sha256": source["checkpoint_sha256"], "provenance_sha256": provenance_sha,
            "molecules": n, "fragments": fragments, "dimension": model.cfg.d_model,
            "molecules_per_batch": molecules_per_batch, "schema": "action-frozen-resume-v2",
            "code": {str(p): sha256(p) for p in Path(__file__).parent.glob("*.py")}}
    for module in (chem, fragment_module, molstore, transformer, forward_data, forward_model,
                   pooling, forward_score, forward_train):
        plan["code"][str(module.__file__)] = sha256(Path(module.__file__))
    journal = ExportJournal(destination, plan)
    arrays = journal.arrays
    arrays["status"][:] = store.status
    write_json(destination / "estimate.json", export_estimate(n, fragments, model.cfg.d_model))
    indices = eligible[~arrays["completed"][eligible]]
    units = [(int(i), []) for i in indices]
    costs = item_costs(store, np.zeros(0, np.int64), units, train_cfg.max_peaks) if len(indices) else None
    # Scheduling-only budget: no forward item pairs exist, but capped fragment
    # count controls batch size exactly as in the production graph encoder.
    if costs is not None:
        costs[:, COSTS.index("pairs")] = fragments
        pair_budget = fragments * molecules_per_batch
        shape = BatchShape.fit(costs, pair_budget, train_cfg.shape_quantile,
                               train_cfg.row_len, train_cfg.chunk_len, train_cfg.edges_per_peak)
        collator = Collator(spectra, shape, max_peaks=train_cfg.max_peaks,
                            intensity_power=train_cfg.intensity_power)
        compiled = torch.compile(model.fragment_states, mode=train_cfg.compile_mode, fullgraph=True)
        ends = pack_greedy(costs, shape.limits())
    else:
        ends = np.zeros(0, np.int64)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        starts = np.r_[0, ends[:-1]] if len(ends) else np.zeros(0, np.int64)
        for a, b in zip(starts, ends, strict=True):
            group = [(MoleculeSource(store, int(i)), specs) for i, specs in units[a:b]]
            for split_sources, batch in collate_fitting(collator, group):
                # collate_fitting returns the exact source slice with each split.
                v = shape.views(batch["buf"].cuda())
                v = {k: x.long() if k in INDEX_FIELDS else x for k, x in v.items()}
                features, _ = compiled(v)
                fm = v["frag_mol"].cpu().numpy()
                nonempty = ((v["frag_lo"] != 0) | (v["frag_hi"] != 0)).cpu().numpy()
                features = features.float().cpu().numpy().astype(np.float16)
                for local_id, (src, _) in enumerate(split_sources):
                    i = src.index
                    lo, hi, cuts, _, ff = store.fragments(i)
                    rows = np.flatnonzero((fm == local_id) & nonempty)
                    if len(rows) != len(lo):
                        raise ValueError("fragment/source correspondence lost during export")
                    chosen = np.arange(len(lo))
                    formulas, masses = store.formula_table(i)
                    count = len(chosen)
                    selected_features = features[rows[chosen]]
                    if not np.isfinite(selected_features).all():
                        raise ValueError(f"nonfinite frozen fragment states for molecule {i}")
                    arrays["frozen"][i, :count] = selected_features
                    arrays["lo"][i, :count] = lo[chosen]
                    arrays["hi"][i, :count] = hi[chosen]
                    arrays["formulas"][i, :count] = formulas[ff[chosen]]
                    arrays["masses"][i, :count] = masses[ff[chosen]]
                    arrays["fragment_ids"][i, :count] = store.chosen(i)
                    arrays["counts"][i] = count
                journal.commit([src.index for src, _ in split_sources])
    for value in arrays.values():
        value.flush()
    exported = np.flatnonzero(arrays["completed"]).tolist()
    if exported != eligible.tolist():
        raise ValueError("frozen export did not cover each supported molecule exactly once")
    if np.any(arrays["counts"] > fragments) or np.any(arrays["counts"][eligible] < 1):
        raise ValueError("invalid retained fragment counts")
    load_groups(packet)
    if sha256(packet / "manifest.json") != population_sha or sha256(provenance) != provenance_sha:
        raise ValueError("population or encoder provenance changed during export")
    if sha256(checkpoint) != source["checkpoint_sha256"]:
        raise ValueError("encoder checkpoint changed during export")
    if sha256(packet / "chemistry_manifest.json") != chemistry_sha:
        raise ValueError("chemistry preparation binding changed during export")
    write_json(destination / "manifest.json", {
        "schema": "atom-distinct-frozen-forward-v1", "checkpoint": str(checkpoint.resolve()),
        "support_selection": "canonical-mask quantiles applied before frozen fragment MLP; full atom graph unchanged",
        "molecules_per_batch": molecules_per_batch,
        "chemistry_only_collation": True,
        "checkpoint_sha256": source["checkpoint_sha256"], "encoder_provenance_sha256": provenance_sha,
        "chemistry_sha256": chemistry_sha, "resume_plan_sha256": sha256(destination / "plan.json"),
        "batch_receipts": {p.name: sha256(p) for p in sorted((destination / "journal").glob("*.json"))},
        "packet_sha256": population_sha, "max_fragments": fragments,
        "exported_molecule_ids": sorted(exported), "unsupported_molecule_ids": np.flatnonzero(store.status == 2).tolist(),
        "full_fragment_slots": int(store.store.frag_off[-1]),
        "retained_fragment_slots": int(arrays["counts"].sum()),
        "conditional_encoder_identity_overlap": sorted(overlap),
        "claim_scope": "conditional" if overlap else "encoder-supervision-excluded",
        "files": {f"{name}.npy": sha256(destination / f"{name}.npy") for name in arrays}})
