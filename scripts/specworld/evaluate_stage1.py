"""Frozen SpecWorld Stage 1 full-formula and acquisition-permutation readouts."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from numba import njit

from casmi import receipt
from casmi.chem import metric_keys, skeletons
from casmi.e2s.isomers import IsomerStore
from casmi.forward.data import N_BOND_CODES, shortest_paths
from casmi.metric import expected_rr, place
from casmi.molstore import N_ATOM_FEAT
from casmi.neuralms.data import collate_graphs
from casmi.specworld.contracts import SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.data import check_unsealed
from casmi.specworld.retrieve import CenteredSlotReadout, CosineSlots, peak_weights, score_slots
from casmi.specworld.trunk import MolTrunk, SpecAnalogTrunk
from casmi.structure.graph import CHARGE, HS, graph_cache
from scripts.frag_physics.roster import Inputs
from scripts.neuralms.evaluate import open_panel
from scripts.neuralms.fitdata import REBIND
from scripts.neuralms.train import batches_with_prefetch
from scripts.path_ion_fit.report import PHYSICAL, score_k64
from scripts.specworld.train_joint import FORMAT as JOINT_FORMAT
from scripts.specworld.train_stage1 import FORMAT, molecule_batch, spectrum_arrays, to_cuda

DATA = Path("data")
PANELS = ("w1", "np500-k128", "h1-k128")
ACQUISITIONS = ("np500-table", "np500-table_perm")
W1_LEDGER = DATA / "tmp/lead_ideas_20261126/error_budget_w1.parquet"
W1_SHA = "c33ec6a1ae824c054a0ccee927d26b609953c8798b51fc7664fa06668e9cced5"


@njit(cache=True, nogil=True)
def _fill_catalogue(rows, atom_off, atom, bond_off, bond, bond_type, feat, code, mask, shortest_path=False):
    for i, row in enumerate(rows):
        lo, hi = atom_off[row], atom_off[row + 1]
        for a in range(hi - lo):
            feat[i, a] = atom[lo + a]
            feat[i, a, HS] = min(feat[i, a, HS], 4)
            feat[i, a, CHARGE] = min(max(feat[i, a, CHARGE], -2), 2) + 2
            mask[i, a] = True
        begin, end = bond_off[row], bond_off[row + 1]
        n = hi - lo
        if shortest_path:
            distances = code[i, :n, :n]
            shortest_paths(n, bond[begin:end], distances)
            for a in range(n):
                for b in range(n):
                    distances[a, b] = distances[a, b] * N_BOND_CODES
        for e in range(begin, end):
            u, v = bond[e]
            kind = bond_type[e, 0]
            code[i, u, v] += kind
            code[i, v, u] += kind


class FormulaCatalogue:
    def __init__(self, inputs):
        self.store = IsomerStore.open(unmasked=True)
        inputs.bind(self.store.path / "meta.json")

    def identities(self, group):
        # Representatives are first, then alternate drawings. The store's
        # separately cached canonical keys also merge residual identity pairs.
        store, lo, hi = self.store, group.start, group.stop
        ident = np.asarray(store.ident[lo:hi], dtype=np.int64) - lo
        k0, k1 = np.searchsorted(store.key_rows, (lo, hi))
        if k1 > k0 and np.any(store.key[k0:k1] != b""):
            known = np.asarray(store.key_rows[k0:k1], dtype=np.int64) - lo
            keys = store.key[k0:k1]
            known = known[keys != b""]
            _, inverse = np.unique(keys[keys != b""], return_inverse=True)
            first = np.full(1 + inverse.max(), group.reps, dtype=np.int64)
            np.minimum.at(first, inverse, ident[known])
            canonical = np.arange(group.reps)
            np.minimum.at(canonical, ident[known], first[inverse])
            ident = canonical[ident]
        return ident


class Catalogue(FormulaCatalogue):
    def __init__(self, inputs):
        super().__init__(inputs)
        cache = graph_cache()
        meta = json.loads(inputs.bind(cache.root / "database.json").read_text())
        if meta["store_build"] != self.store.meta["build"]:
            raise ValueError("drawn graph cache and isomer store disagree on row ordinals")
        self.graph = cache.columns()
        self.atoms = self.graph["atom_off"]
        if len(self.atoms) <= len(self.store):
            raise ValueError("drawn graph cache does not cover the catalogue")

    def slots(self, model, group, chunk=192):
        rows = np.arange(group.start, group.stop)
        widths = self.atoms[rows + 1] - self.atoms[rows]
        if (widths == 0).any():
            raise ValueError(f"catalogue formula group {group.index} has unsupported graphs")
        out = torch.empty((1, len(rows), model.cfg.k_slots, model.cfg.d_slot), device="cuda", dtype=torch.float16)
        order = np.argsort(widths, kind="stable")
        def tiles():
            for start in range(0, len(rows), chunk):
                ix = order[start:start + chunk]
                width = (int(widths[ix[-1]]) + 15) // 16 * 16
                atoms = np.zeros((len(ix), width, N_ATOM_FEAT), np.int8)
                bond = np.zeros((len(ix), width, width), np.uint8)
                mask = np.zeros((len(ix), width), bool)
                g = self.graph
                _fill_catalogue(rows[ix], g["atom_off"], g["atom"], g["bond_off"], g["bond"], g["bond_feat"],
                                atoms, bond, mask, model.shortest_path)
                yield ix, (atoms, bond, mask)

        stream = batches_with_prefetch(tiles()) if model.shortest_path and len(rows) > chunk else tiles()
        for ix, arrays in stream:
            slots = model.encode(*to_cuda(arrays))
            out[:, torch.from_numpy(ix).to("cuda")] = slots
        return out


def load_roster(inputs, analog_panels=None):
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(REBIND.resolve()))
    flags = (
        pl.read_parquet(inputs.bind(W1_LEDGER, W1_SHA))
        .filter("guarded")
        .select("bag_id", "qid", "truth_key", "any_candidate_identity_donor",
                "full_loss_parent_absent", "full_loss_pruned")
        .with_columns(
            disjoint=~pl.col("any_candidate_identity_donor"),
            pruned=(pl.col("full_loss_parent_absent") == 0) & (pl.col("full_loss_pruned") > 0),
        )
    )
    if (flags.height, flags["disjoint"].sum(), flags["pruned"].sum()) != (2736, 1713, 111):
        raise ValueError("the W1 copy/disjoint/pruning denominators changed")

    sources, by_formula = {}, defaultdict(list)
    for name in PANELS:
        panel = open_panel(DATA, name, inputs)
        stores = sources.setdefault(panel.spectra.path.resolve(), panel.spectra)
        if analog_panels is not None:
            analog_panels[name] = SimpleNamespace(bags=panel.bags, spectra=stores)
        records = panel.bags
        if name == "w1":
            records = records.join(flags, on=["bag_id", "qid", "truth_key"], how="inner", validate="1:1")
            if records.height != flags.height:
                raise ValueError("W1 ledger did not join all 2,736 signed query bags")
            records = records.with_columns(
                legacy_retained=(pl.col("full_loss_parent_absent") == 0) & ~pl.col("pruned"),
            )
        else:
            present = panel.rows.select("bag_id", "key").join(
                records.select("bag_id", "truth_key"), left_on=["bag_id", "key"], right_on=["bag_id", "truth_key"],
                how="semi",
            )["bag_id"].unique().implode()
            records = records.with_columns(legacy_retained=pl.col("bag_id").is_in(present),
                                           disjoint=pl.lit(False), pruned=pl.lit(False))
        expected = {"w1": 2736, "np500-k128": 500, "h1-k128": 154}[name]
        if records.height != expected or records["truth_formula"].null_count():
            raise ValueError(f"unexpected query roster for {name}")
        for bag in records.iter_rows(named=True):
            bag["panel"] = name
            bag["raw_path"] = stores.path.resolve()
            by_formula[bag["truth_formula"]].append(bag)
        del panel
    return sources, by_formula


def checkpoint_trunks(payload):
    """Restore only the shared encoders, independently of the checkpoint's downstream heads."""
    fmt = payload.get("format")
    if fmt not in {FORMAT, JOINT_FORMAT}:
        raise ValueError(f"unsupported SpecWorld retrieval checkpoint format: {fmt!r}")
    joint = fmt == JOINT_FORMAT
    cfg = SpecWorldConfig(**payload["config"])
    params = payload["model"]

    def subtree(prefix):
        return {name[len(prefix):]: value for name, value in params.items() if name.startswith(prefix)}

    mol_params = subtree("mol_trunk." if joint else "mol.")
    spec_params = subtree("spec_trunk." if joint else "spec.")
    atom_weight, adduct_weight = mol_params.get("atom_proj.weight"), spec_params.get("adduct.weight")
    if atom_weight is None or adduct_weight is None:
        raise ValueError("checkpoint must contain both SpecWorld trunk parameter sets")
    n_adducts = adduct_weight.shape[0] - 1
    vocab = payload["adduct_vocab"]
    if not isinstance(vocab, dict) or not all(type(i) is int and 0 <= i < n_adducts for i in vocab.values()):
        raise ValueError("checkpoint adduct vocabulary and trunk embedding disagree")
    mol = MolTrunk(cfg, atom_dim=atom_weight.shape[1])
    spec = SpecAnalogTrunk(cfg, n_adducts=n_adducts)
    mol.load_state_dict(mol_params, strict=True)
    spec.load_state_dict(spec_params, strict=True)
    cosine = None
    if not joint and payload.get("arm") in {"v2b", "v2c", "centered"}:
        cosine = CenteredSlotReadout(cfg.d_slot, cfg.k_slots) if payload["arm"] == "centered" else CosineSlots()
        cosine.load_state_dict(subtree("cosine."), strict=True)
    return cfg, mol, spec, cosine


class Scorer:
    def __init__(self, payload, args):
        self.cfg, mol, spec, cosine = checkpoint_trunks(payload)
        self.vocab = payload["adduct_vocab"]
        self.shortest_path = payload["format"] == JOINT_FORMAT
        centered = isinstance(cosine, CenteredSlotReadout)
        self.analog_atoms_enabled = not self.shortest_path
        self.analog_peaks = (args.analog_peaks or 48) if self.shortest_path else 96
        if self.shortest_path:
            self.max_scans = args.max_scans or 3
            self.max_peaks = args.max_peaks_per_scan or 64
        else:
            self.max_scans, self.max_peaks = payload["max_scans"], payload["max_peaks"]
        mol, spec = mol.cuda().eval(), spec.cuda().eval()
        cosine = cosine.cuda().eval() if cosine is not None else None
        self.centered_score = cosine.score if centered else None
        self.scale = cosine.scale() if cosine is not None else None

        def encode(atom, bond, mask):
            state = mol(molecule_batch(atom, bond, mask, self.cfg))
            if centered:
                slots = cosine.molecules(state.psi_slots)
            else:
                slots = state.psi_slots if cosine is None else cosine.unit(state.psi_slots)
            return slots.half()

        def spectrum(*arrays):
            state = spec(SpecAnalogBatch(*arrays))
            weights = peak_weights(state)
            if centered:
                phi = cosine.center(cosine.query_features(state.phi_query, weights), weights)
            else:
                phi = state.phi_query if cosine is None else cosine.unit(state.phi_query)
            return phi, weights

        def encode_atoms(atom, bond, mask):
            return mol(molecule_batch(atom, bond, mask, self.cfg)).h_atom[0].bfloat16()

        self.encode = torch.compile(encode, dynamic=True, fullgraph=True)
        self.encode_atoms = torch.compile(encode_atoms, dynamic=True, fullgraph=True)
        self.analogs = None
        # The joint read interleaves optional donor inputs and many small acquisition
        # shapes. Keep those calls eager while compiling the catalogue hot path.
        self.spectrum = spectrum if self.shortest_path or centered else torch.compile(
            spectrum, dynamic=True, fullgraph=True,
        )

    def score(self, phi, weights, slots, *, chunk_size=512):
        if self.centered_score is not None:
            return self.centered_score(phi, slots, self.scale)
        return score_slots(phi, weights, slots, chunk_size=chunk_size, scale=self.scale)

    def cache_analogs(self, analogs):
        self.analogs = analogs
        if not self.analog_atoms_enabled:
            return
        rows = np.unique([r for lane in analogs.lanes.values() for pairs in lane.values() for r, _ in pairs])
        g = analogs.graph
        widths = g.atom_off[rows + 1] - g.atom_off[rows]
        if not len(rows) or (widths == 0).any():
            raise ValueError("held analog lanes have no usable graphs or include an invalid donor")
        order = np.argsort(widths, kind="stable")
        rows, widths = rows[order], widths[order]
        self.analog_rows = {int(row): i for i, row in enumerate(rows)}
        self.analog_starts = np.r_[1, 1 + np.cumsum(widths)]
        self.analog_atom = torch.zeros((self.analog_starts[-1], self.cfg.d_model),
                                       device="cuda", dtype=torch.bfloat16)
        for start in range(0, len(rows), 192):
            ids = rows[start:start + 192]
            atom, bond, mask = collate_graphs([g.graph(row) for row in ids])
            if not self.shortest_path:
                bond %= N_BOND_CODES
            states = self.encode_atoms(*to_cuda((atom, bond, mask)))
            active = torch.as_tensor(np.flatnonzero(mask), device="cuda")
            self.analog_atom[self.analog_starts[start]:self.analog_starts[start + len(ids)]] = (
                states.flatten(0, 1).index_select(0, active)
            )

    def query(self, store, scans, contexts=None, *, paired_no_analog=False):
        arrays = spectrum_arrays(store, scans, self.vocab, max_scans=self.max_scans, max_peaks=self.max_peaks)
        raw = to_cuda(arrays)
        if self.analogs is None:
            return self.spectrum(*raw)
        if contexts is None:
            raise ValueError("an analog-enabled query requires a signed physical lane and query ID")
        rows, spectra = self.analogs.batch(contexts, self.vocab)
        if not spectra[-2].any():
            bare = self.spectrum(*raw)
            return (*bare, bare[0]) if paired_no_analog else bare
        *analog_peaks, adduct = to_cuda(spectra)
        if not self.analog_atoms_enabled:
            conditioned = self.spectrum(*raw, *analog_peaks, None, None, adduct)
            return (*conditioned, self.spectrum(*raw)[0]) if paired_no_analog else conditioned
        slots = np.asarray([self.analog_rows.get(int(r), -1) for r in rows.ravel()]).reshape(rows.shape)
        offsets = self.analog_starts[np.maximum(slots, 0)]
        size = np.where(slots >= 0, self.analog_starts[np.maximum(slots, 0) + 1] - offsets, 0)
        width = (int(size.max()) + 15) // 16 * 16
        atoms = np.arange(width)
        valid = atoms < size[..., None]
        gather = np.where(valid, offsets[..., None] + atoms, 0)
        h = self.analog_atom[torch.as_tensor(gather, device="cuda")]
        atom_mask = torch.as_tensor(valid, device="cuda")
        conditioned = self.spectrum(*raw, *analog_peaks, h, atom_mask, adduct)
        return (*conditioned, self.spectrum(*raw)[0]) if paired_no_analog else conditioned


def rank_slice(scores, ident, num_ids, truth):
    collapsed = np.full(num_ids, -np.inf, np.float32)
    np.maximum.at(collapsed, ident, scores)
    if truth < 0 or not np.isfinite(collapsed[truth]):
        return None, 0, 0.
    above, tied = place(collapsed, collapsed[truth])
    better, tied = int(above.sum()), int(tied.sum()) - 1
    return better, tied, float(expected_rr(np.asarray(better), np.asarray(tied)))


def freeze_truth_rows(catalogue, requests):
    """Resolve the small truth-equivalence projection before scoring any slice."""
    bags = [b for group in requests.values() for b in group]
    skeleton = skeletons([b["truth_smiles"] for b in bags], workers=2)
    for bag, skel in zip(bags, skeleton, strict=True):
        bag["skeleton"] = skel
    candidates = []
    for formula, same_formula in requests.items():
        try:
            group = catalogue.store.group(formula)
        except KeyError:
            continue
        store = catalogue.store
        sl = slice(group.start, group.stop)
        for bag in same_formula:
            truth = bag["truth_key"].encode()
            exact = store.ik14[sl] == truth
            near = (store.skel[sl] == bag["skeleton"]) if bag["skeleton"] else exact
            possible = np.flatnonzero(exact | near) + group.start
            candidates.append((bag, possible))
    if not candidates:
        return
    rows = np.unique(np.concatenate([possible for _, possible in candidates]))
    keys = metric_keys(catalogue.store.smiles(rows), workers=2) if len(rows) else []
    ids = dict(zip(rows, keys, strict=True))
    for bag, possible in candidates:
        target = bag["truth_key"].encode()
        bag["truth_row"] = next((int(r) for r in possible if ids[r] == target), -1)


def full_read(model, catalogue, sources, requests):
    freeze_truth_rows(catalogue, requests)
    result = []
    compare = model.analogs is not None
    for formula, bags in requests.items():
        try:
            group = catalogue.store.group(formula)
        except KeyError:
            for bag in bags:
                result.append(result_row(bag, 0, None, 0, 0., (None, 0, 0.) if compare else None))
            continue
        ident = catalogue.identities(group)
        slots = catalogue.slots(model, group)
        batches = defaultdict(list)
        for bag in bags:
            batches[bag["raw_path"]].append(bag)
        for path, same_store in batches.items():
            for start in range(0, len(same_store), 4):
                tile = same_store[start:start + 4]
                phi, weights, *control = model.query(
                    sources[path], [bag["spectra"] for bag in tile],
                    [(bag["panel"], bag["qid"]) for bag in tile], paired_no_analog=compare,
                )
                shared = slots.expand(len(tile), -1, -1, -1)
                scores = model.score(phi, weights, shared, chunk_size=2048).cpu().numpy()
                if control:
                    bare = scores if control[0] is phi else (
                        model.score(control[0], weights, shared, chunk_size=2048).cpu().numpy()
                    )
                for i, (bag, row) in enumerate(zip(tile, scores, strict=True)):
                    truth_row = bag["truth_row"]
                    truth = int(ident[truth_row - group.start]) if truth_row >= group.start else -1
                    above, tied, rr = rank_slice(row, ident, group.reps, truth)
                    counterfactual = rank_slice(bare[i], ident, group.reps, truth) if control else None
                    result.append(result_row(bag, group.stop - group.start, above, tied, rr, counterfactual))
    return pl.DataFrame(result)


def result_row(bag, count, better, tied, rr, control=None):
    def ranks(above, equal, reciprocal):
        return {
            "better": above, "tied": equal, "rr": reciprocal,
            **{f"r{n}": (min(max(n - above, 0), equal + 1) / (equal + 1)) if above is not None else 0.
               for n in (48, 128)},
        }

    row = {k: bag[k] for k in ("panel", "bag_id", "qid", "disjoint", "pruned", "legacy_retained")}
    row.update(drawings=count, **ranks(better, tied, rr))
    if control is not None:
        row.update({f"no_analog_{key}": value for key, value in ranks(*control).items()})
    return row



def fixed_scores(model, panel, *acquisitions):
    """Reuse graph slots when the same physical drawings are read under a different acquisition."""
    views = [
        (lane.name, lane.spectra, dict(lane.bags.select("bag_id", "spectra").iter_rows()))
        for lane in (panel, *acquisitions)
    ]
    if any(scans.keys() != views[0][2].keys() for _, _, scans in views[1:]):
        raise ValueError("acquisition permutation must preserve the fixed candidate query IDs")
    rows = panel.rows
    graph = panel.graph
    cache = {}
    unique = rows["row"].unique().to_numpy()
    widths = graph.atom_off[unique + 1] - graph.atom_off[unique]
    ordered = unique[np.argsort(widths, kind="stable")]
    # K64 is small enough to retain one slot tensor per distinct graph.
    slots = torch.empty((len(unique), model.cfg.k_slots, model.cfg.d_slot), device="cuda", dtype=torch.float16)
    for start in range(0, len(unique), 192):
        ids = ordered[start:start + 192]
        atom, bond, mask = collate_graphs([graph.graph(row) for row in ids])
        if not model.shortest_path:
            bond %= N_BOND_CODES
        slots[start:start + len(ids)] = model.encode(*to_cuda((atom, bond, mask)))[0]
        cache.update((int(row), start + i) for i, row in enumerate(ids))
    parts = [[] for _ in views]
    for group in rows.partition_by("bag_id", maintain_order=True):
        bag = group["bag_id"][0]
        ix = torch.as_tensor([cache[r] for r in group["row"]], device="cuda")
        selected = slots[ix][None]
        identity = group.select(PHYSICAL)
        for lane, (name, store, scans) in enumerate(views):
            phi, weights = model.query(store, [scans[bag]], [(name, group["qid"][0])])
            score = model.score(phi, weights, selected)[0].cpu().numpy()
            parts[lane].append(identity.with_columns(score=pl.Series(score), ll=pl.Series(score)))
    return tuple(pl.concat(lane) for lane in parts)


def compare_recall(rows):
    frames = {name: rows.filter(pl.col("panel") == name) for name in PANELS}
    w1 = frames["w1"]
    frames |= {"w1_disjoint_1713": w1.filter("disjoint"), "w1_k128_pruned_111": w1.filter("pruned"),
               "w1_k128_pruned_disjoint": w1.filter(pl.col("pruned") & pl.col("disjoint"))}
    return {
        name: {"queries": df.height, "db_truths_scored": len(df) - df["better"].null_count(),
               "legacy_retained": df["legacy_retained"].sum(), "r48": df["r48"].mean(),
               "r128": df["r128"].mean(), "mrr25_expected_ties": df["rr"].mean(),
               "new_r128_on_legacy_misses": df.filter(~pl.col("legacy_retained"))["r128"].sum(),
               **({c: df[c].mean() for c in ("no_analog_r48", "no_analog_r128", "no_analog_rr")}
                  if "no_analog_rr" in df.columns else {})}
        for name, df in frames.items()
    }


def preflight():
    inputs = Inputs()
    sources, requests = load_roster(inputs)
    catalogue = Catalogue(inputs)
    draw_count = 0
    for formula in requests:
        try:
            g = catalogue.store.group(formula)
        except KeyError:
            continue
        draw_count += g.stop - g.start
    print(json.dumps({"unique_requested_formulae": len(requests), "formula_draws": draw_count,
                      "sources": len(sources), "queries": sum(map(len, requests.values()))}))
    for name in ACQUISITIONS:
        panel = open_panel(DATA, name, inputs)
        print(json.dumps({"fixed": name, "queries": panel.bags.height, "drawings": panel.rows.height}))


@torch.inference_mode()
def evaluate(args):
    args.out = check_unsealed(args.out)
    inputs = Inputs()
    checkpoint = inputs.bind(check_unsealed(args.checkpoint))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Scorer(payload, args)
    analog_enabled = (
        args.joint_analogs != "off" if model.shortest_path else payload.get("arm") in {"v2", "v2b", "v2c", "centered"}
    )
    analog_panels = {} if analog_enabled else None
    sources, requests = load_roster(inputs, analog_panels)
    catalogue = Catalogue(inputs)
    args.out.mkdir(parents=True, exist_ok=True)
    right_name, perm_name = ACQUISITIONS
    right = open_panel(DATA, right_name, inputs)
    permuted = open_panel(DATA, perm_name, inputs)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if analog_panels is not None:
            from scripts.specworld.analog_stage1 import HeldAnalogs

            analog_panels.update({right_name: right, perm_name: permuted})
            keys = {b["truth_key"] for group in requests.values() for b in group}
            analogs = HeldAnalogs(DATA, keys, analog_panels, inputs, max_peaks=model.analog_peaks,
                                 max_analogs=model.cfg.max_analogs)
            model.cache_analogs(analogs)
            print(json.dumps({"analog_coverage": analogs.binding,
                              "cached_atoms": len(model.analog_atom) - 1 if model.analog_atoms_enabled else 0}),
                  flush=True)
        right_scores, perm_on_right = fixed_scores(model, right, permuted)
        perm_scores, = fixed_scores(model, permuted)
        fixed = {right_name: right_scores, perm_name: perm_scores, "np500-perm-on-right": perm_on_right}
        readouts = {}
        for name, scores in fixed.items():
            roster = perm_name if name == perm_name else right_name
            report, _ = score_k64(DATA, roster, scores, inputs)
            readouts[name] = {
                "queries": report["queries"], "mrr25": report["mrr_at_25"]["pathion"],
                "mrr25_with_preserved_tail": report["mrr_at_25"]["pathion_with_tail"],
            }
        print(json.dumps({"fixed_np500_k64": readouts}), flush=True)
        del right, permuted
        whole = full_read(model, catalogue, sources, requests)
    common = right_scores.select("qid", "ik14", "score").join(
        perm_on_right.select("qid", "ik14", pl.col("score").alias("null")),
        on=["qid", "ik14"], validate="1:1",
    )
    rho = (common.group_by("qid").agg(rho=pl.corr("score", "null", method="spearman"))
           .filter(pl.col("rho").is_finite()))
    perm = readouts[ACQUISITIONS[1]]
    matched_perm = readouts["np500-perm-on-right"]["mrr25"]
    median = rho["rho"].median()
    if model.shortest_path or model.centered_score is not None:
        perm_limit, rho_limit = .095, .15
    else:
        perm_limit, rho_limit = (.098, .15) if model.analogs is not None else (.100, .25)
    report = {
        "format": FORMAT, "checkpoint_format": payload["format"],
        "arm": "joint" if model.shortest_path else payload.get("arm", "v1"),
        "checkpoint_step": payload.get("step", payload.get("steps")),
        "inputs_used": {"max_scans": model.max_scans, "max_peaks_per_scan": model.max_peaks,
                        "analog_peaks": model.analog_peaks if analog_enabled else None,
                        "analog_atoms": analog_enabled and model.analog_atoms_enabled,
                        "shortest_path_codes": model.shortest_path},
        "analog_coverage": model.analogs.binding if model.analogs is not None else None,
        "cosine_scale": float(model.scale) if model.scale is not None else None,
        "scope": "whole catalogue within the signed true formula",
        "fixed_np500_k64": readouts, "median_rho": median, "rho_query_count": rho.height,
        "rho_scope": "Both acquisitions on the fixed right-hand K64 drawing roster",
        "perm_gate": max(perm["mrr25"], perm["mrr25_with_preserved_tail"], matched_perm) <= perm_limit
                     and median is not None and median <= rho_limit,
        "whole_slice": compare_recall(whole), "inputs": inputs.digests,
    }
    whole.write_parquet(args.out / "queries.parquet")
    for name, rows in fixed.items():
        rows.write_parquet(args.out / f"{name}-k64.parquet")
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-inputs", action="store_true", required=True)
    parser.parse_args()
    preflight()
