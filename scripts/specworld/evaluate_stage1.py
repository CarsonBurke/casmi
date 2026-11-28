"""Frozen SpecWorld Stage 1 full-formula and acquisition-permutation readouts."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt
from casmi.chem import metric_keys, skeletons
from casmi.e2s.isomers import IsomerStore
from casmi.forward.data import N_BOND_CODES
from casmi.metric import expected_rr, place
from casmi.neuralms.data import collate_graphs
from casmi.specworld.contracts import SpecAnalogBatch, SpecWorldConfig
from casmi.specworld.retrieve import score_slots
from casmi.structure.graph import clipped, graph_cache
from scripts.frag_physics.roster import Inputs
from scripts.neuralms.evaluate import open_panel
from scripts.neuralms.fitdata import REBIND
from scripts.path_ion_fit.report import PHYSICAL, score_k64
from scripts.specworld.train_stage1 import FORMAT, Stage1, molecule_batch, spectrum_arrays, to_cuda

DATA = Path("data")
PANELS = ("w1", "np500-k128", "h1-k128")
ACQUISITIONS = ("np500-table", "np500-table_perm")
W1_LEDGER = DATA / "tmp/lead_ideas_20261126/error_budget_w1.parquet"
W1_SHA = "c33ec6a1ae824c054a0ccee927d26b609953c8798b51fc7664fa06668e9cced5"


class Catalogue:
    def __init__(self, inputs):
        self.store = IsomerStore.open(unmasked=True)
        cache = graph_cache()
        meta = json.loads(inputs.bind(cache.root / "database.json").read_text())
        inputs.bind(self.store.path / "meta.json")
        if meta["store_build"] != self.store.meta["build"]:
            raise ValueError("drawn graph cache and isomer store disagree on row ordinals")
        self.graph = cache.columns()
        self.atoms = self.graph["atom_off"]
        if len(self.atoms) <= len(self.store):
            raise ValueError("drawn graph cache does not cover the catalogue")

    def graph_at(self, row):
        g = self.graph
        lo, hi = self.atoms[row:row + 2]
        e0, e1 = g["bond_off"][row:row + 2]
        atom = clipped(g["atom"][lo:hi])
        bond = np.zeros((len(atom), len(atom)), np.uint8)
        left, right = g["bond"][e0:e1].T
        kind = g["bond_feat"][e0:e1, 0]
        bond[left, right] = bond[right, left] = kind
        return atom, bond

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

    def truth_id(self, group, ident, truth_key, skeleton):
        # The skeleton filter limits canonical key reads to chemically possible
        # truth rows. The shared key cache handles any first-seen drawing once.
        store = self.store
        sl = slice(group.start, group.stop)
        exact = np.flatnonzero(store.ik14[sl] == truth_key)
        possible = np.flatnonzero(store.skel[sl] == skeleton) if skeleton else exact
        if len(possible):
            keys = metric_keys(store.smiles(possible + group.start))
            matched = possible[keys == truth_key]
            if len(matched):
                return int(ident[matched[0]])
        return -1

    def slots(self, model, group, chunk=192):
        rows = np.arange(group.start, group.stop)
        widths = self.atoms[rows + 1] - self.atoms[rows]
        if (widths == 0).any():
            raise ValueError(f"catalogue formula group {group.index} has unsupported graphs")
        out = torch.empty((1, len(rows), model.cfg.k_slots, model.cfg.d_slot), device="cuda", dtype=torch.float16)
        order = np.argsort(widths, kind="stable")
        for start in range(0, len(rows), chunk):
            ix = order[start:start + chunk]
            atoms, bond, mask = collate_graphs([self.graph_at(row) for row in rows[ix]])
            slots = model.encode(*to_cuda((atoms, bond, mask)))
            out[:, torch.from_numpy(ix).to("cuda")] = slots
        return out


def load_roster(inputs):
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


class Scorer:
    def __init__(self, payload):
        self.cfg = SpecWorldConfig(**payload["config"])
        self.vocab = payload["adduct_vocab"]
        self.max_scans, self.max_peaks = payload["max_scans"], payload["max_peaks"]
        model = Stage1(self.cfg, len(self.vocab), 0).cuda().eval()
        model.load_state_dict(payload["model"], strict=True)
        self.mol = torch.compile(model.mol, dynamic=True, fullgraph=True)
        self.spec = torch.compile(model.spec, dynamic=True, fullgraph=True)

    def encode(self, atom, bond, mask):
        state = self.mol(molecule_batch(atom, bond, mask, self.cfg))
        return state.psi_slots.half()

    def query(self, store, scans):
        arrays = spectrum_arrays(store, scans, self.vocab, max_scans=self.max_scans, max_peaks=self.max_peaks)
        state = self.spec(SpecAnalogBatch(*to_cuda(arrays)))
        total = state.peak_intensity.sum(-1, keepdim=True)
        weights = state.peak_intensity / torch.where(total > 0, total, 1)
        return state.phi_query, weights


def rank_slice(scores, ident, num_ids, truth):
    collapsed = np.full(num_ids, -np.inf, np.float32)
    np.maximum.at(collapsed, ident, scores)
    if truth < 0 or not np.isfinite(collapsed[truth]):
        return None, 0, 0.
    above, tied = place(collapsed, collapsed[truth])
    better, tied = int(above.sum()), int(tied.sum()) - 1
    return better, tied, float(expected_rr(np.asarray(better), np.asarray(tied)))


def full_read(model, catalogue, sources, requests):
    all_bags = [b for group in requests.values() for b in group]
    # Resolve each truth's skeleton once up front through the shared structure cache.
    for bag, skel in zip(all_bags, skeletons([b["truth_smiles"] for b in all_bags]), strict=True):
        bag["skeleton"] = int(skel)
    result = []
    for formula, bags in requests.items():
        try:
            group = catalogue.store.group(formula)
        except KeyError:
            for bag in bags:
                result.append(result_row(bag, 0, None, 0, 0.))
            continue
        ident = catalogue.identities(group)
        for bag in bags:
            bag["truth_id"] = catalogue.truth_id(group, ident, bag["truth_key"].encode(), bag["skeleton"])
        slots = catalogue.slots(model, group)
        batches = defaultdict(list)
        for bag in bags:
            batches[bag["raw_path"]].append(bag)
        for path, same_store in batches.items():
            for start in range(0, len(same_store), 4):
                tile = same_store[start:start + 4]
                phi, weights = model.query(sources[path], [bag["spectra"] for bag in tile])
                # A single conversion per formula preserves our serving cache ABI.
                scores = score_slots(phi, weights, slots.expand(len(tile), -1, -1, -1)).cpu().numpy()
                for bag, row in zip(tile, scores, strict=True):
                    above, tied, rr = rank_slice(row, ident, group.reps, bag["truth_id"])
                    result.append(result_row(bag, group.stop - group.start, above, tied, rr))
    return pl.DataFrame(result)


def result_row(bag, count, better, tied, rr):
    return {
        **{k: bag[k] for k in ("panel", "bag_id", "qid", "disjoint", "pruned", "legacy_retained")},
        "drawings": count, "better": better, "tied": tied, "rr": rr,
        **{f"r{n}": (min(max(n - better, 0), tied + 1) / (tied + 1)) if better is not None else 0.
           for n in (48, 128)},
    }


def fixed_scores(model, panel):
    scans = {q["bag_id"]: q["spectra"] for q in panel.bags.iter_rows(named=True)}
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
        bond %= N_BOND_CODES
        slots[start:start + len(ids)] = model.encode(*to_cuda((atom, bond, mask)))[0]
        cache.update((int(row), start + i) for i, row in enumerate(ids))
    parts = []
    for group in rows.partition_by("bag_id", maintain_order=True):
        bag = group["bag_id"][0]
        phi, weights = model.query(panel.spectra, [scans[bag]])
        ix = torch.as_tensor([cache[r] for r in group["row"]], device="cuda")
        score = score_slots(phi, weights, slots[ix][None])[0].cpu().numpy()
        parts.append(group.select(PHYSICAL).with_columns(score=pl.Series(score), ll=pl.Series(score)))
    return pl.concat(parts)


def compare_recall(rows):
    frames = {name: rows.filter(pl.col("panel") == name) for name in PANELS}
    w1 = frames["w1"]
    frames |= {"w1_disjoint_1713": w1.filter("disjoint"), "w1_k128_pruned_111": w1.filter("pruned"),
               "w1_k128_pruned_disjoint": w1.filter(pl.col("pruned") & pl.col("disjoint"))}
    return {
        name: {"queries": df.height, "db_truths_scored": len(df) - df["better"].null_count(),
               "legacy_retained": df["legacy_retained"].sum(), "r48": df["r48"].mean(),
               "r128": df["r128"].mean(), "mrr25_expected_ties": df["rr"].mean(),
               "new_r128_on_legacy_misses": df.filter(~pl.col("legacy_retained"))["r128"].sum()}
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
    inputs = Inputs()
    payload = torch.load(inputs.bind(args.checkpoint), map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT:
        raise ValueError("checkpoint format does not match signed SpecWorld Stage 1")
    model = Scorer(payload)
    sources, requests = load_roster(inputs)
    catalogue = Catalogue(inputs)
    args.out.mkdir(parents=True, exist_ok=True)
    fixed, readouts = {}, {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for name in ACQUISITIONS:
            panel = open_panel(DATA, name, inputs)
            fixed[name] = fixed_scores(model, panel)
            report, _ = score_k64(DATA, name, fixed[name], inputs)
            readouts[name] = {
                "queries": report["queries"], "mrr25": report["mrr_at_25"]["pathion"],
                "mrr25_with_preserved_tail": report["mrr_at_25"]["pathion_with_tail"],
            }
        whole = full_read(model, catalogue, sources, requests)
    common = fixed[ACQUISITIONS[0]].select("qid", "ik14", "score").join(
        fixed[ACQUISITIONS[1]].select("qid", "ik14", pl.col("score").alias("null")),
        on=["qid", "ik14"], validate="1:1",
    )
    rho = (common.group_by("qid").agg(rho=pl.corr("score", "null", method="spearman"))
           .filter(pl.col("rho").is_finite()))
    perm = readouts[ACQUISITIONS[1]]
    median = rho["rho"].median()
    report = {
        "format": FORMAT, "scope": "whole catalogue within the signed true formula",
        "fixed_np500_k64": readouts, "median_rho": median, "rho_query_count": rho.height,
        "perm_gate": max(perm["mrr25"], perm["mrr25_with_preserved_tail"]) <= .100
                     and median is not None and median <= .25,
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
