"""Pack static paired writer menus and their native measured evidence on the CPU."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import BinaryIO

import numpy as np
import polars as pl
import torch

from casmi.aligned import wdata, writer
from casmi.aligned.analog_store import AnalogStore
from casmi.aligned.pack import WriterPack
from casmi.aligned.preference import CONTEXT_FIELDS

QUERIES = 16
CANDIDATES = 8
FIT_BATCHES = 128
DEV_BATCHES = 8
NP_SWITCH_WIDTH = 4


def paired_rows(owners: pl.DataFrame, coords: dict, pack: WriterPack, limit: int,
                switches: dict | None = None) -> list[dict]:
    """Match distinct truth keys within formula and ion, without reusing owners."""
    m_sp, sp_off = pack.m_sp, pack.sp_off
    remaining: list[dict] = []
    rng = np.random.default_rng(150)
    for (group,), frame in owners.group_by("group", maintain_order=True):
        rows = frame.to_dicts()
        menu = coords.get(group)
        if menu is None:
            continue
        matched: dict[int, list[dict]] = {}
        pending: set[int] = set()
        for i, item in enumerate(rows):
            mol = item["mol"]
            sp = m_sp[mol]
            start, end = sp_off[sp], sp_off[sp + 1]
            if end - start > limit:
                continue
            item["tokens"] = np.asarray(pack.sp_tok[start:end])
            item["menu"] = menu
            item["group"] = group
            scans = np.asarray(item["scan"])
            roots = np.asarray(item["root"])
            by_ion = pack.s_adduct[scans]
            pending.add(i)
            for ion in np.unique(by_ion[by_ion >= 0]):
                take = by_ion == ion
                matched.setdefault(int(ion), []).append(item | {
                    "index": i, "ion_scans": scans[take], "ion_copy": set(roots if switches is not None else roots[take])})
        for ion in sorted(matched, key=lambda k: (-len(matched[k]), k)):
            choices = [item for item in matched[ion] if item["index"] in pending]
            rng.shuffle(choices)
            for offset, left in enumerate(choices):
                if left["index"] not in pending:
                    continue
                for right in choices[offset + 1:]:
                    if right["index"] not in pending or not right["ion_copy"].isdisjoint(left["ion_copy"]):
                        continue
                    if switches is not None:
                        left_menu = np_switch_menu(left, right, switches)
                        right_menu = np_switch_menu(right, left, switches)
                        if left_menu is None or right_menu is None:
                            continue
                        left, right = left | {"menu": left_menu}, right | {"menu": right_menu}
                    break
                else:
                    continue
                if left["key"] == right["key"] or left["formula"] != right["formula"]:
                    raise ValueError("invalid same-formula partner owners")
                for item in (left, right):
                    pending.remove(item["index"])
                remaining.append({"formula": left["formula"], "paired": (left, right)})
    return remaining


def menus(candidates: pl.DataFrame, cfg: writer.WriterConfig, minimum: int = CANDIDATES - 2) -> dict:
    """Index candidate drawings on formula group at the native token limit."""
    ordered = (candidates.filter(pl.col("tokens").list.len().is_between(1, cfg.max_len - 2))
               .sort("group", "near_proxy", "np_member", "measured", "row",
                     descending=[False, True, True, True, False]))
    return {
        group: rows.drop("group").to_dicts()
        for (group,), rows in ordered.group_by("group", maintain_order=True)
        if len(rows) >= minimum
    }


def np_switch_menu(item: dict, peer: dict, switches: dict) -> list[dict] | None:
    """Choose the closest certified NP row and a distinct owner-specific switch."""
    excluded = {item["key"], peer["key"]}
    catalog = sorted((c for c in item["menu"] if c["key"] not in excluded),
                     key=lambda c: c["near"] != item["mol_id"])
    edits = switches.get(item["mol_id"], [])
    for candidate in catalog:
        edit = next((row for row in edits if row["key"] not in excluded and row["key"] != candidate["key"]), None)
        if edit is not None:
            return [candidate, edit]
    return None


def split_pairs(pairs: list[dict]) -> tuple[list[dict], np.ndarray]:
    """Partition on formulas before drawing complete batches of 16 queries."""
    rng = np.random.default_rng(218)
    counts = Counter(row["formula"] for row in pairs)
    formulas = sorted(counts)
    rng.shuffle(formulas)
    dev_formulas = set()
    target = min(DEV_BATCHES * QUERIES // 2, max(QUERIES // 2, len(pairs) // 10))
    total = 0
    for formula in formulas:
        dev_formulas.add(formula)
        total += counts[formula]
        if total >= target:
            break
    fit = [row for row in pairs if row["formula"] not in dev_formulas]
    dev = [row for row in pairs if row["formula"] in dev_formulas]
    rng.shuffle(fit)
    rng.shuffle(dev)
    fit_batches = min(len(fit) // (QUERIES // 2), FIT_BATCHES)
    dev_batches = min(len(dev) // (QUERIES // 2), DEV_BATCHES)
    if fit_batches < 4 or not dev_batches:
        raise ValueError("insufficient complete batches of disjoint formulas")
    selected = fit[:fit_batches * QUERIES // 2] + dev[:dev_batches * QUERIES // 2]
    return selected, np.arange(fit_batches + dev_batches) >= fit_batches


def prepare(pack: WriterPack, owners: pl.DataFrame, candidates: pl.DataFrame, donor_ok: np.ndarray,
            checkpoint: Path, analog_path: Path, out: BinaryIO, *,
            switches: dict | None = None) -> tuple[dict, list[Path]]:
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    cfg = writer.config_of(state["config"])
    if (state["step"] != 24000 or tuple(state["vocab"]) != pack.vocab.tokens
            or not cfg.context_v2 or not cfg.lossless
            or state["holdout"] != pack.guard["cohort_sha256"]):
        raise ValueError("the initializer is not the guarded v4 24k writer")
    width = CANDIDATES if switches is None else NP_SWITCH_WIDTH
    if switches is not None:
        switches = {mol: [row for row in edits if len(row["tokens"]) <= cfg.max_len - 2]
                    for mol, edits in switches.items()}
    minimum = width - 2 if switches is None else 1
    pairs = paired_rows(owners, menus(candidates, cfg, minimum), pack, cfg.max_len, switches)
    print(json.dumps({"eligible_matched_pairs": len(pairs)}), flush=True)
    selected, dev = split_pairs(pairs)
    shape = (len(dev), QUERIES, width)
    tok = np.full((*shape, cfg.max_len), pack.vocab.pad, dtype=np.uint8)
    keys = np.empty(shape, dtype="S14")
    packed_rows = np.full(shape, -1, dtype=np.int64)
    scan_rows = np.full((*shape[:2], cfg.spectra), -1, dtype=np.int64)
    mols = np.empty(shape[:2], dtype=np.int64)
    formulas = np.empty((*shape[:2], writer.N_ELEMENTS), dtype=np.int16)
    donors = np.full((*shape[:2], cfg.context), -1, dtype=np.int64)
    rng = np.random.default_rng(260)
    inputs = [checkpoint]
    dev_formula = {pair["formula"] for pair in selected[-int(dev.sum()) * QUERIES // 2:]}
    analog = None
    if switches is None:
        analog = AnalogStore(analog_path)
        if analog.meta["pack_cohort_sha256"] != pack.guard["cohort_sha256"]:
            raise ValueError("the analog store uses another training guard")
        donor_ok = donor_ok & analog.clean_lib
        dev_donor = pack.molecules["formula"].is_in(sorted(dev_formula)).to_numpy()
        all_keys = pack.molecules["key"].to_numpy()
        inputs += [analog_path / "meta.json", *(analog_path / f"{name}.npy" for name in
                   ("clean_lib", "train_nb", "train_sim", "m_mass", "cc_off", "cc_mz", "cc_w", "adduct_carrier"))]
    fields = (*writer.evidence_fields(cfg), *CONTEXT_FIELDS)
    _, evidence = wdata.Shape(wdata.Bucket(cfg.max_len, len(selected) * 2, 0), cfg).empty(pack.vocab.pad)
    acquired = wdata._evidence(pack)
    targets = wdata._targets_lossless(evidence)
    np_count = scan_count = 0
    for p, pair in enumerate(selected):
        paired = pair["paired"]
        # Use blind evidence for one pair in four. The other pairs see only
        # lineage-safe measured context and never a slate member as an analog.
        blind = p % 4 == 0
        for side, item in enumerate(paired):
            peer = paired[1 - side]
            n = 2 * p + side
            i, j = divmod(n, QUERIES)
            mol = item["mol"]
            mols[i, j] = mol
            formulas[i, j] = pack.m_formula[mol]
            if not np.array_equal(pack.m_formula[mol], pack.m_formula[peer["mol"]]):
                raise ValueError("paired writer formula vectors differ")
            first = [(item["key"], item["tokens"]), (peer["key"], peer["tokens"])]
            menu = item["menu"]
            if switches is None:
                menu = [c for c in menu if c["key"] not in (item["key"], peer["key"])]
                menu.sort(key=lambda c: c["near"] != item["mol_id"])
                if len(menu) < width - 2:
                    raise ValueError("a filled pair has fewer than six eligible distinct decoys")
            for k, (key, tokens) in enumerate(first):
                keys[i, j, k] = key
                tok[i, j, k, :len(tokens)] = tokens
            for k, c in enumerate(menu[:width - 2], 2):
                sequence = [pack.vocab.bos, *c["tokens"], pack.vocab.eos]
                keys[i, j, k] = c["key"]
                packed_rows[i, j, k] = c["row"]
                tok[i, j, k, :len(sequence)] = sequence
                np_count += c["np_member"]

            scans = rng.permutation(item["ion_scans"])
            # Mix single scans of matching ion with multi-scan evidence of the
            # same ion. Sampling without replacement preserves physical reads.
            scans = scans[:1] if p % 2 == 0 else scans[:cfg.spectra]
            scan_rows[i, j, :len(scans)] = scans
            scan_count += len(scans)
            wdata.fill_query_lossless(n, scans, *wdata.no_aug(len(scans)), *acquired, *targets)
            if analog is not None and not blind and donor_ok[mol]:
                neighbors = np.asarray(analog.train_nb[mol])
                allowed = (neighbors >= 0) & donor_ok[np.maximum(neighbors, 0)]
                allowed &= ~np.isin(all_keys[np.maximum(neighbors, 0)], keys[i, j].astype(str))
                if not dev[i]:
                    allowed &= ~dev_donor[np.maximum(neighbors, 0)]
                slots = neighbors[allowed][:cfg.context]
                if len(slots):
                    donors[i, j, :len(slots)] = slots
                    sims = np.asarray(analog.train_sim[mol])[allowed][:cfg.context]
                    wdata.fill_analog_slots(evidence, n, n, float(analog.m_mass[mol]), slots, sims,
                                           pack.m_sp, pack.sp_off, pack.sp_tok, pack.m_formula, analog)
    atom_counts = pack.vocab.atoms()[tok].sum(axis=-2)
    if not (atom_counts == formulas[..., writer.HEAVY_COLUMNS][:, :, None]).all():
        raise ValueError("a sampled canonical sequence does not have the expected heavy-atom formula")
    data = {f: evidence[f].reshape(*shape[:2], *evidence[f].shape[1:]) for f in fields}
    np.savez(out, tokens=tok, formula=formulas, keys=keys, candidate_rows=packed_rows, mols=mols,
             scans=scan_rows, donors=donors, dev=dev, **data)
    report = {
        "queries": int(mols.size), "train_queries": int((~dev).sum()) * QUERIES,
        "dev_queries": int(dev.sum()) * QUERIES, "width": width, "scans": scan_count,
        "eligible_pairs": len(pairs), "np_decoy_roles": np_count,
        "queries_with_routed_donors": int((donors >= 0).any(-1).sum()),
        "native_length": cfg.max_len,
    }
    if switches is not None:
        report.update(cohort="np-switch", np_truth_roles=int(mols.size), np_peer_roles=int(mols.size),
                      switch_decoy_roles=int(mols.size), distinct_fit_formulas=len({p["formula"] for p in selected}
                                                                               - dev_formula))
    return report, inputs
