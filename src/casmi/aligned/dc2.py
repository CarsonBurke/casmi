"""c2 trained on the decision it serves: same-formula ranking of structures for a spectrum (docs/briefs/2026-11-20/dc2.md).

    python -m casmi.aligned.dc2 groups                       # CPU: the formula groups, embargo and folds
    python -m casmi.aligned.dc2 train --arm listwise|raw|mle # GPU (mlq): a continuation of the served c2, then its val read
    python -m casmi.aligned.dc2 val --run runs/aligned/c2    # GPU (mlq): a checkpoint's val read alone

Unit: a formula with k >= 2 measured training structures in the writer pack (`casmi.aligned.pack`). A step draws
groups; each gives up to `MAX_BAGS` of its members as bags (1..9 of the member's training spectra, drawn as c2's own
training draws a query, `c2.peaks` = 118 peaks over the bag, exactly c2's served quota) and one candidate list shared
by the group's bags: the bag members first, then the group's other measured members and catalogue isomers (prior rows
of the formula whose key is no member's). Every candidate is read against every bag of its group: a (bags, cands)
matrix s of log likelihoods (canonical spelling, the served q).

Objective (arm listwise): MLE (per-token mean NLL of each bag's own structure) + the donor-centred listwise CE,
    c[i, j] = s[i, j] - mean_{i' != i} s[i', j]     (i' over the group's other bags: same formula, other structures)
    CE_i = logsumexp_j c[i, j] - c[i, own(i)],
summed over bags and divided by the same token count as the MLE term (so a bag's CE weighs as its sequence NLL). Any
spectrum-independent per-structure offset b_j adds equally to s[i, j] and to its donor mean and cancels in c: the loss
cannot reward the structure offset that q carries (brief; `casmi.omni.objective`). Arm mle: the MLE term alone on the
same bags, same steps, same optimizer: the matched control for the objective. Arm raw: the same CE on the raw s, the
order the served q ranks by, so the per-structure offset is trained too (the bench read showed that offset is signal
there: removing any share of it from q loses, standalone and fused).

Embargo (`groups`): every evaluation and S1 query's formula and key, W1's first formula of every evaluation query, the
Enveda external panel's keys and formulas (`scripts.c2rank.external_embargo`), the prospective bench panels' keys and
formulas (`data/bench/fresh/v1`). No group of an embargoed formula is built; no catalogue row of an embargoed key is a
candidate. Held panels (`casmi.data.held_panels`, rule series-guard v2, both series panels): no held structure is a
member or a candidate, and no held scan is drawn into a bag (`held_rows.npy`, per pack spectrum row). The formula
vetoes are not applied. The mle/listwise/raw runs of 2026-11-20 predate the guard (`groups/`, 8,040 guarded members):
equally leaky with each other on the series panels; new runs build `groups_guard/`. Folds: 1/20 of the remaining formulas (hash of the Hill formula) are `val`, never trained by any arm: the
in-distribution read (`val`), whose spectra are c2's own training spectra for both arms alike (an in-sample read for
the origin; arms compare on equal footing, absolute levels are inflated).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from casmi import usage
from casmi.aligned.pack import FormulaIndex, WriterPack, key_ids
from casmi.aligned.wdata import _evidence, _targets, fill_query, spectra_counts
from casmi.aligned.writer import ABSENT, EVIDENCE, Writer, config_of
from casmi.batchbuf import layout, views
from casmi.cuda_graph import compiled
from casmi.data.held_panels import SERIES, exclusion
from casmi.inverse.annotate import N_ELEMENTS, formula_counts

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/tmp/dc2_20261120"
ORIGIN = ROOT / "runs/aligned/c2/best.pt"
ORIGIN_SHA256 = "b8aab786911d20930f236941958a4992419df46c017e1fb8c333fdb831e65450"
VAL_SHARE = 20  # 1 in this many eligible formulas is the val fold
MAX_BAGS = 4  # bags a group gives a step
LENGTHS = (56, 88, 162)  # token buckets, as c2's (`casmi.aligned.wdata.BUCKETS`)


# ---------------------------------------------------------------------------------------------------------------------
# Groups


def embargo() -> tuple[set[bytes], np.ndarray, dict]:
    """(formula count vectors as bytes, key ids, receipt): what no training row may touch."""
    import sys

    sys.path.insert(0, str(ROOT))
    from scripts.c2rank import external_embargo

    cwd = os.getcwd()
    os.chdir(ROOT)  # the external guard's paths are relative to the checkout's root
    try:
        ext_keys, ext_formulas, ext_receipt = external_embargo.load()
    finally:
        os.chdir(cwd)
    pack = WriterPack()
    q = pack.queries
    mol_formula = pack.molecules["formula"].to_list()
    formulas = [mol_formula[m] for m in q["mol"].to_list()]
    keys = pack.molecules["key"].gather(q["mol"]).to_list()
    ev = pl.read_parquet(ROOT / "data/eval_lists/v1/queries.parquet", columns=["formula", "w1_formula", "key"])
    formulas += ev["formula"].to_list() + ev["w1_formula"].drop_nulls().to_list()
    keys += ev["key"].to_list()
    formulas += sorted(ext_formulas)
    keys += sorted(ext_keys)
    fresh = {}
    for name in ("fresh-massbank", "fresh-enveda"):
        t = pl.read_parquet(ROOT / f"data/bench/fresh/v1/{name}.parquet", columns=["key", "formula", "catalogue_ik14"])
        formulas += t["formula"].drop_nulls().to_list()
        keys += t["key"].drop_nulls().to_list() + t["catalogue_ik14"].drop_nulls().to_list()
        fresh[name] = len(t)
    counts = formula_counts(formulas)
    blocked = {c.tobytes() for c in counts if c.any()}
    keys = [k for k in set(keys) if k and len(k) == 14]
    receipt = {"formulas": len(blocked), "keys": len(keys), "external": ext_receipt, "fresh_rows": fresh,
               "query_sets": q.group_by("set").len().sort("set").rows()}
    return blocked, np.unique(key_ids(pl.Series(keys))), receipt


@dataclass(frozen=True)
class Held:
    """The held-panel guard on the writer pack: per pack spectrum row whether it may not train (its structure is held
    or the guard lists the scan), and the held structures' keys (no member, no candidate)."""

    rows: np.ndarray
    keys: pl.Series


def held_rows(pack: WriterPack, m_key: np.ndarray) -> Held:
    """`casmi.data.held_panels`' exclusion (rule `SERIES`) mapped onto the pack: a pack row's `spec_id` is its
    corpus spectrum store row, the index `Exclusion.spectra` is per."""
    ex = exclusion((SERIES,))
    spec = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
    held_mol = np.isin(m_key, key_ids(ex.keys))
    return Held(rows=ex.spectra[spec] | held_mol[np.asarray(pack.s_mol)], keys=ex.keys)


def build_groups(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with usage.Scope() as scope:
        pack, index = WriterPack(), FormulaIndex(WriterPack().path)
        blocked, blocked_keys, receipt = embargo()
        guard = held_rows(pack, np.asarray(index.m_key))
        guard_keys = pl.Series(key_ids(guard.keys), dtype=pl.UInt64).implode()
        np.save(out / "held_rows.npy", guard.rows)
        mols, off = pack.train_spectra()
        free = np.add.reduceat(~guard.rows[pack.train_rows], off[:-1]) if len(mols) else np.zeros(0, np.int64)
        canonical = pack.molecules["canonical"].to_numpy()
        m_sp, sp_off = np.asarray(pack.m_sp), np.asarray(pack.sp_off)
        m_f = np.asarray(index.m_f)
        m_key = np.asarray(index.m_key)
        f_counts = np.asarray(index.formula)
        f_blocked = np.array([c.tobytes() in blocked for c in f_counts])
        length = (sp_off[m_sp[mols] + 1] - sp_off[m_sp[mols]]).astype(np.int64)  # the first spelling's
        member = pl.DataFrame({"mol": mols, "f": m_f[mols], "key": m_key[mols], "length": length,
                               "spectra": free, "j": np.arange(len(mols))})
        n_mols = len(member)
        member = member.filter(pl.Series(canonical[mols]) & (pl.col("f") >= 0))
        dropped_noncanonical = n_mols - len(member)
        member = member.filter(~pl.col("key").is_in(pl.Series(blocked_keys, dtype=pl.UInt64).implode()))
        member = member.unique("key", keep="first", maintain_order=True)  # one structure per key
        n_before_guard = len(member)
        member = member.filter(~pl.col("key").is_in(guard_keys) & (pl.col("spectra") > 0))
        dropped_guard = n_before_guard - len(member)
        per_f = member.group_by("f").agg(k=pl.len()).filter(pl.col("k") >= 2)
        eligible = per_f["f"].to_numpy()
        n_eligible_before = len(eligible)
        eligible = eligible[~f_blocked[eligible]]
        member = member.filter(pl.col("f").is_in(eligible)).sort("f", "mol")
        # Catalogue isomers: prior rows of the formula, key neither a member's nor embargoed, canonical spelling.
        start_f, rows_f = np.asarray(index.start), np.asarray(index.rows)
        prior_off, prior_key = np.asarray(pack.prior_off), np.asarray(index.prior_key)
        f_sorted = np.sort(eligible)
        cat_rows = np.concatenate([rows_f[start_f[f]:start_f[f + 1]] for f in f_sorted])
        cat_f = np.repeat(f_sorted, [start_f[f + 1] - start_f[f] for f in f_sorted])
        cat = pl.DataFrame({"row": cat_rows, "f": cat_f, "key": prior_key[cat_rows],
                            "length": np.diff(prior_off)[cat_rows].astype(np.int64),
                            "held": np.asarray(pack.prior_held)[cat_rows]})
        cat = (cat.join(member.select("f", "key"), on=["f", "key"], how="anti")
               .filter(~pl.col("key").is_in(pl.Series(blocked_keys, dtype=pl.UInt64).implode()) & ~pl.col("held")
                       & ~pl.col("key").is_in(guard_keys))
               .drop("held")
               .unique(["f", "key"], keep="first", maintain_order=True))
        fold = np.array([int.from_bytes(hashlib.sha256(c.tobytes()).digest()[:8], "little") % VAL_SHARE == 0
                         for c in f_counts[f_sorted]])
        groups = (member.group_by("f").agg(k=pl.len(), length=pl.col("length").max(), spectra=pl.col("spectra").sum())
                  .join(cat.group_by("f").agg(catalogue=pl.len()), on="f", how="left").fill_null(0)
                  .join(pl.DataFrame({"f": f_sorted, "val": fold}), on="f").sort("f"))
        member.write_parquet(out / "members.parquet")
        cat.write_parquet(out / "catalogue.parquet")
        groups.write_parquet(out / "groups.parquet")
        bucket = np.searchsorted(np.array(LENGTHS), groups["length"].to_numpy())
        report = {"train_spelled_molecules": n_mols, "dropped_noncanonical_or_no_formula": dropped_noncanonical,
                  "formulas_k2_before_embargo": n_eligible_before, "formulas": len(groups),
                  "formulas_val": int(groups["val"].sum()), "members": len(member), "catalogue_rows": len(cat),
                  "members_by_k": groups["k"].describe().rows(), "catalogue_per_formula": groups["catalogue"].describe().rows(),
                  "train_formulas_by_bucket": np.bincount(bucket[~groups["val"].to_numpy()], minlength=len(LENGTHS) + 1).tolist(),
                  "embargo": receipt,
                  "guard": {"rule": SERIES, "held_keys": guard.keys.len(), "held_pack_rows": int(guard.rows.sum()),
                            "members_dropped": dropped_guard}}
    report |= {"seconds": time.monotonic() - start, "scope": scope.report(), "main": usage.process()}
    (out / "groups.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps(report, indent=1, default=str))


# ---------------------------------------------------------------------------------------------------------------------
# Batches


@dataclass(frozen=True)
class Shape:
    """A step's fixed buffer: `bags` memory rows and `cands` candidate slots per bag of `length` tokens."""
    length: int
    bags: int
    cands: int
    spectra: int
    peaks: int
    alts: int
    energies: int

    def fields(self) -> dict:
        b, s, t, a = self.bags, self.spectra, self.peaks, self.alts
        return {"tokens": (np.uint8, (b, self.cands, self.length)), "formula": (np.int16, (b, N_ELEMENTS)),
                "own": (np.int64, (b,)), "group": (np.int64, (b,)), "donors": (np.float32, (b,)),
                "source": (np.uint8, (b,)), "s_adduct": (np.int16, (b, s)), "s_ce": (np.float32, (b, s, self.energies)),
                "s_pmz": (np.float32, (b, s)), "p_slot": (np.uint8, (b, t)), "p_mz": (np.float32, (b, t)),
                "p_w": (np.float32, (b, t)), "p_n": (np.uint8, (b, t)), "p_alt": (np.uint8, (b, t, a, N_ELEMENTS)),
                "p_err": (np.int16, (b, t, a)), "p_kind": (np.uint8, (b, t, a))}

    def layout(self):
        return layout(self.fields())

    def views(self, buf):
        return views(buf, self.layout()[0])

    def empty(self, pad: int) -> tuple[np.ndarray, dict]:
        buf = np.zeros(self.layout()[1], np.uint8)
        v = self.views(buf)
        v["tokens"][:] = pad
        v["s_adduct"][:] = -1
        v["s_ce"][:] = np.nan
        v["p_slot"][:] = ABSENT
        v["group"][:] = self.bags  # padding: a group of its own, out of every sum
        return buf, v


# Bags a step holds per bucket. Reads (bags x cands) match c2's own rows a step at cands 16: ~21-42k target tokens.
BAGS = {56: 48, 88: 32, 162: 16}


class Groups:
    """The built groups as arrays a batch draws from (one instance per loader worker)."""

    def __init__(self, path: Path, fold: str):
        g = pl.read_parquet(path / "groups.parquet").filter(pl.col("val") == (fold == "val"))
        m = pl.read_parquet(path / "members.parquet").join(g.select("f"), on="f", how="semi").sort("f", "mol")
        c = pl.read_parquet(path / "catalogue.parquet").join(g.select("f"), on="f", how="semi").sort("f", "row")
        self.g = g
        self.f = g["f"].to_numpy()
        self.bucket = np.searchsorted(np.array(LENGTHS), g["length"].to_numpy())
        # groups.parquet is sorted by formula, so each group's members and catalogue rows are one contiguous run
        self.m_off = np.r_[np.searchsorted(m["f"].to_numpy(), self.f), len(m)]
        self.c_off = np.r_[np.searchsorted(c["f"].to_numpy(), self.f), len(c)]
        self.m_mol, self.m_j = m["mol"].to_numpy(), m["j"].to_numpy()
        self.c_row, self.c_len = c["row"].to_numpy(), c["length"].to_numpy()
        self.m_key, self.c_key = m["key"].to_numpy(), c["key"].to_numpy()


class Draws:
    """Batch n of a fold's stream: a function of (seed, n) alone, so the two arms see the same bags step for step
    (the candidate fill draws from its own stream and only the listwise arm reads it)."""

    def __init__(self, path: Path, fold: str, config, cands: int, seed: int, val_bags: int = 8, val_cands: int = 32):
        self.path, self.fold, self.config, self.cands, self.seed = path, fold, config, cands, seed
        self.val_bags, self.val_cands = val_bags, val_cands
        self._ready = False

    def __getstate__(self):
        return {k: self.__dict__[k] for k in ("path", "fold", "config", "cands", "seed", "val_bags", "val_cands")} | {"_ready": False}

    def _prepare(self) -> None:
        pack = self.pack = WriterPack()
        self.groups = Groups(self.path, self.fold)
        self.mols, self.off = pack.train_spectra()
        self.rows = pack.train_rows
        self.held = np.load(self.path / "held_rows.npy", mmap_mode="r")
        counts = spectra_counts(pack)[: self.config.spectra + 1]
        self.counts = counts / counts.sum()
        self.m_sp, self.sp_off, self.sp_tok = np.asarray(pack.m_sp), np.asarray(pack.sp_off), pack.sp_tok
        self.prior_off, self.prior_tok = np.asarray(pack.prior_off), pack.prior_tok
        self.m_formula = np.asarray(pack.m_formula)
        self.evidence = _evidence(pack)
        self.pad = pack.vocab.pad
        c = self.config
        self.shapes = {L: Shape(L, BAGS[L], self.cands, c.spectra, c.peaks, c.alts, c.energies) for L in LENGTHS}
        by_bucket = [np.flatnonzero(self.groups.bucket == b) for b in range(len(LENGTHS))]
        self.by_bucket = by_bucket
        # A bucket is drawn in proportion to its groups over the groups a step of it holds (~one pass per epoch).
        per_step = np.array([BAGS[L] / 2.6 for L in LENGTHS])
        share = np.array([len(x) for x in by_bucket]) / per_step
        self.bucket_p = share / share.sum()
        self._ready = True

    def _bag(self, rng, v, i, j_mol, quota_rng) -> None:
        own = self.rows[self.off[j_mol]:self.off[j_mol + 1]]
        own = own[~self.held[own]]
        k = min(int(quota_rng.choice(len(self.counts), p=self.counts)), len(own))
        chosen = np.sort(quota_rng.choice(own, k, replace=False))
        v["formula"][i] = self.m_formula[self.mols[j_mol]]
        fill_query(i, chosen, self.config.peaks // k, *self.evidence, *_targets(v))

    def _member_tok(self, mol):
        s = self.m_sp[mol]
        return self.sp_tok[self.sp_off[s]:self.sp_off[s + 1]]

    def _cands(self, rng, g, chosen, length, n):
        """The group's candidate list: its bag members, then other members and catalogue isomers (each up to half
        of what is left, the other kind filling a shortfall), at most `n`, each within `length` tokens."""
        G = self.groups
        a, b = G.m_off[g], G.m_off[g + 1]
        others = np.setdiff1d(np.arange(a, b), chosen)
        others = others[rng.permutation(len(others))]
        ca, cb = G.c_off[g], G.c_off[g + 1]
        cat = np.arange(ca, cb)
        cat = cat[G.c_len[cat] <= length]
        cat = cat[rng.permutation(len(cat))]
        room = n - len(chosen)
        n_other = min(len(others), max(room // 2, room - len(cat)))
        n_cat = min(len(cat), room - n_other)
        toks = [self._member_tok(G.m_mol[x]) for x in chosen] + [self._member_tok(G.m_mol[x]) for x in others[:n_other]]
        toks += [self.prior_tok[self.prior_off[G.c_row[x]]:self.prior_off[G.c_row[x] + 1]] for x in cat[:n_cat]]
        return toks

    def batch(self, n: int) -> tuple[int, np.ndarray]:
        if not self._ready:
            self._prepare()
        G = self.groups
        rng_bucket, rng_groups, rng_spectra, rng_cands = (np.random.default_rng([self.seed, n, s]) for s in range(4))
        b = int(rng_bucket.choice(len(LENGTHS), p=self.bucket_p))
        L = LENGTHS[b]
        shape = self.shapes[L]
        buf, v = shape.empty(self.pad)
        pool = self.by_bucket[b]
        order = pool[rng_groups.permutation(len(pool))]
        i = 0
        for slot, g in enumerate(order):
            room = shape.bags - i
            if room < 2:
                break
            a, e = G.m_off[g], G.m_off[g + 1]
            k = min(e - a, MAX_BAGS, room)
            chosen = a + np.sort(rng_groups.choice(e - a, k, replace=False))
            toks = self._cands(rng_cands, g, chosen, L, shape.cands) if shape.cands > 1 else None
            for t, x in enumerate(chosen):
                self._bag(rng_groups, v, i, G.m_j[x], rng_spectra)
                v["group"][i], v["donors"][i] = slot, k - 1
                if toks is None:
                    tok = self._member_tok(G.m_mol[x])
                    v["tokens"][i, 0, :len(tok)] = tok
                    v["own"][i] = 0
                else:
                    for c, tok in enumerate(toks):
                        v["tokens"][i, c, :len(tok)] = tok
                    v["own"][i] = t
                i += 1
        return b, buf

    def val_groups(self):
        """Every val group once, as (shape, buffer, per-bag group ids, per-bag cand count) chunks: all members up to
        `val_bags` bags, `val_cands` candidates; spectra drawn as in training (seeded by group)."""
        if not self._ready:
            self._prepare()
        G = self.groups
        out = []
        for b, L in enumerate(LENGTHS):
            if L not in BAGS:
                continue
            pool = self.by_bucket[b]
            bags = max(BAGS[L] * self.cands // self.val_cands, self.val_bags)
            shape = Shape(L, bags, self.val_cands, self.config.spectra, self.config.peaks, self.config.alts,
                          self.config.energies)
            buf, v = shape.empty(self.pad)
            i, slot, meta = 0, 0, []
            for g in pool:
                a, e = G.m_off[g], G.m_off[g + 1]
                rng = np.random.default_rng([self.seed, 7, int(G.f[g])])
                k = min(e - a, self.val_bags)
                if shape.bags - i < k:
                    out.append((b, shape, buf, meta))
                    buf, v = shape.empty(self.pad)
                    i, slot, meta = 0, 0, []
                chosen = a + np.sort(rng.choice(e - a, k, replace=False))
                toks = self._cands(rng, g, chosen, L, shape.cands)
                for t, x in enumerate(chosen):
                    self._bag(rng, v, i, G.m_j[x], rng)
                    v["group"][i], v["donors"][i] = slot, k - 1
                    for c, tok in enumerate(toks):
                        v["tokens"][i, c, :len(tok)] = tok
                    v["own"][i] = t
                    i += 1
                meta.append((int(G.f[g]), k, len(toks), int(e - a)))
                slot += 1
            if meta:
                out.append((b, shape, buf, meta))
        return out


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, draws: Draws, start: int, stop: int):
        self.draws, self.start, self.stop = draws, start, stop

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        w, n = (info.id, info.num_workers) if info else (0, 1)
        for step in range(self.start + w, self.stop, n):
            b, buf = self.draws.batch(step)
            yield step, b, torch.from_numpy(buf)


# ---------------------------------------------------------------------------------------------------------------------
# Model


def read_matrix(model: Writer, v: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """(bags, cands) summed NLL and target counts of every candidate read against its bag. One encoder pass per bag;
    the cross-attention reads the bag's memory with all its candidates' tokens as one query sequence (no copy of the
    memory per candidate); self-attention stays within each candidate (causal)."""
    tokens = v["tokens"].long()
    B, N, L = tokens.shape
    evidence = {k: v[k] for k in EVIDENCE}
    memory, mask = model.encode(v["formula"], **evidence)
    inputs, targets = tokens[:, :, :-1].reshape(B * N, L - 1), tokens[:, :, 1:].reshape(B * N, L - 1)
    heavy = model.heavy(v["formula"])  # (B, E')
    remaining = heavy.repeat_interleave(N, 0)[:, None] - model.token_atoms[inputs].cumsum(1)
    positions = torch.arange(L - 1, device=tokens.device)
    x = model.token(inputs) + model.position(positions) + model.remaining(model_count(remaining))
    cross_mask = mask[:, None, None, :]
    d = x.shape[-1]
    for block in model.decoder:
        h = block.heads
        q, k, vv = block.qkv(block.ln1(x)).view(B * N, L - 1, 3, h, d // h).permute(2, 0, 3, 1, 4)
        q, k = F.rms_norm(q, (q.shape[-1],)), F.rms_norm(k, (k.shape[-1],))
        a = F.scaled_dot_product_attention(q, k, vv, is_causal=True)
        x = x + block.out(a.transpose(1, 2).reshape(B * N, L - 1, d))
        ck, cv = block.project_memory(memory)  # (B, h, M, dh)
        q = block.cross_q(block.ln_cross(x)).view(B, N * (L - 1), h, d // h).transpose(1, 2)
        q = F.rms_norm(q, (q.shape[-1],))
        a = F.scaled_dot_product_attention(q, ck, cv, attn_mask=cross_mask)
        x = x + block.cross_out(a.transpose(1, 2).reshape(B * N, L - 1, d))
        x = x + block.ffn(block.ln2(x))
    logits = model.output(model.decoder_norm(x))
    nll = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=model.config.pad,
                          reduction="none").view(B, N, L - 1)
    return nll.sum(-1), (targets != model.config.pad).sum(-1).view(B, N).float()


def model_count(remaining):
    from casmi.denovo.model import count_features

    return count_features(remaining)


def centred(s: torch.Tensor, group: torch.Tensor, donors: torch.Tensor, groups: int) -> torch.Tensor:
    """c[i, j] = s[i, j] - mean over the other bags i' of i's group of s[i', j] (`donors` = their count, >= 1)."""
    total = s.new_zeros(groups + 1, s.shape[1]).index_add_(0, group, s)
    return s - (total[group] - s) / donors.clamp(min=1)[:, None]


def objective(nll, count, v, weight: float, centre: bool = True):
    """(loss, stats): MLE on each bag's own structure + `weight` x the listwise CE over the group's candidates, on
    donor-centred scores (`centre`, arm listwise) or on the raw scores the served q ranks by (arm raw)."""
    B, N = nll.shape
    bag = v["group"] < B
    own = v["own"]
    real = count > 0
    rows = torch.arange(B, device=nll.device)
    own_nll, own_count = nll[rows, own], count[rows, own]
    tokens = (own_count * bag).sum()
    mle = (own_nll * bag).sum() / tokens
    stats = {"mle": mle.detach(), "tokens": tokens.detach(), "bags": bag.sum().float()}
    if N == 1:
        return mle, stats
    s = (-nll).masked_fill(~real, 0.0)
    # A padding bag reads zeros throughout (finite, no gradient): -inf rows would give NaN gradients through logsumexp.
    valid = real & bag[:, None]
    c = centred(s, v["group"], v["donors"], B) if centre else s
    c = torch.where(valid, c, torch.where(bag[:, None], -torch.inf, 0.0))
    ce = (torch.logsumexp(c, 1) - c[rows, own]) * bag
    listwise = ce.sum() / tokens
    raw = s.masked_fill(~valid, -torch.inf)
    stats |= {"ce": (ce.sum() / bag.sum()).detach(),
              "top1_centred": ((c.argmax(1) == own) & bag).sum().float().detach() / bag.sum(),
              "top1_raw": ((raw.argmax(1) == own) & bag).sum().float().detach() / bag.sum()}
    return mle + weight * listwise, stats


# ---------------------------------------------------------------------------------------------------------------------
# Training


@dataclass
class Recipe:
    steps: int = 1600
    lr: float = 3e-5  # c2's AdamW rate where its cosine ended (3e-4 x 0.1)
    muon_lr: float = 5e-4  # c2's NorMuon rate where its cosine ended (5e-3 x 0.1)
    weight_decay: float = 0.01
    muon_wd: float = 0.05
    optimizer: str = "normuon"
    warmup: int = 50
    schedule: str = "cosine"
    min_lr_frac: float = 0.0
    cands: int = 16
    weight: float = 1.0
    seed: int = 0
    workers: int = 6


def _load(path: Path, device) -> tuple[Writer, dict]:
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    vocab = WriterPack().vocab
    if tuple(state["vocab"]) != vocab.tokens:
        raise ValueError("vocabulary mismatch between the checkpoint and the writer pack")
    model = Writer(config_of(state["config"]), vocab)
    model.load_state_dict(state["model"])
    return model.to(device), state


@torch.no_grad()
def parity(model: Writer, v: dict) -> dict:
    """`read_matrix` against `Writer.read` (one memory row per candidate) on a batch, both in full fp32: the same
    sums up to fp32 rounding (in bf16 the two differ by rounding alone, ~0.15 nats a sequence at the median, as their
    matmul shapes differ)."""
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        nll, count = read_matrix(model, v)
        memory, mask = model.encode(v["formula"], **{k: v[k] for k in EVIDENCE})
        B, N, L = v["tokens"].shape
        owner = torch.arange(B, device=nll.device).repeat_interleave(N)
        ref = model.read(v["tokens"].long().flatten(0, 1), owner, v["formula"], memory, mask).view(B, N, 2)
    finally:
        torch.set_float32_matmul_precision(precision)
    real = count > 0
    d = (nll - ref[..., 0]).abs()[real]
    out = {"pairs": int(real.sum()), "max_abs": d.max().item(), "p50_abs": d.median().item(),
           "count_equal": bool((count == ref[..., 1]).all())}
    if out["max_abs"] > 2e-3 or not out["count_equal"]:
        raise ValueError(f"shared-memory read disagrees with Writer.read: {out}")
    return out


def place(buf: torch.Tensor, shape: Shape, device) -> dict:
    return shape.views(buf.to(device, non_blocking=True))


def train(arm: str, out: Path, recipe: Recipe, groups: Path) -> dict:
    from casmi.receipt import file_digest
    from casmi.training import lr_at, make_optimizers, set_lr_scale

    if file_digest(ORIGIN)["sha256"] != ORIGIN_SHA256:
        raise ValueError("origin checkpoint differs from the served c2")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    model, state = _load(ORIGIN, device)
    model.train()
    cands = 1 if arm == "mle" else recipe.cands
    weight = 0.0 if arm == "mle" else recipe.weight
    draws = Draws(groups, "train", model.config, cands, recipe.seed)
    opts = make_optimizers(model, model.hidden_matrices(), recipe)
    params = list(model.parameters())
    shapes = {L: Shape(L, BAGS[L], cands, model.config.spectra, model.config.peaks, model.config.alts,
                       model.config.energies) for L in LENGTHS}

    def step_fn(v):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nll, count = read_matrix(model, v)
        return objective(nll, count, v, weight, centre=arm == "listwise")

    step_c = compiled(step_fn, variants=2 * len(LENGTHS))  # a bucket's shape (`LENGTHS`) each
    loader = torch.utils.data.DataLoader(Stream(draws, 0, recipe.steps), batch_size=None, num_workers=recipe.workers,
                                         pin_memory=True, prefetch_factor=4, multiprocessing_context="forkserver")
    log, sums, t0 = [], {}, time.perf_counter()
    first = {}
    for step, b, buf in loader:
        set_lr_scale(opts, lr_at(step, recipe.steps, recipe.warmup, recipe) / recipe.lr)
        v = place(buf, shapes[LENGTHS[b]], device)
        if step == 0:
            checks = parity(model, v)
            print(json.dumps({"parity": checks}), flush=True)
        tic = time.perf_counter()
        loss, stats = step_c(v)
        loss.backward()
        for opt in opts:
            opt.step()
        for p in params:
            p.grad = None
        if LENGTHS[b] not in first:
            torch.cuda.synchronize()
            first[LENGTHS[b]] = time.perf_counter() - tic
        for k, x in stats.items():
            sums.setdefault(k, []).append(x)
        if (step + 1) % 100 == 0 or step + 1 == recipe.steps:
            rec = {"step": step + 1, "s": time.perf_counter() - t0} | {
                k: torch.stack(x).mean().item() for k, x in sums.items()}
            if not all(math.isfinite(x) for x in rec.values()):
                raise ValueError(f"non-finite at {rec}")
            log.append(rec)
            print(json.dumps(rec), flush=True)
            sums.clear()
    torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    saved = {"model": model.state_dict(), "config": state["config"], "vocab": state["vocab"], "step": recipe.steps,
             "continuation": {"arm": arm, "origin": ORIGIN_SHA256, "recipe": recipe.__dict__,
                              "groups": file_digest(groups / "groups.parquet")}}
    temp = out / "best.pt.partial"
    torch.save(saved, temp)
    os.replace(temp, out / "best.pt")
    (out / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
    return {"arm": arm, "parity": checks, "train_s": train_s, "first_step_s": first, "device_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
            "checkpoint": file_digest(out / "best.pt")}


# ---------------------------------------------------------------------------------------------------------------------
# The val read


@torch.no_grad()
def group_ranks(S: np.ndarray, own: np.ndarray) -> tuple[list[tuple], list[tuple]]:
    """One val group's reads from its (bags, cands) score matrix S, bag i's own structure in column own[i]: per bag
    (i, its structure's rank by the raw score, by the donor-centred score); per ordered pair of bags (i, j): (i, j,
    the rank of i's structure on j's spectra, the 2x2 interaction s(i, i) + s(j, j) > s(i, j) + s(j, i), and whether
    i's structure beats j's own on j's spectra). The raw and centred ranks count ties half; the swap rank counts only
    strictly higher scores."""
    k, n = S.shape
    if len(np.unique(own)) != k or (own < 0).any() or (own >= n).any():
        raise ValueError(f"{k} bags do not own {k} distinct candidates of {n}")
    C = S - (S.sum(0, keepdims=True) - S) / max(k - 1, 1)
    bags, pairs = [], []
    for i in range(k):
        mine, cmine = S[i, own[i]], C[i, own[i]]
        bags.append((i, 1 + (S[i] > mine).sum() + 0.5 * ((S[i] == mine).sum() - 1),
                     1 + (C[i] > cmine).sum() + 0.5 * ((C[i] == cmine).sum() - 1)))
        for j in range(k):
            if j != i:  # bag j's spectra, structure i: where structure i ranks when the spectra are a donor's
                theirs = S[j, own[i]]
                pairs.append((i, j, 1 + (S[j] > theirs).sum(), mine + S[j, own[j]] > S[i, own[j]] + theirs,
                              theirs > S[j, own[j]]))
    return bags, pairs


def val_read(checkpoint: Path, groups: Path, out: Path, seed: int = 0) -> dict:
    """Every val group's (bags, cands) log likelihood matrix: per bag its own structure's rank among the group's
    candidates by the raw score (the served q) and by the donor-centred score, the swap read (its own structure's
    rank when read against each other bag's spectra: the offset alone) and the 2x2 interaction over member pairs."""
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    model, _ = _load(checkpoint, device)
    model.eval()
    draws = Draws(groups, "val", model.config, 16, seed)
    read = compiled(read_matrix, variants=2 * len(LENGTHS))  # a bucket's shape (`LENGTHS`) each
    per_bag, pairs = [], []
    tic = time.perf_counter()
    for _bucket, shape, buf, meta in draws.val_groups():
        v = shape.views(torch.from_numpy(buf).to(device))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nll, count = read(model, v)
        s = (-nll).masked_fill(count == 0, -torch.inf).double().cpu().numpy()
        group, own = v["group"].cpu().numpy(), v["own"].cpu().numpy()
        for slot, (f, k, n, _members) in enumerate(meta):
            idx = np.flatnonzero(group == slot)
            if len(idx) != k:
                raise ValueError(f"val group of formula {f}: {len(idx)} bags, expected {k}")
            bags, swaps = group_ranks(s[idx][:, :n], own[idx])
            per_bag += [(f, i, k, n, raw, cen) for i, raw, cen in bags]
            pairs += [(f, *x) for x in swaps]
    t = pl.DataFrame(per_bag, schema=["f", "i", "k", "n", "raw_rank", "c_rank"], orient="row")
    p = pl.DataFrame(pairs, schema=["f", "i", "j", "swap_rank", "interaction", "swap_win"], orient="row")
    out.mkdir(parents=True, exist_ok=True)
    t.write_parquet(out / "val_bags.parquet")
    p.write_parquet(out / "val_pairs.parquet")
    # Formula-weighted (each val formula counts once), as a group's bags share a decision.
    w = t.group_by("f").agg(raw_rr=(1 / pl.col("raw_rank")).mean(), c_rr=(1 / pl.col("c_rank")).mean(),
                            raw_top1=(pl.col("raw_rank") == 1).mean(), n=pl.col("n").first())
    pw = p.group_by("f").agg(swap_rr=(1 / pl.col("swap_rank")).mean(), interaction=pl.col("interaction").mean(),
                             swap_win=pl.col("swap_win").mean())
    report = {"checkpoint": str(checkpoint), "formulas": len(w), "bags": len(t), "pairs": len(p),
              "raw_rr": w["raw_rr"].mean(), "centred_rr": w["c_rr"].mean(), "raw_top1": w["raw_top1"].mean(),
              "swap_rr": pw["swap_rr"].mean(), "interaction_2x2": pw["interaction"].mean(),
              "swap_win": pw["swap_win"].mean(), "cands_mean": w["n"].mean(), "read_s": time.perf_counter() - tic}
    (out / "val.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report), flush=True)
    return report


def arith(alpha: float, out: Path) -> dict:
    """Task arithmetic: origin + alpha * (listwise - mle), the objective's direction without the continuation drift."""
    origin = torch.load(ORIGIN, map_location="cpu", weights_only=False, mmap=True)
    arms = {a: torch.load(ROOT / f"runs/dc2/{a}/best.pt", map_location="cpu", weights_only=False, mmap=True)
            for a in ("listwise", "mle")}
    model = {k: (v + alpha * (arms["listwise"]["model"][k].to(v) - arms["mle"]["model"][k].to(v)))
             if v.is_floating_point() else v for k, v in origin["model"].items()}
    state = origin | {"model": model, "continuation": {"arith": alpha, "origin": str(ORIGIN)}}
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "best.pt.tmp"
    torch.save(state, tmp)
    tmp.replace(out / "best.pt")
    return {"alpha": alpha, "checkpoint": str(out / "best.pt")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("groups")
    t = sub.add_parser("train")
    t.add_argument("--arm", choices=("listwise", "raw", "mle"), required=True)
    t.add_argument("--steps", type=int, default=Recipe.steps)
    t.add_argument("--out", type=Path)
    r = sub.add_parser("val")
    r.add_argument("--checkpoint", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("arith")
    a.add_argument("--alpha", type=float, required=True)
    a.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    groups = OUT / "groups_guard"
    start = time.monotonic()
    if args.cmd == "groups":
        build_groups(groups)
        return
    if args.cmd == "arith":
        print(json.dumps(arith(args.alpha, args.out)))
        return
    with usage.Scope() as scope:
        if args.cmd == "train":
            recipe = Recipe(steps=args.steps)
            out = args.out or ROOT / f"runs/dc2/{args.arm}"
            result = train(args.arm, out, recipe, groups)
            torch.cuda.empty_cache()
            result["val"] = val_read(out / "best.pt", groups, out / "val")
        else:
            out = args.out
            result = {"val": val_read(args.checkpoint, groups, out)}
    result |= {"seconds": time.monotonic() - start, "scope": scope.report(), "main": usage.process()}
    (out / "job.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(json.dumps(result, default=str))


if __name__ == "__main__":
    main()
