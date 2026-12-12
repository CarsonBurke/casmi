"""CPU diagnostic of the trained 35964 Stream B, only on the signed development roster.

Run by path with the pinned code and admission settings in the context-weights record.
Interventions act on the real nonlinear head. The restored full and prior-cleared
scores must match independent unmodified calls. Never publish owner-level scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass, replace
from itertools import batched, permutations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from casmi.usage import process
from casmi.v33 import bilateral_pairformer as pair
from scripts.v33 import swap_decomposition as swap
from scripts.v33.verify_blind_split import ARM_A_SHA256, SPECTRA, _check_hash, _check_shards

RUN = Path("runs/v33_joint_e2e/arm_a_20261211_live")
WEIGHTS = "4d352760016f012ca9f4843b40c2d65389e59e08b5c2bfce4fe24c0ce4699c0c"
SUMMARY = "65145faa58489a98f76e7733d71253c9740797a42e99e60c5811bb100b610592"
PRIOR = tuple(range(1, 12))
ROUTE = tuple(range(19, 23))
BLOCKS = ((0,), ROUTE, PRIOR)
SCHEDULE = ("empty", "source", "route", "cleared", "prior", "source_prior", "route_prior", "full")
COLUMNS = {
    0: "source",
    1: "np",
    2: "coconut",
    3: "lotus",
    4: "np_any",
    5: "curated",
    6: "pubchem",
    7: "literature",
    8: "synonyms",
    9: "cids",
    10: "organisms",
    11: "patents",
    19: "analog",
    20: "brics",
    21: "other",
    22: "seed",
}


@dataclass
class State:
    """Sufficient inputs to the scoring head. No target or owner fields."""

    ll: torch.Tensor
    ctx: torch.Tensor
    valid: torch.Tensor
    same: torch.Tensor
    unexplained: torch.Tensor
    survival: torch.Tensor

    def score(self, head, *, clear=False):
        return self.ll + head(
            self.ll, self.ctx, self.valid, self.same, self.unexplained, self.survival, clear_priors=clear
        )

    @classmethod
    def tied(cls, bags, value=0.5):
        n = [len(b.cand_mc_rows) for b in bags]
        valid = torch.arange(max(n))[None, :] < torch.tensor(n)[:, None]
        ids = torch.zeros_like(valid, dtype=torch.long)
        ctx = torch.zeros((*valid.shape, 24))
        for i, b in enumerate(bags):
            ctx[i, : n[i]] = torch.as_tensor(b.ctx_feat)
            ids[i, : n[i]] = torch.as_tensor(b.formula_ids)
        ctx[..., 12:19] = 0
        ctx[..., 23:] = 0
        same = (ids[:, :, None] == ids[:, None, :]) & valid[:, :, None] & valid[:, None, :]
        return cls(
            torch.zeros_like(ids, dtype=torch.float32),
            ctx,
            valid,
            same,
            torch.full((len(bags), 4), float(value)),
            torch.full((len(bags),), float(value)),
        )


def rotate(state: State):
    """Rotate intact records within each blinded (bag, formula, source) group."""
    width = state.valid.shape[1]
    group = state.same.to(torch.int8).argmax(-1) * 2 + (state.ctx[..., 0] > 0.5).long()
    group = group.masked_fill(~state.valid, 2 * width)
    order = group.argsort(dim=1, stable=True)
    sorted_group = group.gather(1, order)
    starts = sorted_group != sorted_group.roll(1, 1)
    starts[:, 0] = True
    begin = (starts.long() * torch.arange(width)).cummax(1).values
    nxt = torch.where(starts.roll(-1, 1), order.gather(1, begin), order.roll(-1, 1))
    return torch.empty_like(order).scatter_(1, order, nxt)


def _collect(head, state):
    """Retain the actual nonlinear gate and the three per-channel comparison blocks."""
    captured = {}

    def hook(name):
        def record(_module, args):
            captured[name] = args[0]

        return record

    a = head.gate_norm.register_forward_pre_hook(hook("gate"))
    b = head.ctx_norm.register_forward_pre_hook(hook("input"))
    try:
        intact = state.score(head)
    finally:
        a.remove()
        b.remove()
    raw = captured["input"]
    stats = captured["gate"]
    if stats.shape[-1] != 15 or raw.shape[-1] != 87 or not torch.equal(raw[..., :15], stats):
        raise ValueError("Unexpected Stream B input architecture")
    gate = torch.sigmoid(head.gate_fc2(F.gelu(head.gate_fc1(head.gate_norm(stats))))).squeeze(-1)
    return intact, stats, raw[..., 15:].unflatten(-1, (3, 24)), gate


@torch.no_grad()
def replay(head, state: State, *, compact=False):
    """Zeroing a channel zeros its raw and both margin columns exactly.

    A permutation within the same group also permutes the two leave-one-out
    comparisons. This saves repeatedly running the quadratic formula reducer.
    """
    if head.training or tuple(head.prior_clear_col_indices) != PRIOR:
        raise ValueError("Expected the fixed eval-mode clearing policy")
    if (state.ctx[..., 12:19] != 0).any() or (state.ctx[..., 23:] != 0).any():
        raise ValueError("Unexpected unmasked acquisition evidence")
    intact, stats, comp, gate = _collect(head, state)
    cv = state.valid

    def score(value):
        z = torch.cat((stats, value.flatten(-2)), -1)
        raw = head.ctx_fc2(F.gelu(head.ctx_fc1(head.ctx_norm(z)))).squeeze(-1)
        d = gate * raw
        if head.residual_clip > 0:
            d = head.residual_clip * torch.tanh(d / head.residual_clip)
        d = d.masked_fill(~cv, 0.0)
        if head.center_output:
            d = (d - d.sum(1, keepdim=True) / cv.sum(1, keepdim=True)).masked_fill(~cv, 0.0)
        return state.ll + d

    out = {"physical": state.ll}
    for i, name in enumerate(SCHEDULE):
        if compact and name not in ("cleared", "route", "full"):
            continue
        take = [k for j, group in enumerate(BLOCKS) if i & (1 << j) for k in group]
        keep = torch.zeros(24)
        keep[take] = 1
        out[name] = score(comp * keep)
    cleared = state.score(head, clear=True)
    if not torch.equal(out["full"], intact) or not torch.equal(out["cleared"], cleared):
        raise ValueError("Failed to restore original Stream B decisions bitwise")
    if not compact:
        idx = rotate(state)
        rotated = comp[torch.arange(len(cv))[:, None], idx]
        for name in ("full", "cleared"):
            current = comp.clone()
            control = rotated.clone()
            if name == "cleared":
                current[..., PRIOR] = 0
                control[..., PRIOR] = 0
            out[name + "_rotated"] = score(control)
            for k, tag in COLUMNS.items():
                if name == "cleared" and k in PRIOR:
                    continue
                changed = current.clone()
                changed[..., k] = 0
                out[name + "_drop_" + tag] = score(changed)
            for j, tag in enumerate(("absolute", "bag_relative", "sf_relative")):
                changed = current.clone()
                changed[..., j, :] = 0
                out[name + "_drop_" + tag] = score(changed)
            changed = current.clone()
            changed[..., 1:, :] = 0
            out[name + "_drop_relative"] = score(changed)
    if not all(torch.isfinite(v[cv]).all() for v in out.values()):
        raise ValueError("Non-finite Stream B scores")
    return out, gate


def _avg(values, mask):
    n = mask.sum(-1)
    num = np.where(mask, values, 0.0).sum(-1, dtype=np.float64)
    return np.divide(num, n, out=np.full_like(num, np.nan), where=n > 0)


@dataclass
class Grades:
    names: tuple[str, ...]
    formulas: np.ndarray
    generated: np.ndarray
    fields: dict[str, np.ndarray]

    @classmethod
    def join(cls, grades):
        first = grades[0]
        if any(g.names != first.names or g.fields.keys() != first.fields.keys() for g in grades):
            raise ValueError("Inconsistent intervention grid")
        return cls(
            first.names,
            np.concatenate([g.formulas for g in grades]),
            np.concatenate([g.generated for g in grades]),
            {k: np.concatenate([g.fields[k] for g in grades]) for k in first.fields},
        )


def grade(state, scores, targets, formulas):
    """Macro accuracy against same-formula rivals, counting ties as a half."""
    values = np.stack([x.numpy() for x in scores.values()], 1)
    i = np.arange(len(targets))
    t = np.asarray(targets)
    if np.any(t < 0) or not state.valid.numpy()[i, t].all():
        raise ValueError("Invalid destination label")
    same = state.same.numpy()[i, t] & state.valid.numpy()
    gen = state.ctx[..., 0].numpy() > 0.5
    target_gen = gen[i, t]
    rivals = same.copy()
    rivals[i, t] = False
    gap = values[i, :, t][:, :, None] - values
    win = (gap > 0) + 0.5 * (gap == 0)
    fields = {}
    within = gen == target_gen[:, None]
    for name, mask in (("sf", rivals), ("within", rivals & within), ("cross", rivals & ~within)):
        fields[name] = _avg(win, mask[:, None])
        fields[name + "_gap"] = _avg(gap, mask[:, None])
    fields["catalogue_gap"] = _avg(values, (same & ~gen)[:, None]) - _avg(values, (same & gen)[:, None])
    return Grades(tuple(scores), np.asarray(formulas), target_gen, fields)


def allocations(table):
    """Exact Shapley values of the three interventions at fixed physical state."""
    parts = {k: np.zeros_like(table["full"]) for k in ("source", "route", "prior")}
    for path in permutations(range(3)):
        i = 0
        for j in path:
            after = i | (1 << j)
            parts[SCHEDULE[1 << j]] += (table[SCHEDULE[after]] - table[SCHEDULE[i]]) / 6
            i = after
    return parts


def _intervals(formula, contrasts):
    """Paired formula-cluster bootstrap of equally weighted destination means."""
    labels, ids = np.unique(formula, return_inverse=True)
    if len(labels) < 2:
        return {}
    rows = np.column_stack(list(contrasts.values()))
    size = np.bincount(ids).astype(float)
    sums = np.zeros((len(size), rows.shape[1]))
    np.add.at(sums, ids, rows)
    rng = np.random.default_rng(35964)
    samples = []
    for _ in range(16):
        draws = rng.integers(len(size), size=(128, len(size)))
        samples.append(sums[draws].sum(1) / size[draws].sum(1)[:, None])
    ci = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
    return {name: [float(rows[:, j].mean()), *ci[:, j].tolist()] for j, name in enumerate(contrasts)}


MAIN = (
    "physical",
    *SCHEDULE,
    "cleared_rotated",
    "full_rotated",
    "cleared_drop_relative",
    "full_drop_relative",
)


def summary(grades, selected=None, *, detailed=False, ci=False):
    selected = np.ones(len(grades.generated), bool) if selected is None else selected
    response = {}
    for key, values in grades.fields.items():
        ok = selected & np.isfinite(values).all(1)
        if not ok.any():
            continue
        table = dict(zip(grades.names, values[ok].T, strict=True))
        formulas = grades.formulas[ok]
        keep = table if detailed else {name: x for name, x in table.items() if name in MAIN}
        row = {
            "n": int(ok.sum()),
            "formulas": len(np.unique(formulas)),
            "means": {name: float(x.mean()) for name, x in keep.items()},
        }
        if "empty" in table:
            row["shapley"] = {k: float(x.mean()) for k, x in allocations(table).items()}
        if ci and key in ("sf", "within", "cross", "catalogue_gap"):
            comparisons = (
                ("cleared", "physical"),
                ("cleared", "empty"),
                ("cleared", "source"),
                ("cleared", "route"),
                ("cleared", "cleared_rotated"),
                ("full", "cleared"),
                ("full", "full_rotated"),
            )
            row["ci95"] = _intervals(formulas, {a + "-" + b: table[a] - table[b] for a, b in comparisons})
        response[key] = row
    return response


def _verified(live):
    from scripts.v33 import eval_joint_v33_panel as panel

    for module, sha in (
        (swap, "501ceac75a287b7f32e57dde6db6cbfcab7dc1394f1cbfbc5c0bfcb095d1418a"),
        (swap.joint, "b2fa504511ecdb0b7b457c413f582502d8629de014ed3b79bbb1fcb5c0a71991"),
        (pair, "9f27863324c0868995b16f2e6b88cc100aa99b430a2099bed61742fd856f2023"),
        (panel, "ca85bf21e36873ba98e12e4e21add1066658fe5c39b47379f04c2a3a15123d9c"),
    ):
        _check_hash(Path(module.__file__), sha)
    _check_hash(RUN / "summary.json", SUMMARY)
    _check_hash(RUN / "last.pt", WEIGHTS)
    history = json.loads((RUN / "summary.json").read_bytes())["history"][-1]
    if (history["epoch"], history["steps"], history["gates_passed"]) != (5, 3350, False):
        raise ValueError("Expected the failed EMA")
    root = Path("data/tmp/v33_blind_20261211")
    path = root / "manifest.json"
    _check_hash(path, ARM_A_SHA256)
    manifest = json.loads(path.read_bytes())
    files = sorted((root / "dev").glob("*.pt"))
    _check_shards(files, manifest["dev_sha256"], "development")
    if live:
        from casmi import molstore
        from casmi.forward import physics_v5
        from casmi.v33 import async_pack

        for module, sha in (
            (async_pack, "c28961963a3bece6b00efe5b2d8ecefb250306f8dfcbf9fb5dbb5f3fda8f2653"),
            (molstore, "e986e22dd892817f65487b9e83a8883b91b48c7045da14708fba691dbae38cd7"),
            (physics_v5, "5084292e9bc330cdc3433d5620a8108d8d176de78670fb47d7e1ecad1dd8a610"),
        ):
            _check_hash(Path(module.__file__), sha)
        expected = {
            Path(p).name: v for p, v in manifest["inputs_sha256"].items() if Path(p).parent == SPECTRA
        }
        _check_shards(sorted(SPECTRA.glob("*.npy")), expected, "acquisition")
    bags, meta = panel.load_bags_and_meta(files)
    panel.validate_panel_bags(bags, meta, k_cap=128)
    if len(bags) != 2951:
        raise ValueError("Different roster")
    return bags, meta


def _head():
    ck = torch.load(RUN / "last.pt", map_location="cpu", weights_only=False, mmap=True)
    cfg = pair.BilateralPairformerConfig(**ck["pairformer_cfg"])
    if (
        ck["epoch"] != 5
        or ck["step"] != 3350
        or ck["blind_split_sha256"] != ARM_A_SHA256
        or ck["joint_cfg"]["k_total"] != 128
        or cfg.context_mode != "dual_stream"
        or tuple(cfg.prior_clear_col_indices) != PRIOR
        or cfg.is_c3_col_idx != 0
        or cfg.np_likeness_col_idx != 1
        or cfg.ctx_dim != 24
    ):
        raise ValueError("Different EMA or context policy")
    prefix = "pairformer.stream_b."
    weights = {k[len(prefix) :]: v for k, v in ck["ema_model_state_dict"].items() if k.startswith(prefix)}
    head = pair.StreamBContextHead(
        24,
        hidden=max(64, cfg.d_model // 2),
        dropout=cfg.dropout,
        residual_clip=cfg.ctx_residual_clip,
        center_output=cfg.center_output,
        prior_clear_col_indices=PRIOR,
        prior_clear_prob=cfg.prior_clear_prob,
    )
    head.load_state_dict(weights, strict=True)
    return head.eval()


def _readout(head):
    weights = head.state_dict()
    digest = hashlib.sha256()
    for name, value in sorted(weights.items()):
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return dict(
        state_sha256=digest.hexdigest(),
        parameters=sum(w.numel() for w in weights.values()),
        hidden=head.ctx_fc1.out_features,
        residual_clip=head.residual_clip,
        center=head.center_output,
        prior_clear_prob=head.prior_clear_prob,
    )


def _masks(bags):
    counts = Counter(b.bag_formula for b in bags)
    eligible = np.array([counts[b.bag_formula] >= 2 for b in bags])
    if eligible.sum() != 1232 or sum(n >= 2 for n in counts.values()) != 491:
        raise ValueError("Different swap cohort")
    return eligible


def tied():
    bags, meta = _verified(False)
    del meta
    head = _head()
    eligible = _masks(bags)
    collect = {0.5: [], 0: [], 1: []}
    gates = {k: [] for k in collect}
    nz = np.zeros(24, int)
    for chunk in batched(bags, 48):
        base = State.tied(chunk)
        nz += torch.count_nonzero(base.ctx, dim=(0, 1)).numpy()
        for value in collect:
            state = replace(
                base,
                unexplained=torch.full_like(base.unexplained, value),
                survival=torch.full_like(base.survival, value),
            )
            scores, gate = replay(head, state, compact=value != 0.5)
            gates[value].append(gate[state.valid].numpy())
            collect[value].append(
                grade(state, scores, [b.target for b in chunk], [b.bag_formula for b in chunk])
            )
    result = dict(head=_readout(head), rows=sum(len(b.cand_mc_rows) for b in bags), nonzero=nz.tolist())
    for v in collect:
        agg = Grades.join(collect[v])
        row = {
            "swap": summary(agg, eligible, detailed=v == 0.5, ci=v == 0.5),
            "gate_p10_med_p90": np.quantile(np.concatenate(gates[v]), [0.1, 0.5, 0.9]).tolist(),
        }
        if v == 0.5:
            row["dev"] = summary(agg, detailed=True, ci=True)
            for source, mask in (("generated", agg.generated), ("catalogue", ~agg.generated)):
                row[source] = summary(agg, mask, ci=True)
                row["swap_" + source] = summary(agg, mask & eligible)
            if agg.generated[eligible].sum() != 168:
                raise ValueError("Different target sources")
        result[str(v)] = row
    return result


def first_permutation(bags, meta):
    class Capture(swap._Recorder):
        def _record(self, b):
            selected.append(b)
            return super()._record(b)

    selected = []
    probe = Capture(bags, [m["metric_keys"] for m in meta])
    swap.joint.audit_joint_same_formula_swap(probe, bags, None, None, n_perms=1, batch_size=2, seed=swap.SEED)
    if len(selected) != 1232 or len({b.owner_id for b in selected}) != 1232:
        raise ValueError("Different first permutation")
    used = set()
    pairs = []
    for b in sorted(selected, key=lambda b: hashlib.sha256(str(b.owner_id).encode()).digest()):
        a = probe.by_owner[b.owner_id]
        if b.bag_formula not in used and len(a.scan_ids) == len(b.scan_ids) == 1:
            used.add(b.bag_formula)
            pairs.append((a, b))
    return pairs


def live_score(model, ms, spectra, original, bag, swapped):
    """Both acquisitions get the original candidate menu. Grade only after the replay."""
    anon = replace(bag, target=-1, fold_id=-1, owner_id="", bag_formula="")
    out = model([anon], ms, spectra, return_debug=True, clear_priors=swapped)
    state = State(
        out["ll_phys"],
        out["ctx_feat"],
        out["cand_valid"],
        out["same_formula"],
        out["bag_unexp_summary"],
        out["precursor_survival"],
    )
    fixed = State.tied([original])
    if not (torch.equal(fixed.valid, state.valid) and torch.equal(fixed.same, state.same)):
        raise ValueError("Physical scoring changed the available slate")
    masked = fixed.ctx.clone()
    if swapped:
        masked[..., PRIOR] = 0
    if not torch.equal(state.ctx, masked):
        raise ValueError("Unexpected physical context mask")
    # Restore original priors only for the additional off-policy intervention.
    scores, gate = replay(model.pairformer.stream_b, replace(state, ctx=fixed.ctx))
    if not torch.equal(scores["cleared" if swapped else "full"], out["ll_total"]):
        raise ValueError("Changed native total score")
    result = grade(state, scores, [original.target], [original.bag_formula])
    return result, gate[state.valid].numpy()


def live():
    from casmi import molstore
    from scripts.v33.eval_joint_v33_panel import load_joint_checkpoint, load_packed_spectra

    bags, meta = _verified(True)
    pairs = first_permutation(bags, meta)
    del bags, meta
    model, info, _ = load_joint_checkpoint(RUN / "last.pt", device=torch.device("cpu"), prefer_ema=True)
    if not info["used_ema"] or info["step"] != 3350 or info["effective_k_total"] != 128:
        raise ValueError("Wrong weights")
    ms = molstore.Heavy3CutMolStore(molstore.mol_cache(), persistent=True)
    spectra = load_packed_spectra(SPECTRA)
    stages = ("original", "swapped")
    grades, gates = ({s: [] for s in stages} for _ in range(2))
    kept = min(48, len(pairs))
    if kept < 4:
        raise ValueError("Insufficient single-scan paired support")
    result = dict(head=_readout(model.pairformer.stream_b), available=len(pairs))
    start = time.process_time()
    for i, (a, b) in enumerate(pairs):
        if i >= kept:
            break
        for side, bag in zip(stages, (a, b), strict=True):
            row, gate = live_score(model, ms, spectra, a, bag, side == "swapped")
            grades[side].append(row)
            gates[side].append(gate)
        if i == 3:
            elapsed = time.process_time() - start
            kept = max(4, min(kept, int(260 * 4 / elapsed)))
            result.update(prefix_cpu_s=elapsed, kept=kept)
            print(f"Four pairs cost {elapsed:.2f} CPU-s. Retaining {kept} formulas.", flush=True)
    result.update(inference_cpu_s=time.process_time() - start)
    for s in stages:
        agg = Grades.join(grades[s])
        result[s] = dict(
            gate_p10_med_p90=np.quantile(np.concatenate(gates[s]), [0.1, 0.5, 0.9]).tolist(),
            generated=summary(agg, agg.generated),
            catalogue=summary(agg, ~agg.generated),
            all=summary(agg, detailed=True, ci=True),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("live", "tied"))
    mode = parser.parse_args().mode
    with torch.no_grad():
        result = live() if mode == "live" else tied()
    print(
        json.dumps(dict(allow_promotion=False, mode=mode, usage=process(), results=result), allow_nan=False)
    )
