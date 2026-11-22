"""Phase-2 inv_objective: what the inverse contrastive objective pays for at the trained weights (GPU, BF16).

Builds real training batches with the training code path (`ContrastiveBatches.plan` + the `build` collation, the
run's own config and recorded batch shape), runs the trained EMA weights (eval mode: dropout and library dropout
off, so every pass is deterministic) through the compiled static forward under BF16 autocast, and decomposes the
retrieval and cross-head losses of `casmi.inverse.train.contrastive_loss` by negative type:

  retrieval (4096 slots per spectrum): 1 own_sf (its own same-formula decoys), 2 batch_sf (another spectrum's slot
  sharing its formula), 3 batch_near (another formula within 20 ppm of its mass), 4 batch_nom (another formula
  within 1.5 Da), 5 batch_far (the rest); excluded slots (shared metric key, invalid, cross-only) as in training.
  cross (own 16 slots): 1 decoy (random same-formula), 2 mined_sf, 3 mined_foreign (mined8x only).

Per spectrum: softmax mass per type, loss, drop-type loss, entropy, embedding-gradient projection shares (pairwise
decomposition g_T = scale * sum_{j in T} p_j (m_j - m_pos), tangent-projected, sums exactly to the gradient).
On `--grad-batches` batches, parameter gradients of the same pairwise surrogates (one forward + backward each) and
of the two losses, as Gram matrices per parameter group. Also embeddings for geometry, margin histograms by type,
a counterfactual retrieval softmax that includes the mined (cross-only) slots, and a within-formula population
(formulas with >= 8 training structures; one spectrum per structure) for both towers.

    uv run python -m scripts.weight_space.p2_inv_objective_batches --ckpt mined8x
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset

from scripts.weight_space.inverse_common import ROOT, load_model, log

OUT = ROOT / "data/tmp/weight_space_20261108/phase2/inv_objective"
RET_TYPES = ("pos", "own_sf", "batch_sf", "batch_near", "batch_nom", "batch_far", "own_mined_sf", "own_mined_f")
X_TYPES = ("pos", "decoy", "mined_sf", "mined_f")
EXCL = 255
BINS = np.arange(-100.0, 30.01, 0.5)


def train_config(cfg: dict):
    from casmi.inverse.model import InverseConfig
    from casmi.inverse.train import InverseTrainConfig
    tc = InverseTrainConfig()
    for k, v in cfg.items():
        if k not in ("model", "shape") and hasattr(tc, k):
            setattr(tc, k, v)
    tc.model = InverseConfig(**cfg["model"])
    return tc


class Plans(Dataset):
    """Training batches b of epoch `epoch`, built exactly as `ContrastiveBatches.build` builds them, plus the
    slot metadata the decomposition needs."""

    def __init__(self, ds, collator, batches, epoch):
        self.ds, self.collator, self.batches, self.epoch = ds, collator, list(batches), epoch

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, k):
        from casmi.inverse.train import MINED, OWNER
        ds = self.ds
        ds.epoch = self.epoch
        chunk, spec, src, rows, slots, drop = ds.plan(self.batches[k])
        mols, shape = ds.mols, ds.shape
        B, C = len(chunk), shape.slots_per_spectrum
        order = np.argsort(src != OWNER, kind="stable")
        fit = np.cumsum(mols.fp_lengths(src[order], rows[order])) <= shape.entries
        keep = np.sort(order[fit])
        src, rows, slots = src[keep], rows[keep], slots[keep]
        formulas = np.repeat(mols.formula[chunk][:, None], C, 1)
        formulas.reshape(B * C, -1)[slots] = mols.formula_of(src, rows)
        cross_only = slots[src == MINED] if shape.cross_only else None
        self.collator.read_ahead(spec)  # its reads issued together, not faulted in one at a time
        buf, _ = self.collator.collate(spec, (src, rows, slots), target_hash=mols.hashes[OWNER][chunk], drop=drop,
                                       formulas=formulas, cross_only=cross_only)
        M = shape.mols
        slot_src = np.full(M, -1, np.int64)
        slot_row = np.full(M, -1, np.int64)
        slot_src[slots], slot_row[slots] = src, rows
        slot_formula = np.zeros((M, formulas.shape[-1]), np.int16)
        slot_formula[: B * C] = formulas.reshape(B * C, -1)
        return {"buf": buf, "chunk": chunk, "spec": np.asarray(spec), "slot_src": slot_src, "slot_row": slot_row,
                "slot_formula": slot_formula, "b": self.batches[k]}


class FormulaGroups(Dataset):
    """Batches of training structures grouped by formula (32 formulas x 8 structures), one random training spectrum
    each, every structure in its spectrum's positive slot only (no decoys): embeddings of both towers."""

    def __init__(self, ds, collator, mol_lists, seed=0):
        self.ds, self.collator, self.mol_lists = ds, collator, mol_lists
        self.rng_seed = seed

    def __len__(self):
        return len(self.mol_lists)

    def __getitem__(self, k):
        from casmi.inverse.train import OWNER
        ds, mols, shape = self.ds, self.ds.mols, self.ds.shape
        chunk = np.asarray(self.mol_lists[k])
        rng = np.random.default_rng((self.rng_seed, k))
        spec = [int(rng.choice(ds.groups[m])) for m in chunk]
        C = shape.slots_per_spectrum
        slots = np.arange(len(chunk)) * C
        src = np.full(len(chunk), OWNER)
        formulas = np.repeat(mols.formula[chunk][:, None], C, 1)
        self.collator.read_ahead(spec)
        buf, _ = self.collator.collate(spec, (src, chunk.astype(np.int64), slots), target_hash=mols.hashes[OWNER][chunk],
                                       formulas=formulas)
        return {"buf": buf, "chunk": chunk, "spec": np.asarray(spec)}


def collate_one(items):
    return items[0]


def pair_types(meta, mol_valid, mol_hash, target_hash, cross_only, C, element_mass, device):
    """(B, M) uint8 retrieval types (RET_TYPES index, EXCL for slots training leaves out), (B, M) shadow types where
    cross-only slots are kept (the counterfactual softmax), and (B, C) cross types."""
    from casmi.inverse.train import MINED
    sf = torch.as_tensor(meta["slot_formula"], device=device).float()
    src = torch.as_tensor(meta["slot_src"], device=device)
    chunk = meta["chunk"]
    B = len(chunk)
    M = sf.shape[0]
    tf = sf[torch.arange(B, device=device) * C]  # target formulas (positive slots)
    em = torch.as_tensor(element_mass, device=device, dtype=torch.float32)
    tmass, smass = tf @ em, sf @ em
    same_f = (sf[None, :, :] == tf[:, None, :]).all(-1)  # (B, M)
    dm = (smass[None, :] - tmass[:, None]).abs()
    near = dm <= 20e-6 * tmass[:, None]
    nom = dm <= 1.5
    j = torch.arange(M, device=device)
    owner = j // C
    own = owner[None, :] == torch.arange(B, device=device)[:, None]
    pos = j[None, :] == (torch.arange(B, device=device) * C)[:, None]
    t = torch.full((B, M), 5, dtype=torch.uint8, device=device)
    t[nom & ~same_f] = 4
    t[near & ~same_f] = 3
    t[same_f] = 2
    t[own & same_f] = 1
    mined = (src == MINED)[None, :] & own
    shadow = t.clone()
    shadow[mined & same_f] = 6
    shadow[mined & ~same_f] = 7
    t[mined] = 6  # placeholders, excluded below when cross-only
    t[pos] = 0
    shadow[pos] = 0
    excl = ((mol_hash[None, :] == target_hash[:, None]) | ~mol_valid[None, :]) & ~pos
    shadow_excl = excl.clone()
    if cross_only is not None:
        excl = excl | cross_only[None, :]
    t[excl] = EXCL
    shadow[shadow_excl] = EXCL
    # cross types over own slots
    xs = src[: B * C].view(B, C)
    xsf = same_f[:, : B * C].view(B, B, C)[torch.arange(B), torch.arange(B)]  # (B, C) own slots' formula == target
    xt = torch.full((B, C), 1, dtype=torch.uint8, device=device)
    xt[(xs == MINED) & xsf] = 2
    xt[(xs == MINED) & ~xsf] = 3
    xt[:, 0] = 0
    own_valid = mol_valid[: B * C].view(B, C)
    xt[~own_valid & (torch.arange(C, device=device) > 0)] = EXCL
    return t, shadow, xt, tmass


def softmax_stats(logits, types, n_types, counted, w):
    """Per-spectrum softmax statistics by type for logits (B, K) with type codes (B, K) (0 = positive)."""
    lg = logits.masked_fill(types == EXCL, -torch.inf)
    lse = torch.logsumexp(lg, 1)
    lp = lg - lse[:, None]
    p = lp.exp()
    pos_idx = (types == 0).float().argmax(1)
    lpos = lg.gather(1, pos_idx[:, None])[:, 0]
    loss = lse - lpos
    ent = -(p * lp.nan_to_num(neginf=0.0)).sum(1)
    negmask = (types != 0) & (types != EXCL)
    pneg = p * negmask
    Pn = pneg.sum(1)
    q = pneg / Pn.clamp(min=1e-30)[:, None]
    hneg = -(q * torch.log(q.clamp(min=1e-30))).sum(1)
    mass = torch.stack([(p * (types == k)).sum(1) for k in range(n_types)], 1)
    count = torch.stack([(types == k).sum(1) for k in range(n_types)], 1)
    drop = []
    for k in range(1, n_types):
        lk = lg.masked_fill(types == k, -torch.inf)
        drop.append(torch.logsumexp(lk, 1) - lpos)
    margins = lg - lpos[:, None]
    top = margins.masked_fill(~negmask, -torch.inf)
    topv, topi = top.topk(min(8, top.shape[1]), 1)
    return {"loss": loss, "p_pos": p.gather(1, pos_idx[:, None])[:, 0], "entropy": ent, "h_neg": hneg,
            "n_gt_1e-2": (pneg > 1e-2).sum(1), "n_gt_1e-3": (pneg > 1e-3).sum(1), "mass": mass, "count": count,
            "drop_loss": torch.stack(drop, 1), "top_margin": topv, "top_slot": topi,
            "top_type": types.gather(1, topi)}, p, margins, negmask


def hist_by_type(margins, types, n_types, keep):
    out = np.zeros((n_types, len(BINS) - 1))
    for k in range(1, n_types):
        m = margins[(types == k) & keep[:, None]].float().clamp(BINS[0], BINS[-1] - 1e-3)
        if m.numel():
            out[k] = np.histogram(m.cpu().numpy(), BINS)[0]
    return out


def group_of(name: str) -> str:
    return name.split(".")[0] if name.split(".")[0] in ("spec", "mol", "cross") else "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--grad-batches", type=int, default=6)
    ap.add_argument("--epoch", type=int, default=3)
    ap.add_argument("--formula-batches", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    from casmi.chem import ELEMENT_MASSES
    from casmi.cuda_graph import StaticBatch, compile_static, use_expandable_segments
    from casmi.inverse.collate import HostCollator
    from casmi.inverse.data import InverseShape
    from casmi.inverse.train import (ContrastiveBatches, MoleculeData, enabled_training_sources, make_shape,
                                     usable_spectra)
    from casmi.spectra import SpectrumStore
    from casmi.training import group_by_mol

    use_expandable_segments()
    device = torch.device("cuda")
    t0 = time.time()
    model, cfg = load_model(args.ckpt, device)
    tc = train_config(cfg)
    spectra = SpectrumStore()
    held_out = np.load(ROOT / tc.splits / "train_excluded_mols.npy")
    mols = MoleculeData(held_out, graphs=True, negative_exclusions=tc.negative_exclusions,
                        enabled_sources=enabled_training_sources(tc))
    ok = usable_spectra(spectra, mols, tc)
    train = ok.copy()
    train[np.isin(spectra.mol_id, held_out)] = False
    train[np.load(ROOT / tc.splits / "train_excluded_spectra.npy")] = False
    groups = group_by_mol(np.nonzero(train)[0], spectra.mol_id)
    libs = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "libs"])
    e180_only = libs.filter(pl.col("libs") == pl.lit(["enveda-180"]))["mol_id"].to_numpy()
    ds = ContrastiveBatches(groups, mols, tc, tc.seed, downsampled=e180_only)
    rec = dict(cfg["shape"])
    shape = make_shape(tc, rec["entries"], rec["rows"], rec["graph_rows"])
    # Fields added after these runs (cross_only, fragment_alternatives) are absent from the recorded shapes: compare
    # the recorded ones, and require the new ones at their legacy defaults except cross_only (see findings).
    now = shape.record()
    assert {k: now[k] for k in rec} == rec, (now, rec)
    assert all(not now[k] for k in now if k not in rec and k != "cross_only"), now
    ds.shape = shape
    collator = HostCollator(shape, spectra, mols)
    C = shape.slots_per_spectrum
    log(f"{args.ckpt}: {len(groups)} train mols, {len(ds)} batches/epoch, cross_only={shape.cross_only}, "
        f"scale {model.scale().item():.2f} ({time.time() - t0:.0f}s)")
    model.eval()
    scale = model.scale()
    fwd = compile_static(model, tc.compile_mode)
    batch = StaticBatch(shape, device)
    views = batch.views
    elem = ELEMENT_MASSES[: mols.formula.shape[1]]

    idx = np.linspace(0, len(ds) - 1, args.batches).round().astype(int)
    loader = DataLoader(Plans(ds, collator, idx, args.epoch), batch_size=1, collate_fn=collate_one, num_workers=args.workers)
    per = {k: [] for k in ("b", "chunk", "spec")}
    R, X, S = {}, {}, {}
    hist_r = np.zeros((len(RET_TYPES), len(BINS) - 1))
    hist_s = np.zeros_like(hist_r)
    hist_x = np.zeros((len(X_TYPES), len(BINS) - 1))
    emb_spec, emb_mol, slot_meta, grams = [], [], [], []
    grad_names = None
    mol_side = np.zeros((len(RET_TYPES), 2))
    eg = {"num": [], "den": [], "norm": []}

    def app(d, k, v):
        d.setdefault(k, []).append(v.detach().float().cpu().numpy() if torch.is_tensor(v) else v)

    for n, meta in enumerate(loader):
        batch.load(meta["buf"].to(device, non_blocking=True))
        grad_pass = n < args.grad_batches
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = fwd(views)
        out = {k: v.detach().clone() for k, v in out.items()}
        spec, mol = out["spec"].float(), out["mol"].float()
        B = spec.shape[0]
        logits = scale.detach() * spec @ mol.T
        valid = views["mol_valid"]
        target = torch.arange(B, device=device) * C
        counted = views["spec_valid"] & valid[target]
        w = counted.float() / counted.sum().clamp(min=1)
        cross_only = views.get("mol_cross_only")
        t, shadow, xt, tmass = pair_types(meta, valid, views["mol_hash"], views["target_hash"], cross_only, C, elem,
                                          device)
        st, p, margins, negmask = softmax_stats(logits, t, 6, counted, w)
        ss, _, smargins, _ = softmax_stats(logits, shadow, 8, counted, w)
        x = out["cross"].float()
        sx, q, xmargins, xneg = softmax_stats(x, xt, 4, counted, w)
        # Embedding gradient of the retrieval loss, spectrum side: sum_j (p_j - y_j) scale m_j, tangent projected.
        mpos = mol[target]
        g_types = []
        for k in range(1, 6):
            pk = p * (t == k)
            gk = scale.detach() * (pk @ mol - pk.sum(1, keepdim=True) * mpos)
            gk = gk - (gk * spec).sum(1, keepdim=True) * spec
            g_types.append(gk)
        gtot = sum(g_types)
        cm = counted.float()
        eg["num"].append(torch.stack([(gk * gtot).sum(1) * cm for gk in g_types], 1).cpu().numpy())
        eg["den"].append(((gtot * gtot).sum(1) * cm).cpu().numpy())
        eg["norm"].append(torch.stack([gk.norm(dim=1) * cm for gk in g_types], 1).cpu().numpy())
        # Molecule side: pair (i, j) gives p_ij s_i to m_j and -p_ij s_i to m_pos(i); tangent-projected per slot.
        Gs = []
        for k in range(1, 6):
            pk = p * (t == k) * w[:, None]
            G = scale.detach() * (pk.T @ spec)
            G.index_add_(0, target, -scale.detach() * pk.sum(1, keepdim=True) * spec)
            G = G - (G * mol).sum(1, keepdim=True) * mol
            Gs.append(G)
        Gt = sum(Gs)
        for k, G in enumerate(Gs):
            mol_side[k + 1] += [(G * Gt).sum().item(), (G * G).sum().item()]
        mol_side[0] += [(Gt * Gt).sum().item(), 0]
        keep = counted
        hist_r += np.pad(hist_by_type(margins, t, 6, keep), ((0, 2), (0, 0)))
        hist_s += hist_by_type(smargins, shadow, 8, keep)
        hist_x += hist_by_type(xmargins, xt, 4, keep)
        for k, v in st.items():
            app(R, k, v)
        for k, v in ss.items():
            app(S, k, v)
        for k, v in sx.items():
            app(X, k, v)
        app(R, "counted", counted)
        app(R, "tmass", tmass)
        app(R, "lib_id", views["lib_id"][:B])
        app(R, "domain_id", views["domain_id"][:B])
        app(R, "x_valid_slots", (xt != EXCL).sum(1))
        per["b"].append(np.full(B, meta["b"]))
        per["chunk"].append(meta["chunk"])
        per["spec"].append(meta["spec"])
        emb_spec.append(spec.half().cpu().numpy())
        emb_mol.append(mol[:-1].half().cpu().numpy())
        slot_meta.append({"src": meta["slot_src"][:-1], "row": meta["slot_row"][:-1],
                          "formula": meta["slot_formula"][:-1], "valid": valid[:-1].cpu().numpy(),
                          "top_slot": st["top_slot"].cpu().numpy()})
        if grad_pass:
            # Parameter gradients of the pairwise surrogates sum_i w_i sum_{j in T} sg(p_ij)(l_ij - l_ipos), and of
            # the two losses themselves; one forward + backward each (eval mode: identical activations).
            pdet, qdet = p.detach(), q.detach()
            surrogates = [("ret", k) for k in range(1, 6)] + [("x", k) for k in range(1, 4)] + [("ret_loss", 0),
                                                                                            ("x_loss", 0)]
            vecs = []
            for kind, k in surrogates:
                model.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    o = fwd(views)
                lg = model.scale() * o["spec"].float() @ o["mol"].float().T
                if kind == "ret":
                    m = (t == k)
                    if not m.any():
                        vecs.append(None)
                        continue
                    lpos = lg[torch.arange(B, device=device), target]
                    s = (w[:, None] * pdet * m * (lg - lpos[:, None]).masked_fill(~m, 0.0)).sum()
                elif kind == "x":
                    m = (xt == k)
                    if not m.any():
                        vecs.append(None)
                        continue
                    xx = o["cross"].float()
                    s = (w[:, None] * qdet * m * (xx - xx[:, :1]).masked_fill(~m, 0.0)).sum()
                elif kind == "ret_loss":
                    lgm = lg.masked_fill(t == EXCL, -torch.inf)
                    s = (w * torch.where(counted, torch.logsumexp(lgm, 1) - lg[torch.arange(B, device=device), target],
                                         0.0)).sum()
                else:
                    xx = o["cross"].float().masked_fill(xt == EXCL, -torch.inf)
                    s = (w * torch.where(counted, torch.logsumexp(xx, 1) - xx[:, 0], 0.0)).sum()
                s.backward()
                o = lg = s = xx = lpos = lgm = None
                named = [(nm, prm) for nm, prm in model.named_parameters()]
                if grad_names is None:
                    grad_names = sorted({group_of(nm) for nm, _ in named})
                vec = {}
                for gname in grad_names:
                    parts = [prm.grad.float().flatten() for nm, prm in named if group_of(nm) == gname and prm.grad is not None]
                    vec[gname] = torch.cat(parts) if parts else torch.zeros(1, device=device)
                vecs.append(vec)
                torch.cuda.empty_cache()
            K = len(surrogates)
            gram = {}
            for gname in grad_names:
                G = np.zeros((K, K))
                for a in range(K):
                    for b2 in range(a, K):
                        if vecs[a] is None or vecs[b2] is None:
                            continue
                        va, vb = vecs[a][gname], vecs[b2][gname]
                        if va.numel() != vb.numel():
                            continue
                        G[a, b2] = G[b2, a] = float((va.double() * vb.double()).sum())
                gram[gname] = G.tolist()
            grams.append({"surrogates": [f"{a}:{b}" for a, b in surrogates], "gram": gram})
            del vecs
            model.zero_grad(set_to_none=True)
        log(f"batch {n} (b={meta['b']}): ret loss {float((w * st['loss'].nan_to_num()).sum()):.3f} "
            f"x loss {float((w * sx['loss'].nan_to_num()).sum()):.3f} ({time.time() - t0:.0f}s)")

    # Within-formula population: formulas with >= 8 training structures, 32 formulas x 8 structures per batch.
    rng = np.random.default_rng(1)
    train_mols = np.array(sorted(groups))
    fstr = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "formula"])
    fs = fstr.filter(pl.col("mol_id").is_in(train_mols)).group_by("formula").agg(pl.col("mol_id"))
    fs = fs.filter(pl.col("mol_id").list.len() >= 8)
    chosen = rng.choice(fs.height, min(fs.height, 32 * args.formula_batches), replace=False)
    lists = []
    for a in range(0, len(chosen), 32):
        ms = []
        for r in chosen[a:a + 32]:
            ids = np.asarray(fs["mol_id"][int(r)].to_list())
            ms += rng.choice(ids, 8, replace=False).tolist()
        lists.append(ms)
    floader = DataLoader(FormulaGroups(ds, collator, lists), batch_size=1, collate_fn=collate_one, num_workers=args.workers)
    fg = {"spec": [], "mol": [], "chunk": [], "specid": []}
    for meta in floader:
        batch.load(meta["buf"].to(device, non_blocking=True))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = fwd(views)
        n = len(meta["chunk"])
        fg["spec"].append(out["spec"][:n].float().cpu().numpy())
        fg["mol"].append(out["mol"][torch.arange(n, device=device) * C].float().cpu().numpy())
        fg["chunk"].append(meta["chunk"])
        fg["specid"].append(meta["spec"])
    log(f"formula groups: {sum(len(c) for c in fg['chunk'])} structures ({time.time() - t0:.0f}s)")

    def cat(d):
        return {k: np.concatenate(v) for k, v in d.items()}
    tag = args.ckpt
    np.savez_compressed(OUT / f"batches_{tag}.npz",
                        **{f"R_{k}": v for k, v in cat(R).items()}, **{f"S_{k}": v for k, v in cat(S).items()},
                        **{f"X_{k}": v for k, v in cat(X).items()}, **{f"P_{k}": v for k, v in cat(per).items()},
                        **{f"EG_{k}": v for k, v in cat(eg).items()},
                        hist_r=hist_r, hist_s=hist_s, hist_x=hist_x, bins=BINS, mol_side=mol_side,
                        scale=float(scale.item()))
    np.savez_compressed(OUT / f"emb_{tag}.npz", spec=np.concatenate(emb_spec), mol=np.stack(emb_mol),
                        src=np.stack([m["src"] for m in slot_meta]), row=np.stack([m["row"] for m in slot_meta]),
                        formula=np.stack([m["formula"] for m in slot_meta]),
                        valid=np.stack([m["valid"] for m in slot_meta]),
                        top_slot=np.concatenate([m["top_slot"] for m in slot_meta]), C=C)
    np.savez_compressed(OUT / f"formula_groups_{tag}.npz", **cat(fg))
    (OUT / f"grams_{tag}.json").write_text(json.dumps({"groups": grad_names, "batches": grams}))
    log(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
