#!/usr/bin/env python3
"""Train `IsoDiff-v3-Fwd6v2` (Direct Peak-Level Pairwise/Setwise Isomer Differentiator)
on 100% H2-Alias-Clean frozen `Forward-v6b-v2-AliasClean` + H2-alias-filtered V4 hard-rival slates.

Hard GPU efficiency design (targeting >= 480 W sustained on RTX 5090):
  - Single clean Zero-CE backbone (`Forward-v6b-v2-AliasClean`, NO `Forward-v4.5` cliff).
  - 2x packed tiles (`OWNERS=32`, `BASE_CAPS * tile_scale`) saturating RTX 5090 SMs.
  - `torch.compile` on frozen trunk submodules + `IsoDiffV3Fwd6v2Arbitrator`.
  - ZERO host syncs (`.item()`, `.cpu()`, `.any()`, `torch.nonzero`) inside the step loop.
  - `pin_memory=True`, `non_blocking=True`, `prefetch(depth=4)`, BF16 Tensor Cores.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

from casmi import batchbuf, compile_cache, usage  # noqa: E402
from casmi.e2s.kpack import COSTS, RaggedShape  # noqa: E402
from casmi.forward.data import N_PEAK_FEATURES  # noqa: E402
from casmi.isodiff_v3.fwd6v2 import (  # noqa: E402
    DEFAULT_EPOCH_V2_REL,
    DEFAULT_FWD6V2_REL,
    FORMAT_FWD6V2,
    IsoDiffV3Fwd6v2,
    IsoDiffV3Fwd6v2Config,
    build_h2_alias_blocked_keys,
    isodiff_v3_fwd6v2_loss,
    load_verified_fwd6v2,
)
from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.fragment_reader import reciprocal_ranks  # noqa: E402
from casmi.training import EMA  # noqa: E402
from scripts.isodiff_v2.train_isodiff_v2 import (  # noqa: E402
    BASE_CAPS,
    DATA,
    DEFAULT_MINED,
    G_CAP_BASE,
    GPEAKS_CAP_BASE,
    HITS,
    MAIN_ROOT,
    OWNERS,
    QUARTER_BANK,
    V4_BANKS,
    V4_CORPUS,
    WIDTH,
    IsoDiffTileShape,
    _open_bank_direct,
    _rebind_physical_domains,
)
from scripts.isodiff_v3.train_isodiff_v3 import IsoDiffV3FoldFeed, JoinedIsoDiffV3Feed  # noqa: E402
from scripts.specworld.train_fragment_reader import plateau_roles, prefetch  # noqa: E402


def scaled_tile_shapes(tile_scale: int = 2) -> tuple[IsoDiffTileShape, ...]:
    """Build larger packed tile shapes (`OWNERS * tile_scale`) to saturate RTX 5090 SMs."""
    s = max(1, int(tile_scale))
    return tuple(
        IsoDiffTileShape(
            RaggedShape.from_caps(
                dict(zip(COSTS, np.round(BASE_CAPS * s * mult).astype(np.int64).tolist(), strict=True)),
                128,
                256,
                N_PEAK_FEATURES,
            ),
            owners=OWNERS * s,
            width=WIDTH,
            groups=int(round(G_CAP_BASE * s * mult)),
            gpeaks=int(round(GPEAKS_CAP_BASE * s * mult)),
        )
        for mult in (1.0, 1.5)
    )


class _PowerMonitor:
    """Lightweight background nvidia-smi sampler to report mean/p90 GPU power (W) & util (%)."""

    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self.watts: list[float] = []
        self.utils: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw,utilization.gpu", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=2.0,
                ).strip()
                first = out.splitlines()[0].split(",")
                self.watts.append(float(first[0].strip()))
                self.utils.append(float(first[1].strip()))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self.watts:
            return {"n_samples": 0, "mean_w": 0.0, "p90_w": 0.0, "max_w": 0.0, "mean_util": 0.0}
        w = np.asarray(self.watts, dtype=np.float64)
        u = np.asarray(self.utils, dtype=np.float64)
        # Skip initial warmup samples if enough samples exist
        w_steady = w[min(len(w) // 4, 10) :] if len(w) > 12 else w
        u_steady = u[min(len(u) // 4, 10) :] if len(u) > 12 else u
        return {
            "n_samples": int(len(w)),
            "mean_w": round(float(w_steady.mean()), 1),
            "p90_w": round(float(np.percentile(w_steady, 90)), 1),
            "max_w": round(float(w_steady.max()), 1),
            "mean_util": round(float(u_steady.mean()), 1),
        }


def _filter_blocked_wrong_scans(
    wrong_offsets: np.ndarray,
    wrong_scans: np.ndarray,
    donor_qids: np.ndarray,
    donor_keys: np.ndarray,
    h2_blocked: set[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Rebuild CSR (wrong_offsets, wrong_scans) and donor_qids dropping any H2-blocked or unmapped donor.

    Preserves exact CSR slices for all non-blocked owners without shifting subsequent owners' slices.
    """
    n_owners = len(donor_keys)
    if len(wrong_offsets) != n_owners + 1 or len(donor_qids) != n_owners:
        raise ValueError(
            f"wrong_scans shape mismatch: offsets={len(wrong_offsets)} qids={len(donor_qids)} keys={n_owners}"
        )
    new_offsets = np.zeros(n_owners + 1, dtype=wrong_offsets.dtype)
    new_qids = donor_qids.copy()
    kept_slices: list[np.ndarray] = []
    n_cleared = 0
    cursor = 0
    for oi in range(n_owners):
        lo = int(wrong_offsets[oi])
        hi = int(wrong_offsets[oi + 1])
        if hi > lo:
            dk = str(donor_keys[oi])
            if (not dk) or (dk in h2_blocked):
                new_qids[oi] = -1
                n_cleared += 1
            else:
                kept_slices.append(wrong_scans[lo:hi])
                cursor += hi - lo
        new_offsets[oi + 1] = cursor
    new_scans = np.concatenate(kept_slices) if kept_slices else np.empty(0, dtype=wrong_scans.dtype)
    return new_offsets, new_scans, new_qids, n_cleared


def open_h2_clean_v4_feeds(
    specs: tuple[IsoDiffTileShape, ...],
    h2_blocked: set[str],
    *,
    tile_scale: int = 2,
    max_gen_rivals: int = 4,
) -> tuple[JoinedIsoDiffV3Feed, dict[str, int]]:
    """Open 4-fold V4 hard-rival feeds with strict H2-alias-closure filtering on owners & rivals."""
    members = (
        pl.read_parquet(check_unsealed(V4_CORPUS / "members.parquet"), columns=["mol_id", "spectra"])
        .rename({"mol_id": "qid"})
        .cast({"qid": pl.Int64})
    )
    raw_meta_p = check_unsealed(DATA / "corpus/spectra_store/meta.parquet")
    raw_domains = pl.read_parquet(raw_meta_p, columns=["domain_id"])["domain_id"].to_numpy()
    owner_pub = (
        pl.read_parquet(raw_meta_p, columns=["mol_id", "lib"])
        .group_by("mol_id")
        .agg(is_pub=(pl.col("lib") != "enveda-180").any())
        .rename({"mol_id": "qid"})
        .cast({"qid": pl.Int64})
    )

    feeds: list[IsoDiffV3FoldFeed] = []
    held_keys_set: set[str] = set()
    n_owners_blocked = 0
    n_rivals_blocked = 0
    n_wrong_donors_cleared = 0
    fold_donor_keys: list[np.ndarray] = []

    for fold in range(4):
        folder = check_unsealed(DEFAULT_MINED / f"fold-{fold}")
        owners = pl.read_parquet(folder / "owners.parquet").sort("qid")
        rivals = pl.read_parquet(folder / "rivals.parquet")
        bdir = QUARTER_BANK if fold == 0 else (V4_BANKS / f"fold-{fold}")
        draws, acqs = _open_bank_direct(bdir)
        if not np.array_equal(owners["qid"].to_numpy(), draws.qids):
            raise ValueError(f"fold {fold}: owners/draws qid mismatch")

        held = plateau_roles(owners["component_key"].to_numpy()) if fold == 0 else np.zeros(len(owners), bool)
        if fold == 0:
            held_keys_set = set(owners.filter(held)["truth_key"].to_list())

        # Pass held_keys_set | h2_blocked into BOTH wrong_scans donor filter AND IsoDiffV3FoldFeed
        # so NO rival or fallback wrong_scans donor can be an H2 alias or a held-val molecule!
        blocked_for_rivals = held_keys_set | h2_blocked

        # Fail-closed H2-alias + held-val embargo filter on prepacked fallback `wrong_scans` donors
        dk_path = check_unsealed(bdir / "acquisitions/donor_keys.npy")
        if not dk_path.is_file():
            raise FileNotFoundError(
                f"[IsoDiff-v3-Fwd6v2] FAIL-CLOSED missing donor_keys.npy for fold-{fold}: {dk_path}"
            )
        donor_keys = np.load(dk_path)
        new_wo, new_ws, new_dq, n_wd_cleared = _filter_blocked_wrong_scans(
            acqs.wrong_offsets, acqs.wrong_scans, acqs.donor_qids, donor_keys, blocked_for_rivals
        )
        acqs = replace(acqs, wrong_offsets=new_wo, wrong_scans=new_ws, donor_qids=new_dq)
        n_wrong_donors_cleared += n_wd_cleared
        fold_donor_keys.append(donor_keys)
        phys = owners.select("qid").join(members, on="qid", how="left", validate="1:1", maintain_order="left")
        acqs = _rebind_physical_domains(acqs, phys, owners, raw_domains)
        is_pub = (
            owners.select("qid")
            .join(owner_pub, on="qid", how="left", validate="1:1", maintain_order="left")["is_pub"]
            .fill_null(False)
            .to_numpy()
        )
        feed = IsoDiffV3FoldFeed(
            fold, draws, acqs, owners, held, rivals, is_pub, blocked_for_rivals, specs, max_gen_rivals=max_gen_rivals
        )
        # Scale tier_caps to match scaled specs so we actually pack tile_scale x owners per tile!
        s_mult = max(1, int(tile_scale))
        feed.tier_caps = tuple(
            np.r_[
                np.round(BASE_CAPS * s_mult * mult),
                round(G_CAP_BASE * s_mult * mult),
                round(GPEAKS_CAP_BASE * s_mult * mult),
            ].astype(np.int64)
            for mult in (1.0, 1.5)
        )

        # Mask out any owner whose truth_key hits H2 alias closure (and purge from formula_groups)!
        tk_arr = owners["truth_key"].to_list()
        owner_is_h2 = np.array([str(k) in h2_blocked for k in tk_arr], dtype=bool)
        n_hit_o = int(owner_is_h2.sum())
        if n_hit_o > 0:
            n_owners_blocked += n_hit_o
            feed.hard_proposals[owner_is_h2, :] = -1
            feed.held[owner_is_h2] = False
            feed.has_mined_hard[owner_is_h2] = False
            clean_fg: dict[tuple[str, bool], np.ndarray] = {}
            for key_f, idxs in feed.formula_groups.items():
                kept = idxs[~owner_is_h2[idxs]]
                if len(kept) >= 2:
                    clean_fg[key_f] = kept
            feed.formula_groups = clean_fg

        # Double-check zero H2-alias rivals survive in hard_proposals
        hp = feed.hard_proposals
        valid_hp = hp >= 0
        if valid_hp.any():
            pk_used = feed.proposal_keys[hp[valid_hp]]
            hit_r = np.array([str(k) in h2_blocked for k in pk_used], dtype=bool)
            if hit_r.any():
                n_rivals_blocked += int(hit_r.sum())
                # Remove any blocked rival (e.g. in held validation rows)
                for oi in range(len(owners)):
                    for ci in range(hp.shape[1]):
                        br = int(hp[oi, ci])
                        if br >= 0 and str(feed.proposal_keys[br]) in h2_blocked:
                            hp[oi, ci] = -1

        feeds.append(feed)
        print(
            f"  [fold {fold}] owners={len(owners)} h2_dropped={n_hit_o} pub={int(is_pub.sum())} "
            f"mined_hard={int(feed.has_mined_hard.sum())} dual_pol={int(feed.is_dual_pol.sum())} "
            f"zero_ce={int(feed.is_zero_ce.sum())} held={int(feed.held.sum())}",
            flush=True,
        )

    # Dynamic post-filter leak check across ALL surviving eligible owners, rivals, formula_groups peers,
    # AND fallback `wrong_scans` donor owners!
    leak_owners = 0
    leak_rivals = 0
    leak_peers = 0
    leak_wrong_donors = 0
    for feed, donor_keys in zip(feeds, fold_donor_keys, strict=True):
        el_mask = feed.hard_proposals[:, 0] >= 0
        if el_mask.any():
            el_keys = feed.truth_keys[el_mask]
            leak_owners += sum(1 for k in el_keys if str(k) in h2_blocked)
        # Re-verify zero H2-blocked, held-val, or unmapped fallback wrong_scans donors remain across ALL owners
        has_wrong = np.diff(feed.acqs.wrong_offsets) > 0
        for oi in np.flatnonzero(has_wrong).tolist():
            dk = str(donor_keys[oi])
            if (not dk) or (dk in h2_blocked) or (dk in held_keys_set):
                leak_wrong_donors += 1
        hp = feed.hard_proposals
        vhp = hp >= 0
        if vhp.any():
            leak_rivals += sum(1 for k in feed.proposal_keys[hp[vhp]] if str(k) in h2_blocked)
        for idxs in feed.formula_groups.values():
            leak_peers += sum(1 for k in feed.truth_keys[idxs] if str(k) in h2_blocked)
    total_leaks = leak_owners + leak_rivals + leak_peers + leak_wrong_donors
    if total_leaks != 0:
        raise RuntimeError(
            f"[IsoDiff-v3-Fwd6v2] FAIL-CLOSED post-filter H2 leak detected: "
            f"owners={leak_owners}, rivals={leak_rivals}, peers={leak_peers}, wrong_donors={leak_wrong_donors}"
        )

    audit = {
        "n_h2_blocked_keys": len(h2_blocked),
        "n_owners_dropped": n_owners_blocked,
        "n_rivals_dropped": n_rivals_blocked,
        "n_wrong_donors_cleared": n_wrong_donors_cleared,
        "h2_alias_leak_check": total_leaks,
    }
    return JoinedIsoDiffV3Feed(feeds), audit


def _forward_and_loss(
    model: IsoDiffV3Fwd6v2,
    spec: IsoDiffTileShape,
    views: dict[str, torch.Tensor],
    *,
    ce_drop_bag: torch.Tensor | None = None,
    label_smoothing: float = 0.03,
    exact_match: bool = False,
):
    B_o, K = spec.owners, spec.width
    valid = views["valid"]
    wrong_valid = views["wrong_valid"]
    bag_cand_valid = torch.stack((valid, valid & wrong_valid), dim=1).reshape(2 * B_o, K)
    out = model.forward_ragged(
        views,
        spec.raw,
        HITS,
        bag_mols=views["bag_mols"].long(),
        bag_valid=valid,
        inst_owner=views["inst_owner"].long(),
        inst_cand=views["inst_cand"].long(),
        inst_group=views["inst_group"].long(),
        group_bag=views["group_bag"].long(),
        group_spec=views["group_spec"].long(),
        group_real=views["group_real"],
        bag_cand_valid=bag_cand_valid,
        n_bags=2 * B_o,
        gpeaks_cap=spec.gpeaks,
        ce_drop_bag=ce_drop_bag,
        exact_match=exact_match,
    )
    out_r = {k: v[0::2] for k, v in out.items() if v.ndim >= 1 and v.shape[0] == 2 * B_o}
    out_w = {k: v[1::2] for k, v in out.items() if v.ndim >= 1 and v.shape[0] == 2 * B_o}
    for sk in ("pk_gain_mean", "pk_resp_mean", "pk_supp_mean"):
        if sk in out:
            out_r[sk] = out[sk]
    losses = isodiff_v3_fwd6v2_loss(
        out_r,
        out_w,
        valid=valid,
        wrong_valid=wrong_valid,
        positive=views["positive"],
        donor_truth=views["donor_truth"],
        use_recip=views["use_recip"],
        label_smoothing=label_smoothing,
    )
    return losses, out_r, out_w


@torch.no_grad()
def _validate_held(
    model: IsoDiffV3Fwd6v2,
    ema: EMA,
    specs: tuple[IsoDiffTileShape, ...],
    feed: JoinedIsoDiffV3Feed,
    device: torch.device,
    pool: ThreadPoolExecutor,
    *,
    force_zero_ce: bool = False,
) -> dict:
    model.eval()
    tot_loss = tot_mrr_tot = tot_mrr_delta = tot_mrr_fwd6 = 0.0
    tot_gate_r = tot_gate_f = tot_max_delta = tot_for_delta = 0.0
    n_c = 0
    with ema.applied():
        for tier, _, buffers in prefetch(feed, feed.epoch(0, validate=True), pool, depth=2):
            spec = specs[tier]
            layout, _ = spec.layout()
            views = batchbuf.views(buffers[0].to(device, non_blocking=True), layout)
            ce_drop_bag = (
                torch.ones(2 * spec.owners, dtype=torch.bool, device=device) if force_zero_ce else None
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses, out_r, out_w = _forward_and_loss(
                    model, spec, views, ce_drop_bag=ce_drop_bag, label_smoothing=0.0, exact_match=True
                )
            rr_tot, comp = reciprocal_ranks(out_r["scores"], views["positive"], views["valid"])
            rr_del, _ = reciprocal_ranks(out_r["delta_score"], views["positive"], views["valid"])
            rr_fwd, _ = reciprocal_ranks(out_r["LL"], views["positive"], views["valid"])
            c_cnt = int(comp.sum().item())
            if c_cnt > 0:
                tot_loss += float(losses["list_total"].item()) * c_cnt
                tot_mrr_tot += float(rr_tot.sum().item())
                tot_mrr_delta += float(rr_del.sum().item())
                tot_mrr_fwd6 += float(rr_fwd.sum().item())
                tot_gate_r += float(out_r["bag_spec_gate"][comp].sum().item())
                tot_gate_f += float(out_w["bag_spec_gate"][comp].sum().item())
                tot_max_delta += float(out_r["delta_score"][comp].abs().amax(dim=1).sum().item())
                tot_for_delta += float(out_w["delta_score"][comp].abs().amax(dim=1).sum().item())
                n_c += c_cnt
    model.train()
    model.extractor.forward_v6.eval()
    d = max(1, n_c)
    return {
        "n_comp": n_c,
        "list_loss": round(tot_loss / d, 5),
        "mrr_total": round(tot_mrr_tot / d, 5),
        "mrr_delta": round(tot_mrr_delta / d, 5),
        "mrr_fwd6_lce": round(tot_mrr_fwd6 / d, 5),
        "gate_r": round(tot_gate_r / d, 4),
        "gate_f": round(tot_gate_f / d, 4),
        "mean_max_delta": round(tot_max_delta / d, 4),
        "mean_for_delta": round(tot_for_delta / d, 4),
    }


def _save_trainable_ckpt(path: Path, model: IsoDiffV3Fwd6v2, ema: EMA, cfg: IsoDiffV3Fwd6v2Config, meta: dict) -> None:
    # Unwrap any compiled submodules cleanly before saving state_dict
    raw_sd = {}
    with ema.applied():
        for k, v in model.state_dict().items():
            clean_k = k.replace("._orig_mod.", ".")
            if clean_k.startswith("extractor.forward_v6."):
                continue
            raw_sd[clean_k] = v.detach().cpu()
    torch.save({"format": FORMAT_FWD6V2, "config": {"model": asdict(cfg)}, "weights": raw_sd, "meta": meta}, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--forward-v6", type=Path, default=MAIN_ROOT / DEFAULT_FWD6V2_REL)
    ap.add_argument("--epoch-v2", type=Path, default=MAIN_ROOT / DEFAULT_EPOCH_V2_REL)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--start-epoch", type=int, default=0)
    ap.add_argument("--total-epochs", type=int, default=2)
    ap.add_argument("--tile-scale", type=int, default=2, help="Scale OWNERS & BASE_CAPS (2 => 32 owners/tile)")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-axial-layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--weight-decay", type=float, default=3e-2)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--ce-drop-prob", type=float, default=0.50)
    ap.add_argument("--max-gen-rivals", type=int, default=4)
    ap.add_argument("--profile-steps", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out_dir = check_unsealed(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = compile_cache.pool_size(args.workers)

    t0 = time.monotonic()
    with usage.Scope() as scope:
        if device.type == "cuda":
            torch.empty(0, device=device)
            torch.cuda.reset_peak_memory_stats(device)
            torch.set_float32_matmul_precision("high")

        print("[IsoDiff-v3-Fwd6v2] Verifying 100% H2-alias-clean Forward-v6b-v2 & epoch_v2...", flush=True)
        fwd6, prov = load_verified_fwd6v2(args.forward_v6, device, epoch_v2_dir=args.epoch_v2)
        print(f"[IsoDiff-v3-Fwd6v2] Provenance PASS: sha256={prov['ckpt_sha256'][:16]}... epoch_v2={prov['epoch_v2_owners']} owners", flush=True)

        print("[IsoDiff-v3-Fwd6v2] Building opaque H2-alias closure blocked keys & opening 4-fold hard feeds...", flush=True)
        h2_blocked = build_h2_alias_blocked_keys(DATA)
        specs = scaled_tile_shapes(args.tile_scale)
        feed, data_audit = open_h2_clean_v4_feeds(
            specs, h2_blocked, tile_scale=args.tile_scale, max_gen_rivals=args.max_gen_rivals
        )
        print(f"[IsoDiff-v3-Fwd6v2] Data H2-clean audit: {json.dumps(data_audit)}", flush=True)

        cfg = IsoDiffV3Fwd6v2Config(
            d_model=args.d_model,
            n_axial_layers=args.n_axial_layers,
            dropout=args.dropout,
        )
        torch.manual_seed(20261206)
        model = IsoDiffV3Fwd6v2(fwd6, cfg).to(device)
        model.extractor.forward_v6.eval()

        t_params = list(model.trainable_parameters())
        n_params = sum(p.numel() for p in t_params)
        print(
            f"[IsoDiff-v3-Fwd6v2] Trainable params: {n_params:,} | tile_scale={args.tile_scale} "
            f"(owners={specs[0].owners}/tile) | d_model={cfg.d_model} | axial={cfg.n_axial_layers} | compile={not args.no_compile}",
            flush=True,
        )

        if (not args.no_compile) and device.type == "cuda":
            print("[IsoDiff-v3-Fwd6v2] Compiling frozen Forward-v6b-v2 trunk & IsoDiffV3Fwd6v2Arbitrator...", flush=True)
            model.extractor.forward_v6.mol = torch.compile(model.extractor.forward_v6.mol, mode="default")
            model.extractor.forward_v6.fragment_context = torch.compile(model.extractor.forward_v6.fragment_context, mode="default")
            model.extractor.forward_v6.item_hidden_pre = torch.compile(model.extractor.forward_v6.item_hidden_pre, mode="default")
            model.extractor.forward_v6.item_out = torch.compile(model.extractor.forward_v6.item_out, mode="default")
            model.arbitrator = torch.compile(model.arbitrator, mode="default")

        opt = torch.optim.AdamW(t_params, lr=args.lr, weight_decay=args.weight_decay, fused=(device.type == "cuda"))
        ema = EMA(t_params, decay=0.996)

        pool = ThreadPoolExecutor(max_workers=max(1, workers))
        pmon = _PowerMonitor(interval_s=0.5)
        try:
            ep0_tiles = feed.epoch(args.start_epoch, validate=False)
            steps_per_epoch = len(ep0_tiles)
            total_steps = args.profile_steps if args.profile_steps > 0 else steps_per_epoch * args.total_epochs
            warmup_steps = min(200, max(20, total_steps // 20))
            print(
                f"[IsoDiff-v3-Fwd6v2] Epoch-{args.start_epoch} tiles={steps_per_epoch}, total_steps={total_steps}, warmup={warmup_steps}",
                flush=True,
            )

            def _set_lr(step_i: int) -> float:
                if step_i < warmup_steps:
                    lr_cur = args.lr * (step_i + 1) / max(1, warmup_steps)
                else:
                    prog = min(1.0, (step_i - warmup_steps) / max(1, total_steps - warmup_steps))
                    lr_cur = 1e-5 + 0.5 * (args.lr - 1e-5) * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                return lr_cur

            global_step = args.start_epoch * steps_per_epoch
            best_score = -1.0
            history = []
            ce_gen = torch.Generator(device=device).manual_seed(20261206 + 1000 * args.start_epoch)

            if args.profile_steps == 0:
                pmon.start()
            for ep in range(args.start_epoch, args.start_epoch + args.epochs):
                tiles = ep0_tiles if ep == args.start_epoch else feed.epoch(ep, validate=False)
                if args.profile_steps > 0:
                    tiles = tiles[: args.profile_steps]
                ep_t0 = time.monotonic()
                run_loss_t = torch.zeros((), device=device)
                run_n = 0
                stat_keys = ("pair_neural", "list_delta", "recip", "foreign_null", "gate_r_mean", "gate_f_mean")
                win_stats_t = {k_s: torch.zeros((), device=device) for k_s in stat_keys}
                win_max_delta_t = torch.zeros((), device=device)
                win_n = 0
                win_t0 = time.monotonic()

                model.train()
                model.extractor.forward_v6.eval()

                # ZERO host syncs inside this loop!
                for tier, _n_own, buffers in prefetch(feed, tiles, pool, depth=4):
                    spec = specs[tier]
                    layout, _ = spec.layout()
                    views = batchbuf.views(buffers[0].to(device, non_blocking=True), layout)
                    lr_cur = _set_lr(global_step)
                    opt.zero_grad(set_to_none=True)

                    ce_drop_bag = None
                    if args.ce_drop_prob > 0.0:
                        drop_o = torch.rand(spec.owners, generator=ce_gen, device=device) < args.ce_drop_prob
                        ce_drop_bag = drop_o.repeat_interleave(2)

                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        losses, out_r, _out_w = _forward_and_loss(
                            model, spec, views, ce_drop_bag=ce_drop_bag, label_smoothing=0.03, exact_match=False
                        )

                    loss = losses["loss"]
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(t_params, 1.0)
                    opt.step()
                    ema.update()

                    run_loss_t = run_loss_t + loss.detach()
                    run_n += 1
                    win_n += 1
                    for k_s in stat_keys:
                        win_stats_t[k_s] = win_stats_t[k_s] + losses[k_s]
                    win_max_delta_t = win_max_delta_t + out_r["delta_score"].detach().abs().amax()
                    global_step += 1

                    # Reset timing window & start steady-state power monitor after 10-step compile warmup!
                    if args.profile_steps > 0 and global_step == 10:
                        torch.cuda.synchronize(device)
                        pmon.start()
                        win_t0 = time.monotonic()
                        win_n = 0

                    if (args.profile_steps == 0 and global_step % 400 == 0) or (
                        args.profile_steps > 0 and global_step == args.profile_steps
                    ):
                        torch.cuda.synchronize(device)
                        dt_s = max(1e-6, time.monotonic() - win_t0)
                        ms_per_step = (dt_s / max(1, win_n)) * 1000.0
                        wn = max(1, win_n)
                        print(
                            json.dumps(
                                {
                                    "event": "step",
                                    "ep": ep + 1,
                                    "step": global_step,
                                    "lr": round(lr_cur, 6),
                                    "loss": round(float(run_loss_t.item()) / max(1, run_n), 4),
                                    "pair_n": round(float(win_stats_t["pair_neural"].item()) / wn, 4),
                                    "list_d": round(float(win_stats_t["list_delta"].item()) / wn, 4),
                                    "recip": round(float(win_stats_t["recip"].item()) / wn, 4),
                                    "for_null": round(float(win_stats_t["foreign_null"].item()) / wn, 4),
                                    "gate_r": round(float(win_stats_t["gate_r_mean"].item()) / wn, 3),
                                    "gate_f": round(float(win_stats_t["gate_f_mean"].item()) / wn, 3),
                                    "max_delta": round(float(win_max_delta_t.item()) / wn, 3),
                                    "beta_v6": round(float(model.arbitrator.beta_v6.item()), 3),
                                    "ms_step": round(ms_per_step, 2),
                                    "vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
                                }
                            ),
                            flush=True,
                        )
                        for k_s in stat_keys:
                            win_stats_t[k_s].zero_()
                        win_max_delta_t.zero_()
                        win_n = 0
                        win_t0 = time.monotonic()
                    if args.profile_steps > 0 and global_step >= args.profile_steps:
                        break

                if args.profile_steps > 0:
                    gpu_stats = pmon.stop()
                    pk_g = float(out_r["pk_gain_mean"].item())
                    pk_r = float(out_r["pk_resp_mean"].item())
                    pk_s = float(out_r["pk_supp_mean"].item())
                    if not (pk_g > 0.0 and pk_r > 0.0 and pk_s > 0.0):
                        raise RuntimeError(
                            f"FAIL-CLOSED observed-peak signal check failed: gain={pk_g}, resp={pk_r}, supp={pk_s}"
                        )
                    prof = {
                        "profile_steps": global_step,
                        "tile_scale": args.tile_scale,
                        "owners_per_tile": specs[0].owners,
                        "steps_per_epoch": steps_per_epoch,
                        "ms_step_warm": round(ms_per_step, 2),
                        "projected_epoch_min": round(steps_per_epoch * ms_per_step / 60000.0, 2),
                        "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
                        "obs_peak_stats": {"pk_gain_mean": round(pk_g, 5), "pk_resp_mean": round(pk_r, 5), "pk_supp_mean": round(pk_s, 5)},
                        "gpu_power": gpu_stats,
                        "provenance": prov,
                        "data_audit": data_audit,
                        "usage": scope.report(),
                    }
                    (out_dir / "profile.json").write_text(json.dumps(prof, indent=2) + "\n")
                    print(f"[PROFILE] {json.dumps(prof)}", flush=True)
                    return

                run_loss = float(run_loss_t.item())
                val_nat = _validate_held(model, ema, specs, feed, device, pool, force_zero_ce=False)
                val_0ce = _validate_held(model, ema, specs, feed, device, pool, force_zero_ce=True)
                ep_s = round(time.monotonic() - ep_t0, 1)
                rec = {
                    "epoch": ep + 1,
                    "step": global_step,
                    "train_loss": round(run_loss / max(1, run_n), 5),
                    "ep_wall_s": ep_s,
                    "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
                    "beta_v6": round(float(model.arbitrator.beta_v6.item()), 4),
                    "held_nat": val_nat,
                    "held_0ce": val_0ce,
                }
                history.append(rec)
                print(f"[EPOCH {ep + 1}] {json.dumps(rec)}", flush=True)

                meta = {"epoch": ep + 1, "provenance": prov, "data_audit": data_audit, "metrics": rec}
                _save_trainable_ckpt(out_dir / f"epoch{ep + 1}.pt", model, ema, cfg, meta)
                _save_trainable_ckpt(out_dir / "last.pt", model, ema, cfg, meta)
                combo_mrr = 0.5 * (val_nat["mrr_delta"] + val_0ce["mrr_delta"])
                if combo_mrr > best_score:
                    best_score = combo_mrr
                    _save_trainable_ckpt(out_dir / "best.pt", model, ema, cfg, meta)

            gpu_stats = pmon.stop()
            summary = {
                "wall_s": round(time.monotonic() - t0, 2),
                "trainable_params": n_params,
                "best_combo_mrr_delta": round(best_score, 5),
                "gpu_power": gpu_stats,
                "provenance": prov,
                "data_audit": data_audit,
                "history": history,
                "usage": scope.report(),
                "peak_vram_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 3),
            }
            (out_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"[DONE] {json.dumps(summary)}", flush=True)
        finally:
            pmon.stop()
            pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
