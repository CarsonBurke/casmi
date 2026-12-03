"""GPU `FormulaConstrainedGrammar` v2 decoder for `SpecGen v4` (`SpecEmbed-ANN v2` 380k Analog-Conditioned).

Decodes `z_np` (204q) and `np500` (500q) at 512 draws (`T=1.0`, `T=1.15`) using strictly V4-clean
`SpecEmbed-ANN v2` donors (verifying 0 donor leakage against truth keys before decoding!), writing
`.npz` archives in the exact format consumed by `eval_constrained_decode.py` and `rerank_dpo_eval.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/corpus/spectra_store").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.pack import PEAKS, PEAKS_LOSSLESS, WriterPack  # noqa: E402
from casmi.aligned.wdata import hypothesis_rows  # noqa: E402
from casmi.aligned.writer import evidence_fields  # noqa: E402
from casmi.chem import ELEMENT_INDEX  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.denovo.fast_decode import GuidedDecodeWorkspace  # noqa: E402
from casmi.writer.specgen import DEFAULT_SPECUNI_DATA10X, DEFAULT_WPACK, SpecUniTrunkWrapper  # noqa: E402
from casmi.writer.specgen_v4 import (  # noqa: E402
    DEFAULT_DONOR_STORE,
    SpecEmbedDonorStore,
    SpecGenWriterV4,
    apply_se_donor_dropout,
    fill_se_context_chunk,
)
from scripts.aligned.stage1_guided_decode import (  # noqa: E402
    CHUNK,
    ENCODE,
    _formula_size_order,
    _load_clean_z,
    _load_np500,
)


@torch.inference_mode()
def decode_specgen_v4_panel(
    model: SpecGenWriterV4,
    trunk: SpecUniTrunkWrapper | None,
    vocab,
    source_pack,
    donor_store: SpecEmbedDonorStore,
    panel_ev: dict[str, np.ndarray],
    qids: np.ndarray,
    formula: np.ndarray,
    spectra: list[np.ndarray],
    draws: int,
    width: int,
    q_batch: int,
    out_dir: Path,
    panel_name: str,
    ws_cache: dict,
    *,
    temperature: float = 1.0,
    seed: int = 0,
    strict_smiles: str = "constrained",
    zero_analog: bool = False,
) -> dict:
    device = next(model.parameters()).device
    dtype = torch.bfloat16
    counts = torch.as_tensor(formula, device=device)
    heavy = model.heavy(counts).to(torch.int32)
    hydrogens = counts[:, ELEMENT_INDEX["H"]]
    rounds = -(-draws // width)
    actual_draws = rounds * width
    n = len(qids)
    L = model.config.max_len
    fields = evidence_fields(model.config)
    ctx_keys = (
        "c_idx", "c_tok", "c_formula", "c_feat", "p_analog",
        "se_q", "se_q_valid", "se_d", "se_sim", "se_dm", "se_d_valid",
    )
    has_ctx = model.config.context > 0

    t0 = time.monotonic()
    mem_all, mask_all, ctx_mem_all, ctx_mask_all = [], [], [], []
    for a in range(0, n, ENCODE):
        z = min(a + ENCODE, n)
        part = slice(a, z)
        rows = hypothesis_rows(source_pack, model.config, spectra[part], formula[part])
        ctx_np = fill_se_context_chunk(
            rows,
            model.config,
            formula[part],
            donor_store,
            panel_ev["q_emb"][part],
            panel_ev["nb"][part],
            panel_ev["sim"][part],
        )
        ev_t = {k: torch.as_tensor(rows[k], device=device) for k in fields}
        ctx_t = {k: torch.as_tensor(ctx_np[k], device=device) for k in ctx_keys}
        if zero_analog:
            ctx_t = apply_se_donor_dropout(ctx_t, 1.0, model.config.pad)
        with torch.autocast("cuda", dtype=dtype, cache_enabled=False):
            qp, pv = trunk.encode_writer_evidence(ev_t) if trunk is not None else (None, None)
            mc, mkc, cm, cmk = model.encode_v4(counts[part], ev_t, ctx_t, qp, pv)
        mem_all.append(mc.clone())
        mask_all.append(mkc.clone())
        if has_ctx and cm is not None and cmk is not None:
            ctx_mem_all.append(cm.clone())
            ctx_mask_all.append(cmk.clone())

    mem_cond = torch.cat(mem_all, 0)
    mask_cond = torch.cat(mask_all, 0)
    ctx_mem = torch.cat(ctx_mem_all, 0) if ctx_mem_all else None
    ctx_mask = torch.cat(ctx_mask_all, 0) if ctx_mask_all else None
    enc_s = time.monotonic() - t0

    row_order = _formula_size_order(formula)
    gather = torch.as_tensor(row_order, device=device)
    restore = np.argsort(row_order)

    tw = time.monotonic()
    tag = f"{panel_name}_w0p00"
    out_path = out_dir / f"{tag}.npz"
    ws_key = ("gws", q_batch, width, has_ctx, strict_smiles, temperature, int(mem_cond.shape[1]))
    gws: GuidedDecodeWorkspace | None = ws_cache.get(ws_key)
    ids_out = np.empty((n, actual_draws, L), dtype=np.uint8)
    sc_out = np.empty((n, actual_draws), dtype=np.float32)
    sp_out = np.empty((n, actual_draws), dtype=np.float32)
    done_out = np.empty((n, actual_draws), dtype=bool)
    if gws is not None:
        gws.rng.manual_seed(seed)

    for a in range(0, n, q_batch):
        z = min(a + q_batch, n)
        bs = z - a
        idx = gather[a:z]
        if bs < q_batch:
            idx = torch.cat((idx, idx[-1:].expand(q_batch - bs)), 0)
        mc_b, mkc_b = mem_cond[idx], mask_cond[idx]
        cm_b = ctx_mem[idx] if ctx_mem is not None else None
        cmk_b = ctx_mask[idx] if ctx_mask is not None else None
        hv_b = heavy[idx]
        if gws is None:
            for old_k in [k for k in list(ws_cache) if isinstance(k, tuple) and k[0] == "gws"]:
                ws_cache.pop(old_k).close()
            torch.cuda.empty_cache()
            gws = GuidedDecodeWorkspace(
                model, vocab, mc_b, mkc_b, None, None, model.token_atoms,
                width=width, length=L, guidance=0.0, temperature=temperature, graph_chunk=CHUNK,
                ctx_mem=cm_b, ctx_mask=cmk_b, use_prior=False, compact_cross=(q_batch > 1),
                grouped_cross=(q_batch > 1), strict_smiles=strict_smiles,
            )
            gws.rng.manual_seed(seed)
            ws_cache[ws_key] = gws
        else:
            gws.update_memory(mc_b, mkc_b, None, None, cm_b, cmk_b)

        block = gws.sample_rounds(hv_b, rounds, hydrogens=hydrogens[idx])
        for target, value in zip((ids_out[a:z], sc_out[a:z], sp_out[a:z], done_out[a:z]), block, strict=True):
            target[:] = value.numpy().reshape(q_batch, actual_draws, *target.shape[2:])[:bs]
        if z % 128 < q_batch or z == n:
            print(f"[v4 {tag} T={temperature}] {z}/{n} queries, {time.monotonic() - tw:.1f}s", flush=True)

    ids_out, sc_out, sp_out, done_out = (x[restore] for x in (ids_out, sc_out, sp_out, done_out))
    np.savez(out_path, qids=qids, ids=ids_out, score_cond=sc_out, score_prior=sp_out, done=done_out)
    sec = time.monotonic() - tw
    return {
        "panel": panel_name,
        "queries": n,
        "draws": actual_draws,
        "temperature": temperature,
        "zero_analog": zero_analog,
        "encode_s": round(enc_s, 2),
        "decode_s": round(sec, 2),
        "ms_per_query": round(1000.0 * sec / max(n, 1), 1),
        "complete_share": round(float(done_out.mean()), 4),
        "npz": str(out_path),
    }


def _verify_zero_donor_leakage(panel_name: str, truth_keys: list[str], nb: np.ndarray, donor_keys: list[str]) -> None:
    leaks = 0
    for i, tkey in enumerate(truth_keys):
        for d_id in nb[i].tolist():
            if d_id >= 0 and donor_keys[int(d_id)] == tkey:
                leaks += 1
    if leaks > 0:
        raise RuntimeError(f"DONOR LEAKAGE on {panel_name}: {leaks} retrieved donors match truth ik14!")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--donor-store", type=Path, default=None)
    ap.add_argument("--specuni-ckpt", type=Path, default=None)
    ap.add_argument("--pack", type=Path, default=DATA_ROOT / DEFAULT_WPACK)
    ap.add_argument("--panels", default="z_np,np500")
    ap.add_argument("--temperatures", default="1.0,1.15")
    ap.add_argument("--draws", type=int, default=512)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--q-batch", type=int, default=4)
    ap.add_argument("--zero-analog", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.monotonic()
    use_expandable_segments()
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    model, state = SpecGenWriterV4.from_checkpoint(args.ckpt, device=device)
    model.eval()

    resolved_donors = args.donor_store
    if resolved_donors is None:
        saved_ds = state.get("donor_store")
        resolved_donors = Path(saved_ds) if saved_ds else (DATA_ROOT / DEFAULT_DONOR_STORE)
        if not resolved_donors.is_absolute():
            resolved_donors = DATA_ROOT / resolved_donors
    donor_store = SpecEmbedDonorStore(resolved_donors)
    d_keys = donor_store.donor_keys

    resolved_specuni = args.specuni_ckpt
    if resolved_specuni is None:
        saved_su = state.get("specuni_ckpt")
        resolved_specuni = Path(saved_su) if saved_su else (DATA_ROOT / DEFAULT_SPECUNI_DATA10X)
        if not resolved_specuni.is_absolute():
            resolved_specuni = DATA_ROOT / resolved_specuni
    trunk = SpecUniTrunkWrapper(resolved_specuni).to(device).eval()
    pack = WriterPack(args.pack)

    panels = [p.strip() for p in args.panels.split(",") if p.strip()]
    temps = [float(x.strip()) for x in args.temperatures.split(",") if x.strip()]

    panel_data = {}
    if "z_np" in panels:
        qids, formula, spectra, meta = _load_clean_z(pack, model.config.spectra)
        keep = (meta["pool"] == "z_np").to_numpy()
        idx = np.flatnonzero(keep)
        z_qids = qids[idx]
        z_formula = formula[idx]
        z_spectra = [spectra[int(i)] for i in idx]
        z_meta = meta.filter(meta["pool"] == "z_np")
        z_meta.write_parquet(args.out / "z_np_meta.parquet")
        z_ev = donor_store.load_eval_panel("z_np", z_qids)
        _verify_zero_donor_leakage("z_np", z_meta["key"].to_list(), z_ev["nb"], d_keys)
        panel_data["z_np"] = (pack, z_qids, z_formula, z_spectra, z_ev)
    if "np500" in panels:
        cap = PEAKS_LOSSLESS if model.config.lossless else PEAKS
        acq, qids, formula, spectra, meta = _load_np500(pack.vocab, cap, model.config.spectra)
        meta.write_parquet(args.out / "np500_meta.parquet")
        np_ev = donor_store.load_eval_panel("np500", qids)
        _verify_zero_donor_leakage("np500", meta["key"].to_list(), np_ev["nb"], d_keys)
        panel_data["np500"] = (acq, qids, formula, spectra, np_ev)

    print(f"[SpecGen v4 decode] Verified 0 donor leakage on {list(panel_data.keys())}; zero_analog={args.zero_analog}", flush=True)

    report = {
        "ckpt": str(args.ckpt),
        "step": int(state.get("step", 0)),
        "donor_store": str(resolved_donors),
        "zero_analog": args.zero_analog,
        "donor_leaks": 0,
        "draws": args.draws,
        "results": {},
    }

    with usage.Scope() as scope:
        ws_cache: dict = {}
        for temp in temps:
            t_tag = f"t{int(round(temp * 100)):03d}"
            t_dir = args.out / f"constrained_{t_tag}"
            t_dir.mkdir(parents=True, exist_ok=True)
            report["results"][t_tag] = {}
            for pname in panels:
                src_pack, qids, formula, spectra, ev_panel = panel_data[pname]
                st = decode_specgen_v4_panel(
                    model, trunk, pack.vocab, src_pack, donor_store, ev_panel,
                    qids, formula, spectra, args.draws, args.width, args.q_batch,
                    t_dir, pname, ws_cache, temperature=temp, seed=args.seed,
                    zero_analog=args.zero_analog,
                )
                report["results"][t_tag][pname] = st
                print(
                    f"[SpecGen v4 decode {pname} {t_tag}] {st['decode_s']}s ({st['ms_per_query']} ms/q) "
                    f"complete={st['complete_share']:.4f}",
                    flush=True,
                )
        for k in list(ws_cache):
            if isinstance(k, tuple) and k[0] == "gws":
                ws_cache.pop(k).close()

    report["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    report["seconds"] = round(time.monotonic() - t0, 2)
    report["scope"] = scope.report()
    (args.out / "decode_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
