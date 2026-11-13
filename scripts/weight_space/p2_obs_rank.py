"""Phase-2 obs: frozen-weight observation arms on the inverse's held-out isomer ranking.

Same harness as phase 1 (`inverse_eval.py`: IsomerEval population, compiled static forward replayed as a CUDA
graph in BF16, every arm on the same collated batch). New arms (pre-registered in phase2/obs/predictions.md):

  weight edits (spec.peak_in.0 / spec.cond.0 input columns mean-ablated over the population's peaks):
    int_both, int_sqrt, int_log          intensity inputs (sqrt(i / max), log(i) / 10)
    fine5, fine20                        Fourier periods < 5 mDa / < 20 mDa, peak m/z and neutral-loss banks
    ce_const                             has-CE, mean-CE and CE-spread inputs of the condition MLP
  input edits (the spectrum encoder's peak m/z only; annotations and fragment matches are collated as is):
    jit3, jit10                          multiplicative Gaussian m/z noise of 3 / 10 ppm

    uv run python -m scripts.weight_space.p2_obs_rank --ckpt frag --population npx
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/weight_space"))
from inverse_common import build_population, load_model, log  # noqa: E402
from inverse_eval import N_F, PERIODS, Arms, bank_cols, feature_context  # noqa: E402

OUT = ROOT / "data/tmp/weight_space_20261108/phase2/obs"
DEFAULT_ARMS = "baseline,int_both,int_sqrt,int_log,fine5,fine20,ce_const,jit3,jit10"


class ObsArms(Arms):
    @torch.no_grad()
    def apply(self, arm: str) -> list[str]:
        ctx = self.ctx
        if arm in ("int_both", "int_sqrt", "int_log"):
            cols = {"int_both": [4 * N_F, 4 * N_F + 1], "int_sqrt": [4 * N_F], "int_log": [4 * N_F + 1]}[arm]
            return self._mean_ablate("spec.peak_in.0", np.array(cols), ctx["peak_mean"])
        if arm in ("fine5", "fine20"):
            sel = PERIODS < (0.005 if arm == "fine5" else 0.020)
            return self._mean_ablate("spec.peak_in.0", np.r_[bank_cols(0, sel), bank_cols(1, sel)], ctx["peak_mean"])
        if arm == "ce_const":
            return self._mean_ablate("spec.cond.0", np.arange(2 * N_F, 2 * N_F + 3), ctx["cond_mean"])
        if arm.startswith("jit"):
            return []
        return super().apply(arm)


def jitter(buf: torch.Tensor, shape, ppm: float, gen: torch.Generator) -> torch.Tensor:
    """A copy of the batch whose peak tokens' m/z carry multiplicative Gaussian noise of `ppm`."""
    out = buf.clone()
    v = shape.views(out)
    mz, seg, cond = v["tok_mz"], v["tok_spec"], v["tok_cond"]
    peak = (seg >= 0) & ~cond
    noise = torch.randn(mz.shape, generator=gen, dtype=torch.float64, device=mz.device) * ppm * 1e-6
    mz.mul_(torch.where(peak, 1.0 + noise, torch.ones_like(noise)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--population", default="val", choices=("val", "npx"))
    ap.add_argument("--arms", default=DEFAULT_ARMS)
    args = ap.parse_args()
    from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
    from casmi.inverse.train import ISOMER_SETS

    use_expandable_segments()
    device = torch.device("cuda")
    t0 = time.time()
    model, cfg = load_model(args.ckpt, device)
    spectra, mols, ev, shape = build_population(cfg, population=args.population)
    log(f"population {args.population}: {len(ev.specs)} spectra, {len(ev.cand_spec)} candidates, {len(ev)} batches "
        f"({time.time() - t0:.0f}s)")
    ctx = feature_context(model, spectra, ev.specs, shape, device)
    arms = args.arms.split(",")
    editor = ObsArms(model, ctx)
    fwd = GraphedForward(model, compile_static(model, cfg["compile_mode"]), StaticBatch(shape, device), torch.bfloat16)
    scale = model.scale().item()
    n, C = len(ev.cand_spec), ev.C
    bi = {a: torch.empty(n, device=device) for a in arms}
    xe = {a: torch.empty(n, device=device) for a in arms}
    gen = torch.Generator().manual_seed(20261108)
    loader = DataLoader(ev, batch_size=None, shuffle=False, num_workers=12, pin_memory=False)
    for bno, item in enumerate(loader):
        units = ev.units[ev.plans[item["index"]]]
        u = torch.from_numpy(np.repeat(np.arange(len(units)), units[:, 2] - units[:, 1])).to(device)
        c = torch.from_numpy(np.concatenate([np.arange(b - a) for _, a, b in units])).to(device)
        dest = torch.from_numpy(np.concatenate([np.arange(a, b) for _, a, b in units])).to(device)
        for arm in arms:
            touched = editor.apply(arm)
            buf = jitter(item["buf"], shape, float(arm[3:]), gen) if arm.startswith("jit") else item["buf"]
            out = fwd(buf)
            bi[arm][dest] = scale * (out["spec"][u].float() * out["mol"][u * C + c].float()).sum(-1)
            xe[arm][dest] = out["cross"][u, c].float()
            editor.restore(touched)
        if bno % 20 == 0:
            log(f"batch {bno}/{len(ev)} {time.time() - t0:.0f}s")
    res, rr_out = {"ckpt": args.ckpt, "population": args.population, "n_spectra": len(ev.specs), "arms": {}}, {}
    for arm in arms:
        m = {}
        for prefix in ISOMER_SETS:
            among = ev.among(prefix, device)
            for kind, score in (("isomer", bi[arm]), ("cross", xe[arm]), ("sum", bi[arm] + xe[arm])):
                rr, _ = ev.ranks(score, among, device)
                m[f"{prefix}_{kind}_mrr"] = rr.mean().item()
                rr_out[f"{arm}|{prefix}|{kind}"] = rr.cpu().numpy().astype(np.float32)
        res["arms"][arm] = m
        log(arm, {k: round(v, 4) for k, v in m.items() if k.startswith("val_") and k.count("_") == 2})
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{args.ckpt}_{args.population}"
    np.savez_compressed(OUT / f"rank_{tag}.npz", specs=ev.specs, spec_mol=spectra.mol_id[ev.specs],
                        cand_spec=ev.cand_spec, cand_src=ev.cand_src, cand_row=ev.cand_row,
                        bi=bi["baseline"].cpu().numpy(), xe=xe["baseline"].cpu().numpy(), **rr_out)
    (OUT / f"rank_{tag}.json").write_text(json.dumps(res, indent=1))
    log(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
