from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from casmi.core import device as casmi_device

from .model import S2V6_SCHEMA, S2V6Config, SpecMolFormerS2V6
from .pack import collate_s2v6_bags


def load_s2v6_checkpoint(
    path: Path | str,
    device: torch.device,
    *,
    use_ema: bool = True,
) -> tuple[SpecMolFormerS2V6, dict]:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    if ckpt.get("schema") != S2V6_SCHEMA:
        raise ValueError(f"unsupported s2v6 checkpoint schema {ckpt.get('schema')!r}")
    m_rec = ckpt["config"]["model"] if "model" in ckpt["config"] else ckpt["config"]
    cfg = S2V6Config(**{k: v for k, v in m_rec.items() if k in S2V6Config.__dataclass_fields__})
    model = SpecMolFormerS2V6(cfg).eval()
    sd = ckpt["ema"] if (use_ema and isinstance(ckpt.get("ema"), dict)) else ckpt["model"]
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    return model, ckpt


def _ceil8(n: int) -> int:
    return ((n + 7) // 8) * 8 if n > 0 else 0


@torch.inference_mode()
def score_s2v6_packs(
    model: SpecMolFormerS2V6,
    packs: list[dict[str, np.ndarray]],
    device: torch.device,
    *,
    batch_bags: int = 0,
    alpha_bio: float = 1.0,
    zero_prior: bool = False,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    nb = len(packs)
    if nb == 0:
        return [], [], np.zeros(0, dtype=np.float64)
    eff_alpha = 0.0 if zero_prior else float(alpha_bio)
    is_cuda = device.type == "cuda"
    amp_dt = casmi_device.amp_dtype(device) if is_cuda else torch.float32
    use_amp = is_cuda and amp_dt in (torch.float16, torch.bfloat16)
    col_dtype = np.float16 if (use_amp and amp_dt == torch.float16) else np.float32

    out_joint: list[np.ndarray] = [np.zeros(int(p["cand_x"].shape[0]), dtype=np.float64) for p in packs]
    out_spec: list[np.ndarray] = [np.zeros(int(p["cand_x"].shape[0]), dtype=np.float64) for p in packs]
    out_abs = np.zeros(nb, dtype=np.float64)

    order = sorted(
        range(nb),
        key=lambda i: (
            max(_ceil8(int(packs[i]["cand_x"].shape[0])), 8) * max(_ceil8(int(packs[i]["peak_bag"].shape[0])), 8),
            _ceil8(int(packs[i]["cand_x"].shape[0])),
            _ceil8(int(packs[i]["peak_bag"].shape[0])),
        ),
        reverse=True,
    )
    low_vram_gpu = is_cuda and int(torch.cuda.get_device_properties(device).total_memory) <= 18 * 1024**3
    cell_budget = 131_072 if low_vram_gpu else 524_288
    lo = 0
    while lo < nb:
        if batch_bags > 0:
            ids = order[lo : lo + int(batch_bags)]
        elif not is_cuda:
            ids = order[lo : lo + 64]
        else:
            ids = []
            mk = 8
            mp = 8
            while lo + len(ids) < nb and len(ids) < 128:
                nxt = order[lo + len(ids)]
                nk = max(mk, max(_ceil8(int(packs[nxt]["cand_x"].shape[0])), 8))
                np_ = max(mp, max(_ceil8(int(packs[nxt]["peak_bag"].shape[0])), 8))
                cells = max(nk * np_, (nk * nk) // 2)
                max_b = 16 if (low_vram_gpu and nk >= 64) else 128
                if ids and (len(ids) >= max_b or (len(ids) + 1) * cells > cell_budget):
                    break
                mk, mp = nk, np_
                ids.append(nxt)
        lo += len(ids)
        sub_p = [packs[i] for i in ids]
        batch = collate_s2v6_bags(
            sub_p,
            device=device,
            dtype=col_dtype,
            pin=is_cuda,
            pad_mult=8 if is_cuda else 1,
        )
        with torch.amp.autocast(device.type, dtype=amp_dt, enabled=use_amp):
            res = model(batch, alpha_bio=eff_alpha)
        sj = res["s_joint"].float().cpu().numpy().astype(np.float64)
        ss = res["s_spec"].float().cpu().numpy().astype(np.float64)
        ab = res["absent_logit"].float().cpu().numpy().astype(np.float64)
        for j, bi in enumerate(ids):
            k_i = int(packs[bi]["cand_x"].shape[0])
            if k_i > 0:
                out_joint[bi] = sj[j, :k_i].copy()
                out_spec[bi] = ss[j, :k_i].copy()
            out_abs[bi] = float(ab[j])
    return out_joint, out_spec, out_abs
