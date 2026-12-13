"""The Structure model (`casmi.models.inverse.isomer.Isomer`, catalogue policy) behind the bag model's interface:

    stage1 = 24 * cos(query(unit), structure(bits)) + 40 * cos(bit evidence, bits)

over a unit's sparse spectrum features (`sparse`) and a candidate's 9,216 bits, with the bit log-odds relative to the
fit molecules' bit frequencies (`prior`).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from casmi.models.inverse.isomer import Isomer

from .model import BagModel, unpack_bits


@dataclass
class StructureConfig:
    kind: str = "structure"
    d_embed: int = 256
    multi: bool = True
    bits: bool = True
    formula: bool = False
    use_ret: bool = True

    def record(self) -> dict:
        return asdict(self)


class StructureModel(nn.Module):
    cross = None
    stage1 = BagModel.stage1
    stage1_bits_and_jcov = BagModel.stage1_bits_and_jcov
    mass_term = BagModel.mass_term

    def __init__(self, cfg: StructureConfig):
        super().__init__()
        self.cfg = cfg
        self.net = Isomer("catalogue")
        self.register_buffer("log_scale", torch.tensor(math.log(24.0)))
        self.register_buffer("log_bit_scale", torch.tensor(math.log(40.0)))

    def scale(self) -> torch.Tensor:
        return self.log_scale.exp()

    def bit_scale(self) -> torch.Tensor:
        return self.log_bit_scale.exp()

    def units(self, v: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], None]:
        net = self.net
        signal = net.project(v["sp_idx"].long(), F.dropout(v["sp_val"], 0.12, self.training), kernel="bag")
        hidden = net.encoder(signal)
        evidence = net.log_odds(hidden).float()
        return {"emb": F.normalize(net.query(hidden).float(), dim=-1), "bits": evidence + net.prior,
                "bit_query": evidence}, None

    def molecules(self, v: dict[str, torch.Tensor]) -> tuple[torch.Tensor, None, torch.Tensor]:
        bits = unpack_bits(v["words"]).to(self.net.mass.dtype)
        return F.normalize(self.net.structure(bits).float(), dim=-1), None, v["mol_valid"]
