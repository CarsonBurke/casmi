"""Restore the three exact production readers on authorized exposed measurements."""

from types import SimpleNamespace

import numpy as np
import torch

from scripts.discovery import observed_issue, observed_writer_score
from scripts.discovery import retrieval_race_raw as raw
from scripts.discovery.refit_model_data import require

FIT = "229b4f84fb320f28b8dbe5d943b24e7c01b0bdffb6ff66c31fd045e196c4e2ee"
ISSUE = "50f73316e78ae4390c80980528873d5eba5dbf5aa67bf1c97466c81205a53623"
GATES = {
    "history": "b283b037fd46a8219104fe66c5bfe40bd146afdd02d0e52515fabc753bc2f697",
    "prospective": "256d0fdace3c734b1eef310d85ae3696ecad5138ca0f9b4c8ce24e8fb9ff5c9e",
}


class Mean:
    """Use members for exact prices. The compact keys agree up to FP32 reduction order."""

    def __init__(self, members):
        self.members = tuple(members)
        require(len(self.members) == 3, "three readers required")
        self.query = raw.compact_query([m.query for m in members])

    @torch.inference_mode()
    def embed(self, packed):
        return raw.compact_candidate([m.embed(packed) for m in self.members])

    @torch.inference_mode()
    def __call__(self, bits, owner, index):
        values = self.members[0](bits, owner, index)
        for model in self.members[1:]:
            values += model(bits, owner, index)
        values /= len(self.members)
        return values


@torch.inference_mode()
def structure(role):
    roles = raw.ROLES if role == "diagnostic" or role == raw.ROLES else (role,)
    require(roles == raw.ROLES or (len(roles) == 1 and roles[0] in raw.ROLES), "exposed roles only")
    torch.set_float32_matmul_precision("highest")
    models = {
        "free": raw.train.free.load(raw.train.FREE),
        **{arm: raw.train.load(arm, FIT) for arm in raw.train.ARMS},
    }
    runtime = SimpleNamespace(encode=observed_issue.encode, unpack=observed_issue.refit.unpack)
    queries = {arm: [] for arm in raw.ARMS}
    for r in roles:
        bank, layout, states, _ = raw.load_full(r, FIT, ISSUE, "query")
        for arm, model in models.items():
            original = torch.tensor(states[arm], device="cuda")
            result = observed_writer_score.Structure.encode(runtime, model, bank.search, admitted=original)
            visible = torch.as_tensor(np.diff(layout.offsets) > 0, device="cuda")
            require(torch.equal(original[visible], result.query[visible]), "altered active state")
            queries[arm].append(result.query)
        del bank, layout, states
    return Mean(
        [observed_writer_score.Structure(models[k], torch.cat(queries[k]), runtime.unpack) for k in raw.ARMS]
    )
