"""Authenticated initialization of only the shared AtomIon graph trunk."""

from hashlib import sha256
from io import BytesIO

import torch

from scripts.discovery import masked_partners_fit as train
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt


def weights(pin):
    """Read the predeclared minimum held switch-NLL checkpoint as immutable bytes."""
    root = train.ROOT
    receipt = read_receipt(root / "fit.json", pin)
    require(
        root.resolve() == root.absolute()
        and receipt["binding"] == train.binding()
        and receipt["drawings"] == 5675661
        and len(receipt["passes"]) == train.EPOCHS,
        "different pretraining release",
    )
    losses = [p["val"]["all"][3] for p in receipt["passes"]]
    require(receipt["selected"] == 1 + losses.index(min(losses)), "different checkpoint selection")
    path = root / "trunk.pt"
    require(not path.is_symlink() and path.is_file() and not path.stat().st_mode & 0o222, "unsafe weights")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == receipt["weights"], "changed pretrained graph state")
    return torch.load(BytesIO(raw), map_location="cpu", weights_only=True)


def install(net, state):
    """Preserve all parameter objects, optimizer references and existing spectrum heads."""
    target = net.state_dict()
    keys = {k for k in target if k.partition(".")[0] in train.model.TRUNK}
    require(
        set(state) == keys
        and bool(keys)
        and all(
            state[k].shape == target[k].shape
            and state[k].dtype == target[k].dtype
            and bool(torch.isfinite(state[k]).all())
            for k in keys
        ),
        "incomplete or incompatible graph trunk",
    )
    missing, unexpected = net.load_state_dict(state, strict=False, assign=False)
    require(not unexpected and set(missing) == set(target) - keys, "unexpected transfer")
    return net


def apply(net, pin):
    """Initialize once before supervised optimization. No auxiliary heads are installed."""
    return install(net, weights(pin))
