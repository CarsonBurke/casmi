"""Restore the monotone reference response on both physical menus, without outcome access."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    analog_memory_full,
    analog_memory_full_release,
    analog_memory_raw,
    analog_memory_raw_release,
    event_fit,
    observed_cleavage_issue,
    observed_early_release,
    observed_issue_release,
    observed_physical_early,
    observed_physical_extend,
    panel_ancestry,
)
from scripts.discovery import observed_context as core
from scripts.discovery import observed_context_physical as physical
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_context_20261212")
FIT = "65644f27fd499dc862489411233cd9c9cfb95cb963ec3abb30c01df1cc8abaca"
PHYSICAL = "9ad6fdffd6d21010ed034d0072e760db41b4b32a9bd7f15ffc0d9211db75ac62"
EARLY = "2bae8fd39b8cb7944d84eabfa29218b6195ba9908c82a6f2301e0eaf8b28d649"
LATE = observed_physical_extend.LATE
BASES = ("transfer", "joint", "full")
OUTPUT = ("paired", *core.OUTPUT)


def binding():
    return dict(
        schema="observed.context.prices.v1",
        fit=FIT,
        physical=PHYSICAL,
        control=LATE,
        early=EARLY,
        menus=physical.EARLY,
        raw=analog_memory_raw_release.PINS,
        full=analog_memory_full_release.PINS,
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                core,
                physical,
                analog_memory_raw,
                analog_memory_full,
                observed_physical_early,
                observed_cleavage_issue,
                observed_early_release,
            )
        },
        issuer=data.digest(__file__),
        rows=list(OUTPUT),
        bases=list(BASES),
        allow_promotion=False,
    )


def models(train, fit):
    """Load the verified fit on CPU for the pointwise conservation terms."""
    doc = event_fit.verify(train, fit)
    path = Path(doc["parent"]["artifact"])
    identity = panel_ancestry._identity(path)
    states = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    require(tuple(states) == train.ARMS, "wrong context models")
    nets = {}
    for name, state in states.items():
        net = train.make(name)
        net.load_state_dict(state)
        nets[name] = net.eval()
    require(panel_ancestry._identity(path) == identity, "changed context state")
    return nets


def project(nets, channel, path, role, policy, menu, report):
    live = menu.sid >= 0
    physical.validate(path, live)
    support = channel.values
    require(
        channel.role == role
        and data.sha(channel.owners) == report["owners"]
        and data.sha(menu.sid) == report["sid"][policy]
        and channel.menu == (physical.EARLY if policy == "full" else observed_issue_release.PINS[role][2])
        and tuple(channel.names) == tuple(analog_memory_raw.NAMES)
        and support.shape == (*live.shape, core.TRAIN.model.CHANNELS)
        and support.dtype == np.float32
        and np.isfinite(support).all()
        and support.min() >= 0
        and not support[~live].any(),
        "changed raw donor channel or slot order",
    )
    value = core.add(nets, torch.from_numpy(path.copy()), torch.from_numpy(support.copy())).numpy()
    physical.validate(value, live)
    delta = value[core.OUTPUT.index("context")] - value[core.OUTPUT.index("erased_donor")]
    require((delta >= 0).all(), "negative conservation contribution")
    return value, dict(
        supported=int((delta > 0).sum()),
        positive=float(delta.max()),
        owners=data.sha(channel.owners),
        source=channel.sha256,
    )


def controls(role, old, new, late, full):
    require(
        np.array_equal(old.groups, late.groups)
        and np.array_equal(new.scores, full["base"])
        and np.array_equal(full["old"], late.base[1] + late.effects[2, 1])
        and np.array_equal(full["paired"], full["base"] + full["effects"][1]),
        f"changed {role} physical anchors",
    )
    return dict(transfer=late.base[0], joint=late.base[1], full=new.scores), dict(
        transfer=late.base[0] + late.effects[2, 1], joint=full["old"], full=full["paired"]
    )


def decisions(base, control, increments):
    """Use the same physical increment on both original offsets, with no mass adjustment."""
    result = {}
    for name in BASES:
        z = base[name]
        correction = increments["full" if name == "full" else "evidence"]
        require(
            z.dtype == np.float64 and z.shape == correction.shape[1:] and np.isfinite(z).all(),
            "invalid held offsets",
        )
        prices = np.concatenate((control[name][None], z[None] + correction))
        require(np.isfinite(prices).all(), "nonfinite raw logit")
        result[name] = prices
    return result


def publish(scope):
    target = ROOT / "prices"
    require(not target.exists() and not target.is_symlink(), "published raw prices exist")
    proof = binding()
    paths, doc = physical.load(core, FIT, ROOT / "physical", PHYSICAL)
    nets = models(core.TRAIN, FIT)
    menus, order = observed_early_release.load(physical.EARLY)
    late, sources = observed_cleavage_issue.load(LATE)
    full, _ = observed_physical_early.load(EARLY)
    reports = {}
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "prices"
        stage.mkdir()
        for role in physical.ROLES:
            report = doc["reports"][role]
            require(
                report["owners"] == order["reports"][role]["owners"] == sources["reports"][role]["owners"],
                "crossed signed raw owner order",
            )
            old, new = menus[role]["late"], menus[role]["full"]
            base, paired = controls(role, old, new, late[role], full[role])
            corrections = {}
            info = {}
            for policy, menu, provider in (
                ("evidence", old, analog_memory_raw),
                ("full", new, analog_memory_full),
            ):
                corrections[policy], info[policy] = project(
                    nets, provider.load(role), paths[role][policy], role, policy, menu, report
                )
            shared = observed_physical_extend.alignment(old, new)
            i, j = np.nonzero(shared >= 0)
            require(
                np.array_equal(corrections["evidence"][:, i, shared[i, j]], corrections["full"][:, i, j]),
                "shared donor or physical values changed",
            )
            result = decisions(base, paired, corrections)
            path = stage / f"{role}.npz"
            np.savez(path, **result)
            reports[role] = dict(
                owners=report["owners"],
                sid=report["sid"],
                shape=list(result["full"].shape),
                info=info,
                shared=len(i),
                sha256=data.digest(path),
                bytes=path.stat().st_size,
            )
            print(role, reports[role], flush=True)
        require(binding() == proof, "context issue changed")
        receipt = dict(binding=proof, reports=reports, scope=scope.report(), usage=usage.process())
        (stage / "receipt.json").write_text(json.dumps(receipt, allow_nan=False, indent=2))
        stage.rename(target)
    print("issued", data.digest(target / "receipt.json"), receipt["usage"], receipt["scope"])


def load(pin):
    root = ROOT / "prices"
    require(
        root.resolve() == root.absolute()
        and not root.is_symlink()
        and data.digest(root / "receipt.json") == pin,
        "wrong context receipt",
    )
    doc = json.loads((root / "receipt.json").read_bytes())
    require(doc["binding"] == binding() and tuple(doc["reports"]) == physical.ROLES, "wrong trial or roles")
    result = {}
    for role, r in doc["reports"].items():
        path = root / f"{role}.npz"
        require(
            not path.is_symlink() and path.stat().st_size == r["bytes"] and data.digest(path) == r["sha256"],
            "wrong context payload",
        )
        result[role] = {}
        with np.load(path, allow_pickle=False) as f:
            require(tuple(f.files) == BASES, "missing raw offsets")
            for k in BASES:
                array = f[k]
                require(
                    list(array.shape) == r["shape"]
                    and array.shape[0] == len(OUTPUT)
                    and array.dtype == np.float64
                    and np.isfinite(array).all(),
                    "wrong raw price shape",
                )
                array.flags.writeable = False
                result[role][k] = dict(zip(OUTPUT, array, strict=True))
    return result, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
