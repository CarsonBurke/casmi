"""Physical event corrections on the exact evidence menu. No scoring labels."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from scripts.discovery import observed_transfer

VARIANTS = ("declared", "carrier", "isotope")
READERS = ("single", "paired", "rewired")
BASES = ("transfer", "joint")
MODES = ("cross", "preserve")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(slots=True)
class PhysicalTable:
    store: object
    peaks: object

    def batch(self, ids, capacity):
        from scripts.discovery import cleavage_fit

        return cleavage_fit.Table.batch(self, ids, capacity)


def adapter(bridge, *, sites=None):
    """Use the original signed batch assembly without its unrelated training priors."""
    from casmi.inverse import cleavage_pack
    from scripts.discovery import rel_reader_data

    require(
        bridge.values.shape == (len(bridge.index), 96, 16)
        and bridge.values.dtype == np.float32
        and np.isfinite(bridge.values).all()
        and (bridge.values[bridge.index.any(axis=1), 0, 9] >= 1).all(),
        "changed acquisition exposure",
    )
    return PhysicalTable(
        store=cleavage_pack.Store(bridge, bridge.sites if sites is None else sites, "cuda"),
        peaks=rel_reader_data.upload(bridge.values),
    )


def restore(raw, bridge, effects):
    """Undo a virtual owner axis before any posterior adjustment or grouping."""
    require(
        effects.dtype == np.float32
        and effects.shape == (len(READERS), *bridge.index.shape)
        and np.isfinite(effects).all()
        and not effects[:, bridge.index == 0].any(),
        "bad physical increment",
    )
    if bridge is raw:
        return effects
    require(
        bridge.source is raw
        and bridge.position.shape == bridge.index.shape
        and np.array_equal(bridge.index != 0, bridge.position >= 0),
        "unrelated virtual profile",
    )
    live = bridge.position >= 0
    pos = bridge.position[live]
    require(
        np.all((pos >= 0) & (pos < raw.index.size))
        and np.array_equal(bridge.index[live], raw.index.ravel()[pos])
        and np.array_equal(
            np.broadcast_to(bridge.owner[:, None], live.shape)[live], pos // raw.index.shape[1]
        ),
        "changed physical or owner projection",
    )
    return bridge.restore(effects)


def increments(nets, raw, bridge):
    from scripts.discovery import cleavage_issue

    result = cleavage_issue.increments(nets, adapter(bridge)).cpu().numpy()
    return restore(raw, bridge, result)


def bases(raw, signed):
    """Anchor the correction to original FP64 evidence plus its signed residual."""
    live = raw.index != 0
    require(raw.scores.dtype == np.float64 and np.array_equal(raw.groups >= 0, live), "changed menu support")
    expected = raw.scores[None] + signed.delta
    require(
        signed.arms == observed_transfer.ARMS and np.array_equal(expected, signed.cross),
        "changed base logits",
    )
    out = np.stack([signed.cross[signed.arms.index(k)] for k in BASES])
    require(np.isfinite(out).all() and not out[:, ~live].any(), "invalid base energies")
    return out


def applied(base, groups, correction):
    """Transport over retained formulas, using the pre-cleavage log mass as the reference."""
    require(
        base.shape == groups.shape
        and base.dtype == np.float64
        and groups.dtype.kind == "i"
        and np.isfinite(base).all()
        and not base[groups < 0].any(),
        "invalid retained inventory",
    )
    # Here the pre-cleavage joint energy is already a measure over this menu.
    # No additional formula offset remains. Only the group labels define partitions.
    menu = SimpleNamespace(groups=groups, sid=groups, native=base, scores=base)
    return observed_transfer.transport(menu, correction, arms=READERS)


@dataclass(frozen=True, slots=True, eq=False)
class Result:
    groups: np.ndarray
    base: np.ndarray
    effects: np.ndarray

    def prices(self):
        require(
            self.base.shape == (len(BASES), *self.groups.shape)
            and self.effects.shape == (len(VARIANTS), len(READERS), *self.groups.shape),
            "changed score dimensions",
        )
        for i, b in enumerate(BASES):
            yield b, self.base[i]
            for j, v in enumerate(VARIANTS):
                z = applied(self.base[i], self.groups, self.effects[j])
                for mode in MODES:
                    for k, r in enumerate(READERS):
                        yield f"{b}.{v}.{r}.{mode}", getattr(z, mode)[k]
