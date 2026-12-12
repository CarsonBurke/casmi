"""Aggregate opportunities for conditional isomer assignment, production-training inputs only."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from casmi import chem, usage
from scripts.discovery import (
    deployment_inputs,
    deployment_inverse_labels,
    deployment_menu,
    deployment_menu_input,
    deployment_menu_labels,
    deployment_menu_projection,
    deployment_menu_score,
    deployment_reach,
    deployment_targets,
    rel_issue,
)
from scripts.discovery import measurement_assignment as exchange
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_measurement_assignment_20261212")


def settings(truth):
    root = deployment_inputs.ROOT
    doc = json.loads(deployment_inputs.read(root / "receipt.json", truth.measurements))
    require(
        doc["policy"] == deployment_inputs.ROLE
        and doc["schema"] == deployment_inputs.SCHEMA
        and doc["elements"] == list(chem.ELEMENTS)
        and hashlib.sha256("\n".join(doc["adducts"]).encode()).hexdigest()
        == deployment_inputs.panel_spectra.ADDUCTS_SHA
        and doc["files"]["formula"] == data.sha(truth.formula)
        and doc["files"]["owner_offsets"] == data.sha(truth.owner_offsets),
        "wrong raw context release",
    )
    geometry = deployment_inputs.geometry(*doc["geometry"])

    def read(key):
        dtype, shape = geometry[key]
        size = np.dtype(dtype).itemsize * int(np.prod(shape))
        return np.frombuffer(deployment_inputs.read(root / key, doc["files"][key], size), dtype).reshape(
            shape
        )

    return read("adduct_id"), read("ce")


@dataclass(frozen=True)
class Cells:
    offsets: np.ndarray
    identity: np.ndarray
    positions: np.ndarray
    starts: np.ndarray
    prices: np.ndarray
    winners: np.ndarray
    active: np.ndarray
    retained: np.ndarray
    rich: np.ndarray
    free: np.ndarray

    def score(self, row, col):
        # Callers price only exact neutral-composition peers. The offset is local,
        # including removal of any duplicate physical representatives.
        k = self.positions[col]
        require(np.all((k >= 0) & (self.starts[row] == self.starts[col])), "foreign or unavailable peer")
        return self.prices[self.offsets[row] + k].astype(np.float64)


def physical():
    """Reconcile the signed issued depth as in deployment_reach without recosting full ranks."""
    pin = deployment_targets.MENU
    doc = json.loads(rel_issue._read(deployment_menu.ROOT / "receipt.json", pin, 65536))
    binding = doc["binding"]
    x = deployment_menu_projection.load(binding["observations"])
    menu = deployment_menu.open_ordered(pin, x)
    bank, layout, values = deployment_menu_score.tape(x, binding["tape"])
    labels = deployment_menu_labels.load(deployment_reach.LABELS, pin, proposals=menu)
    truth = deployment_targets.load()
    observation = json.loads(
        rel_issue._read(deployment_menu_projection.ROOT / "receipt.json", binding["observations"], 65536)
    )
    require(
        truth.menu == pin
        and observation["binding"]["measured"] == truth.measurements
        and np.array_equal(truth.owners, labels.owners)
        and truth.sha256
        == json.loads(
            rel_issue._read(deployment_menu_labels.ROOT / "receipt.json", deployment_reach.LABELS, 65536)
        )["binding"]["truth"]
        and np.array_equal(labels.indexed, truth.sid >= 0)
        and np.max(np.diff(truth.alias_offsets)) == 1,
        "changed training inputs",
    )
    sid = truth.sid.copy()
    for canonical, other in deployment_menu_input.branch.ALIASES:
        sid[sid == other] = canonical
    starts = np.zeros(len(sid), np.int64)
    starts[layout.roster] = layout.starts
    width = np.diff(layout.offsets)
    local = np.full(len(sid), -1, np.int64)
    ix = np.flatnonzero(labels.indexed)
    position = np.searchsorted(bank.sid, sid[ix])
    local[ix] = position - starts[ix]
    require(
        np.all((local[ix] >= 0) & (local[ix] < width[ix]))
        and np.array_equal(bank.sid[position], sid[ix])
        and len(np.unique(sid[ix])) == len(ix)
        and np.array_equal(np.minimum(width, 128), menu.valid.sum(1)),
        "physical label outside native layout",
    )
    kept = np.flatnonzero(labels.reached)
    require(
        np.array_equal(menu.sid[kept, labels.target[kept]], sid[kept])
        and np.array_equal(
            values[layout.offsets[kept] + local[kept]], menu.scores[kept, labels.target[kept]]
        ),
        "published order contradicts full scores",
    )
    n, o = (truth.formula[:, chem.ELEMENTS.index(s)] for s in ("N", "O"))
    cells = Cells(
        layout.offsets[:-1],
        sid,
        local,
        starts,
        values,
        menu.sid[:, 0].copy(),
        labels.reached & (width > 1),
        labels.reached,
        (n == 0) & (o >= 4),
        n == 0,
    )
    return (
        truth,
        cells,
        dict(
            **deployment_menu_input.POLICY,
            measurements=truth.measurements,
            observations=binding["observations"],
            menu=pin,
            targets=truth.sha256,
            labels=labels.sha256,
            tape=binding["tape"],
            census=data.digest(__file__),
            objective=data.digest(exchange.__file__),
        ),
    )


def peers(a, b, component):
    """One or at least two distinct external component contacts for each owner."""
    require(np.all(component[a] != component[b]), "non-independent peer")
    largest = np.full(len(component), -1, np.int64)
    smallest = np.full(len(component), int(component.max()) + 1, np.int64)
    for i, j in ((a, b), (b, a)):
        np.minimum.at(smallest, i, component[j])
        np.maximum.at(largest, i, component[j])
    return largest >= 0, largest > smallest


def chemistry(a, b, packed):
    """Apply the .65 threshold exactly in integer arithmetic. Unknown fingerprints cannot qualify."""
    counts = np.bitwise_count(packed).sum(1, dtype=np.int32)
    close = np.empty(len(a), bool)
    for i in range(0, len(a), 8192):
        part = slice(i, i + 8192)
        x, y = a[part], b[part]
        common = np.bitwise_count(packed[x] & packed[y]).sum(1, dtype=np.int32)
        union = counts[x] + counts[y] - common
        close[part] = (common > 0) & (20 * common >= 13 * union)
    return close


def gates(a, b, context, close):
    return {
        "composition": np.ones(len(a), bool),
        "carrier": context.carrier,
        "energy": context.energy,
        "complete": (context.bundle[a] >= 0) & (context.bundle[a] == context.bundle[b]),
        "close": close,
        "close_energy": close & context.energy,
    }


def populations(cells):
    return {"n_bearing": ~cells.free, "no_n": cells.free, "no_n_o4": cells.rich}


def capacity(a, b, component, cells, masks):
    output = {}
    indexed = cells.identity >= 0
    wrong = indexed & (cells.winners != cells.identity)
    for name, allow in masks.items():
        x, y = a[allow], b[allow]
        one, multi = peers(x, y, component)
        measured = np.zeros_like(indexed)
        for i, j in ((x, y), (y, x)):
            measured[i[wrong[i] & indexed[j] & (cells.winners[i] == cells.identity[j])]] = True
        report = {}
        for title, eligible in populations(cells).items():
            strata = dict(
                all=eligible,
                inactive=eligible & ~cells.active,
                missing=eligible & ~indexed,
                pruned=eligible & indexed & ~cells.retained,
                singleton=eligible & cells.retained & ~cells.active,
                first_wrong=eligible & wrong,
            )
            report[title] = dict(
                pairs=int(eligible[x].sum()),
                winner_is_peer=int(measured[eligible].sum()),
                **{k: [int(z.sum()), int(one[z].sum()), int(multi[z].sum())] for k, z in strata.items()},
            )
        output[name] = report
    return output


@dataclass(frozen=True)
class Pair:
    directional: np.ndarray
    simultaneous: np.ndarray
    assignment: np.ndarray
    conditional_only: np.ndarray
    individual: np.ndarray
    conditional: np.ndarray
    distinct: np.ndarray


def paired(ma, mb):
    """Positive endpoint margins support the true pairing. Equal scores receive half credit."""
    margin = ma + mb
    wins = (1 + np.sign(ma)) / 2
    other = (1 + np.sign(mb)) / 2
    joint = wins * other
    success = (1 + np.sign(margin)) / 2
    individual = (np.logaddexp(0, -ma) + np.logaddexp(0, -mb)) / 2
    conditional = np.logaddexp(0, -margin) / 2
    return Pair(
        (wins + other) / 2, joint, success, success - joint, individual, conditional, individual - conditional
    )


def margins(a, b, cells, masks):
    present = (cells.identity[a] >= 0) & (cells.identity[b] >= 0)
    x, y = a[present], b[present]
    ma = cells.score(x, x) - cells.score(x, y)
    mb = cells.score(y, y) - cells.score(y, x)
    require(np.isfinite(ma).all() and np.isfinite(mb).all(), "missing reciprocal score")
    indicators = {k: mask[present] for k, mask in masks.items()}
    winner = (cells.winners[x] == cells.identity[y]) | (cells.winners[y] == cells.identity[x])
    ambiguous = np.abs(ma + mb) <= 2
    indicators.update(
        ambiguous=ambiguous,
        ambiguous_complete=ambiguous & indicators["complete"],
        first=winner,
        first_energy=winner & indicators["energy"],
        first_complete=winner & indicators["complete"],
        first_close=winner & indicators["close"],
    )
    metrics = vars(paired(ma, mb))
    output = {}
    for gate, keep in indicators.items():
        table = {}
        for name, sample in populations(cells).items():
            take = keep & sample[x]
            if take.any():
                table[name] = dict(
                    pairs=int(take.sum()),
                    owners=int(len(np.unique(np.r_[x[take], y[take]]))),
                    **{k: float(m[take].mean()) for k, m in metrics.items()},
                )
        output[gate] = table
    return output


def cycles(formula, contact, bundle, cells):
    """Retain whole compatible groups only. No score-based selection inside a cycle."""
    eligible = np.flatnonzero(bundle >= 0)
    keys = np.column_stack((formula[eligible], bundle[eligible]))
    group = np.unique(keys, axis=0, return_inverse=True)[1].ravel()
    answer = {}
    for ix in exchange.partitions(group):
        rows = eligible[ix]
        n = rows.shape[1]
        if n < 3:
            continue
        disjoint = np.all(np.diff(np.sort(contact[rows], axis=1), axis=1) > 0, axis=1)
        indexed = (cells.identity[rows] >= 0).all(1)
        for name, sample in populations(cells).items():
            use = sample[rows[:, 0]]
            if not use.any():
                continue
            cell = answer.setdefault(name, dict(groups=0, repeated=0, absent=0, large=0, compared=0, by_n={}))
            cell["groups"] += int(use.sum())
            cell["repeated"] += int((use & ~disjoint).sum())
            cell["absent"] += int((use & disjoint & ~indexed).sum())
            chosen = rows[use & disjoint & indexed]
            if n > 8:
                cell["large"] += int(len(chosen))
                continue
            if len(chosen):
                cell["compared"] += int(len(chosen))
                z = torch.from_numpy(cells.score(chosen[:, :, None], chosen[:, None, :]))
                out = exchange.loss(z)
                left, right = np.triu_indices(n, 1)
                pair = paired(
                    (z[:, left, left] - z[:, left, right]).numpy(),
                    (z[:, right, right] - z[:, right, left]).numpy(),
                )
                cell["by_n"][int(n)] = dict(
                    groups=int(len(chosen)),
                    individual=float(out.individual.mean()),
                    conditional=float(out.assignment.mean()),
                    distinct=float(out.distinct.mean()),
                    pair_individual=float(pair.individual.mean()),
                    pair_conditional=float(pair.conditional.mean()),
                    pair_distinct=float(pair.distinct.mean()),
                )
    return answer


def census():
    truth, cells, binding = physical()
    code = "015b6bfad620997460f2600c5a778eadcaa69859c64576c79b7fcdaec19b9812"
    packed = deployment_inverse_labels.load(code, truth.owners)[:, :256].copy().view(np.uint64)
    binding["fingerprints"] = code
    a, b = exchange.pairs(truth.formula, truth.component)
    context = exchange.contexts(a, b, truth.owner_offsets, truth.lib_id, truth.domain_id, *settings(truth))
    masks = gates(a, b, context, chemistry(a, b, packed))
    require(
        not np.any(masks["complete"] & ~masks["energy"]) and not np.any(masks["energy"] & ~masks["carrier"]),
        "acquisition compatibility is not nested",
    )
    return dict(
        binding=binding,
        capacity=capacity(a, b, truth.component, cells, masks),
        pairs=margins(a, b, cells, masks),
        cycles=cycles(truth.formula, truth.component, context.bundle, cells),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = census()
    report.update(process=usage.process(), scope=scope.report())
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "capacity.json").open("x") as out:
        out.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(data.digest(ROOT / "capacity.json"), report["process"], report["scope"])
