"""Chemical directionality at already registered single boundaries on deployment measurements."""

from __future__ import annotations

import json

import numpy as np
from numba import njit

from casmi import cache, chem, usage
from scripts.discovery import (
    branch_mass_contrast,
    deployment_coordinates,
    deployment_inverse_labels,
    deployment_menu,
    deployment_menu_labels,
    deployment_reach,
    deployment_targets,
    ion_bridge_match,
    ion_two_cut_reuse,
    rel_issue,
    rel_site_inputs,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

K1 = "a45598adbd320d9789877ead6b1652f79c71cfe46cf433ec631f3b239fd4ade0"
C, H, OXYGEN = (chem.ELEMENTS.index(e) + 8 for e in ("C", "H", "O"))
MECHANISMS = ("broad", "branch", "directed", "small_product", "residual_product")


@njit(cache=True, inline="always")
def _count(full, side, direction, k):
    return np.int32(full[k]) - np.int32(side[k]) if direction else np.int32(side[k])


@njit(cache=True, inline="always")
def _neutral(full, side, direction):
    charge = _count(full, side, direction, 6)
    if (charge != 0 if direction else charge != 128) or _count(full, side, direction, 7) != 0:
        return False
    for k in range(8, 24):  # noqa: SIM110 - Numba cannot compile generator expressions.
        if k not in (C, H, OXYGEN) and _count(full, side, direction, k):
            return False
    return True


@njit(cache=True)
def signatures(full, cuts):
    """Identify an exact carbonyl edge and the two successive single boundaries.

    RCO and RCOO have the same carbon and hydrogen counts. The extra O
    must be the common endpoint at the two cuts. The carbonyl oxygen at
    the first cut must be a terminal double-bonded oxygen.
    """
    flag = np.zeros((len(cuts), 2), np.uint8)
    carbonyl = np.zeros(128, np.bool_)
    matches = np.empty(len(cuts), np.int32)
    count = 0
    for edge in cuts:
        if edge[4] == 2:
            for d in range(2):
                if (
                    _count(full, edge, d, 5) == 1
                    and _count(full, edge, d, OXYGEN) == 1
                    and _count(full, edge, d, H) == 0
                ):
                    carbonyl[edge[3 - d]] = True
    if carbonyl.any():
        for j, first in enumerate(cuts):
            if first[4] != 1:
                continue
            for d in range(2):
                if not carbonyl[first[2 + d]]:
                    continue
                c = _count(full, first, d, C)
                h = _count(full, first, d, H)
                if c < 8 or h % 2 != 1 or _count(full, first, d, OXYGEN) != 1 or not _neutral(full, first, d):
                    continue
                at = first[3 - d]
                for k, second in enumerate(cuts):
                    if j == k or second[4] != 1:
                        continue
                    for e in range(2):
                        if second[2 + e] != at:
                            continue
                        if (
                            _count(full, second, e, C) == c
                            and _count(full, second, e, H) == h
                            and _count(full, second, e, OXYGEN) == 2
                            and _neutral(full, second, e)
                        ):
                            flag[j, d] = 1
                            flag[k, e] = 2
                            code = c * 256 + h
                            seen = False
                            for prior in range(count):
                                if matches[prior] == code:
                                    seen = True
                            if not seen:
                                matches[count] = code
                                count += 1
    return flag, matches[:count]


@njit(cache=True)
def peak_bits(flags, charge, direction, code):
    """Choose a direct diagnostic ion or loss, retaining broad matches as controls.

    A protonated-side assignment can also expel the precursor's carrier
    difference alongside the acid or ketene, e.g. NH3 from [M+NH4]+.
    """
    small = flags[direction]
    loss = flags[1 - direction]
    result = 1
    if small or loss:
        result |= 2
        shift = (code & 7) - 4
        if code < 8 and shift == -charge and ((small == 1 and charge > 0) or (small == 2 and charge < 0)):
            result |= 4 | 8
        if (loss == 1 and shift == 1) or (loss == 2 and shift == -1):
            result |= 4 | 16
    return result


@njit(cache=True)
def _collect(ions, flags, hits):
    covered = np.zeros((len(ions), 3), np.uint8)
    for row in hits:
        p = row[0]
        if p >= len(ions) or row[1] >= len(flags) or row[2] > 1 or not 0 < row[3] < 16:
            raise ValueError("single boundary outside the menu")
        charge = np.int32(ions[p, 7])
        if abs(charge) != 1 or ions[p, 0] <= 0:
            raise ValueError("invalid measured ion")
        raw = np.int32(row[4]) + 256 * np.int32(row[5])
        error = (raw if raw < 32768 else raw - 65536) * ion_bridge_match.UNIT
        tolerance = max(0.002, 8e-6 * np.float64(ions[p, 0]))
        rule = peak_bits(flags[row[1]], charge, row[2], row[3])
        for j, center in enumerate((0, -3, 3)):
            if abs(error - center * tolerance) <= tolerance:
                covered[p, j] |= rule
    support = np.zeros((5, 3), np.float64)
    total = 0.0
    for p, peak in enumerate(ions):
        if 0 < peak[0] < peak[2] - 1.6:
            total += peak[3]
            for j in range(3):
                for channel in range(5):
                    if (covered[p, j] >> channel) & 1:
                        support[channel, j] += peak[3]
    if total:
        support /= total
    return support, total


@njit(cache=True)
def _contrast(owners, where, index, peaks, whole, cut_off, cuts, hit_off, hits):
    n = len(owners)
    scores = np.zeros((n, 2, 5, 3), np.float64)
    counts = np.zeros((n, 3), np.int32)
    product = np.zeros(n, np.float64)
    for i, owner in enumerate(owners):
        actual = np.empty(0, np.int32)
        for j in range(2):
            offer = index[owner, where[i, j]]
            slot = owner * index.shape[1] + where[i, j]
            if offer <= 0:
                raise ValueError("unoffered comparison")
            flags, branches = signatures(whole[offer], cuts[cut_off[offer] : cut_off[offer + 1]])
            counts[i, j] = len(branches)
            if j == 0:
                actual = branches
            else:
                for left in actual:
                    for right in branches:
                        counts[i, 2] += int(left == right)
            support, total = _collect(peaks[owner], flags, hits[hit_off[slot] : hit_off[slot + 1]])
            scores[i, j] = support
            product[i] = total
    return scores, counts, product


def load():
    geometry = deployment_coordinates
    root = geometry.ROOT
    doc = json.loads(rel_issue._read(root / "receipt.json", K1, 65536))
    menu_pin = deployment_targets.MENU
    require(
        doc["binding"] == geometry.binding(menu_pin) and root.resolve() == root.absolute(),
        "wrong physical table",
    )
    menu, ions = deployment_menu.load(menu_pin)
    truth = deployment_targets.load()
    labels = deployment_menu_labels.load(deployment_reach.LABELS, menu_pin, proposals=menu)
    deployment_inverse_labels.check_assignment(truth, labels)
    sid, index = rel_site_inputs._partition(menu.sid)
    spec = geometry.layout(len(sid), index.size, doc["stats"])
    require(
        set(doc["files"]) == set(spec)
        and data.sha(sid) == doc["sid"]
        and data.sha(index) == doc["index"]
        and np.array_equal(ions.owners, menu.owners),
        "altered geometry axis",
    )
    arrays = {
        k: ion_two_cut_reuse._column(root / k, doc["files"][k], *spec[k])
        for k in ("whole", "cut_off", "cuts", "hit_off", "hits")
    }
    for value in arrays.values():
        cache.random_access(value)
    selected = np.flatnonzero(labels.reached & menu.valid[:, 1])
    where = np.stack((labels.target[selected], np.int64(labels.target[selected] == 0)), axis=1)
    require(
        np.all(where < menu.sid.shape[1])
        and np.all(where[:, 0] != where[:, 1])
        and np.all(menu.sid[selected[:, None], where] >= 0),
        "noncompeting target",
    )
    chunks = []
    try:
        for i in range(0, len(selected), 4096):
            part = slice(i, i + 4096)
            chunks.append(_contrast(selected[part], where[part], index, ions.values, **arrays))
            cache.release_random()
    finally:
        cache.release_random()
    scores, counts, power = (np.concatenate(c) for c in zip(*chunks, strict=True))
    n, o = (truth.formula[selected, chem.ELEMENTS.index(symbol)] for symbol in ("N", "O"))
    return scores, counts, power, where[:, 0] != 0, n, o


def opportunity(counts):
    a, b, same = counts.T
    require(np.all(same <= np.minimum(a, b)) and np.all(counts >= 0), "inconsistent branches")
    return dict(
        all=np.ones(len(a), bool),
        neither=(a == 0) & (b == 0),
        target_only=(a > 0) & (b == 0),
        other_only=(a == 0) & (b > 0),
        same=(a > 0) & (a == b) & (a == same),
        exchange=(a == b) & (a > same),
        different=(a != b) & (np.minimum(a, b) > 0),
    )


def summarize(scores, which, measured):
    selected = scores[which & measured]
    out = dict(total=int(np.sum(which)), retained=len(selected))
    if not len(selected):
        return out
    contrast = selected[:, 0] - selected[:, 1]
    for j, name in enumerate(MECHANISMS):
        delta = contrast[:, j, 0]
        off = contrast[:, j, 1:].mean(1)
        out[name] = dict(
            target=float(selected[:, 0, j, 0].mean()),
            other=float(selected[:, 1, j, 0].mean()),
            difference=float(delta.mean()),
            offcenter=float(off.mean()),
            corrected=float((delta - off).mean()),
            positive=int(np.sum(delta > 1e-9)),
            tied=int(np.sum(np.abs(delta) <= 1e-9)),
            negative=int(np.sum(delta < -1e-9)),
        )
    return out


def census():
    scores, counts, area, wrong, n, o = load()
    require(
        len(scores) == 63190
        and np.sum((n == 0) & (o >= 4)) == 1702
        and np.min(scores) >= 0
        and np.max(scores) <= 1 + 1e-9
        and np.all(scores[:, :, 0] >= scores[:, :, 1] - 1e-12)
        and np.all(scores[:, :, 1] >= scores[:, :, 2] - 1e-12),
        "changed measurement scope",
    )
    groups = opportunity(counts)
    populations = {"n_bearing": n > 0, "no_n": n == 0, "no_n_o4": (n == 0) & (o >= 4)}
    result = {}
    for name, subset in populations.items():
        result[name] = {
            label: {
                scope: summarize(scores, subset & mask & group, area > 0) for scope, group in groups.items()
            }
            for label, mask in (("wrong", wrong), ("correct", ~wrong))
        }
    return dict(
        binding=dict(
            **deployment_coordinates.source.POLICY,
            menu=deployment_targets.MENU,
            labels=deployment_reach.LABELS,
            assignments=deployment_targets.SHA,
            coordinates=K1,
            code=data.digest(__file__),
        ),
        supply=result,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = census()
    report.update(process=usage.process(), scope=scope.report())
    path = branch_mass_contrast.ROOT / "support.json"
    path.parent.mkdir(exist_ok=True)
    with path.open("x") as out:
        out.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(data.digest(path), report["process"], report["scope"])
