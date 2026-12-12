"""Independent FIT-only donor and recipient audit for blind structural assembly."""

import numpy as np
from numba import njit

from casmi import usage
from casmi.eval.transfer import checked
from casmi.structure.pickled import ELEMENT_OF
from scripts.discovery import fit_routes_target, fit_structure_issue
from scripts.discovery import fit_structure_issue_release as pins
from scripts.discovery import rel_completion_branch_partition as projection
from scripts.discovery import valence_assembly as va
from scripts.discovery import valence_assembly_bank as bank
from scripts.discovery.refit_model_data import require

BANK = "21b70ec19cfe0f1fc4dc18e5db519d15a0aa35f2564d5ceb6c6afac90efcf503"
FOLDS = "e1318749f12aba56675e38067a2a32d94372f51f361aca1f921d6102261511c8"
ROOT = va.ROOT / "grade"


def frequencies(archive):
    """Distinct owner support from the union of open cells and both terminal orientations."""
    n, size = len(archive["route"]), len(archive["off"]) - 1
    incidence = []
    for field, width in (("block", 1), ("terminal", 2)):
        ptr = archive[field + "_off"]
        keys = archive[field][:, :width].ravel()
        require(
            ptr.shape == (n + 1,)
            and ptr[0] == 0
            and ptr[-1] * width == len(keys)
            and (np.diff(ptr) >= 0).all()
            and ((keys >= 0) & (keys < size)).all(),
            "invalid incidence posting",
        )
        owner = np.repeat(np.arange(n), np.diff(ptr) * width)
        incidence.append(owner * size + keys)
    distinct = np.unique(np.concatenate(incidence))
    donor = archive["route"][distinct // size].astype(np.int64)
    require(np.isin(donor, [0, 1]).all(), "invalid producer")
    return np.bincount((1 - donor) * size + distinct % size, minlength=2 * size).reshape(2, size)


@njit(cache=True)
def inventories(data, off, ids, counts, arity):
    for k, i in enumerate(ids):
        size = data[off[i]]
        if size < 1 or off[i] + size >= off[i + 1]:
            raise ValueError("invalid open atom extent")
        vec = np.zeros(17, np.int64)
        slots = 0
        for a in range(off[i] + 1, off[i] + 1 + size):
            label = data[a]
            z = label % 256
            if label < 0 or z >= len(ELEMENT_OF) or ELEMENT_OF[z] < 0 or ELEMENT_OF[z] == 1:
                raise ValueError("foreign element")
            vec[ELEMENT_OF[z]] += 1
            vec[16] += label // 256 % 32 - 16
            vec[1] += label // 8192 % 32
            slots += label // 1048576
        if slots != arity[k] or (vec != counts[k]).any():
            raise ValueError("changed branch charge, formula or ports")


def donors(archive, market):
    ids, freq = market["keys"], frequencies(archive)
    require(
        np.array_equal(np.sort(ids), np.flatnonzero(freq.sum(0)))
        and np.array_equal(freq[:, ids], market["counts"]),
        "ineligible donor or wrong owner frequency",
    )
    previous = b""
    for key in ids:
        raw = va.key(archive, key).tobytes()
        require(previous < raw, "donor keys not distinct or sorted by content")
        previous = raw
    inventories(archive["data"], archive["off"], ids, market["inventory"], market["arity"])
    return dict(
        vocabulary=len(ids),
        donor_occurrences=freq.sum(1).tolist(),
        terms_per_recipient_half=(freq > 0).sum(1).tolist(),
        shared_terms=int((freq.min(0) > 0).sum()),
        unique_terms=((freq > 0) & (freq[::-1] == 0)).sum(1).tolist(),
    )


def families(route, family, folds):
    require(
        family.shape == folds.shape == route.shape
        and np.isin(folds, [1, 2, 3, 4]).all()
        and np.array_equal(route, folds >= 3),
        "recipient producer disagreement",
    )
    order = np.argsort(family)
    adjacent = family[order[1:]] == family[order[:-1]]
    require((folds[order[1:]][adjacent] == folds[order[:-1]][adjacent]).all(), "family exposure")
    return len(family) - int(adjacent.sum())


def recipients():
    pilot = projection.pilot
    profile = projection.inputs.read("profile", pilot.PROFILE)
    path = projection.inputs.ROOT / "profile" / "axes.npz"
    with np.load(checked(path, profile["axes"]), allow_pickle=False) as f:
        who = f["who"]
    doc = pilot.read("profile", projection.PREVIOUS)
    q = checked(pilot.ROOT / "profile" / "queries", doc["queries"])
    require(
        who.shape == (3329,)
        and np.issubdtype(who.dtype, np.integer)
        and ((who >= 0) & (who < va.N)).all()
        and len(np.unique(who)) == len(who)
        and q.stat().st_size == len(who) * 10240 * 4
        and pilot.structure.OOF == pins.OOF,
        "changed recipient projection",
    )
    return who, doc["queries"]


def population(archive):
    folds = fit_routes_target.load(FOLDS)
    count = families(archive["route"], folds.family, folds.folds)
    menu = fit_structure_issue.load_fit()
    catalog = menu.bits.bank
    require(
        menu.role == "fit"
        and menu.sha256 == pins.FIT
        and va.io.sha(archive["route"]) == fit_structure_issue.ROUTES
        and np.array_equal(archive["index"], np.arange(va.N))
        and np.array_equal(archive["owners"], menu.owners)
        and np.array_equal(archive["formula"], catalog.formula[catalog.group]),
        "changed candidate or owner ledger",
    )
    return menu, count


def binding():
    return dict(
        auditor=va.io.digest(__file__),
        role="fit",
        allow_promotion=False,
        allow_evaluation=False,
        donors=BANK,
        archive=bank.ARCHIVE,
        folds=FOLDS,
        menu=pins.FIT,
        teacher=pins.OOF,
        projection=projection.PREVIOUS,
        axes=projection.pilot.PROFILE,
    )


def audit():
    archive = va.load(bank.ARCHIVE)
    menu, count = population(archive)
    who, q = recipients()
    result = donors(archive, bank.load(BANK))
    return dict(
        binding=binding(),
        families=count,
        recipients=len(who),
        queries=q,
        route=np.bincount(archive["route"][who]).tolist(),
        owners=va.io.sha(menu.owners[who]),
        **result,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        proof = audit()
    proof.update(scope=scope.report(), usage=usage.process())
    print({k: v for k, v in proof.items() if k != "binding"})
    va.io.stamp(ROOT / "donors.json", proof)
