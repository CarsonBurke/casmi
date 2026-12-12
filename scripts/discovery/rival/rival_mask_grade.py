"""Post-seal graph contact census. No witness may condition proposal generation."""

import argparse
import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import fit_routes_target as labels
from scripts.discovery import rel_completion_fit as source
from scripts.discovery import rival_mask as blind
from scripts.discovery.refit_model_data import digest, require

ORDERS = "b6de59cbd91bed53431795c5fdfb1e301f90f280fdebfe4683a0164fc8fa61ea"
TARGET = "e1318749f12aba56675e38067a2a32d94372f51f361aca1f921d6102261511c8"


def locate(sid, pairs):
    i, donor = pairs[:, :2].T
    require(((i >= 0) & (i < len(sid)) & (donor >= 0)).all(), "bad edge")
    rows, cols = np.nonzero(sid[i] == donor[:, None])
    found = np.zeros(sid.shape, bool)
    found[i[rows], cols] = True
    require(len(rows) == int(found.sum()) and len(np.unique(rows)) == len(rows), "repeated edge")
    return found


def opportunities(contact, target, order, depth):
    """Count all views analytically with one pass over k+1 slots."""
    require(0 < depth < order.shape[1] + 1 and contact.shape[1] == order.shape[0], "invalid dimensions")
    intact = contact[:, :depth].sum(1, dtype=np.int16)
    counts = np.broadcast_to(intact[:, None], (len(contact), len(order))).copy()
    counts[:, 1 : depth + 1] += contact[:, depth, None].astype(np.int16) - contact[:, :depth]
    outside = len(order) - 1
    hidden = np.where(target < outside, target.astype(np.int64) + 1, 0)
    synthetic = counts[np.arange(len(contact)), hidden]
    return counts, synthetic


def summarize(y, contact, order, depth):
    counts, recovered = opportunities(contact, y.target, order, depth)
    valid = y.target < blind.WIDTH
    held = ((y.family.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> 60) == 0
    outcomes = {}
    for name, group in dict(all=np.ones(len(held), bool), train=~held, validation=held).items():
        result = {}
        for cell, mask in dict(
            natural=~y.indexed,
            miss=y.indexed & ~valid,
            live=valid,
            first=y.target == 0,
            other=valid & (y.target > 0),
        ).items():
            rows = group & mask
            x = recovered[rows]
            choices = counts[rows, 1:] > 0
            if cell in ("live", "first", "other"):
                choices[np.arange(len(x)), y.target[rows]] = False
            result[cell] = dict(
                n=len(x),
                hit=int((x > 0).sum()),
                none=int((x == 0).sum()),
                multiple=int((x > 1).sum()),
                parents=int(x.sum()),
                families=len(np.unique(y.family[rows & (recovered > 0)])),
                intact=int((counts[rows, 0] > 0).sum()),
                other_views=int(choices.sum()),
            )
        outcomes[name] = result
    return outcomes


def grade(pin, scope):
    x = blind.load(pin)
    folder = source.ROOT / "orders"
    proof = json.loads(checked(folder / "receipt.json", ORDERS).read_bytes())
    require(
        proof["labels"] == TARGET and proof["binding"] == source.binding() and source.RAW == blind.MENU,
        "changed witness authority",
    )
    y = labels.load(TARGET)
    pairs = source.load(proof["contacts"])["pairs"]
    found = locate(x.sid, pairs)
    ii = np.flatnonzero(y.target < x.sid.shape[1])
    require(
        not found[ii, y.target[ii]].any() and not ((~y.indexed) & (y.target < 128)).any(),
        "self-edge or foreign witness",
    )
    with np.load(checked(folder / "ranks.npz", proof["sha"]), allow_pickle=False) as data:
        rank = data["measured"]
    result = {}
    for k in blind.DEPTHS:
        out = summarize(y, found, x.order, k)
        reference = np.bincount(pairs[(rank > 0) & (rank <= k), 0], minlength=len(found))
        _, actual = opportunities(found, y.target, x.order, k)
        require(np.array_equal(actual, reference), "single-deletion proof mismatch")
        result[k] = out
        print(k, out["all"], flush=True)
    blind.io.publish(
        blind.ROOT / "support.json",
        scope,
        plan=pin,
        order=ORDERS,
        target=TARGET,
        producer=digest(__file__),
        support=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    with usage.Scope() as scope:
        grade(parser.parse_args().pin, scope)
