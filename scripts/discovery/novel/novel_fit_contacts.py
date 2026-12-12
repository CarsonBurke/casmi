"""FIT-only labels. Verify candidate parent and child by exact native graph round trips."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.e2s import isomers
from casmi.eval.transfer import checked
from casmi.inverse import novel_reverse as reverse
from casmi.inverse.observed_search import ALIASES, exclusions
from casmi.structure.digests import DigestStore
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_issue as provider
from scripts.discovery import observed_search as inventory
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery import rel_completion_fit_contact_inputs as fit
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_novel_fit_contacts_20261212")
PROFILE = np.arange(0, fit.source.N, 64)
PARENT_COLUMNS = ("status", "atom_off", "atom", "bond_off", "bond", "bond_feat")
FIELDS = ("owner", "sid", "rule", "u", "v", "bond")
NATURAL = isomers.COCONUT | isomers.LOTUS


def binding():
    return dict(
        role="fit",
        allow_evaluation=False,
        allow_promotion=False,
        training_labels_only=True,
        labels=fit.source.binding(),
        folds=fit.ranks.TARGET,
        public=provider.prior.provenance(False)["flags"],
        inventory=inventory.PINS,
        skeleton=catalogue.PINS["skel"],
        producer=io.digest(__file__),
        components={
            m.__name__: io.digest(m.__file__)
            for m in (reverse, reverse.parent, reverse.products, reverse.law, fit, provider)
        },
        fields=list(FIELDS),
    )


def load(pin, stage="contacts"):
    root = ROOT / stage
    doc = read_receipt(root / "receipt.json", pin)
    require(doc["binding"] == binding() and doc["stage"] == stage, "foreign training labels")
    with np.load(checked(root / "labels.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


def labels():
    bank, rows, truth = fit.source.evidence()
    y = fit.fit_routes_target.load(fit.ranks.TARGET)
    require(y.menu == fit.source.RAW and np.array_equal(y.indexed, truth >= 0), "unaligned FIT conditions")
    for first, other in ALIASES:
        truth[truth == other] = first
    side = fit.split(y.family)
    require(
        np.array_equal(np.unique(y.folds), [1, 2, 3, 4])
        and len(np.unique(y.family)) == len(np.unique(np.column_stack([y.family, y.folds, side]), axis=0)),
        "unblocked families",
    )
    return bank, rows, truth, y, side


def public(formulas):
    eligible, flags = provider.public()
    grid = inventory.catalogue()
    index = reverse.parent.inventory(grid, eligible, exclusions([]))
    permit = reverse.permitted(formulas, grid.formula[index.groups])
    digests = DigestStore()
    digests.check()
    identity = digests.identity
    cache.random_access(identity)
    keys = identity[index.sid]
    order = np.argsort(keys, kind="stable")
    cache.release_random()
    return permit, keys[order], index.sid[order], flags


def counts(contacts, chosen, indexed, flags, skeleton):
    i, sid = contacts[:, :2].T
    selected = (flags[sid] & NATURAL) > 0
    label = np.zeros(len(indexed), dtype=np.int32)
    k = np.lexsort((skeleton, i))
    diff = np.r_[True, (i[k][1:] != i[k][:-1]) | (skeleton[k][1:] != skeleton[k][:-1])]
    if len(i):
        np.add.at(label, i[k[diff]], 1)
    variants = np.bincount(i[selected], minlength=len(label))
    patterns = np.unique(contacts[:, :2], axis=0)
    raw = np.bincount(patterns[:, 0], minlength=len(label))
    totals = {}
    for group, mask in (("unindexed", ~indexed), ("omitted", indexed)):
        ix = chosen[mask[chosen]]
        totals[group] = dict(
            n=len(ix),
            natural=int((variants[ix] > 0).sum()),
            any=int((raw[ix] > 0).sum()),
            donors=int(raw[ix].sum()),
            skeletons={str(x): int((label[ix] >= x).sum()) for x in (1, 2, 3, 5, 10, 20)},
        )
    return totals


def issue(profile, root):
    start = perf_counter()
    bank, rows, truth, y, side = labels()
    prior = None
    indices = PROFILE
    if profile is not None:
        _, prior = load(profile, "profile")
        require(np.array_equal(prior["source"], PROFILE), "incomplete profile")
        indices = np.setdiff1d(np.arange(len(rows)), PROFILE, assume_unique=True)
    permitted, keys, sids, flags = public(bank.formula)
    cols = io.model.store_columns()
    require(not cols["status"][rows].any(), "missing FIT native drawing")
    params = (
        rows,
        truth,
        bank.formula,
        bank.group,
        permitted,
        keys,
        sids,
        *(cols[key] for key in PARENT_COLUMNS),
    )
    ready = perf_counter()
    stats = np.zeros((fit.source.N, 6), np.int32)
    parts = []

    def batch(owner):
        before = perf_counter()
        x, contacts = reverse.block(owner, *params)
        return x, np.asarray(contacts, dtype=np.int32).reshape(-1, len(FIELDS)), perf_counter() - before

    seq = [indices[j : j + 96] for j in range(0, len(indices), 96)]
    stats[seq[0]], initial, _ = batch(seq[0])
    parts.append(initial)
    warm = perf_counter()
    if prior is None:
        n = 24
        control = reverse.block(indices[:n], *params[:4], np.ones_like(permitted), *params[5:])[1]
        require(
            np.array_equal(
                np.asarray(control).reshape(-1, len(FIELDS)), initial[initial[:, 0] <= indices[n - 1]]
            ),
            "lossy composition filter",
        )
    else:
        stats[PROFILE] = prior["stats"]
        parts.append(prior["contacts"])
    checked_at = perf_counter()
    worker_s = 0.0
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for j in range(1, len(seq), 40):
            tile = seq[j : j + 40]
            for owners, (values, pairs, cost) in zip(tile, pool.map(batch, tile), strict=True):
                stats[owners] = values
                parts.append(pairs)
                worker_s += cost
            cache.release_random()
            if j % 160 == 1:
                print(
                    "processed",
                    sum(map(len, seq[: j + 40])),
                    "wall",
                    perf_counter() - checked_at,
                    "CPU bound",
                    worker_s,
                    flush=True,
                )
    done = perf_counter()
    full = PROFILE if profile is None else np.arange(len(rows))
    contacts = np.concatenate(parts)
    contacts = contacts[np.lexsort(contacts[:, 2::-1].T)]
    owner, sid, rule = contacts[:, :3].T
    require(
        not np.isin(sid, exclusions([])).any()
        and (sid != truth[owner]).all()
        and np.isin(owner, full).all()
        and len(np.unique(contacts[:, :3], axis=0)) == len(owner),
        "ambiguous or hidden label",
    )
    skeleton = catalogue._read("skel")[sid]
    require(skeleton.all(), "uncertified parent")
    result = counts(contacts, full, y.indexed, flags, skeleton)
    path = root / "labels.npz"
    with path.open("xb") as f:
        np.savez(
            f,
            source=full,
            stats=stats[full],
            contacts=contacts,
            skeleton=skeleton,
            flags=flags[sid],
            shift=reverse.parent.INDEX.ravel()[rule].astype(np.int16),
            indexed=y.indexed[full],
            fold=y.folds[full],
            side=side[full],
            family=y.family[full],
            owners=bank.owners[full],
        )
    return dict(
        binding=binding(),
        sha=io.digest(path),
        stage="profile" if profile is None else "contacts",
        profile=profile,
        n=len(full),
        rows=len(contacts),
        stats=stats.sum(0).tolist(),
        active=len(keys),
        groups=len(bank.formula),
        mean_rules=float(permitted[bank.group[full]].sum(1).mean()),
        summary=result,
        setup_s=ready - start,
        compile_s=warm - ready,
        controls_s=checked_at - warm,
        bulk_s=done - checked_at,
        worker_s=worker_s,
        audit_s=perf_counter() - done,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as scratch:
        root = Path(scratch) / "out"
        root.mkdir()
        with usage.Scope() as scope:
            result = issue(args.profile, root)
        result.update(scope=scope.report(), process=usage.process())
        print({k: v for k, v in result.items() if k != "binding"})
        io.stamp(root / "receipt.json", result)
        root.rename(ROOT / result["stage"])
