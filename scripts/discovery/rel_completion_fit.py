"""Training labels only. Census of exact inverse legal edits on the 70,902 FIT graphs."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_contacts as kernel
from casmi.inverse import observed_search
from casmi.structure import digests
from scripts.discovery import counterjoin_pairs, fit_projection, fit_structure_issue_release, rel_bank
from scripts.discovery import inverse_writer as grammar
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_rel_fit_h_20261212")
N = 70_902
RAW = "076c1962467efb9d15576b1e217f63fabde3974637fc2c976b2b00d8e7f135ba"
SUPPLIED = fit_structure_issue_release.FIT


def binding():
    return dict(
        role="fit",
        schema="casmi.discovery.fit-inverse-contact.v1",
        allow_evaluation=False,
        allow_promotion=False,
        training_labels_only=True,
        raw=RAW,
        supplied=SUPPLIED,
        owners=fit_projection.OWNERS_SHA,
        targets=counterjoin_pairs.PIN,
        witness=rel_bank.ANSWER_SHA,
        catalogue=rel_bank.RECEIPT_SHA,
        sources={
            m.__name__: grammar.digest(m.__file__)
            for m in (kernel, kernel.completion, kernel.certify, observed_search, digests, rel_bank)
        },
        issue=grammar.digest(__file__),
    )


def load(pin, stage="contacts"):
    root = ROOT / stage
    doc = json.loads(checked(root / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding() and doc["stage"] == stage, "foreign training contact")
    with np.load(checked(root / "labels.npz", doc["sha"]), allow_pickle=False) as f:
        return dict(f)


def evidence():
    """Check menu seals before opening the FIT-only graph and physical witness labels."""
    from scripts.discovery import fit_routes_menu, fit_structure_issue

    for root, pin in ((fit_routes_menu.ROOT, RAW), (fit_structure_issue.ROOT / "fit", SUPPLIED)):
        checked(root / "receipt.json", pin)
    bank, _ = rel_bank.open_bank()
    target = counterjoin_pairs.load()
    rows = target["rows"].astype(np.int64)
    require(
        grammar.sha(bank.owners) == fit_projection.OWNERS_SHA
        and np.array_equal(target["owners"], bank.owners)
        and np.array_equal(rows, target["rows"])
        and (rows >= 0).all()
        and len(np.unique(rows)) == N,
        "changed physical graph targets",
    )
    truth = rel_bank.sids(bank, rel_bank.answers(bank))
    require((truth == -1).sum() == 1790, "changed inventory")
    return bank, rows, truth


def project(bank, rows, truth, previous):
    cols = grammar.model.store_columns()
    store = digests.DigestStore()
    labels = store.identity
    require(
        (cols["status"][rows] == 0).all()
        and np.all(bank.rep_start + np.diff(bank.off) <= len(labels))
        and rows.max() < len(labels),
        "missing physical graph",
    )
    cache.random_access(labels)
    skipped = np.arange(0, N, 128)
    active = np.ones(N, dtype=bool)
    active[skipped] = False
    ix = np.flatnonzero(active) if previous else skipped
    order = ix[np.argsort(bank.group[ix], kind="stable")]
    groups, first = np.unique(bank.group[order], return_index=True)
    first = np.r_[first, len(order)]
    stats = np.zeros((N, 5), dtype="<i4")
    stats[:, 0] = -99
    pairs = []
    if previous:
        require(np.array_equal(previous["source"], skipped), "unexpected profile owner set")
        stats[skipped] = previous["stats"]
        pairs.extend(previous["pairs"].tolist())

    banned = frozenset(observed_search.exclusions([]))
    hidden_id = truth.copy()
    for first_sid, alias in observed_search.ALIASES:
        hidden_id[truth == alias] = first_sid

    def block(k):
        g = groups[k]
        a = int(bank.rep_start[g])
        width = int(bank.off[g + 1] - bank.off[g])
        keys = labels[a : a + width]
        idx = np.argsort(keys, kind="stable")
        sorted_keys = keys[idx]
        group_pairs = []
        for i in order[first[k] : first[k + 1]]:
            target = grammar.graph_arrays(cols, rows[i])
            actions, refused, hits = kernel.incoming(*target, sorted_keys, idx)
            rejected = hidden = 0
            for pos, info in hits:
                sid = a + pos
                if sid == hidden_id[i] or sid in banned:
                    hidden += 1
                    continue
                if cols["status"][sid] or not kernel.verify(target, grammar.graph_arrays(cols, sid), info):
                    rejected += 1
                    continue
                group_pairs.append((int(i), sid, info))
            stats[i] = actions, refused, len(hits), hidden, rejected
        return group_pairs

    start = perf_counter()
    pairs.extend(block(0))
    compiled = perf_counter()
    step = 192
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for lo in range(1, len(groups), step):
            for result in pool.map(block, range(lo, min(lo + step, len(groups)))):
                pairs.extend(result)
            cache.release_random()
    finished = perf_counter()
    print(
        "Projection",
        len(ix),
        "rows",
        len(groups),
        "groups",
        "first",
        compiled - start,
        "bulk",
        finished - compiled,
        flush=True,
    )
    source = np.arange(N) if previous else skipped
    stats = stats[source]
    found = np.array(pairs, dtype="<i4").reshape(-1, 3)
    found = found[np.lexsort((found[:, 1], found[:, 0]))]
    require(
        stats[:, 0].min() >= -4
        and len(found) == (stats[:, 2] - stats[:, 3] - stats[:, 4]).sum()
        and np.all(found[:, 1] != truth[found[:, 0]])
        and not np.any(np.all(found[:-1, :2] == found[1:, :2], axis=1)),
        "incomplete or duplicated inverse projection",
    )
    return dict(source=source, pairs=found, stats=stats)


def describe(out, truth):
    ix, stats, pairs = (out[k] for k in ("source", "stats", "pairs"))
    m = np.bincount(pairs[:, 0], minlength=N)[ix]
    doc = {}
    for name, mask in (("natural", truth[ix] < 0), ("indexed", truth[ix] >= 0)):
        x = stats[mask]
        c = m[mask]
        doc[name] = dict(
            owners=len(c),
            actions=int(np.maximum(0, x[:, 0]).sum()),
            ineligible=[int((x[:, 0] == -k).sum()) for k in range(1, 5)],
            refused=int(x[:, 1].sum()),
            hidden=int(x[:, 3].sum()),
            rejected=int(x[:, 4].sum()),
            contacts=int(c.sum()),
            any=int((c > 0).sum()),
            multiple=int((c > 1).sum()),
        )
    print(doc, flush=True)
    return doc


def issue(profile_pin):
    stage = "contacts" if profile_pin else "profile"
    root = ROOT / stage
    require(not root.exists(), "repeated signed projection")
    with usage.Scope() as scope:
        bank, rows, truth = evidence()
        previous = load(profile_pin, "profile") if profile_pin else None
        out = project(bank, rows, truth, previous)
        stats = describe(out, truth)
    doc = dict(
        binding=binding(),
        stage=stage,
        from_profile=profile_pin,
        stats=stats,
        scope=scope.report(),
        usage=usage.process(),
    )
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as folder:
        dst = Path(folder) / "release"
        dst.mkdir()
        path = dst / "labels.npz"
        np.savez(path, **out)
        grammar.stamp(dst / "receipt.json", dict(doc, sha=grammar.digest(path)))
        dst.rename(root)
    print(doc["usage"], doc["scope"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile-pin")
    issue(p.parse_args().profile_pin)
