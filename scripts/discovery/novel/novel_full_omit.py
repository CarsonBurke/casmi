"""Remove retained key aliases from the issued FIT-only donor order."""

import numpy as np

from casmi.structure.digests import DigestStore
from scripts.discovery import fit_routes_target as labels
from scripts.discovery import inverse_writer as io
from scripts.discovery import observed_issue_rank as keys
from scripts.discovery import rel_completion_fit_contact_inputs as authority
from scripts.discovery.frontier_real import require


def binding():
    return dict(
        target=authority.ranks.TARGET,
        reservation=io.digest(__file__),
        split=io.digest(authority.__file__),
        physical=io.digest(keys.__file__),
        witnesses=io.digest(labels.__file__),
        inventory=keys.KEY_TABLES,
        role="fit",
    )


def credentials():
    y = labels.load(authority.ranks.TARGET)
    source = labels.fit_routes.owners()
    physical, words = labels.addresses(source)
    store = DigestStore()
    store.check()
    require(np.all((physical >= 0) & (physical < len(store))), "unresolved training rows")
    for name, pin in keys.KEY_TABLES.items():
        require(io.digest(keys.catalogue.ISO / (name + ".npy")) == pin, "different keys")
    return source, store.skeleton[physical], words, y.folds, authority.split(y.family)


def omit(auth, rows, sid, skeleton, group):
    source, heavy, words, fold, side = auth
    who = rows["source"]
    require(np.array_equal(source[who], rows["owners"]), "unmatched donor owners")
    arm, i, j = np.nonzero(skeleton == heavy[who][None, :, None])
    proposed = sid[arm, i, j]
    require(np.all(proposed >= 0), "missing physical skeleton")
    unique, ix = np.unique(proposed, return_inverse=True)
    match = keys.witnesses(unique)[ix] == words[who[i]]
    deny = np.zeros_like(sid, bool)
    deny[arm, i, j] = match
    query = i[match]
    groups = group[deny]
    return (
        deny,
        dict(fold=fold[who], side=side[who]),
        dict(
            checked=len(proposed),
            distinct=len(unique),
            denied=int(deny.sum()),
            queries=len(np.unique(query)),
            singleton=int((rows["width"][groups] == 1).sum()),
        ),
    )
