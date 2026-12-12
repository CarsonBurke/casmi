"""Sparse exact verification and alias resolution on frozen assembly outputs.

An uncertain competitor can influence a paid rank only if at least one member
reaches the weakest possible answer's tie band. Alias classes retain *all*
members when any member reaches that band, including a lower catalogue anchor.
"""

from types import SimpleNamespace

import numpy as np
from rdkit import Chem

from casmi import cache, chem, metric
from casmi.e2s.graphs import MolTensors, to_mol
from casmi.structure import certify
from casmi.structure.pickled import ATOMIC_NUMBERS, ELEMENT_OF
from scripts.discovery import (
    counterjoin_pairs,
    fit_projection,
    fit_structure_issue_grade,
    novel_fit_unlisted,
    panel_targets_issue,
    refit_catalogue_build,
)
from scripts.discovery import valence_assembly_proof as proof
from scripts.discovery.refit_model_data import require

CONTACT = "93f7c1017337b1059ac4f6f61b3e31566dfb772af23acfac4e762ef156a3dd0f"
io = proof.io


def signed_labels(menu, who):
    _, ledger = novel_fit_unlisted.load(CONTACT)
    source = ledger["source"]
    require(np.array_equal(np.sort(who), source), "different role or result population")
    order = np.searchsorted(source, who)
    labels = fit_structure_issue_grade.attach(menu)
    listed = labels.indexed[who]
    group = menu.bits.bank.group[who]
    no_w = ~listed & (ledger["full"][order, 0] == 0)
    neither = no_w & ~ledger["h"][order]
    ix = np.full(len(menu.owners), -1, np.int64)
    ix[who] = np.arange(len(who))
    pairs = ix[ledger["matched"]]
    require(
        pairs.shape == (1539, 2)
        and (pairs >= 0).all()
        and not listed[pairs[:, 0]].any()
        and listed[pairs[:, 1]].all()
        and len(np.unique(pairs)) == pairs.size
        and np.array_equal(group[pairs[:, 0]], group[pairs[:, 1]])
        and (int((~listed).sum()), int(no_w.sum()), int(neither.sum())) == (1790, 1118, 962),
        "changed matched controls",
    )
    x = counterjoin_pairs.load()
    require(np.array_equal(menu.owners, x["owners"]), "foreign native truth addresses")
    coords = fit_projection.fit_rows()
    ids = np.sort(menu.owners[who])
    rows = coords[np.isin(coords[:, 1], ids)]
    _, keys = panel_targets_issue._source(SimpleNamespace(owners=ids, pairs=rows))
    words = keys.to_numpy().astype("S14")[np.searchsorted(ids, menu.owners[who])]
    return SimpleNamespace(
        words=words,
        rows=x["rows"][who],
        native=x["physical"][who],
        skeleton=x["skeleton"][who],
        group=group,
        eligible=listed,
        outside=no_w,
        neither=neither,
        pairs=pairs,
        family=labels.family[who],
        target=labels.target[who],
        sha256=labels.sha256,
    )


def view(tape, menu, projected, labels):
    """Columns are answer, original physical offers, direct terminals and hubs."""
    who = tape["who"]
    ids = menu.sid[who]
    rows = tape["refs"].reshape(len(who), -1)
    loc = np.column_stack((labels.rows, ids, -1 - np.maximum(rows, 0)))
    fixed = ids.shape[1] + 1
    prices = np.column_stack(
        (
            np.full(len(who), -np.inf, np.float32),
            np.where(ids >= 0, menu.scores[who], -np.inf),
            tape["price"].reshape(rows.shape),
        )
    )
    native = np.column_stack(
        (labels.native, projected["native"], np.where(rows >= 0, projected["values"][rows, 0], 0))
    )
    skeleton = np.column_stack(
        (labels.skeleton, projected["skeleton"], np.where(rows >= 0, projected["values"][rows, 1], 0))
    )
    valid = np.isfinite(prices)
    require(
        np.array_equal(valid[:, 1:], skeleton[:, 1:] != 0) and labels.native.all() and labels.skeleton.all(),
        "unverifiable offer",
    )
    return SimpleNamespace(
        prices=prices,
        fixed=fixed,
        native=native,
        skeleton=skeleton,
        loc=loc,
        labels=labels,
    )


def groups(data):
    """Return raw identity codes, exact duplicate rows, and decision-relevant skeleton collisions."""
    native, skel, price, fixed = data.native, data.skeleton, data.prices, data.fixed
    n, cols = native.shape
    # Include a unique fallback for each unavailable native digest.
    start = np.arange(n) * cols
    ids = np.arange(native.size, dtype=np.int32).reshape(native.shape)
    exact, uncertain = [], []
    possible = skel == skel[:, :1]
    floor = np.min(np.where(possible[:, 1:], price[:, 1:], np.inf), axis=1)
    high, tie = metric.place(price, floor[:, None])
    active = (high | tie) & np.isfinite(price)
    for i in range(n):
        row = np.flatnonzero(skel[i])
        order = row[np.argsort(native[i, row])]
        keys = native[i, order]
        same = (keys[1:] == keys[:-1]) & (keys[1:] != 0)
        if same.any():
            boundaries = np.r_[0, np.flatnonzero(~same) + 1]
            lengths = np.diff(np.r_[boundaries, len(order)])
            ids[i, order] = start[i] + np.repeat(order[boundaries], lengths)
            present = (lengths > 1) & np.logical_or.reduceat(order >= fixed, boundaries)
            exact.append(start[i] + order[np.repeat(present, lengths)])
        order = row[np.argsort(skel[i, row])]
        keys = skel[i, order]
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
        codes = ids[i, order]
        many = np.maximum.reduceat(codes, starts) != np.minimum.reduceat(codes, starts)
        present = many & np.logical_or.reduceat(order >= fixed, starts)
        needed = present & np.logical_or.reduceat(active[i, order], starts)
        selected = np.repeat(needed, np.diff(np.r_[starts, len(order)]))
        uncertain.append(start[i] + order[selected])
    return ids, np.concatenate(exact) if exact else np.empty(0, np.int64), np.concatenate(uncertain)


def graph(tape, encoded):
    lo, hi = tape["off"][encoded : encoded + 2]
    code = tape["data"][lo:hi]
    n = int(code[0])
    labels = code[1 : n + 1].astype(np.int64)
    pair, kind = np.divmod(code[n + 1 :].astype(np.int64), certify.BOND_LABELS)
    return labels & (io.RING - 1), np.column_stack(np.divmod(pair, n)), kind


def spell(tape, encoded):
    labels, ends, kind = graph(tape, encoded)
    bonds = np.zeros((len(labels), len(labels)), np.uint8)
    bonds[ends[:, 0], ends[:, 1]] = kind
    tensors = MolTensors(
        ELEMENT_OF[labels & 255].astype(np.int8),
        (((labels >> 8) & 31) - 16).astype(np.int8),
        ((labels >> 13) & 31).astype(np.int8),
        bonds + bonds.T,
    )
    try:
        return Chem.MolToSmiles(to_mol(tensors), isomericSmiles=False)
    except (ValueError, RuntimeError):
        return None


def reference(columns, sid):
    require(columns["status"][sid] == 0, "unsupported exact anchor")
    atoms, ends, feat = io.graph_arrays(columns, sid)
    z = np.asarray(ATOMIC_NUMBERS)[atoms[:, 0]]
    require((z > 1).all(), "unexpected explicit hydrogen")
    labels = z.astype(np.int64) + ((atoms[:, 3].astype(np.int64) + 16) << 8)
    labels += atoms[:, 2].astype(np.int64) << 13
    return labels, ends.astype(np.int64), feat[:, 0].astype(np.int64)


def check_repeats(data, tape, exact):
    """Test full native certificates for every full-graph digest used as an equality."""
    if not len(exact):
        return 0
    where = data.loc.ravel()[exact]
    nodes, first = np.unique(where, return_index=True)
    native = data.native.ravel()[exact[first]]
    columns = io.model.store_columns()
    authority = {}
    for i, address in enumerate(nodes):
        if i % 512 == 511:
            cache.release_random()
        labels, ends, kind = graph(tape, -1 - address) if address < 0 else reference(columns, address)
        code = certify.certificate(labels, *certify.csr_of(len(labels), ends, kind))
        key = native[i]
        require(len(code) and certify.digest(code) == key, "foreign native digest")
        payload = code.astype("<i4").tobytes()
        require(authority.setdefault(key, payload) == payload, "native digest collision")
    cache.release_random()
    return len(nodes)


def catalogue_keys(rows):
    keys, _, cold = refit_catalogue_build._keys(rows)
    if cold or (keys == b"").any():
        off, heap = map(refit_catalogue_build._read, ("smiles_off", "smiles_heap"))
        pos = np.flatnonzero(keys == b"")
        names = [heap[off[r] : off[r + 1]].tobytes().decode() for r in rows[pos]]
        keys[pos] = chem.metric_keys(names)
    require((keys != b"").all(), "unresolved catalogue alias")
    return keys


def requests(data, ids, where):
    # Within each native duplicate class prefer an existing authority. One word
    # per drawn identity suffices, regardless of owner and recipe multiplicity.
    codes = ids.ravel()[where]
    unique, first, back = np.unique(codes, return_index=True, return_inverse=True)
    cells = where[first]
    # A native class may contain the answer or a catalogue row plus a synthetic copy.
    np.minimum.at(cells, back, where)
    loc = data.loc.ravel()[cells]
    target = cells % ids.shape[1] == 0
    db, dbback = np.unique(loc[(loc >= 0) & ~target], return_inverse=True)
    gen, genback = np.unique(-loc[loc < 0] - 1, return_inverse=True)
    return SimpleNamespace(
        ids=unique,
        cells=cells,
        target=target,
        loc=loc,
        back=back,
        public=db,
        dbback=dbback,
        generated=gen,
        genback=genback,
    )


def settle(data, ids, where, req, generated, public):
    words = np.zeros(len(req.ids), "S14")
    words[req.target] = data.labels.words[req.cells[req.target] // ids.shape[1]]
    words[(req.loc >= 0) & ~req.target] = public[req.dbback]
    words[req.loc < 0] = generated[req.genback]
    # Collapse only within an owner and a skeleton. Empty keys stay unmerged.
    names = words[req.back]
    known = names != b""
    where = where[known]
    key = np.rec.fromarrays(
        (where // ids.shape[1], data.skeleton.ravel()[where], names[known]),
        names=("owner", "skeleton", "metric"),
    )
    _, first, back = np.unique(key, return_index=True, return_inverse=True)
    buf = ids.ravel()
    before = buf[where].copy()
    buf[where] = before[first[back]]
    return int(len(np.unique(before)) - len(first))


def prepare(release, proof_pin):
    projected = proof.load(proof_pin, release)
    tape = proof.load_tape(release)
    menu = proof.audit.fit_structure_issue.load_fit()
    labels = signed_labels(menu, tape["who"])
    rows = view(tape, menu, projected, labels)
    ids, exact, where = groups(rows)
    req = requests(rows, ids, where)
    work = dict(
        repeated_drawings=len(np.unique(rows.loc.ravel()[exact])),
        exact_cells=len(exact),
        possible_cells=len(where),
        public=len(req.public),
        generated=len(req.generated),
        answers=int(req.target.sum()),
    )
    return tape, rows, ids, exact, where, req, work


if __name__ == "__main__":
    import argparse

    from casmi import usage

    p = argparse.ArgumentParser()
    p.add_argument("release")
    p.add_argument("proof")
    args = p.parse_args()
    with usage.Scope() as scope:
        work = prepare(args.release, args.proof)[-1]
    evidence = dict(
        release=args.release,
        proof=args.proof,
        role="fit",
        contact=CONTACT,
        source=io.digest(__file__),
        work=work,
        scope=scope.report(),
        usage=usage.process(),
    )
    print(evidence)
    io.stamp(proof.audit.ROOT / "volume.json", evidence)
