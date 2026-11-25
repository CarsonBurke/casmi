"""Spectrum-guided preselection for an edit beam. Only nominated graphs need drawings and keys."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice

import numpy as np

from casmi.analog_evidence import PEAK_FIELDS, peak_evidence, shift_usable
from casmi.chem import ELEMENT_MASSES, parse_adduct
from casmi.generate.delta import DIRECT, ZERO, H, bridges, graph_counts, planned, subtract, tailor
from casmi.generate.switch import (
    FP_WORDS,
    Graph,
    apply_switch,
    expand,
    fingerprint,
    fp_tanimoto,
    from_smiles,
    wl_hash,
)


@dataclass(frozen=True)
class Neighbour:
    graph: Graph
    move: str
    proxy: float


@lru_cache(maxsize=1024)
def parent_graph(smiles: str) -> Graph | None:
    """Live graph cache for the bounded beam. Unsupported neutral graphs cannot start a path."""
    try:
        graph = from_smiles(smiles)
    except (ValueError, RuntimeError):
        return None
    if graph is None or len(graph) == 0:
        return None
    return graph


def shift_sites(graph: Graph, query: np.ndarray, donor: np.ndarray, precursor: float, delta: float,
                query_adduct: str, donor_adduct: str) -> np.ndarray:
    """Soft site evidence from donor bridge fragments observed unchanged or shifted in the query.

    A cut ion reports on the side carrying it. If several sides explain the same peak, average their
    votes. Peaks with both direct and shifted matches are ambiguous and do not vote. Only compare
    matching singly charged monomers whose measured shift agrees with the neutral formula delta.
    """
    scores = np.zeros(len(graph), np.float64)
    if not shift_usable(query_adduct, donor_adduct, delta) or not len(query) or not len(donor):
        return scores
    evidence = peak_evidence(query, donor, precursor, delta, shifted=True, limit=64)
    mz, _, query_i, direct_i, _, shift_i, _ = evidence.T
    assert evidence.shape[1] == len(PEAK_FIELDS)
    clear = (direct_i > 0) ^ (shift_i > 0)
    if not clear.any():
        return scores
    shifted = shift_i[clear] > 0
    donor_mz = mz[clear] - np.where(shifted, delta, 0)
    weight = np.sqrt(query_i[clear] * np.where(shifted, shift_i[clear], direct_i[clear]))
    atom_mass = ELEMENT_MASSES[graph.element] + graph.hs * ELEMENT_MASSES[H]
    carrier = parse_adduct(donor_adduct).ion_mz(0.0)
    votes = np.zeros((len(donor_mz), len(graph)), np.float64)
    matches = np.zeros(len(donor_mz), np.int32)
    for cut in bridges(graph):
        base = atom_mass[cut.side].sum() + carrier
        # H transfer at a cleavage can leave the drawn H count, add one, or remove one.
        errors = base + np.arange(-1, 2)[:, None] * ELEMENT_MASSES[H] - donor_mz
        where = np.flatnonzero(np.min(np.abs(errors), axis=0) <= .02)
        for i in where:
            votes[i, cut.side] += 1 if shifted[i] else -1
        matches[where] += 1
    valid = matches > 0
    if valid.any():
        scores = (weight[valid] / matches[valid]) @ votes[valid] / weight[valid].sum()
    return scores


def graph_refs(drawings: list[str]) -> np.ndarray:
    """Cheap graph guide based on the first few spectrum-selected writer drawings."""
    graphs = [parent_graph(s) for s in drawings]
    return np.asarray([fingerprint(g.element, g.hs, g.bonds) for g in graphs if g is not None],
                      dtype=np.uint64).reshape((-1, FP_WORDS))


def neighbours(graph: Graph, target: tuple[int, ...], remaining: int, references: np.ndarray,
                sites: np.ndarray, limit: int) -> Iterator[Neighbour]:
    """Bounded ranked expansion, stratified by move family and then merged by cheap spectral evidence."""
    delta = subtract(target, graph_counts(graph))
    choices = tuple(planned(delta, remaining))
    cuts = tuple(bridges(graph)) if any(m.kind in ("detach", "exchange", "move") for m in choices) else ()
    parent_id = int(wl_hash(graph.element, graph.hs, graph.bonds))
    # One WL representative per drawing neighbourhood at this cheap stage. Only nominated drawings
    # become beam entries, where the caller uses the actual competition key.
    tailoring: dict[int, Neighbour] = {}
    for move in choices:
        for product, touched in tailor(graph, cuts, move):
            identity = int(wl_hash(product.element, product.hs, product.bonds))
            if identity == parent_id:
                continue
            fp = fingerprint(product.element, product.hs, product.bonds)
            similarity = max((fp_tanimoto(fp, ref) for ref in references), default=0.0)
            site = float(sites[np.asarray(touched)].mean()) if len(sites) else 0.0
            score = similarity + .25 * site
            previous = tailoring.get(identity)
            if previous is None or score > previous.proxy:
                tailoring[identity] = Neighbour(product, move.name, score)
    tail = sorted(tailoring.values(), key=lambda v: -v.proxy)
    if delta == ZERO or (remaining > 1 and delta in DIRECT):
        switch, hashes, similarity, _ = expand(graph.element, graph.hs, graph.bonds, references)
        if len(sites):
            # Hydrogen is encoded as -1. Average the touched heavy atoms only.
            touched = switch[:, 3:]
            present = touched >= 0
            site = (sites[touched.clip(min=0)] * present).sum(1) / present.sum(1)
            similarity += .25 * site
        seen = {parent_id, *tailoring}

        def switches() -> Iterator[Neighbour]:
            for i in np.argsort(-similarity, kind="stable"):
                identity = int(hashes[i])
                if identity in seen:
                    continue
                seen.add(identity)
                ok, bonds, hs = apply_switch(graph.bonds, graph.hs, *switch[i, 3:])
                if ok:
                    yield Neighbour(Graph(graph.element, hs, bonds), "switch", float(similarity[i]))

        # Reserve room for each family. One family's larger menu must not consume both quotas.
        changed = list(islice(switches(), limit - min(len(tail), limit // 2)))
        tail = tail[:limit - len(changed)]
        yield from sorted([*tail, *changed], key=lambda v: -v.proxy)
    else:
        yield from tail[:limit]


def masked_neighbours(graph: Graph, spectra: list[tuple[str, np.ndarray]], limit: int) -> Iterator[Neighbour]:
    """Keep the core and its attachment fixed, and propose isomers inside its least supported peripheral group."""
    atom_mass = ELEMENT_MASSES[graph.element] + graph.hs * ELEMENT_MASSES[H]
    options = []
    for cut in bridges(graph):
        if not 3 <= len(cut.side) <= min(16, len(graph) // 2):
            continue
        mass = float(atom_mass[cut.side].sum())
        support = 0.0
        for name, peaks in spectra:
            adduct = parse_adduct(name)
            if adduct is None or adduct.n_mol != 1 or abs(adduct.charge) != 1 or not len(peaks):
                continue
            ions = adduct.ion_mz(mass) + np.arange(-1, 2) * ELEMENT_MASSES[H]
            errors = np.abs(peaks[:, 0, None] - ions)
            support += float(peaks[errors.min(axis=1) <= .02, 1].sum())
        options.append((support, cut))
    seen = {int(wl_hash(graph.element, graph.hs, graph.bonds))}
    emitted = 0
    for support, cut in sorted(options, key=lambda option: option[0])[:2]:
        ix = np.ix_(cut.side, cut.side)
        side = Graph(graph.element[cut.side], graph.hs[cut.side], graph.bonds[ix])
        switches, _, _, _ = expand(side.element, side.hs, side.bonds, np.empty((0, FP_WORDS), np.uint64))
        for move in switches:
            ok, bonds, hs = apply_switch(side.bonds, side.hs, *move[3:])
            if not ok:
                continue
            out_bonds, out_hs = graph.bonds.copy(), graph.hs.copy()
            out_bonds[ix], out_hs[cut.side] = bonds, hs
            key = int(wl_hash(graph.element, out_hs, out_bonds))
            if key not in seen:
                seen.add(key)
                yield Neighbour(Graph(graph.element, out_hs, out_bonds), "rewrite", -support)
                emitted += 1
                if emitted >= limit:
                    return
