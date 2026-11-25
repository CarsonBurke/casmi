"""Formula-exact single-port edits, ranked by counterfactual fragment shifts."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cache

import numpy as np

from casmi.absent.evolve import MAX_ATOMS, _certificate, _encode_formula, _members, _Record
from casmi.analogs import TOL_DA
from casmi.chem import ELEMENT_MASSES, ELEMENTS, parse_adduct
from casmi.fragments import enumerate_fragments, fragment_formulas
from casmi.generate.delta import H, Template, _attach, graph_counts, templates
from casmi.generate.switch import Graph

_H_CODE = _encode_formula(tuple(int(i == H) for i in range(len(ELEMENTS))))
_H_MASS = ELEMENT_MASSES[H]
_MAX_MOTIF_ATOMS = 12  # rooted certificates are already cached through this size
_MAX_FRAGMENTS = 2048


@dataclass(frozen=True, slots=True)
class Motif:
    formula: int  # hydrogen-capped
    graph: Graph
    hosts: frozenset[int]
    rooted: bytes


@dataclass(frozen=True, slots=True)
class Site:
    anchor: int
    removed: int
    formula: int  # hydrogen-capped core
    deletion: bool = False


@dataclass(frozen=True, slots=True)
class Route:
    site: Site
    motif: Motif | None


def _piece(graph: Graph, atoms: list[int], root: int) -> Graph:
    order = [root, *(i for i in atoms if i != root)]
    hs = graph.hs[order]
    hs[0] += 1
    return Graph(graph.element[order], hs, graph.bonds[np.ix_(order, order)])


@cache
def _fixed_motifs() -> tuple[Motif, ...]:
    return tuple(Motif(_encode_formula(graph_counts(row.graph)), row.graph, frozenset(row.hosts),
                       _certificate(row.graph, 0)) for row in templates().values())


def motif_index(donors: list[_Record]) -> dict[int, tuple[Motif, ...]]:
    """Index hand templates and rooted motifs observed in the current guarded donor list."""
    buckets: dict[int, dict[bytes, Motif]] = defaultdict(dict)
    for motif in _fixed_motifs():
        buckets[motif.formula][motif.rooted] = motif
    for donor in donors:
        for cut in donor.cuts:
            if not cut.rooted:
                continue
            formula = cut.formula + _H_CODE
            graph = _piece(donor.graph, _members(cut.mask), cut.root)
            rooted = _certificate(graph, 0)
            host = int(donor.graph.element[cut.outside])
            existing = buckets[formula].get(rooted)
            hosts = frozenset((host,)) if existing is None else existing.hosts | {host}
            buckets[formula][rooted] = Motif(formula, graph, hosts, rooted)
    return {formula: tuple(bucket.values()) for formula, bucket in buckets.items()}


def routes(donor: _Record, target: tuple[int, ...], index: dict[int, tuple[Motif, ...]]) -> list[Route]:
    """Enumerate exact single-bond exchanges, deletions and substitutions for one H."""
    wanted = _encode_formula(target)
    if wanted == donor.formula:
        return []
    sites = [Site(int(anchor), 0, donor.formula) for anchor in np.flatnonzero(donor.graph.hs)]
    sites.extend(Site(cut.outside, cut.mask, donor.formula - cut.formula + _H_CODE)
                 for cut in donor.cuts if cut.mask.bit_count() <= _MAX_MOTIF_ATOMS
                 and 2 * cut.mask.bit_count() <= len(donor.graph))
    out = []
    for site in sites:
        if site.formula == wanted and site.removed:
            out.append(Route(Site(site.anchor, site.removed, site.formula, deletion=True), None))
        host = int(donor.graph.element[site.anchor])
        need = wanted - site.formula + 2 * _H_CODE
        retained = len(donor.graph) - site.removed.bit_count()
        out.extend(Route(site, motif) for motif in index.get(need, ())
                   if host in motif.hosts and retained + len(motif.graph) <= MAX_ATOMS)
    return out


def assemble(donor: _Record, route: Route) -> Graph:
    site = route.site
    core = donor.graph
    anchor = site.anchor
    if site.removed:
        retained = ((1 << len(core)) - 1) ^ site.removed
        atoms = _members(retained)
        hs = core.hs[atoms]
        anchor = atoms.index(anchor)
        hs[anchor] += 1
        core = Graph(core.element[atoms], hs, core.bonds[np.ix_(atoms, atoms)])
    if route.motif is None:
        return core
    return _attach(core, Template(route.motif.graph, ()), anchor)


@dataclass(frozen=True, slots=True)
class FragmentTable:
    masses: np.ndarray
    masks: tuple[int, ...]
    overflow: bool


def fragment_table(graph: Graph) -> FragmentTable:
    """Reuse the CASMI one/two-cut enumerator in the donor's cached atom order."""
    a, b = np.nonzero(np.triu(graph.bonds, 1))
    lo, hi, cuts, _, overflow = enumerate_fragments(len(graph), a, b, 2, _MAX_FRAGMENTS)
    fragments = cuts > 0  # the intact precursor cannot localize an edit
    lo, hi = lo[fragments], hi[fragments]
    formulas = fragment_formulas(lo, hi, graph.element, graph.hs, len(ELEMENTS), H)
    masses = formulas.astype(np.float64) @ ELEMENT_MASSES
    order = np.argsort(masses, kind="stable")
    masks = tuple(int(lo[i]) | (int(hi[i]) << 64) for i in order)
    return FragmentTable(masses[order], masks, bool(overflow))


def fragment_adduct(adduct: str):
    ion = parse_adduct(adduct)
    return ion if ion and ion.n_mol == 1 and abs(ion.charge) == 1 and ion.delta == (("H", ion.charge),) else None


def annotate(table: FragmentTable, adduct: str, observed: np.ndarray) -> tuple[tuple[int, ...], ...]:
    """Distinct candidate masks per donor ion, with shared one-H transfer tolerance."""
    ion = fragment_adduct(adduct)
    if ion is None:
        raise ValueError(f"unsupported shift localization carrier {adduct}")
    neutral = observed - ion.ion_mz(0.0)
    exact = neutral[:, None] + _H_MASS * np.arange(-1, 2)
    start = np.searchsorted(table.masses, exact - TOL_DA)
    stop = np.searchsorted(table.masses, exact + TOL_DA, side="right")
    return tuple(tuple(sorted({mask for lo, hi in zip(a, b, strict=True) for mask in table.masks[lo:hi]}))
                 for a, b in zip(start, stop, strict=True))


def _direction(site: Site, mask: int) -> int:
    has_anchor = bool(mask & (1 << site.anchor))
    if not site.removed:
        return 1 if has_anchor else -1
    overlap = mask & site.removed
    if not overlap:
        # Deletion restores H at the retained anchor. Its ion may have
        # conserved mass through a different transfer state, so abstain.
        return 0 if has_anchor and site.deletion else -1
    if overlap == site.removed and has_anchor:
        return 1
    return 0


def site_scores(sites: list[Site], masks: tuple[tuple[int, ...], ...], weights: np.ndarray,
                n_direct: int, scramble: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Balance both channels. Contradictory atom assignments cancel, missing masks abstain."""
    if not 0 < n_direct < len(masks):
        return np.zeros(len(sites)), np.zeros(len(sites))
    signed = weights.astype(np.float64, copy=True)
    signed[:n_direct] *= -0.5 / max(float(weights[:n_direct].sum()), 1e-12)
    signed[n_direct:] *= 0.5 / max(float(weights[n_direct:].sum()), 1e-12)
    evidence = np.array([[sum(_direction(site, mask) for mask in options) / len(options) if options else 0.0
                          for options in masks] for site in sites], dtype=np.float64)
    return evidence @ signed, evidence[:, scramble] @ signed
