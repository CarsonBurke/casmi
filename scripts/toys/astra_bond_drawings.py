"""Explain actual metric-key hits that did not match a truth's literal pair of rooted SMILES."""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import polars as pl

from casmi.generate.products import SeedGraphs
from casmi.structure.certify import certificates
from casmi.structure.digests import DigestStore
from casmi.usage import Scope, process


def side(graphs, row, piece):
    seed = graphs.seed(row)
    lo, hi = graphs.cut_range(row)
    at = int(np.flatnonzero(graphs.coded["core"][1][lo:hi] == piece)[0])
    kept = seed.keep[at]
    pos = np.cumsum(kept) - 1
    root = int(pos[seed.attach[at]])
    labels = seed.label[kept].copy()
    if seed.lost[at] < 0:
        labels[root] -= 1 << 13
    edges = kept[seed.ends].all(axis=1)
    return labels, pos[seed.ends[edges]], seed.bond[edges], root


def nx_graph(labels, ends, bond):
    graph = nx.Graph()
    graph.add_nodes_from((i, {"element": int(v) & 255, "label": int(v)}) for i, v in enumerate(labels))
    graph.add_edges_from((int(a), int(b), {"bond": int(t)}) for (a, b), t in zip(ends, bond, strict=True))
    return graph


def inspect(data, out):
    hold = pl.read_parquet(
        data / "tmp/assembly_20261119/truths.parquet", columns=["mol_id", "key", "sid", "smiles"]
    )
    r = pl.read_parquet(out / "read.parquet")
    e = pl.read_parquet(out / "emitted.parquet")
    full = (pl.col("context") == "own") & (pl.col("arm") == "2048")
    keys = ["qid", "width", "context", "arm"]
    wins = r.filter(full & pl.col("hit")).select(*keys, "rank").join(e, on=keys + ["rank"])
    wins = wins.unique(subset=["qid", "pair"])
    mol = pl.read_parquet(data / "corpus/structures.parquet", columns=["mol_id", "smiles"])
    names = dict(mol.select("mol_id", "smiles").iter_rows())
    rows = {m: (sid, smiles) for m, sid, smiles in hold.select("mol_id", "sid", "smiles").iter_rows()}
    graphs = SeedGraphs(data / "decoys/reach/splits/graphs")
    digests = DigestStore()
    result = []
    for mid, pair, d1, d2, key, written in wins.select(
        "qid", "pair", "donor_a", "donor_b", "key", "smiles"
    ).iter_rows():
        pa, pb = pair >> 32, pair & 0xFFFFFFFF
        al, ae, ab, ai = side(graphs, graphs.find(names[d1]), pa)
        bl, be, bb, bi = side(graphs, graphs.find(names[d2]), pb)
        labels = np.r_[al, bl]
        other = len(al) + bi
        ends = np.concatenate([ae, len(al) + be, np.array([[ai, other]])])
        bonds = np.r_[ab, bb, 1]
        cert, ident, skel, refused = certificates(labels, labels & 255, ends, bonds)
        sid, raw = rows[mid]
        assert len(cert) and not refused and skel == digests.skeleton[sid]
        truth_row = graphs.find(raw)
        t = graphs.seed(truth_row)
        prod = nx_graph(labels, ends, bonds)
        tg = nx_graph(t.label, t.ends, t.bond)
        matcher = nx.isomorphism.GraphMatcher(prod, tg, node_match=lambda a, b: a["element"] == b["element"])
        best = None
        equivalent_maps = 0
        for mapping in matcher.isomorphisms_iter():
            changes = []
            for i, lab in enumerate(labels):
                ref = int(t.label[mapping[i]])
                if lab != ref:
                    changes.append(
                        (
                            int(lab) & 255,
                            (int(lab) >> 13) & 31,
                            (ref >> 13) & 31,
                            ((int(lab) >> 8) & 31) - 16,
                            ((ref >> 8) & 31) - 16,
                        )
                    )
            diffs = [
                (prod.edges[a, b]["bond"], tg.edges[mapping[a], mapping[b]]["bond"])
                for a, b in prod.edges
                if prod.edges[a, b]["bond"] != tg.edges[mapping[a], mapping[b]]["bond"]
            ]
            mapped = {mapping[ai], mapping[other]}
            sites = [i for i, (u, v) in enumerate(zip(t.attach, t.lost, strict=True)) if {u, v} == mapped]
            # Prefer an actual recorded cut among symmetry-equivalent minimum-change mappings.
            score = (len(changes) + len(diffs), not bool(sites))
            if best is None or score < best[0]:
                best = (score, changes, diffs, sites)
                equivalent_maps = 1
            elif score == best[0]:
                equivalent_maps += 1
        assert best is not None
        _, changes, diffs, sites = best
        a, b = (graphs.coded["core"][2][k].as_py() for k in (pa, pb))
        tnames = sorted({tuple(sorted(graphs.cut(truth_row, j)[:2])) for j in sites})
        result.append(
            dict(
                qid=mid,
                key=key,
                written=written,
                raw_truth=raw,
                standardized_truth=graphs.std(truth_row),
                drawn_equal=(int(ident) == int(digests.identity[sid])),
                standard_equal=not (changes or diffs),
                H_charge_changes=changes,
                bond_changes=diffs,
                mapped_target_cut=bool(sites),
                target_marked_pairs=tnames,
                generated_marked_pair=[a, b],
                equal_best_maps=equivalent_maps,
            )
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with Scope(0.1, whole=True) as scope:
        result = inspect(args.data, args.out)
    (args.out / "winning_drawings.json").write_text(
        json.dumps(dict(cases=result, scope=scope.report(), process=process()), indent=2) + "\n"
    )
