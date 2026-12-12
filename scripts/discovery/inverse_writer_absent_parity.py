"""Verify generalized bridge projection against physical fitting structures."""

import numpy as np

from casmi import cache, usage
from casmi.structure import pickled
from casmi.structure.certify import atom_label
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent as wide
from scripts.discovery import inverse_writer_absent_bits as pack
from scripts.discovery import panel_nested, refit_structure
from scripts.discovery.frontier_real import require


def run():
    rows = wide.load()["rows"]
    selected = np.linspace(0, len(rows) - 1, 1024, dtype=np.int32)
    teacher = refit_structure.load().for_fit(panel_nested.Plan().fit_rows((0,)), teacher=(0,))
    require(len(teacher.owners) == len(rows), "teacher order")
    columns = grammar.model.store_columns()
    counts = np.zeros(pickled.FP_DIM, np.int64)
    touched = np.zeros_like(counts)
    out = np.zeros((len(selected), pack.bits.WIDTH), np.uint8)
    used, rings = [], []
    for j, pos in enumerate(selected):
        atoms, edges, feat = grammar.graph_arrays(columns, rows[pos])
        if (atoms[:, 0] == 1).any():
            continue
        if j % 256 == 255:
            cache.release_random()
        z = np.asarray(pickled.ATOMIC_NUMBERS)[atoms[:, 0]]
        labels = atom_label(z, atoms[:, 3], atoms[:, 2], atoms[:, 5] > 0, np.zeros(len(z), int))
        labels += grammar.AROMATIC * atoms[:, 4].astype(np.int64)
        pack.projection(labels, edges.astype(np.int64), feat[:, 0].astype(np.int64), out[j], counts, touched)
        used.append(j)
        rings.append(bool((atoms[:, 6] == 3).any()))
    cache.release_random()
    diff = np.unpackbits(out[used] ^ teacher.bits[selected[used]], axis=1)
    intervals = ((0, 2048), (2048, 6144), (6144, 8192), (8192, 9216))
    mismatch = [int(diff[:, a:b].any(1).sum()) for a, b in intervals]
    require(len(used) > 900, "insufficient parity")
    return dict(
        n=len(used),
        differs=mismatch,
        changed=[int(diff[:, a:b].sum()) for a, b in intervals],
        triangles=sum(rings),
        other=int((diff.any(1) & ~np.array(rings)).sum()),
        role=wide.ROLE,
        code=grammar.digest(__file__),
        allow_promotion=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(process=usage.process(), scope=scope.report())
    grammar.stamp(wide.ROOT / "parity.json", doc)
    print(doc)
