"""The canonical (nonrandom) V5 training spelling from the signed as-drawn graph.

The stored property is independent of spelling vocabulary, query and candidate.
The release binds only the accepted Direct slots and intersects the 37736 mask.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import rdkit
from numba import njit
from rdkit import Chem

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.denovo import tokens as lex
from casmi.e2s import graphs
from casmi.eval.replay import require
from casmi.structure import certify
from scripts.discovery import uniform_spelling as u

ROOT = Path("data/tmp/discovery_canonical_spelling_20261211")
UNIFORM = "53218449d80f3296637284a33324d8b7b86b1bbc20427af7bb83fbd42eafcbec"
STORE = cache.CACHE / "writer_asdrawn_rdkit_v1"
SCHEMA = {"canonical": pl.String, "traversal": pl.Binary, "status": pl.String}
LEGACY = (("writer_lexical_tape", "raw"), ("writer_canonical_formula_ca842b7895ba", "smiles"))
ELEMENT = np.full(128, -1, np.int8)
for symbol, z in u.Z.items():
    ELEMENT[z] = u.ELEMENT_INDEX[symbol]


def _semantic(atom):
    """Same high bits as u._labels, including the full state of out-of-vocab atoms."""
    e, d, h, q, ar, valence = atom[:, [0, 1, 2, 3, 4, 8]].astype(np.int64).T
    z = np.array([u.Z.get(s, 0) for s in u.ELEMENTS])[e]
    require(
        (z > 0).all()
        and ((d >= 0) & (d <= 7)).all()
        and ((h >= 0) & (h < 4)).all()
        and ((q >= 1) & (q <= 3)).all()
        and ((ar == 0) | (ar == 1)).all()
        and ((valence >= 0) & (valence <= 6)).all(),
        "atom state outside lossless domain",
    )
    return (d << 25) | (z << 18) | (valence << 15) | (q << 12) | (h << 9) | (ar << 8)


@njit(cache=True)
def _certs(labels, ends, bond, aoff, boff):
    """Canonical graph key. Keep the ordered graph if symmetry search refuses it."""
    starts = aoff + boff + np.arange(len(aoff))
    flat = np.empty(starts[-1], np.uint32)
    ordered = 0
    for i in range(len(starts) - 1):
        lab = labels[aoff[i] : aoff[i + 1]]
        n = len(lab)
        a, b = boff[i], boff[i + 1]
        off, nbr, kind = certify.csr_of(n, ends[a:b], bond[a:b])
        cert = certify.certificate(lab, off, nbr, kind)
        if not len(cert):
            cert = certify._leaf(np.arange(n), lab, off, nbr, kind, n, b - a, 8)
            ordered += 1
        flat[starts[i] : starts[i + 1]] = cert
    return flat, starts, ordered


def _keys(g):
    flat, off, ordered = _certs(_semantic(g.atom), g.ends, g.order, g.aoff, g.boff)
    little = flat.astype("<u4", copy=False)
    return [
        base64.b64encode(little[a:b]).decode("ascii") for a, b in zip(off[:-1], off[1:], strict=True)
    ], ordered


def _unpack(key):
    cert = np.frombuffer(base64.b64decode(key, validate=True), "<u4").astype(np.int64)
    labels = cert[1 : 1 + cert[0]]
    return cert, labels, ELEMENT[(labels >> 18) & 127], ((labels >> 12) & 7), ((labels >> 9) & 7)


def _tensors(key):
    cert, lab, elem, q, h = _unpack(key)
    n = len(lab)
    edges = cert[1 + n :]
    a, b = np.divmod(edges // 8, n)
    kind = edges % 8
    require(
        (elem >= 0).all() and (a < b).all() and (b < n).all() and ((kind >= 1) & (kind <= 4)).all(),
        "invalid cached graph",
    )
    bonds = np.zeros((n, n), np.uint8)
    bonds[a, b] = bonds[b, a] = kind
    return graphs.MolTensors(elem, (q - 2).astype(np.int8), h.astype(np.int8), bonds), lab


def _emit(key):
    """The only RDKit path. Called once per missing cache key and never per slot."""
    t, lab = _tensors(key)
    try:
        mol = lex.stereo_free(graphs.to_mol(t))
        actual = graphs.mol_tensors(mol)
        if not all(
            np.array_equal(getattr(t, name), getattr(actual, name))
            for name in ("element", "charge", "hs", "bonds")
        ):
            return "", b"", "changed"
        if any(
            a.GetIsAromatic() != bool(label & 256)
            or a.GetTotalValence() != ((label >> 15) & 7)
            or a.GetDegree() != label >> 25
            for a, label in zip(mol.GetAtoms(), lab, strict=True)
        ):
            return "", b"", "changed"
        text = Chem.MolToSmiles(mol)
        order = bytes(json.loads(mol.GetProp("_smilesAtomOutputOrder")))
    except (RuntimeError, ValueError):
        return "", b"", "sanitize"
    return text, order, "ok"


def _compute(keys):
    return [_emit(key) for key in keys]


def _property(keys, workers):
    table = cache.cached_values(STORE, keys, _compute, SCHEMA, workers, chunk=256, key="graph")
    return {k: (text, order, status) for k, text, order, status in table.iter_rows()}


def _legacy():
    """Only exact stereo-free canonical fixed points can retain the original atom order."""
    points = set()
    for folder, column in LEGACY:
        parts = sorted((cache.CACHE / folder).glob("*.parquet"))
        if parts:
            rows = (
                pl.scan_parquet(parts)
                .select(pl.col(column).alias("raw"), "canonical")
                .filter((pl.col("raw") == pl.col("canonical")) & ~pl.col("raw").str.contains(r"[@/\\]"))
                .collect()
            )
            points.update(rows["raw"])
    return points


def _fixed(g, keys, base, vocab, tables, known):
    """A legacy fixed point needs a full lexical proof against the original numbered graph."""
    law, punct, read = tables
    fixed = {}
    labels = u._labels(g.atom, law)
    for i, slot in enumerate(g.first):
        seq = base.tokens[slot, : base.length[slot]]
        text = vocab.decode(seq)
        if text not in known:
            continue
        lab = labels[g.aoff[i] : g.aoff[i + 1]]
        n = len(lab)
        a, b = g.boff[i : i + 2]
        off, nbr, kind = certify.csr_of(n, g.ends[a:b], g.order[a:b])
        perm = np.arange(n)
        cert = certify._leaf(perm, lab, off, nbr, kind, n, b - a, 8)
        if u._verified(cert, seq, perm, punct, read):
            require(keys[i] not in fixed or np.array_equal(fixed[keys[i]], seq), "conflicting fixed points")
            fixed[keys[i]] = seq
    return fixed


def _verify(key, value, vocab, tables, limit):
    text, order, status = value
    if status != "ok":
        require(status in ("sanitize", "changed") and not text and not order, "invalid rejection")
        return None, status
    seq = vocab.encode(text)
    if seq is None:
        return None, "lexeme"
    if len(seq) > limit:
        return None, "length"
    law, punct, read = tables
    cert, labels, e, q, h = _unpack(key)
    labels |= law[e, h, q, (labels >> 8) & 1, (labels >> 15) & 7] & 255
    perm = np.frombuffer(order, np.uint8).astype(np.int64)
    seq = seq.astype(np.uint8)
    require(u._verified(cert, seq, perm, punct, read), "canonical spelling graph mismatch")
    return seq, "ok"


def _projection(g, base, vocab, known, workers):
    keys, ordered = _keys(g)
    tables = u._tables(vocab)
    fixed = _fixed(g, keys, base, vocab, tables, known)
    unique, inverse = np.unique(np.asarray(keys, dtype=object), return_inverse=True)
    required = [key for key in unique if key not in fixed]
    cached = _property(required, workers)
    require(len(cached) == len(required), "incomplete property cache")
    tokens = np.zeros((len(unique), u.LIMIT), np.uint8)
    length = np.zeros(len(unique), np.int64)
    reason = []
    for i, key in enumerate(unique):
        if key in fixed:
            seq, status = fixed[key], "ok"
        else:
            seq, status = _verify(key, cached[key], vocab, tables, u.LIMIT)
        reason.append(status)
        if seq is not None:
            length[i] = len(seq)
            tokens[i, : len(seq)] = seq
    live = base.length > 0
    idx = inverse.ravel()[g.inverse]
    out, n = np.zeros_like(base.tokens), np.zeros_like(base.length)
    out[live], n[live] = tokens[idx], length[idx]
    reasons = np.asarray(reason)[idx]
    stats = dict(
        distinct_rows=len(keys),
        distinct_graphs=len(unique),
        ordered_keys=ordered,
        fixed=len(fixed),
        property_graphs=len(cached),
        totals={str(s): int(np.count_nonzero(reasons == s)) for s in np.unique(reasons)},
    )
    return out, n, stats


def _binding():
    return dict(
        schema="casmi.discovery.canonical.spelling.v1",
        code=u._digest(Path(__file__).read_bytes()),
        graph_code=u._digest(Path(graphs.__file__).read_bytes()),
        token_code=u._digest(Path(lex.__file__).read_bytes()),
        rdkit=rdkit.__version__,
        uniform=UNIFORM,
        parent=u._binding(),
        prepared=u.PREP_SHA,
        graph=u.GRAPH_SHA,
        slots=u.SLOTS,
        roster=u.ORDER,
        fit=u.original.FIT,
        allow_promotion=False,
    )


def _build():
    vocab, _, _ = u.original._manifest()
    base = u._base()
    live = base.length > 0
    g = u._graphs(live)
    reference = json.loads(u._read(u.ROOT / "receipt.json", UNIFORM))
    graph_sha = [u._digest(v) for v in (g.atom, g.ends, g.order, g.aoff, g.boff)]
    require(
        reference["binding"] == u._binding() and graph_sha == reference["stats"]["graph_sha256"],
        "different graph projection",
    )
    out, n, stats = _projection(g, base, vocab, _legacy(), min(4, grant()))
    data = u._validate(base, out, n, vocab)
    uniform = u.load(UNIFORM)
    ok = n > 0
    common = ok & (uniform.length > 0)
    require(np.array_equal(data.formula[common], uniform.formula[common]), "different common formula")
    same = common & (uniform.tokens == out).all(1)
    equal = ok & (base.tokens == out).all(1)
    collision = u.archive.widths(base.owner, u.archive.code(out))
    require((collision[ok] == 1).all(), "canonical collapsed two metric keys")
    stats.update(
        graph_sha256=graph_sha,
        raw_support=int(live.sum()),
        support=int(ok.sum()),
        complete=845 - len(np.unique(base.owner[~ok])),
        owners=len(np.unique(base.owner[ok])),
        same_raw=int(equal.sum()),
        changed_raw=int((ok & ~equal).sum()),
        common=int(common.sum()),
        same_uniform=int(same.sum()),
        changed_uniform=int((common & ~same).sum()),
        longer_uniform=int((common & (n > uniform.length)).sum()),
        shorter_uniform=int((common & (n < uniform.length)).sum()),
        canonical_only=int((ok & ~common).sum()),
        uniform_only=int(((uniform.length > 0) & ~common).sum()),
        targets=int((n[ok] - 1).sum()),
        ambiguous_keys=int((collision[ok] > 1).sum()),
    )
    return data, stats


def load(sha: str) -> u.original.Inputs:
    """Consume signed tokens only, without physical graph reads or RDKit computation."""
    require(
        not ROOT.is_symlink()
        and ROOT.is_dir()
        and {p.name for p in ROOT.iterdir()} == {"receipt.json", "length.npy", "tokens.npy"},
        "unexpected canonical bundle",
    )
    meta = json.loads(u._read(ROOT / "receipt.json", sha))
    require(
        meta["binding"] == _binding() and set(meta["files"]) == {"tokens.npy", "length.npy"},
        "different canonical inputs",
    )

    def read(name):
        return np.load(io.BytesIO(u._read(ROOT / name, meta["files"][name])), allow_pickle=False)

    vocab, _, _ = u.original._manifest()
    return u._validate(u._base(), read("tokens.npy"), read("length.npy"), vocab)


def publish():
    require(not ROOT.exists() and not ROOT.is_symlink(), "already published")
    binding = _binding()
    data, stats = _build()
    with TemporaryDirectory(dir=ROOT.parent, prefix=".canonical-inputs-") as tmp:
        path = Path(tmp)
        require(binding == _binding(), "producer changed")
        sha = u._save(path, data, stats, binding)
        path.rename(ROOT)
    check = load(sha)
    for name in ("owner", "formula", "tokens", "length"):
        require(np.array_equal(getattr(data, name), getattr(check, name)), "release mismatch")
    return dict(sha=sha, stats=stats)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = publish()
    print(json.dumps(result), usage.process(), scope.report())
