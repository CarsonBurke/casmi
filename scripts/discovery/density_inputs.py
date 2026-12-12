"""Label-free V5 targets in occupied Direct slot order, with opaque query addresses."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import ELEMENT_INDEX, ELEMENTS, formula_vector, parse_formula
from casmi.denovo.tokens import HEAVY, SPECIALS, Vocab
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import arbitrate as base
from scripts.discovery import choice_inputs, system_policy
from scripts.discovery import leader_channel_writer as lexical
from scripts.discovery.choice_observations import slot_hash

FIT = "8bed6d3381a0c9372ab2792330ca34e14d4ce29db7ae7096719aef08c4cf108b"
LEXICAL = "d28a6707ad0703f93095163ff858d67a1f00f2740c8b9c24d7816807c5105682"
LIMIT = 162  # frozen V5 metadata, 37606
COLUMNS = [ELEMENT_INDEX[e] for e in HEAVY]


@dataclass(frozen=True)
class Inputs:
    owner: np.ndarray
    formula: np.ndarray
    tokens: np.ndarray
    length: np.ndarray
    slot_sha: str
    uid_hash: str


def _manifest():
    manifest = json.loads(checked(lexical.BUNDLE / "manifest.json", base.MANIFEST).read_bytes())
    require(
        manifest["n"] == 845
        and manifest["files"]["fit/best.pt"]["sha256"] == FIT
        and manifest["custody"]["retained_denied"] == manifest["custody"]["fit_identity_hits"] == 0,
        "wrong V5 projection",
    )

    def read(name):
        return checked(lexical.BUNDLE / name, manifest["files"][name]["sha256"])

    vocab = Vocab(tuple(json.loads(read("context/vocab.json").read_bytes())["tokens"]))
    order = pl.read_parquet(read("queries.parquet"), columns=["molecule_id"])["molecule_id"].to_list()
    uid_hash = hashlib.sha256("\n".join(order).encode()).hexdigest()
    require(
        uid_hash == system_policy.ORDER and len(set(order)) == len(order) == 845, "wrong opaque query order"
    )
    return vocab, order, uid_hash


def _representatives(tab, written, query):
    """Bind every writer row, including shared offers. Keep the search literal intact."""
    read = written.with_row_index("wrow").select(
        "wrow", "molecule_id", "rank", wmk="metric_key", literal="smiles", elemental="formula"
    )
    t = tab.join(read, on="wrow", how="left", maintain_order="left", validate="m:1")
    search = t["score"].is_not_null()
    linked = t["wrow"].is_not_null()
    w = t.filter(linked)
    require(
        t["slot"].to_list() == list(range(len(t)))
        and (search | linked).all()
        and search.equals(t["smiles"].is_not_null())
        and linked.equals(t["writer_rank"].is_not_null())
        and w["metric_key"].null_count() == int((linked & ~search).sum())
        and w["molecule_id"].to_list() == np.asarray(query)[linked.to_numpy()].tolist()
        and w["wmk"].equals(w["mk"])
        and w["rank"].equals(w["writer_rank"])
        and w["writer_formula"].equals(w["elemental"]),
        "changed offer binding",
    )
    rows = t.select(
        smiles=pl.coalesce("smiles", "literal"),
        formula=pl.when(search).then(pl.col("formula")).otherwise(pl.col("elemental")).fill_null(""),
    )
    require(not rows["smiles"].null_count() and (rows["smiles"] != "").all(), "empty drawing")
    return rows


def _missing(names):
    """Only empty formulas are resolved from the candidate's existing as-drawn graph."""
    from casmi.structure.graph import graph_cache

    cache = graph_cache()
    found = cache.found(names)
    require(found.height == len(names), "absent cached drawing")
    c = cache.columns()
    result = {}
    for s, r in found.select("smiles", "row").iter_rows():
        atoms = c["atom"][slice(*c["atom_off"][r : r + 2])]
        require(c["status"][r] == 0 and len(atoms) and atoms[:, 3].sum() == 0, "bad repaired structure")
        f = np.bincount(atoms[:, 0], minlength=len(ELEMENTS))
        f[ELEMENT_INDEX["H"]] += int(atoms[:, 2].sum())
        result[s] = f
    return result


def _encode(rows, vocab, max_len):
    """One lexical encoding per distinct literal. Preserve all invalid rows as zeros."""
    require(
        vocab.tokens[:3] == SPECIALS and len(vocab.tokens) == len(vocab.index) <= 256 and max_len >= 3,
        "wrong vocabulary or limit",
    )
    encoded = {s: lexical.spell(s, vocab) for s in rows["smiles"].unique()}
    formula = {f: formula_vector(parse_formula(f)) for f in rows["formula"].unique() if f}
    absent = rows.filter(pl.col("formula") == "")["smiles"].unique()
    repaired = _missing(absent) if len(absent) else {}
    f = np.empty((len(rows), len(ELEMENTS)), np.int16)
    tokens = np.zeros((len(rows), max_len), np.uint8)
    length = np.zeros(len(rows), np.int64)
    unknown = too_long = 0
    for i, (s, raw) in enumerate(rows.select("smiles", "formula").iter_rows()):
        f[i] = formula[raw] if raw else repaired[s]
        ids = encoded[s]
        if ids is None:
            unknown += 1
        elif len(ids) > max_len:
            too_long += 1
        else:
            length[i] = len(ids)
            tokens[i, : len(ids)] = ids
    require((f >= 0).all() and (f[:, COLUMNS].sum(1) > 0).all(), "invalid candidate composition")
    # Count each placed heavy element. Nonnegative prefix counts imply no prefix overdrew.
    atoms = vocab.atoms()
    require((atoms >= 0).all() and (atoms.sum(1) <= 1).all() and not atoms[:3].any(), "bad token law")
    live = np.flatnonzero(length)
    sequence = tokens[live]
    require(
        np.all(sequence[:, 0] == vocab.bos)
        and np.all(sequence[np.arange(len(live)), length[live] - 1] == vocab.eos)
        and np.all((sequence == vocab.bos).sum(1) == 1)
        and np.all((sequence == vocab.eos).sum(1) == 1)
        and np.array_equal((sequence != vocab.pad).sum(1), length[live]),
        "bad BOS/EOS framing",
    )
    for lo in range(0, len(live), 1024):
        at = live[lo : lo + 1024]
        ok = (atoms[tokens[at]].sum(1, dtype=np.int32) == f[at][:, COLUMNS]).all(1)
        length[at[~ok]] = 0
    tokens[length == 0] = 0
    f[length == 0] = 0
    return (
        f,
        tokens,
        length,
        dict(
            unknown=unknown,
            over_length=too_long,
            heavy_mismatch=len(live) - int((length > 0).sum()),
            repaired=int((rows["formula"] == "").sum()),
        ),
    )


def _project(vocab, max_len):
    checked(Path(lexical.__file__), LEXICAL)
    expected, order, uid_hash = _manifest()
    require(vocab.tokens == expected.tokens and max_len == LIMIT, "V5 token configuration changed")
    ids, d, keys, tab, _ = choice_inputs.inputs()
    address = system_policy.align(ids, order)
    original = d.owner[d.retain]
    owner = address[original]
    slot_sha = slot_hash(tab["uid"], tab["mk"])
    require(
        slot_sha == system_policy.SLOTS
        and len(owner) == 34615
        and ids.gather(original).equals(tab["uid"])
        and np.array_equal(keys[d.retain], tab["mk"].to_numpy()),
        "changed Direct layout",
    )
    receipt = json.loads(checked(base.WRITER / "receipt.json", base.RELEASE).read_bytes())
    require(receipt["decode"]["manifest"] == base.MANIFEST, "unbound Writer offers")
    offers = pl.read_parquet(
        checked(base.WRITER / "offers.parquet", receipt["outputs"]["offers.parquet"]["sha256"]),
        columns=["molecule_id", "metric_key", "rank", "smiles", "formula"],
    )
    rows = _representatives(tab, offers, np.asarray(order)[owner])
    f, t, n, stats = _encode(rows, vocab, max_len)
    search = tab["score"].is_not_null().to_numpy()
    shared = tab["wrow"].is_not_null().to_numpy() & search
    raw_alias = search & (tab["metric_key"] != tab["mk"]).fill_null(False).to_numpy()

    def coverage(mask):
        return [int((mask & (n > 0)).sum()), int(mask.sum())]

    stats.update(
        search=coverage(search),
        writer_only=coverage(~search),
        shared=coverage(shared),
        raw_alias=coverage(raw_alias),
    )
    return Inputs(owner, f, t, n, slot_sha, uid_hash), stats


def inputs(vocab: Vocab, max_len: int) -> Inputs:
    return _project(vocab, max_len)[0]


if __name__ == "__main__":
    from casmi.usage import Scope, process
    from scripts.discovery.writer_input import CONFIG

    with Scope() as usage:
        vocab, _, _ = _manifest()
        data, stats = _project(vocab, CONFIG.max_len)
        ready = data.length > 0
        result = dict(
            uid=data.uid_hash,
            slots=data.slot_sha,
            max_len=CONFIG.max_len,
            usable=int(ready.sum()),
            owners=len(np.unique(data.owner[ready])),
            complete=845 - len(np.unique(data.owner[~ready])),
            token_count=int(data.length.sum()),
            hashes={
                k: hashlib.sha256(getattr(data, k)).hexdigest()
                for k in ("owner", "tokens", "formula", "length")
            },
        )
        print(result, stats, process())
    print(usage.report())
