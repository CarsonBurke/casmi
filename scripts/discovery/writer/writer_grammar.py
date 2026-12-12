"""Judge-only V5 reach of signed C3 traversals. Never produce per-owner output.

The policy in issue_blind calls decode_panel with strict_smiles=False. In this
mode each non-special token costs a non-negative heavy vector. No prefix of a
complete spelling can exceed its final use of any element. Thus end inventory
equality is necessary and sufficient for the entire mask trace. Hydrogen belongs
to the final resolver, which compares elemental counts, ignoring charge suffixes.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import ELEMENT_INDEX, ELEMENTS, formula_vector
from casmi.denovo.tokens import HEAVY, SPECIALS, Vocab
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.structure.graph import graph_cache
from scripts.discovery.issue_blind import REVISION
from scripts.discovery.lineage import CORPUS, PACK
from scripts.discovery.lineage_core import WRITER
from scripts.discovery.prepare_blind import BUNDLE, BUNDLE_SHA, DATA, OUT
from scripts.discovery.resolve_blind import DECODER, DRAWS, MANIFEST, TARGET, composition
from scripts.discovery.writer_complement import REACH, SOURCES
from scripts.discovery.writer_offers import Inputs, _signed
from scripts.discovery.writer_uniform import bind, input_order
from scripts.v33.masked_policy import PANEL, population

DEST = DATA / "tmp/discovery_writer_grammar_20261211/support.json"
# As in revision bc677c7d6. The subsequent _sample_tokens method extraction
# leaves _legal unchanged. These hashes fail closed if that interpretation drifts.
SOURCE = {
    "scripts/discovery/issue/issue_blind.py": DECODER,
    "scripts/aligned/stage1_guided_decode.py": "f673df99c447d0f7aab0e5d25e3298dfe392bb581a291861d56ecd8803da1f45",
    "src/casmi/models/denovo/tokens.py": "e680295b03f244d274803932326f22f36149253b00786c245c6dc35f94cfedb7",
    "src/casmi/models/denovo/fast_decode.py": "d2179f9edc41c3985bb15f6d3e6609e76e6a5e1bfdf79058383e19e99bdf5e1e",
    "src/casmi/models/aligned/writer.py": "eac7c01b019a1756a2008b750d117746748921ea65a75a10b248b44adf7e785e",
    "src/casmi/models/inverse/annotate.py": "0db06305d6da5ab32765ced107570eba85941600099972cdf8b124874a5f2e6f",
    "src/casmi/core/chem.py": "112470588092acdc2ceb14702c4d592e6ca6357ca6631c1e115a6a63962b7ba7",
}
COLUMNS = [ELEMENT_INDEX[e] for e in HEAVY]
SUFFIX = re.compile(r"([+-])(\d*)$")


def charge(formula):
    match = SUFFIX.search(formula)
    return 0 if match is None else int(match[2] or 1) * (1 if match[1] == "+" else -1)


def counts(formula):
    atoms = composition(formula)
    require(bool(atoms), "unresolved composition")
    return formula_vector(atoms)


@dataclass(frozen=True)
class Law:
    vocab: Vocab
    atoms: np.ndarray
    limit: int

    @classmethod
    def build(cls, vocab, limit):
        atoms = vocab.atoms()
        require(
            vocab.tokens[:3] == SPECIALS
            and len(vocab.tokens) == len(vocab.index) <= 256
            and np.all(atoms >= 0)
            and np.all(atoms.sum(1) <= 1)
            and not atoms[:3].any(),
            "invalid Writer vocabulary",
        )
        return cls(vocab, atoms, limit)

    def literal(self, text):
        try:
            ids = self.vocab.encode(text)
        except AssertionError:
            return "syntax", None
        if ids is None:
            return "vocabulary", None
        return self.sequence(ids)

    def sequence(self, ids):
        """Validate the native BOS..EOS framing. Return a mask inventory, never a score."""
        require(
            ids.ndim == 1
            and np.issubdtype(ids.dtype, np.integer)
            and len(ids) >= 3
            and ids[0] == self.vocab.bos
            and ids[-1] == self.vocab.eos
            and ((ids[1:-1] >= 3) & (ids[1:-1] < len(self.atoms))).all(),
            "malformed stored spelling",
        )
        if len(ids) > self.limit:
            return "length", None
        return "ready", self.atoms[ids].sum(0)


def classify(path, actual, menus):
    """First unavoidable rejection over *all* supplied routes for this drawing."""
    status, used = path
    if status != "ready":
        return status
    # The atom matrix must agree with the independently bound physical drawing.
    if not np.array_equal(used, actual[COLUMNS]):
        return "token_inventory"
    if not len(menus):
        return "no_menu"
    remaining = menus[:, COLUMNS] - used
    if not np.any((remaining >= 0).all(1)):
        return "overdraw"
    if not np.any((remaining == 0).all(1)):
        return "eos"
    if not np.any((menus == actual).all(1)):
        return "hydrogen"
    return "legal"


def native_masks(law, pairs):
    """Cross-check the reduction on every packed canonical token in CPU batches.

    This calls the isolated legality predicate only. No model or logits are loaded.
    """
    import torch

    from casmi.denovo.fast_decode import GuidedDecodeWorkspace

    if not pairs:
        return 0
    remaining, following = [], []
    for ids, inventory in pairs:
        remaining.append(inventory[None] - law.atoms[ids[:-1]].cumsum(axis=0))
        following.append(ids[1:])
    left, target = np.concatenate(remaining), np.concatenate(following).astype(np.int64)
    for off in range(0, len(left), 2048):
        step = slice(off, off + 2048)
        a = torch.as_tensor(left[step], dtype=torch.float32)
        state = SimpleNamespace(
            remaining=a,
            atoms=torch.as_tensor(law.atoms, dtype=torch.float32),
            vocab=law.vocab,
            grammar=None,
            done=torch.zeros(len(a), dtype=torch.bool),
            score_cond=torch.zeros(len(a)),
        )
        allowed, inactive, failed = GuidedDecodeWorkspace._legal(state)
        require(
            not inactive.any()
            and not failed.any()
            and allowed[torch.arange(len(a)), torch.as_tensor(target[step])].all(),
            "masked native prefix",
        )
    return len(target)


def abi(inputs):
    """Bind checkpoint metadata and teacher data before reading the evaluation rows."""
    import torch

    from casmi.aligned.writer import config_of

    for name, digest in SOURCE.items():
        checked(Path(name), digest)
    release = json.loads(checked(TARGET / "receipt.json", WRITER).read_bytes())
    require(
        release["program"] == receipt.file_digest(Path("scripts/discovery/resolve/resolve_blind.py"))
        and release["decode"]["revision"] == REVISION
        and release["decode"]["measurements"]["dtype"] == "bf16",
        "wrong V5 issue program",
    )
    old = json.loads(checked(BUNDLE / "bundle.json", BUNDLE_SHA).read_bytes())["files"]
    live = json.loads(checked(OUT / "manifest.json", MANIFEST).read_bytes())
    role_pack = "context/fit_guard.json"
    require(
        old["fit/best.pt"] == live["files"]["fit/best.pt"] == inputs.issue["checkpoint"]
        and old["context/vocab.json"] == live["files"]["context/vocab.json"]
        and old[role_pack] == inputs.roles["outputs"]["pack/fit_guard.json"]
        and live["cohort"] == inputs.roles["cohort_sha256"],
        "training pack and issuance diverged",
    )
    vfile = "context/vocab.json"
    vocab = Vocab(tuple(json.loads(checked(OUT / vfile, old[vfile]["sha256"]).read_bytes())["tokens"]))
    checkpoint = checked(OUT / "fit/best.pt", old["fit/best.pt"]["sha256"])
    # Read the trusted checkpoint header only. No Writer model is instantiated.
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    cfg = config_of(state["config"])
    require(tuple(state["vocab"]) == vocab.tokens and state["holdout"] == live["cohort"], "wrong vocabulary")
    del state
    teacher = {}
    for k in ("sp_tok", "sp_off", "m_sp", "m_formula"):
        name = f"context/{k}.npy"
        teacher[k] = np.load(checked(BUNDLE / name, old[name]["sha256"]), mmap_mode="r", allow_pickle=False)
    return Law.build(vocab, cfg.max_len), teacher


def drawing_evidence(smiles):
    """Look up only the masked reference graphs already used in the repair audit."""
    store = graph_cache()
    cols = store.columns()
    rows = dict(store.found(smiles).select("smiles", "row").iter_rows())
    out = {}
    for name in smiles:
        row = rows[name]
        require(cols["status"][row] == 0, "missing registered drawing")
        atoms = cols["atom"][slice(*cols["atom_off"][row : row + 2])]
        inventory = np.bincount(atoms[:, 0], minlength=len(ELEMENTS))
        inventory[ELEMENT_INDEX["H"]] += int(atoms[:, 2].sum())
        out[name] = inventory, int(atoms[:, 3].sum()), bool(atoms[:, 3].any())
    return out


def roster(inputs):
    panel, cells = input_order()
    physical = population(DATA)
    require(
        physical["id"].equals(panel["id"])
        and physical["truth_key"].equals(panel["truth_key"])
        and np.array_equal(cells["c3"], physical["masked_c3"].to_numpy()),
        "W1 order mismatch",
    )
    offers, _, routes = bind(WRITER, panel)
    masked = panel.with_row_index("qid").with_columns(physical["smiles"]).filter(pl.Series(cells["c3"]))
    ids = masked["mol_id"].implode()
    signed = inputs.bind(PACK + "molecules.parquet", inputs.guard["overlays"]["molecules.parquet"])
    pack = (
        pl.scan_parquet(signed, row_index_name="owner")
        .filter(pl.col("mol_id").is_in(ids))
        .select(
            "mol_id",
            "owner",
            "spellings",
            "canonical",
            pl.col("key").alias("pack_key"),
            pl.col("formula").alias("packed_formula"),
        )
        .collect()
    )
    corpus = (
        pl.scan_parquet(inputs.bind(CORPUS, _signed(inputs.roles["inputs"], CORPUS)))
        .filter(pl.col("mol_id").is_in(ids))
        .select("mol_id", pl.col("key").alias("corrected"), pl.col("smiles").alias("source_smiles"))
        .collect()
    )
    edits = REACH + "edit_reach.parquet"
    base = pl.read_parquet(checked(DATA / edits, SOURCES[edits]), columns=["uid", "v32_post"])
    answers = offers.select(
        pl.col("molecule_id").alias("id"),
        pl.col("metric_key").alias("truth_key"),
        pl.col("smiles").alias("offer"),
        pl.col("formula").alias("offer_formula"),
    )
    for table, key in [(pack, "mol_id"), (corpus, "mol_id"), (base, "uid"), (answers, ["id", "truth_key"])]:
        masked = masked.join(table, on=key, how="left", validate="1:1", maintain_order="left")
    hit = masked["offer"].is_not_null()
    require(
        len(masked) == 238
        and hit.sum() == 204
        and not masked["v32_post"].null_count()
        and masked["v32_post"].sum() == 193
        and (hit | masked["v32_post"]).sum() == 225,
        "changed publication",
    )
    menus = {k: [] for k in masked["qid"]}
    for q, r, text, n in routes.select("qid", "route", "formula", "planned_draws").sort("route").iter_rows():
        if q in menus:
            require(r == len(menus[q]) and n == DRAWS[r], "unbound route")
            menus[q].append(text)
    require(all(len(v) in (0, 3) for v in menus.values()), "incomplete decoder route")
    return masked, menus


def packed(row, teacher):
    """Only this physical owner may provide a witness, never a lookalike in another row."""
    owner = row["owner"]
    if owner is None or row["truth_key"] != row["corrected"]:
        return "unbound", []
    start, stop = teacher["m_sp"][owner : owner + 2]
    require(
        stop - start == row["spellings"]
        and (not row["canonical"] or stop > start)
        and np.array_equal(teacher["m_formula"][owner], counts(row["packed_formula"])),
        "molecule-to-spelling index drift",
    )
    tok, off = teacher["sp_tok"], teacher["sp_off"]
    sequences = [tok[slice(*off[j : j + 2])] for j in range(start, stop)]
    return ("canonical" if row["canonical"] else "no_canonical"), sequences


def inspect_owner(row, menu, graph, law, teacher, parity):
    actual, net, charged = graph
    target = counts(row["formula"])
    require(np.array_equal(actual, target), "drawn inventory differs from W1")
    heavy = target[COLUMNS]
    routes = np.array([counts(t) for t in menu], dtype=np.int16).reshape(-1, len(ELEMENTS))
    full = (routes == target).all(1)
    enough = (routes[:, COLUMNS] >= heavy).all(1)
    same = (routes[:, COLUMNS] == heavy).all(1)
    hit = row["offer"] is not None
    declaration, sequences = packed(row, teacher)
    literal = classify(law.literal(row["smiles"]), actual, routes)
    canonical = declaration
    statuses = Counter()
    lens = []
    if sequences:
        native = counts(row["packed_formula"])
        for i, ids in enumerate(sequences):
            status = classify(law.sequence(ids), native, routes)
            statuses[status] += 1
            if i == 0 and row["canonical"]:
                canonical = status
                if status == "legal":
                    parity.append((ids, native[COLUMNS]))
            lens.append(len(ids))
    answer = "absent"
    if hit:
        emitted = counts(row["offer_formula"])
        require((routes == emitted).all(1).any(), "issued key has no physical route")
        answer = classify(law.literal(row["offer"]), emitted, routes)
    witness = literal == "legal" or statuses["legal"] > 0
    return dict(
        e180=row["pool"] == "e180",
        issued=hit,
        v32=bool(row["v32_post"]),
        formula=bool(full.any()),
        enough=bool(enough.any()),
        heavy=bool(same.any()),
        minimum_overflow=int(heavy.sum()) + 2 > law.limit,
        unsupported_element=bool(((heavy > 0) & ~law.atoms.any(0)).any()),
        formal_sites=charged,
        net_charge=net != 0,
        w1_charge_changed=charge(row["formula"]) != net,
        charge_suffix_mismatch=bool(full.any() and all(charge(menu[j]) != net for j in np.flatnonzero(full))),
        charged_without_matching_suffix=bool(
            net and full.any() and all(charge(menu[j]) != net for j in np.flatnonzero(full))
        ),
        first=int(np.argmax(full) + 1) if full.any() else 0,
        draws=sum(int(DRAWS[r]) for r in np.flatnonzero(full)),
        corrected_key=row["truth_key"] == row["corrected"],
        old_key=row["truth_key"] == row["pack_key"],
        same_literal=row["smiles"] == row["source_smiles"],
        teacher_composition=(
            row["packed_formula"] is not None
            and composition(row["packed_formula"]) == composition(row["formula"])
        ),
        literal=literal,
        canonical=canonical,
        statuses=statuses,
        lengths=lens,
        issued_text=answer,
        packed=bool(sequences),
        witness=witness,
        any_witness=hit or witness,
        alternate_only=bool(statuses["legal"] and canonical != "legal"),
    )


def report(rows):
    def subset(records):
        flags = (
            "formula",
            "heavy",
            "enough",
            "minimum_overflow",
            "unsupported_element",
            "formal_sites",
            "net_charge",
            "w1_charge_changed",
            "charge_suffix_mismatch",
            "charged_without_matching_suffix",
            "corrected_key",
            "old_key",
            "same_literal",
            "teacher_composition",
            "packed",
            "witness",
            "any_witness",
            "alternate_only",
            "issued",
            "v32",
        )
        statuses = Counter()
        for r in records:
            statuses.update(r["statuses"])
        lengths = [n for r in records for n in r["lengths"]]
        return dict(
            n=len(records),
            **{k: int(sum(r[k] for r in records)) for k in flags},
            paths=len(lengths),
            path_status=dict(statuses),
            lengths=np.quantile(lengths, [0, 0.5, 1]).tolist() if lengths else None,
            **{
                k: dict(Counter(r[k] for r in records))
                for k in ("literal", "canonical", "issued_text", "first", "draws")
            },
        )

    groups = {
        "all": rows,
        "on_menu": [r for r in rows if r["formula"]],
        "off_menu": [r for r in rows if not r["formula"]],
        "v5_found": [r for r in rows if r["issued"]],
        "v5_miss": [r for r in rows if not r["issued"]],
        "v32_miss": [r for r in rows if not r["v32"]],
        "union_miss": [r for r in rows if not r["v32"] and not r["issued"]],
        "e180": [r for r in rows if r["e180"]],
        "other": [r for r in rows if not r["e180"]],
    }
    for route in (1, 2, 3):
        groups[f"first_{route}"] = [r for r in rows if r["first"] == route]
    return {name: subset(group) for name, group in groups.items()}


def run():
    inputs = Inputs()
    law, teacher = abi(inputs)
    masked, menus = roster(inputs)
    graphs = drawing_evidence(masked["smiles"])
    parity = []
    rows = [
        inspect_owner(row, menus[row["qid"]], graphs[row["smiles"]], law, teacher, parity)
        for row in masked.iter_rows(named=True)
    ]
    require(sum(r["formula"] for r in rows) == 236, "changed composition benchmark")
    return dict(
        scope="Masked development only. Legal traversal support, no probability estimate.",
        allow_promotion=False,
        source=receipt.file_digest(Path(__file__)),
        dependencies=SOURCE,
        panel=PANEL,
        release=WRITER,
        projection=MANIFEST,
        teacher=BUNDLE_SHA,
        custody=inputs.hashes,
        reach_status=SOURCES[REACH + "edit_reach.parquet"],
        vocabulary=len(law.vocab.tokens),
        max_length=law.limit,
        draws=DRAWS,
        strict_smiles=False,
        verified_steps=native_masks(law, parity),
        verified_canonicals=len(parity),
        results=report(rows),
    )


def main():
    require(not DEST.exists(), "refusing to overwrite a signed read")
    with usage.Scope(whole=True) as scope:
        result = run()
    result.update(job=scope.report(), process=usage.process())
    DEST.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(DEST, result)
    print("support", receipt.file_digest(DEST), result["process"], result["job"])
    print("ABI", result["vocabulary"], result["max_length"], "mask steps", result["verified_steps"])
    for name in ("all", "v5_miss", "union_miss"):
        print(name, result["results"][name])


if __name__ == "__main__":
    main()
