"""Development-only outcomes after the graph writer, rank contrasts and prefixes are all fixed."""

import json
from time import perf_counter

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure.digests import skeletons
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_credit as value
from scripts.discovery import novel_parent_emit as emit
from scripts.discovery import observed_issue_grade as judge
from scripts.discovery import rel_completion_raw_ceiling as previous
from scripts.discovery import rel_completion_raw_lex as supply
from scripts.discovery import round_grade, system_grade
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

OUTPUT = "14d57540bc2e75ee65058fc5bb463949ee78478153ee7af633dee5ec200383d0"
REFERENCE = "cd0f6621e551b20317fd8f549279c7d283a6aaf5affc5b19754c69f155718733"
ROOT = emit.ROOT
ARMS = emit.policy.ARMS
MIXED = tuple(f"{a}_{p}" for a in ARMS for p in ("train", "f15"))
PRIMARY = ARMS.index("precursor")


def binding():
    return dict(
        emitted=OUTPUT,
        prior=previous.GRADE,
        reference=REFERENCE,
        operator=io.digest(__file__),
        ranking=io.digest(value.__file__),
        metric=io.digest(value.metric.__file__),
        arms=list(ARMS),
        mixed=list(MIXED),
        allow_promotion=False,
    )


def references(meta, old, baseline):
    """Verify every role's owner order, public masks, grade groups and exact control."""
    identity, heavy, cells = [], [], {}
    begin = 0
    for role in supply.ROLES:
        prefix = role + "_"
        inputs = supply.raw(role)
        descriptor = meta["roles"][role]
        family, groups, names, texts, known = (judge.history if role == "history" else judge.prospective)(
            inputs
        )
        owner = old[prefix + "owner"]
        stop = begin + len(owner)
        require(
            len(family) == descriptor["n"] == len(owner)
            and inputs.sha256 == descriptor["raw"]
            and io.sha(inputs.ids) == descriptor["roster"]
            and io.sha(inputs.banned) == descriptor["mask"]
            and np.array_equal(owner, np.arange(begin, stop))
            and np.array_equal(family, old[prefix + "family"])
            and np.array_equal(known, old[prefix + "known"])
            and np.allclose(baseline[owner], old[prefix + "results"][:, 0], rtol=0, atol=1e-12),
            "different control, family or owner",
        )
        identity.append(judge.masked_policy.as_keys(names))
        heavy.append(skeletons(texts, workers=grant(), extend=False))
        subsets = {
            k.removeprefix(prefix + "subset_"): x for k, x in old.items() if k.startswith(prefix + "subset_")
        }
        if role == "history":
            cells[role] = {k: subsets[k] for k in ("all", "outside", "v13_C1C2", "c3")}
            cells[role]["masked_np"] = groups["c3"] & ~groups["e180"]
            cells[role]["masked_e180"] = groups["c3"] & groups["e180"]
        else:
            cells[role] = {
                k: subsets[k]
                for k in ("all", "tims", "train_and_v13_clear", "unindexed", "kept")
                if k in subsets
            }
            for name in ("gnps", "massbank", "enveda-180"):
                cells[role]["unindexed_" + name] = groups[name] & subsets["unindexed"]
            cells[role]["no_formula"] = subsets["unindexed"] & (known < 0)
        begin = stop
    require(begin == len(baseline), "incomplete owner axis")
    return np.concatenate(identity), np.concatenate(heavy), cells


def exact_contacts(links, keys, truth, raw, offset, issued):
    """Check every same-skeleton candidate through an actual emitted string."""
    ptr, identity = links["ptr"], links["skeleton"]
    require(
        len(truth) == len(keys) == len(ptr) - 1 and truth.all() and identity.all() and (keys != b"").all(),
        "unresolved skeleton or identity",
    )
    possible = np.flatnonzero(identity[links["slots"]] == np.repeat(truth, np.diff(ptr)))
    owner = np.searchsorted(ptr[1:], possible, side="right")
    physical, ix = np.unique(links["slots"][possible], return_inverse=True)
    names = emit.export.literals(raw, offset, physical, 1)
    lookup = np.searchsorted(issued["physical"], physical)
    resolved = (lookup < len(issued["physical"])) & (
        issued["physical"][np.minimum(lookup, len(issued["physical"]) - 1)] == physical
    )
    require(
        np.array_equal(issued["smiles"][lookup[resolved]], np.array(names, dtype="S")[resolved]),
        "emitted spelling drift",
    )
    words = chem.metric_keys([n or None for n in names], workers=grant() if len(names) > 512 else 1)
    hits = np.zeros(len(links["slots"]), bool)
    hits[possible[words[ix] == keys[owner]]] = True
    return hits, dict(
        possible=len(possible),
        keys=len(words),
        missing=int((words == b"").sum()),
        exact=int(hits.sum()),
        checked_output=int(resolved.sum()),
    )


def audit(old, links, hits, table):
    """Keep previous *actual* contacts separate from the H-shift reverse witness."""
    info = read_receipt(previous.ROOT / "audit.json", REFERENCE)
    reference = pl.read_parquet(checked(previous.ROOT / "postgrade.parquet", info["sha"]))
    ptr = links["ptr"]
    raw = np.flatnonzero(hits)
    fresh = raw[~table["duplicate"][raw]]

    def members(positions):
        m = np.zeros(len(ptr) - 1, bool)
        m[np.searchsorted(ptr[1:], positions, side="right")] = True
        return m

    found = members(fresh)
    cases = reference["case"].to_numpy()
    prior = np.concatenate([old[role + "_any_offer"] for role in supply.ROLES])
    require(
        np.array_equal(
            np.sort(cases),
            np.flatnonzero(np.r_[old["history_subset_c3"], old["prospective_subset_unindexed"]]),
        )
        and np.array_equal(prior[cases], reference["picked"].to_numpy()),
        "different previous support",
    )
    h = np.zeros_like(found)
    v13 = np.zeros_like(found)
    h[cases] = reference["seed_128"].to_numpy()
    v13[cases] = reference["archived_hit"].fill_null(False).to_numpy()
    formula = np.concatenate([old[role + "_known"] for role in supply.ROLES])
    extra = found & ~prior
    probes, counts = emit.policy.density.load(emit.policy.COUNT)
    available = hits[probes]
    sources = [members(fresh[table["contacts"][fresh, j] > 0]) for j in range(3)]
    result = dict(
        raw=members(raw),
        fresh=found,
        duplicate=members(raw[table["duplicate"][raw]]),
        native=sources[0],
        np=sources[1],
        spectral=sources[2],
        np_only=sources[1] & ~sources[0] & ~sources[2],
        spectral_only=sources[2] & ~sources[0] & ~sources[1],
        missing_formula=found & (formula < 0),
        prior=prior,
        extra=extra,
        combined=prior | found,
        extra_missing_formula=extra & (formula < 0),
        extra_vs_h_oracle=extra & ~h,
        extra_vs_v13=extra & ~v13,
        probe=members(probes[available]),
    )
    for j, name in enumerate(emit.policy.density.local.NAMES):
        result["probe_" + name] = members(probes[available & (counts[:, j] > 0)])
    return result


def interval(family, delta):
    ci, band = round_grade.intervals(family, delta[:, :, None], draws=8192)
    return dict(delta=delta.mean(0).tolist(), ci95=ci[:, 0].tolist(), simultaneous95=band[:, 0].tolist())


def summarize(role, cells, old, support, baseline, writer, integrated, written):
    owner = old[role + "_owner"]
    family = old[role + "_family"]
    results = {}
    for key, mask in cells.items():
        q = owner[mask]
        if not len(q):
            continue
        w, m, c = writer[q], integrated[q], baseline[q]
        delta = m[:, :, 0] - c[:, None, 0]
        prior = support["prior"][q]
        fresh = support["fresh"][q]
        data = dict(
            n=len(q),
            families=len(np.unique(family[mask])),
            support={k: int(v[q].sum()) for k, v in support.items()},
            control=c.mean(0).tolist(),
            writer=w.mean(0).tolist(),
            integrated=m.mean(0).tolist(),
            new_paid=w[~prior & fresh, :, 2].sum(0).tolist(),
            new_first=w[~prior & fresh, :, 1].sum(0).tolist(),
            lost_first=((m[:, :, 1] < 1) & (c[:, None, 1] == 1)).sum(0).tolist(),
            gained_first=((m[:, :, 1] == 1) & (c[:, None, 1] < 1)).sum(0).tolist(),
            gross=np.maximum(0, delta).mean(0).tolist(),
            loss=np.maximum(0, -delta).mean(0).tolist(),
            submissions=written[q].sum(0).tolist(),
        )
        if key in ("c3", "masked_np", "masked_e180", "unindexed"):
            data["writer_vs_precursor"] = interval(family[mask], w[:, :, 0] - w[:, PRIMARY, None, 0])
        if role == "history" and key in ("all", "outside"):
            axes = {k: cells[k][mask] for k in ("v13_C1C2", "c3")}
            scores = dict(control=c[:, 0])
            scores.update(zip(MIXED, m[:, :, 0].T, strict=True))
            data["weighted"] = system_grade.intervals(
                family[mask], axes, scores, [(k, "control") for k in MIXED], draws=8192
            )
        elif key in ("all", "tims", "train_and_v13_clear", "unindexed", "masked_np", "masked_e180", "c3"):
            data["integrated_vs_control"] = interval(family[mask], delta)
        results[key] = data
    return results


def run():
    start = perf_counter()
    scores, issued = emit.load(OUTPUT)
    _, joint = emit.policy.controls()
    _, links, _ = emit.base.model.load(emit.base.PIN)
    meta, _, raw, offset = emit.base.graph.load(emit.base.model.encoding.PIN)
    _, table = emit.base.load(emit.policy.density.PIN)
    ready = perf_counter()
    old = previous.read()
    targets = np.concatenate([old[role + "_old_target"] for role in supply.ROLES])
    baseline = value.catalogue(joint, targets)
    keys, truth, subsets = references(meta, old, baseline)
    attached = perf_counter()
    hits, report = exact_contacts(links, keys, truth, raw, offset, issued)
    print("exact", report, flush=True)
    support = audit(old, links, hits, table)
    identified = perf_counter()
    writer, _ = value.outputs(issued, scores, links, joint, targets, hits, mixed=False)
    integrated, written = value.outputs(issued, scores, links, joint, targets, hits, mixed=True)
    writer = writer[:, :, 0, :]
    integrated = integrated.reshape(len(targets), len(MIXED), 3)
    written = written.reshape(len(targets), len(MIXED), 2)
    payload = dict(
        hits=np.flatnonzero(hits),
        fresh=np.flatnonzero(hits & ~table["duplicate"]),
        baseline=baseline,
        writer=writer,
        integrated=integrated,
        written=written,
        **{"support_" + k: v for k, v in support.items()},
    )
    summary = {}
    for role, cells in subsets.items():
        payload[role + "_owner"] = old[role + "_owner"]
        payload[role + "_family"] = old[role + "_family"]
        payload.update({role + "_subset_" + k: v for k, v in cells.items()})
        summary[role] = summarize(role, cells, old, support, baseline, writer, integrated, written)
        key = "c3" if role == "history" else "unindexed"
        print(role, summary[role][key]["support"], summary[role][key]["writer"][PRIMARY], flush=True)
    path = ROOT / "grade.npz"
    with path.open("xb") as f:
        np.savez(f, **payload)
    return dict(
        binding=binding(),
        sha=io.digest(path),
        report=report,
        summary=summary,
        load_s=ready - start,
        control_s=attached - ready,
        resolve_s=identified - attached,
        grade_s=perf_counter() - identified,
    )


def load(pin):
    doc = read_receipt(ROOT / "grade.json", pin)
    require(doc["binding"] == binding(), "changed development grade")
    with np.load(checked(ROOT / "grade.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k not in ("summary", "binding")})
    io.stamp(ROOT / "grade.json", result)
