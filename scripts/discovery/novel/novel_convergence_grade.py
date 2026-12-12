"""Audit only signed emitted outputs on the public development exposures used by the earlier writer."""

import argparse
from time import perf_counter

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_emit as emit
from scripts.discovery import novel_parent_grade as narrow
from scripts.discovery import rel_completion_raw_shift_grade as shift
from scripts.discovery import system_grade
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = emit.ROOT
PRIOR = "14796c7df144d50f3b36dd323cae58387f108c642bb54d20bd6f1890db2e351c"
H = "69575d266f7ded5c9df03d9f6d250b53935a39e3b3bf403cbae7347f9b3908ff"
ARMS = emit.policy.ARMS
MIXED = tuple(a + "_" + p for a in ARMS for p in ("train", "f15"))
encode = emit.policy.encode
value = narrow.value


def binding(output):
    return dict(
        emitted=output,
        prior=PRIOR,
        shift=H,
        original=narrow.previous.GRADE,
        operator=io.digest(__file__),
        grade=narrow.binding(),
        arms=list(ARMS),
        mixed=list(MIXED),
        allow_promotion=False,
    )


def contacts(links, hits, valid, prior, meta, original):
    released = read_receipt(shift.ROOT / "grade.json", H)
    with np.load(checked(shift.ROOT / "grade.npz", released["sha"]), allow_pickle=False) as pack:
        joined = []
        for role in narrow.supply.ROLES:
            require(io.sha(pack[role + "_owners"]) == meta["roles"][role]["roster"], "changed H identities")
            joined.append(
                np.column_stack(
                    [
                        pack[role + "_distinct"].any(1),
                        pack[role + "_screen"][:, 0],
                        pack[role + "_completion"].any(1),
                    ]
                )
            )
        written, screens, kept = np.concatenate(joined).T
    audit = read_receipt(narrow.previous.ROOT / "audit.json", narrow.REFERENCE)
    reference = pl.read_parquet(checked(narrow.previous.ROOT / "postgrade.parquet", audit["sha"]))
    ptr = links["ptr"]

    def any_hit(mask):
        result = np.zeros(len(ptr) - 1, bool)
        result[np.searchsorted(ptr[1:], np.flatnonzero(mask), side="right")] = True
        return result

    old = prior["support_fresh"]
    found = any_hit(hits & valid)
    require(not (old & ~found).any(), "lost inherited raw contact")
    earlier = prior["support_prior"]
    archived = np.zeros_like(found)
    archived[reference["case"].to_numpy()] = reference["archived_hit"].fill_null(False).to_numpy()
    history = np.zeros_like(found)
    history[prior["history_owner"]] = True
    absent = np.concatenate([original[role + "_known"] < 0 for role in narrow.supply.ROLES])
    new = found & ~old
    extra = found & ~written & ~earlier
    data = dict(
        raw=any_hit(hits),
        fresh=found,
        prior=old,
        new=new,
        extra=extra,
        missing_formula=found & absent,
        extra_beyond_narrow=extra & ~old,
        extra_vs_screen=found & ~screens & ~earlier,
        extra_vs_retained=found & ~written & ~kept,
        extra_vs_v13=found & ~archived & history,
        extra_vs_all=extra & ~archived & history,
        combined=found | earlier | written,
    )
    for k in (2, 3, 5, 10, 20):
        data["votes_" + str(k)] = any_hit(hits & valid & (links["support"] >= k))
    return data


def summarize(role, cells, old, support, baseline, writer, mixed, written):
    owner = old[role + "_owner"]
    family = old[role + "_family"]
    if role == "history":
        cells["np_outside"] = cells["masked_np"] & cells["outside"]
    else:
        if "train_and_v13_clear" in cells:
            cells["unindexed_clear"] = cells["unindexed"] & cells["train_and_v13_clear"]
    result = {}
    for label, mask in cells.items():
        if not mask.any():
            continue
        index = owner[mask]
        c, w, m = baseline[index], writer[index], mixed[index]
        extra = support["extra"][index]
        d = m[:, :, 0] - c[:, None, 0]
        data = dict(
            n=len(index),
            families=len(np.unique(family[mask])),
            support={k: int(v[index].sum()) for k, v in support.items()},
            baseline=c.mean(0).tolist(),
            writer=w.mean(0).tolist(),
            integrated=m.mean(0).tolist(),
            extra_paid=w[extra, :, 2].sum(0).tolist(),
            extra_first=w[extra, :, 1].sum(0).tolist(),
            new_paid=w[support["new"][index], :, 2].sum(0).tolist(),
            new_first=w[support["new"][index], :, 1].sum(0).tolist(),
            gross=np.maximum(d, 0).mean(0).tolist(),
            loss=np.maximum(-d, 0).mean(0).tolist(),
            gained_first=((m[:, :, 1] == 1) & (c[:, None, 1] < 1)).sum(0).tolist(),
            lost_first=((m[:, :, 1] < 1) & (c[:, None, 1] == 1)).sum(0).tolist(),
            submissions=written[index].sum(0).tolist(),
        )
        if (
            label in ("c3", "masked_np", "masked_e180", "np_outside", "unindexed", "unindexed_clear")
            and data["families"] > 1
        ):
            delta = np.concatenate([w[:, :, 0] - w[:, j, None, 0] for j in (0, 1, 2)], 1)
            data["writer_contrasts"] = narrow.interval(family[mask], delta)
        if role == "history" and label in ("all", "outside"):
            axes = {k: cells[k][mask] for k in ("v13_C1C2", "c3")}
            scores = dict(control=c[:, 0])
            scores.update(zip(MIXED, m[:, :, 0].T, strict=True))
            pairs = [(a, "control") for a in MIXED] + [
                (a, MIXED[i % 2]) for i, a in enumerate(MIXED) if i > 1
            ]
            data["weighted"] = system_grade.intervals(family[mask], axes, scores, pairs, draws=8192)
        elif (
            label in ("all", "train_and_v13_clear", "unindexed", "tims", "c3", "masked_np", "np_outside")
            and data["families"] > 1
        ):
            data["integrated_contrasts"] = narrow.interval(
                family[mask], np.column_stack([d, d - m[:, np.arange(len(MIXED)) % 2, 0] + c[:, None, 0]])
            )
        result[label] = data
    return result


def run(output):
    start = perf_counter()
    links, issued = emit.load(output)
    _, joint = emit.narrow.policy.controls()
    meta, graphs, raw = encode.verify.load(encode.PIN)
    _, projection, _ = emit.policy.pricing.load(emit.policy.PRICES)
    valid = ~projection["duplicate"][links["order"]]
    require(np.array_equal(links["slots"], graphs["slots"][links["order"]]), "private graph order changed")
    ready = perf_counter()
    _, first = narrow.load(PRIOR)
    old = narrow.previous.read()
    targets = np.concatenate([old[role + "_old_target"] for role in narrow.supply.ROLES])
    baseline = value.catalogue(joint, targets)
    keys, truth, cells = narrow.references(meta, old, baseline)
    hits, report = narrow.exact_contacts(links, keys, truth, raw, graphs["offset"], issued)
    print("exact", report, flush=True)
    support = contacts(links, hits, valid, first, meta, old)
    identified = perf_counter()
    writer, _ = value.outputs(issued, links["scores"], links, joint, targets, hits, mixed=False)
    mixed, written = value.outputs(issued, links["scores"], links, joint, targets, hits, mixed=True)
    writer = writer[:, :, 0, :]
    mixed = mixed.reshape(len(targets), len(MIXED), 3)
    written = written.reshape(len(targets), len(MIXED), 2)
    earlier = narrow.ARMS.index("opportunity")
    require(
        np.array_equal(baseline, first["baseline"])
        and np.array_equal(writer[:, 0], first["writer"][:, earlier])
        and np.array_equal(mixed[:, :2], first["integrated"][:, earlier * 2 : earlier * 2 + 2]),
        "control grade mismatch",
    )
    report["controls"] = len(baseline)
    payload = dict(
        hits=np.flatnonzero(hits),
        fresh=np.flatnonzero(hits & valid),
        baseline=baseline,
        writer=writer,
        integrated=mixed,
        written=written,
        **{"support_" + k: v for k, v in support.items()},
    )
    summary = {}
    for role, axes in cells.items():
        summary[role] = summarize(role, axes, old, support, baseline, writer, mixed, written)
        payload[role + "_owner"] = old[role + "_owner"]
        payload[role + "_family"] = old[role + "_family"]
        payload.update({role + "_subset_" + k: v for k, v in axes.items()})
        name = "masked_np" if role == "history" else "unindexed"
        print(role, summary[role][name]["support"], np.array(summary[role][name]["writer"])[:, 0], flush=True)
    path = ROOT / "grade.npz"
    with path.open("xb") as f:
        np.savez(f, **payload)
    return dict(
        binding=binding(output),
        sha=io.digest(path),
        summary=summary,
        report=report,
        load_s=ready - start,
        check_s=identified - ready,
        grade_s=perf_counter() - identified,
    )


def load(pin):
    doc = read_receipt(ROOT / "grade.json", pin)
    require(doc["binding"] == binding(doc["binding"]["emitted"]), "different response risks")
    with np.load(checked(ROOT / "grade.npz", doc["sha"]), allow_pickle=False) as f:
        return doc, dict(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("issued")
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = run(args.issued)
    result.update(process=usage.process(), scope=scope.report())
    print({k: v for k, v in result.items() if k not in ("binding", "summary")})
    io.stamp(ROOT / "grade.json", result)
