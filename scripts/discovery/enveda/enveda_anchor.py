"""Read one previously graded Enveda-180 contrast from signed products positions.

No raw measurements, protected or unpublished records, structure joins, teacher
predictions, classifier calls, writer positions, or assay re-selection. A clear
historical contact indicator does not certify any legacy training exposure.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import metric, usage
from scripts.discovery import observed_context_grade as context
from scripts.discovery import observed_path_mass as old
from scripts.discovery import observed_transfer_grade as rank
from scripts.discovery import rel_completion_raw_k2_grade as slots
from scripts.discovery import round_grade as cluster
from scripts.discovery import selection_cross as issued
from scripts.discovery import selection_cross_grade as report
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_enveda_anchor_20261212")
ROLE = "prospective"
NEW = "11763e4d58ac86705c402228242db9816c58cdcbfa9048e6be700ad26e94155f"
ARMS = ("independent", "hierarchy_D")
CELLS = ("enveda-180", "train_clear", "train_and_v13_clear", "unindexed")
DRAWS = 8192


def checked(path: Path, pin: str):
    require(path.resolve() == path.absolute() and digest(path) == pin, "changed signed asset")
    return path


def document(path, pin):
    return json.loads(checked(path, pin).read_bytes())


def offers():
    """Recover only the two existing physical responses and verify their decision hashes."""
    receipt = document(issued.ROOT / "receipt.json", report.PIN)["release"]
    require(
        receipt["producer"] == digest(issued.__file__)
        and receipt["fit"] == issued.sealed.FIT
        and receipt["emission"] == issued.sealed.PIN
        and receipt["table"] == issued.selection.TABLE
        and receipt["prior"] == issued.cross.event.products.PRODUCTS
        and receipt["allow_promotion"] is False,
        "wrong density release",
    )
    previous = old.event.trial("path_reader_issue")
    current = old.event.trial(issued.cross.TRIAL)
    first, left = old.direct.load(previous, old.FIT, old.PATHS)
    second, right = old.direct.load(current, issued.sealed.FIT, issued.sealed.PIN)
    a, b = left["reports"][ROLE], right["reports"][ROLE]
    locked = receipt["reports"][ROLE]
    require(
        a["owners"] == b["owners"] == locked["owners"]
        and a["rows"]["products"] == b["rows"]["products"] == locked["menu"]["sid"]
        and old.event.arms(current) == issued.cross.MODELS,
        "mismatched signed product axis",
    )
    menu = issued.product(ROLE, b)
    require(
        all(sha(getattr(menu, k)) == v for k, v in locked["menu"].items()),
        "changed product menu",
    )
    control = menu.scores + first[ROLE]["products"][old.event.arms(previous).index(ARMS[0])]
    density = issued.selection.schema.load(issued.selection.TABLE).dense()
    trial = issued.price(menu, second[ROLE]["products"], density)
    require(
        {k: sha(v) for k, v in trial.items()} == locked["prices"],
        "changed hierarchy decisions",
    )
    folder = slots.issue.ROOT
    order = document(folder / "ordered.json", slots.PIN)
    require(
        order["binding"] == slots.issue.binding()
        and ARMS[0] == slots.issue.price.ARMS[0]
        and slots.issue.price.CONTROL == old.PATHS,
        "unbound original decisions",
    )
    with np.load(checked(folder / "ordered.npz", order["sha"]), allow_pickle=False) as archive:
        require(
            np.array_equal(archive["prospective_sid"], menu.sid)
            and np.array_equal(archive["prospective_db"][0], np.where(menu.valid, control, -np.inf)),
            "different 39334 positions or decisions",
        )
    return menu, {ARMS[0]: control, ARMS[1]: trial[ARMS[1]]}, locked["owners"]


def masks(labels, n):
    family, target = labels["family"], labels["target"]
    require(
        family.shape == target.shape == (n,)
        and family.dtype.kind in "iu"
        and target.dtype.kind in "iu"
        and (target <= 128).all()
        and (target >= 0).all()
        and all(labels[k].shape == (n,) and labels[k].dtype == bool for k in CELLS),
        "wrong slot fields",
    )
    enveda = labels["enveda-180"]
    clear = labels["train_and_v13_clear"]
    absent = labels["unindexed"]
    require(
        labels["train_clear"][enveda].all()
        and not (absent & (target < 128)).any()
        and np.unique(family[enveda]).size == enveda.sum(),
        "contact, visibility or family drift",
    )
    return dict(
        all=enveda,
        no_recorded_contact=enveda & clear,
        historical_family=enveda & ~clear,
        indexed=enveda & ~absent,
        natural=enveda & absent,
    )


def authorized(owners, n):
    """Open only the published slot number, family, and four fixed strata."""
    roots = old.event.ROOT
    a = document(roots / "path_reader_issue/prospective_grade.json", slots.GRADE[ROLE])
    b = document(roots / "cross_formula_issue/prospective_grade.json", report.REFERENCES[ROLE])
    d = document(issued.ROOT / "grade.json", NEW)
    g = document(slots.issue.ROOT / "grade.json", report.auth.JUDGE)
    require(
        all(x["allow_promotion"] is False for x in (a, b, d, g))
        and a["role"] == b["role"] == ROLE
        and a["owners"] == b["owners"] == owners
        and a["family"] == b["family"]
        and a["pin"] == old.PATHS
        and a["fit"] == old.FIT
        and b["pin"] == issued.sealed.PIN
        and b["fit"] == issued.sealed.FIT
        and d["reference"][ROLE] == report.REFERENCES[ROLE]
        and d["pin"] == report.PIN
        and d["slots"] == report.auth.JUDGE
        and d["program"] == digest(report.__file__)
        and g["pin"] == slots.PIN
        and g["reader"] == digest(slots.__file__)
        and g["reference"][ROLE] == slots.GRADE[ROLE],
        "unverified aggregate receipts",
    )
    path = checked(slots.issue.ROOT / "grade.npz", g["sha"])
    with np.load(path, allow_pickle=False) as archive:
        labels = dict(target=archive["prospective_target"], family=archive["prospective_family"])
        labels.update({k: archive["prospective_cell_" + k] for k in CELLS})
    cells = masks(labels, n)
    require(
        tuple(int(z.sum()) for z in cells.values()) == (700, 692, 8, 678, 22)
        and sha(labels["family"]) == a["family"]
        and a["prices"]["products.independent"] == g["results"][ROLE]["points"][ARMS[0]],
        "wrong source counts, family or grade",
    )
    expected = {ARMS[0]: a["prices"]["products.independent"], ARMS[1]: d["results"][ROLE]["points"][ARMS[1]]}
    return labels, cells, expected


def account(row, select):
    """Decompose loss with unchanged physical representatives and declared tie handling."""
    hit = row["match"][select]
    rr, within = row["rr"][select], row["within"][select]
    same = hit - within
    cross = within - rr
    require(
        np.isfinite(rr).all() and min(same.min(), cross.min()) >= -1e-11,
        "invalid composition accounting",
    )
    return dict(
        rr=float(rr.mean()),
        first=float(row["first"][select].mean()),
        paid=float(row["paid"][select].mean()),
        lost_absent=float((~hit).mean()),
        lost_within=float(same.mean()),
        lost_across=float(cross.mean()),
    )


def compare(rows, family, select, *, bootstrap):
    a, b = (rows[k] for k in ARMS)
    require(
        select.any() and np.array_equal(a["match"], b["match"]),
        "absence or support changed",
    )
    delta = b["rr"][select] - a["rr"][select]
    first = b["first"][select] - a["first"][select]
    summary = dict(
        n=int(select.sum()),
        families=int(np.unique(family[select]).size),
        retained=int(a["match"][select].sum()),
        scores={k: account(row, select) for k, row in rows.items()},
        delta=float(delta.mean()),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        gain=float(np.maximum(delta, 0).mean()),
        cost=float(np.maximum(-delta, 0).mean()),
        first_credit_gained=float(np.maximum(first, 0).sum()),
        first_credit_lost=float(np.maximum(-first, 0).sum()),
    )
    if bootstrap:
        pointwise, _ = cluster.intervals(family[select], delta[:, None, None], draws=DRAWS)
        summary["paired95"] = pointwise[0, 0].tolist()
    return summary


def evidence():
    menu, prices, owners = offers()
    require(menu.sid.shape == (1438, 128) and tuple(prices) == ARMS, "different issue shape")
    labels, cells, expected = authorized(owners, len(menu.sid))
    rows = context.outcomes(prices, menu, labels["target"])
    full = {k: float(row["rr"].mean()) for k, row in rows.items()}
    require(
        all(abs(full[k] - expected[k]) < 1e-12 for k in ARMS),
        "archived prices failed full population control",
    )
    return dict(
        schema="casmi.enveda.exposed.v1",
        allow_promotion=False,
        allow_training=False,
        v13_paired=False,
        source=ROLE,
        control=ARMS[0],
        treatment=ARMS[1],
        identity=owners,
        menu=sha(menu.sid),
        scores={k: sha(v) for k, v in prices.items()},
        references=dict(
            old=old.PATHS,
            new=issued.sealed.PIN,
            selection=report.PIN,
            grade=NEW,
            original=slots.GRADE[ROLE],
            cross=report.REFERENCES[ROLE],
            order=slots.PIN,
            exposed=report.auth.JUDGE,
        ),
        issuer=digest(__file__),
        helpers={m.__name__: digest(m.__file__) for m in (context, rank, metric, cluster)},
        draws=DRAWS,
        controls=full,
        results={
            k: compare(rows, labels["family"], v, bootstrap=k in ("all", "no_recorded_contact"))
            for k, v in cells.items()
        },
    )


def main():
    require(not ROOT.exists() and not ROOT.is_symlink(), "existing aggregate")
    with usage.Scope() as scope:
        summary = evidence()
    summary.update(usage=usage.process(), scope=scope.report())
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        (stage / "receipt.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print(digest(ROOT / "receipt.json"), summary["results"]["all"], summary["usage"], summary["scope"])


if __name__ == "__main__":
    main()
