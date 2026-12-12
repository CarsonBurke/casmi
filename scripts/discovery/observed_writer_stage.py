"""Build one immutable writer release against the scalar reader's signed standalone runtime."""

from __future__ import annotations

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from casmi import usage
from scripts.discovery import observed_bundle_stage as base
from scripts.discovery import observed_physical_delivery as delivery
from scripts.discovery import observed_product_stage as product
from scripts.discovery import observed_writer_ancestors as parent
from scripts.discovery import observed_writer_control as inventory
from scripts.discovery import observed_writer_fragments as fragments
from scripts.discovery.observed_bundle import require, verified
from scripts.discovery.observed_physical_stage import replace_once
from scripts.discovery.refit_model_data import digest

ROOT = Path("data/tmp/discovery_observed_writer_20261212").resolve()
RELEASE = ROOT / "release"
SCALAR = ROOT.parent / "discovery_observed_scalar_20261212/release"
SEAL = "5185362cc5615f459dbaf05c10e921d1d27dd44a591d2e0ab5f52440b025daf3"
EXTRA = {
    "ancestors": (
        "ancestors",
        "parent",
        parent.PIN,
        "86444fe1d4cd1b16f17dbc689f47b163df8b0f3c97da86ca2fa43b8ce10827fb",
    ),
    "completion": (
        "completion",
        "completion",
        fragments.PIN,
        "c004eb3a79c299a8851251b6229310a1e54299902c1f5a6ba9cde2403ed11494",
    ),
    "drawn": (
        "inventory",
        "drawn",
        inventory.PIN,
        "b69593750c2113bc25f2ede8f6925573f00dfc8b25a4ad10a5363cda60438fd4",
    ),
}
D = "scripts/discovery/"


def patch(source, pairs):
    for old, new in pairs:
        source = replace_once(source, old.encode(), new.encode())
    return source


def modules():
    names = {
        "casmi/": "metric structure/pickled structure/certify structure/inchi",
        "casmi/inverse/": """analog_parent analog_parent_graphs analog_memory_quartets convergent
        convergent_rank convergent_products convergent_support local_parent local_spans local_transduction
        local_drawings local_contacts completion_branch_features completion completion_raw_export
        completion_raw_prefix analog_memory_presence analog_memory_writer analog_memory_scalar fingerprint""",
        D: """analog_parent analog_parent_bank observed_writer_w observed_writer_drawings
        observed_writer_inventory observed_writer_joint observed_writer_score observed_writer_runtime""",
    }
    files = {
        prefix + k + ".py": base.source_file(prefix + k).read_bytes()
        for prefix, group in names.items()
        for k in group.split()
    }
    files[D + "observed_writer_records.py"] = base.source_file(
        D + "observed_writer_portable_records"
    ).read_bytes()
    files["casmi/structure/__init__.py"] = b""
    for name, fields, imports in (
        ("casmi/molstore", "_HYB N_ATOM_FEAT N_BOND_FEAT", "from rdkit import Chem"),
        (
            "casmi/structure/graph",
            "MAX_ATOMS _BOND EMPTY drawn_graph",
            "from rdkit import Chem\nfrom casmi.chem import ELEMENT_INDEX\nfrom casmi.molstore import _HYB, N_ATOM_FEAT, N_BOND_FEAT",
        ),
    ):
        files[name + ".py"] = base.selected(base.source_file(name), fields, imports)
    return files


def augment(files):
    # Return the same measured Structure state and exact native logits from the original sweep.
    name = D + "observed_physical_runtime.py"
    files[name] = patch(
        files[name],
        [
            (
                "return z[:1].cpu().numpy(), stats",
                """from scripts.discovery.observed_writer_score import Structure
    return z[:1].cpu().numpy(), stats, Structure.encode(runtime, model, bank.search, admitted=q)""",
            ),
            ("z, stats = native(", "z, stats, scorer = native("),
            ("arms=(gate,), adjustment=adjust", 'arms=(gate, "late"), adjustment=adjust'),
            (
                "return submission.menu(orders, 0), audit",
                """sweep = SimpleNamespace(ids=bank.ids, routes=bank.search.routes, layout=layout, z=z[0],
                            menu=submission.menu(orders, 1), banned=bank.search.banned)
    return submission.menu(orders, 0), audit, sweep, scorer""",
            ),
        ],
    )
    # Share the graph stream. Compute the metric skeleton before any ring repair.
    name = D + "observed_geometry_paths.py"
    files[name] = patch(
        files[name],
        [
            (
                "sites = bridge.rel_sites.encode(cols, rows)",
                """from scripts.discovery.observed_writer_joint import skeleton
    sk = skeleton(cols)
    sites = bridge.rel_sites.encode(cols, rows)""",
            ),
            (
                "return span, sites, first, second, extra.topology",
                "return span, sites, first, second, sk, extra.topology",
            ),
            ("geometry = extra.Geometry(n)", "geometry = extra.Geometry(n)\n    sk = np.zeros(n, np.uint64)"),
            ("for span, local, first, second, layout in", "for span, local, first, second, token, layout in"),
            ("sites[lo:hi] = local", "sk[lo:hi] = token\n        sites[lo:hi] = local"),
            (
                "return sites, first, second, geometry.finish",
                "return sites, first, second, sk, geometry.finish",
            ),
            ("sites, first, second, topology = drawings(", "sites, first, second, sk, topology = drawings("),
            ("stats.update(", "stats.update(skeleton=sk[index],"),
        ],
    )


def stage_code(source, path):
    from scripts.discovery import observed_writer_c_stage

    with ZipFile(io.BytesIO(source)) as z:
        files = {name: z.read(name) for name in z.namelist()}
    augment(files)
    for additions in (modules(), observed_writer_c_stage.modules()):
        for name, code in additions.items():
            require(name not in files or files[name] == code, "incompatible source " + name)
            files[name] = code
    with ZipFile(path, "x") as z:
        for key, code in sorted(files.items()):
            compile(code, key, "exec")
            z.writestr(ZipInfo(key), code, compress_type=ZIP_DEFLATED)


def kernel(source, before, after):
    return patch(
        source,
        [
            (before, after),
            (
                '    presence = find("presence/receipt.json", pins["presence"])',
                """    extra = {
        "ancestors": find("identity.json", pins["parent"], "parent"),
        "completion": find("identity.json", pins["completion"], "completion"),
        "drawn": find("inventory.json", pins["drawn"], "drawn"),
    }
    presence = find("presence/receipt.json", pins["presence"])""",
            ),
            (
                "return reader, presence, physical, residual, inverse, doc, test",
                "return reader, presence, physical, residual, inverse, extra, doc, test",
            ),
            ("inverse, doc, root):", "inverse, extra, doc, root):"),
            (
                "    for name in sorted(entries):",
                """    for name, source in extra.items():
        if name not in entries:
            raise ValueError("unrequested writer mount " + name)
        (root / name).symlink_to(source.resolve())
    for name in sorted(entries - extra.keys()):""",
            ),
            ("inverse, doc, test = paths(", "inverse, extra, doc, test = paths("),
            ("inverse, doc, Path(work)", "inverse, extra, doc, Path(work)"),
        ],
    )


def build(stage):
    prior = json.loads(verified(SCALAR / "release.json", SEAL))
    source = SCALAR / "reader"
    doc = json.loads(verified(source / "manifest.json", prior["manifest"]))
    pins = doc["pins"]
    reader = stage / "reader"
    dataset = stage / "delivery/reader"
    notebook = stage / "delivery/kernel"
    for folder in (reader, dataset, notebook):
        folder.mkdir(parents=True)
    extras = {}
    for folder, (origin, key, pin, stamp) in EXTRA.items():
        rec = json.loads(verified(ROOT / origin / "receipt.json", stamp))
        require(pin == (rec["files"]["inventory.json"] if key == "drawn" else rec[key]), "wrong asset")
        pins[key] = pin
        extras[folder] = dict(id=rec.get("identity", rec.get("id")), members=rec["members"], receipt=stamp)
        doc["sizes"].update({folder + "/" + k: v for k, v in rec["members"].items()})
    for name, pin in (
        ("reader.pt", pins["reader"]),
        ("products.npy", pins["products"]),
        ("density/receipt.json", pins["density"]),
        ("density/density.npz", product.upstream.selection_production.TABLE),
    ):
        product.upstream.transfer(source / name, reader / name, pin)
    stage_code(verified(source / "serve.zip", pins["source"]), reader / "serve.zip")
    entry = replace_once(
        verified(source / "run.py", pins["launcher"]), b"observed_product_runtime", b"observed_writer_runtime"
    )
    compile(entry, "run.py", "exec")
    (reader / "run.py").write_bytes(entry)
    checks = {str(f.relative_to(reader)): digest(f) for f in reader.rglob("*") if f.is_file()}
    pins.update(source=checks["serve.zip"], launcher=checks["run.py"], writer="external")
    doc["sizes"].update({k: (reader / k).stat().st_size for k in checks})
    delivery.write(reader / "manifest.json", doc)
    manifest = checks["manifest.json"] = digest(reader / "manifest.json")
    config = json.loads((SCALAR / "delivery/reader/dataset-metadata.json").read_bytes())
    require(config["id"] == prior["reader"]["id"], "wrong parent dataset")
    name = product.version(dataset, "joint", config)
    archive = dataset / "reader.tar"
    shared = delivery.archive(reader, archive, checks)
    asset = dict(
        id=name,
        shared=shared,
        members=delivery.verify_archive(archive, checks),
        sha256=digest(archive),
        archive=archive.stat().st_size,
    )
    old = SCALAR / "delivery/kernel"
    meta = json.loads(verified(old / "kernel-metadata.json", prior["kernel"]))
    require(
        meta["dataset_sources"][-1] == prior["reader"]["id"]
        and meta["is_private"]
        and meta["enable_gpu"]
        and not meta["enable_internet"],
        "unrecognized deployment",
    )
    body = kernel(verified(old / meta["code_file"], prior["script"]), prior["manifest"], manifest)
    slug = delivery.LABEL + "writer"
    meta["dataset_sources"][-1:] = [name, *(x["id"] for x in extras.values())]
    meta.update(id=meta["id"].split("/")[0] + "/" + slug, title=slug, code_file="observed_writer.py")
    script = notebook / meta["code_file"]
    compile(body, str(script), "exec")
    script.write_bytes(body)
    delivery.write(notebook / "kernel-metadata.json", meta)
    return dict(
        parent=SEAL,
        reader=asset,
        inverse=prior["inverse"],
        catalog=prior["catalog"],
        extras=extras,
        manifest=manifest,
        script=digest(script),
        kernel=digest(notebook / "kernel-metadata.json"),
        producer=digest(__file__),
    )


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "release"
        with usage.Scope() as scope:
            report = build(stage)
        report.update(scope=scope.report(), usage=usage.process())
        delivery.write(stage / "release.json", report)
        require(not RELEASE.exists(), "release exists")
        stage.rename(RELEASE)
        print(digest(RELEASE / "release.json"), report)
