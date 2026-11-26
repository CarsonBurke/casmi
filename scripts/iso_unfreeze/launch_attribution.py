"""Attribute Kineto launch counts using runtime correlation and autograd sequences."""
from __future__ import annotations

import argparse
import gzip
import heapq
import json
from collections import defaultdict
from pathlib import Path


def events(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        event = None
        for line in stream:
            if line == "  {\n":
                event = [line]
            elif event is not None:
                event.append(line)
                if line.rstrip() in ("  },", "  }"):
                    yield json.loads("".join(event).rstrip(",\n"))
                    event = None


def source(name):
    return name.rsplit("/src/casmi/", 1)[-1]


def group(name):
    names = (
        ("omni/structure.py", "backbone/structure"),
        ("omni/query.py", "backbone/query"),
        ("omni/emission.py", "backbone/emission"),
        ("omni/readout.py", "backbone/readout"),
        ("gpumatch.py", "backbone/match"),
        ("isoformer/backbone.py", "backbone/layout"),
        ("isoformer/intensity.py", "isoformer/intensity"),
        ("isoformer/model.py", "isoformer/model"),
        ("isoformer/library", "isoformer/library"),
        ("isoformer/train_s3.py", "objective"),
        ("optim.py", "update"),
        ("training.py", "update"),
    )
    for path, label in names:
        if path in name:
            return label
    return None


def attribute(path):
    queries = defaultdict(list)
    spans = defaultdict(list)
    device = defaultdict(float)
    kernel_names = {}
    phases = []
    for event in events(path):
        if event.get("ph") != "X":
            continue
        name, cat = event["name"], event.get("cat")
        args = event.get("args", {})
        if cat == "kernel":
            device[args.get("correlation")] += event["dur"]
            kernel_names[args.get("correlation")] = name.split("<", 1)[0]
        elif cat in ("cuda_runtime", "cuda_driver") and "LaunchKernel" in name:
            queries[event["tid"]].append((event, "launch"))
        elif cat in ("cuda_runtime", "cuda_driver") and "Synchronize" in name:
            queries[event["tid"]].append((event, "sync"))
        elif name.startswith("autograd::engine::evaluate_function: "):
            spans[event["tid"]].append((event, "backward"))
        elif cat == "cpu_op" and "Sequence number" in args and args.get("Fwd thread id") == 0:
            queries[event["tid"]].append((event, "forward"))
        elif cat == "python_function" and (name.startswith("casmi/") or "/src/casmi/" in name):
            spans[event["tid"]].append((event, "frame"))
        elif cat == "user_annotation" and name.startswith("replay/"):
            phases.append(event)

    launches = []
    syncs = defaultdict(int)
    origins = {}
    for tid, thread in queries.items():
        ordered = sorted(spans[tid], key=lambda pair: pair[0]["ts"])
        active = {}
        expires = []
        i = 0
        for event, kind in sorted(thread, key=lambda pair: pair[0]["ts"]):
            t = event["ts"]
            while i < len(ordered) and ordered[i][0]["ts"] <= t:
                frame, role = ordered[i]
                active[i] = (frame["dur"], i, frame, role)
                heapq.heappush(expires, (frame["ts"] + frame["dur"], i))
                i += 1
            while expires and expires[0][0] <= t:
                _, expired = heapq.heappop(expires)
                del active[expired]
            sites = sorted(active.values())
            context = [source(e["name"]) for _, _, e, role in sites if role == "frame"]
            phase = next((e["name"] for e in phases if e["ts"] <= t < e["ts"] + e["dur"]), "outside")
            origin = next((group(s) for s in context if group(s)), "unknown")
            label = context[0] if context else "unknown"
            detected = [s for s in context if group(s) == origin and origin != "unknown"]
            if detected:
                label = detected[0]
                if origin == "backbone/structure":
                    label = context[0]
            key = event.get("args", {}).get("Sequence number")
            if kind == "forward":
                if key not in origins or event["dur"] > origins[key][0]:
                    origins[key] = (event["dur"], origin, label, event["ts"])
            elif kind == "sync":
                key = next((e.get("args", {}).get("CallFrom") for _, _, e, _ in sites
                            if e.get("args", {}).get("CallFrom", "").startswith("casmi/")), label)
                syncs[f"{event['name']} {key}"] += 1
            else:
                backward = next((e for _, _, e, role in sites if role == "backward"), None)
                launches.append((event, phase, origin, label, backward))

    def totals(rows):
        return {k: {"launches": n, "cuda_ms": round(us / 1000, 3)}
                for k, (n, us) in sorted(rows.items(), key=lambda item: -item[1][0])}

    by_module = defaultdict(lambda: [0, 0.])
    by_site = defaultdict(lambda: [0, 0.])
    by_kernel = defaultdict(float)
    for e, phase, module, label, backward in launches:
        if backward is not None:
            key = backward.get("args", {}).get("Sequence number")
            fwd = origins.get(key)
            if fwd is not None and fwd[3] < backward["ts"]:
                _, module, label, _ = fwd
            elif module == "unknown":
                module, label = "backward/unmapped", backward["name"].split(": ", 1)[-1]
        if phase == "replay/update":
            module = "update"
        correlation = e.get("args", {}).get("correlation")
        duration = device[correlation]
        by_kernel[(module, kernel_names.get(correlation, "(no kernel)"))] += duration
        for table, key in ((by_module, module), (by_site, f"{phase} {label}")):
            table[key][0] += 1
            table[key][1] += duration
    kernels = sorted(by_kernel.items(), key=lambda row: -row[1])[:40]
    return {"launches": len(launches), "modules": totals(by_module), "sites": totals(by_site),
            "synchronizations": dict(syncs),
            "top_kernels": [[*key, round(us / 1000, 3)] for key, us in kernels]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(attribute(args.trace), indent=2) + "\n")


if __name__ == "__main__":
    main()
