"""Measure native tool-fragment proposals including request-local table construction."""

import argparse
import json
import time
from pathlib import Path

from compact_mtp import digest, validate_target
from compact_prepacked_study import archived
from native_pair import write
from native_tool_candidates import fragment_ids, simulate, transitions
from native_tool_panel import functions
from native_tool_replication import PANEL, SUFFIX
from original512_prepacked import measure
from toolcall_panel import SOURCE
from transformers import AutoTokenizer


def run(engine, target, source, model, study, output):
    validate_target(target)
    cases = archived(study / "plan.json", PANEL)
    control = archived(model, SUFFIX)
    if digest(source) != SOURCE:
        raise ValueError("unexpected ToolACE source")
    summary = json.loads((study / "live/summary.json").read_bytes())
    direct = archived(
        study / "live/0-direct.json", summary["raw_sha256"]["0-direct.json"]
    )
    items = json.loads(source.read_bytes())
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    table = {tuple(k): v for k, v in control["entries"]}
    per_request_ns = []
    for c in cases:
        tools = functions(items[int(c["id"])])
        start = time.perf_counter_ns()
        fragments = fragment_ids(tools, tk)
        per_request_ns.append(time.perf_counter_ns() - start)
        c["request"]["schema_fragments"] = fragments
    routes = {"control": ["schema-control", model], "schema": ["schema-tools", model]}
    output.mkdir(parents=True, exist_ok=False)
    write(output / "fragment-preparation-ns.json", per_request_ns)
    measure(
        engine,
        target,
        cases,
        direct,
        None,
        tuple(routes),
        routes,
        [("schema", "control")],
        output / "live",
    )
    summary = json.loads((output / "live/summary.json").read_bytes())
    schedules = {}
    for i, arm in enumerate(summary["launch_order"]):
        rows = json.loads((output / "live" / f"{i}-{arm}.json").read_bytes())
        checked = []
        for c, r, ref in zip(cases, rows, direct, strict=True):
            req = c["request"]
            args = transitions(req, ref["token_ids"], table, req["schema_fragments"])
            counts = simulate(*args, 4 if arm == "schema" else 0)
            if r["token_ids"] != ref["token_ids"] or any(
                counts[k] != r["stats"][k]
                for k in ("rounds", "accepted", "proposed", "copied")
            ):
                raise ValueError("schema policy or target disagrees with CPU replay")
            checked.append(counts)
        schedules[f"{i}-{arm}"] = checked
    write(output / "counters.json", schedules)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "source", "model", "study", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
