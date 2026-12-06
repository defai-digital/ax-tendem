"""Compare the tool-schema proposal source and direct singleton schedule in one binary."""

import argparse
import json
import time
from pathlib import Path

from compact_mtp import digest, validate_target
from compact_prepacked_study import archived
from native_pair import write
from native_tool_budget_audit import REFERENCE
from native_tool_candidates import fragment_ids, simulate, transitions
from native_tool_context import LONG_PLAN
from native_tool_panel import functions
from original512_prepacked import measure
from suffix_abstention import COUNTERS
from suffix_precedence import SUFFIX
from toolcall_panel import SOURCE


def run(engine, target, source, model, study, output):
    from transformers import AutoTokenizer

    validate_target(target)
    if digest(source) != SOURCE:
        raise ValueError("unexpected tool corpus")
    cases = archived(study / "plan.json", LONG_PLAN)
    refs = archived(study / "reference.json", REFERENCE)
    table = {tuple(k): v for k, v in archived(model, SUFFIX)["entries"]}
    items = json.loads(source.read_bytes())
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    costs, counts = [], {"plain": [], "schema": []}
    for case, ref in zip(cases, refs, strict=True):
        tools = functions(items[int(case["id"])])
        start = time.perf_counter_ns()
        fragments = fragment_ids(tools, tk)
        costs.append(time.perf_counter_ns() - start)
        args = transitions(case["request"], ref, table, fragments)
        for name, width in (("plain", 0), ("schema", 4)):
            counts[name].append(simulate(*args, width))
        case["request"]["schema_fragments"] = fragments

    modes = {
        "old-plain": "schema-control",
        "new-plain": "schema-control-direct",
        "old-schema": "schema-tools",
        "new-schema": "schema-tools-direct",
    }
    pairs = [
        ("new-schema", "old-schema"),
        ("new-schema", "new-plain"),
        ("new-plain", "old-plain"),
        ("old-schema", "old-plain"),
    ]
    output.mkdir(parents=True, exist_ok=False)
    write(output / "fragment-preparation-ns.json", costs)
    write(output / "expected-counters.json", counts)
    live = output / "live"
    measure(
        engine,
        target,
        cases,
        [{"token_ids": ref} for ref in refs],
        None,
        tuple(modes),
        {k: [v, model] for k, v in modes.items()},
        pairs,
        live,
    )
    summary = json.loads((live / "summary.json").read_bytes())
    for n, arm in enumerate(summary["launch_order"]):
        name = f"{n}-{arm}.json"
        rows = archived(live / name, summary["raw_sha256"][name])
        for row, expected in zip(rows, counts[arm.split("-")[1]], strict=True):
            if any(row["stats"][k] != expected[k] for k in COUNTERS):
                raise ValueError(f"proposal counts differ in {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "source", "model", "study", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    run(**vars(parser.parse_args()))
