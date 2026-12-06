"""Time the fitted two-entry fallback against schema, direct and Qwen native MTP."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from compact_mtp import INDEX, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from native_pair import write
from native_tool_budget_audit import REFERENCE as LONG_REFERENCE
from native_tool_candidates import fragment_ids, simulate, transitions
from native_tool_context import LONG_PLAN
from native_tool_panel import functions
from native_tool_replication import PANEL
from original512_prepacked import measure
from suffix_abstention import COUNTERS
from suffix_precedence import SUFFIX
from toolcall_panel import SOURCE

FROZEN_PAIRS = [[40, 3172], [510, 15704]]
SHORT_REFERENCE = "cbfb2f6ef3d186e0e835f49a42446665381ddd4a8e9ad159e5c8e9f410c5d2f6"


def predicted_counts(req, ids, table, fragments, anchors):
    cap, rows = transitions(req, ids, table, fragments)
    augmented = []
    for i, (base, width, schema, gold, copied) in enumerate(rows):
        fallback = schema if width >= 4 and schema is not None else anchors.get(ids[i])
        augmented.append((base, 1, fallback, gold, copied))
    return simulate(cap, augmented, 1)


def frozen_pairs(report):
    selected = report["selected"]["table"]
    support = report["gates"]["table"]
    if selected not in support:
        raise ValueError("live timing requires a support-selected anchor table")
    pairs = [[k, report["table"][str(k)]] for k in support[selected]]
    if pairs != FROZEN_PAIRS:
        raise ValueError("the fitted anchor pairs changed")
    return pairs


def run(engine, target, source, model, screen, short, long, four, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "timing"
        measure_and_check(
            engine, target, source, model, screen, short, long, four, staged
        )
        staged.rename(output)


def measure_and_check(
    engine, target, source, model, screen, short, long, four, output
):
    from transformers import AutoTokenizer

    validate_target(target)
    if (
        digest(source) != SOURCE
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
    ):
        raise ValueError("unexpected teacher source or native MTP")
    report = json.loads(screen.read_bytes())
    pairs = frozen_pairs(report)
    table = {tuple(k): v for k, v in archived(model, SUFFIX)["entries"]}
    items = json.loads(source.read_bytes())
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    cases, direct = [], []
    counts = {"schema": [], "anchors": []}
    for label, study, plan, ref in (
        ("short", short, PANEL, SHORT_REFERENCE),
        ("larger", long, LONG_PLAN, LONG_REFERENCE),
    ):
        for case, ids in zip(
            archived(study / "plan.json", plan),
            archived(study / "reference.json", ref),
            strict=True,
        ):
            req = case["request"]
            fragments = fragment_ids(functions(items[int(case["id"])]), tk)
            cases.append(
                dict(case, panel=label, request=dict(req, schema_fragments=fragments))
            )
            direct.append({"token_ids": ids})
            for arm, mapping in (("schema", {}), ("anchors", dict(pairs))):
                counts[arm].append(
                    predicted_counts(req, ids, table, fragments, mapping)
                )
    output.mkdir(parents=True, exist_ok=False)
    anchors = output / "anchors.json"
    write(
        anchors,
        {
            "schema": "ax-tendem.qwen4-suffix.v1",
            "target_index": INDEX,
            "width": 5,
            "entries": [([k], v) for k, v in pairs],
        },
    )
    write(output / "expected.json", counts)
    arms = {
        "direct": ["direct"],
        "schema": ["schema-tools-direct", model],
        "anchors": ["schema-tool-anchors", model, anchors],
        "mtp": ["original512-affine4", four],
    }
    live = output / "live"
    measure(
        engine,
        target,
        cases,
        direct,
        None,
        tuple(arms),
        arms,
        [("anchors", arm) for arm in arms if arm != "anchors"],
        live,
        omit_request_fields={
            "direct": ("schema_fragments",),
            "mtp": ("schema_fragments",),
        },
    )
    report = json.loads((live / "summary.json").read_bytes())
    for n, arm in enumerate(report["launch_order"]):
        if arm in counts:
            name = f"{n}-{arm}.json"
            rows = archived(live / name, report["raw_sha256"][name])
            for row, expected in zip(rows, counts[arm], strict=True):
                if any(row["stats"][k] != expected[k] for k in COUNTERS):
                    raise ValueError(f"serving decisions differ from replay in {name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "engine",
        "target",
        "source",
        "model",
        "screen",
        "short",
        "long",
        "four",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
