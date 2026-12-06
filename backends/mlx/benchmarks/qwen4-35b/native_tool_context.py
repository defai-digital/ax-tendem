"""Measure frozen Qwen4 routes on fresh tool queries with longer native prompts."""

import argparse
import json
from pathlib import Path

from compact_mtp import digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from native_pair import invoke, write
from native_task_crossover import validate_comparators
from native_tool_candidates import fragment_ids, simulate, transitions
from native_tool_panel import functions, native_requests
from native_tool_replication import PANEL, grade
from suffix_comparators import crossover
from suffix_precedence import SUFFIX
from toolcall_panel import CONFIRMATION, SOURCE, eligible, load_plan

LONG_PLAN = "e373516b005cc18f3ef3791bdae3f4c0360e19f9ea01e8db105ce04af3b392e2"


def select(source, target, plan, confirmation, prior, output):
    from transformers import AutoTokenizer

    if digest(source) != SOURCE:
        raise ValueError("unexpected tool dataset")
    items = json.loads(source.read_bytes())
    used = [c for part in load_plan(plan).values() for c in part]
    used.extend(load_plan(confirmation, CONFIRMATION))
    used.extend(archived(prior, PANEL))
    names = {n for c in used for n in c["tools"]}
    users = {items[int(c["id"])]["conversations"][0]["value"].casefold() for c in used}
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    result = []
    for i, user, _, tools, reference in eligible(items):
        if user.casefold() in users or not names.isdisjoint(tools):
            continue
        rows, _ = native_requests(
            [{"id": i}], items, tokenizer, cap=128, context_limit=2048
        )
        if not rows or len(rows[0]["request"]["token_ids"]) < 1024:
            continue
        result.append(
            dict(rows[0], panel="long-tools", tools=tools, reference=reference)
        )
        names.update(tools)
        users.add(user.casefold())
        if len(result) == 16:
            write(output, result)
            return
    raise ValueError("insufficient distinct eligible queries with long tool schemas")


def bench(
    engine, comparator, target, public, tendem, four, model, plan, source, output
):
    validate_target(target)
    validate_comparators(public, tendem)
    if (
        digest(source) != SOURCE
        or digest(model) != SUFFIX
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
    ):
        raise ValueError("unexpected source, Qwen MTP or independent table")
    cases = archived(plan, LONG_PLAN)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "plan.json", cases)
    refs = [
        r["token_ids"]
        for r in invoke(
            engine, target, ["direct"], [c["request"] for c in cases], False
        )
    ]
    write(output / "reference.json", refs)
    arms = {
        "direct": (engine, ["direct"], False),
        "public": (comparator, ["public", public], False),
        "suffix": (engine, ["suffix-copy", model], True),
        "tendem": (comparator, ["tendem", tendem], False),
        "mtp": (engine, ["original512-affine4", four], True),
    }
    crossover(
        arms,
        cases,
        refs,
        [("suffix", a) for a in arms if a != "suffix"],
        target,
        output / "live",
        measure_memory=True,
    )
    grade(output, source, target, model, plan_sha=LONG_PLAN)

    schema_replay(target, model, source, output)


def schema_replay(target, model, source, study):
    """Apply the already selected v0.3.42 schema rule on the new direct histories."""
    from transformers import AutoTokenizer

    if digest(source) != SOURCE:
        raise ValueError("unexpected tool source")
    cases = archived(study / "plan.json", LONG_PLAN)
    refs = json.loads((study / "reference.json").read_bytes())
    table = {tuple(k): v for k, v in archived(model, SUFFIX)["entries"]}
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    items = json.loads(source.read_bytes())
    results = []
    for case, ids in zip(cases, refs, strict=True):
        fragments = fragment_ids(functions(items[int(case["id"])]), tokenizer)
        steps = transitions(case["request"], ids, table, fragments)
        results.append(
            {
                "id": case["id"],
                "baseline": simulate(*steps, 0),
                "schema": simulate(*steps, 4),
            }
        )
    write(study / "schema-replay.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn, keys in [
        (select, "source target plan confirmation prior output"),
        (bench, "engine comparator target public tendem four model plan source output"),
    ]:
        p = sub.add_parser(fn.__name__)
        p.set_defaults(fn=fn)
        for k in keys.split():
            p.add_argument("--" + k, type=Path, required=True)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
