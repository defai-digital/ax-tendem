"""Time frozen Qwen4 drafters on fresh native-format ToolACE requests."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compact_mtp import digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from native_pair import invoke, write
from native_task_crossover import validate_comparators
from native_tool_panel import functions, native_requests
from suffix_comparators import crossover
from suffix_student import lookup, prepare, replay
from toolcall_panel import CONFIRMATION, SOURCE, eligible, load_plan
from toolcall_structure import call_blocks, status

PANEL = "19a5b081852f0f50616413e797cb781dfafce353f5f9bfdcbf242f55c45ad09d"
SUFFIX = "b7ced2a863e194f4805a9694f8daf97f5833e837bea1c7e447ad24500484d26d"


def select(source, plan, confirmation, tokenizer):
    if digest(source) != SOURCE:
        raise ValueError("unexpected ToolACE source")
    items = json.loads(source.read_bytes())
    used = [c for split in load_plan(plan).values() for c in split]
    used.extend(load_plan(confirmation, CONFIRMATION))
    names = {name for c in used for name in c["tools"]}
    prompts = {items[c["id"]]["conversations"][0]["value"].casefold() for c in used}
    cases = []
    for i, prompt, _, tools, reference in eligible(items):
        if prompt.casefold() in prompts or not names.isdisjoint(tools):
            continue
        rows, _ = native_requests([{"id": i}], items, tokenizer, cap=128)
        if not rows:
            continue
        cases.append(dict(rows[0], tools=tools, reference=reference))
        prompts.add(prompt.casefold())
        names.update(tools)
        if len(cases) == 32:
            return cases
    raise ValueError("insufficient independent native prompts")


def run(
    engine,
    comparator,
    target,
    public,
    tendem,
    four,
    suffix,
    source,
    plan,
    confirmation,
    output,
):
    from transformers import AutoTokenizer

    validate_target(target)
    validate_comparators(public, tendem)
    if (
        digest(suffix) != SUFFIX
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
    ):
        raise ValueError("unexpected suffix table or MTP")
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    cases = select(source, plan, confirmation, tk)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "plan.json", cases)
    if digest(output / "plan.json") != PANEL:
        raise ValueError("replication requests differ before timing")
    direct = invoke(engine, target, ["direct"], [c["request"] for c in cases], False)
    refs = [r["token_ids"] for r in direct]
    write(output / "reference.json", refs)
    arms = {
        "direct": (engine, ["direct"], False),
        "public": (comparator, ["public", public], False),
        "suffix": (engine, ["suffix-copy", suffix], True),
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

    grade(output, source, target, suffix)


def grade(output, source, target, suffix, *, plan_sha=PANEL):
    from transformers import AutoTokenizer

    if digest(source) != SOURCE or digest(suffix) != SUFFIX:
        raise ValueError("unexpected source or baseline table")
    live = output / "live"
    summary = json.loads((live / "summary.json").read_bytes())
    for name, sha in summary["raw_sha256"].items():
        if digest(live / name) != sha:
            raise ValueError("timing archive differs")
    cases = json.loads((live / "plan.json").read_bytes())
    if (
        digest(live / "plan.json") != digest(output / "plan.json")
        or digest(output / "plan.json") != plan_sha
    ):
        raise ValueError("expected the frozen native replication plan")
    refs = json.loads((output / "reference.json").read_bytes())
    items = json.loads(source.read_bytes())
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    table = {tuple(k): v for k, v in json.loads(suffix.read_bytes())["entries"]}
    outcomes = {}
    for i, arm in enumerate(summary["order"]):
        rows = json.loads((live / f"{i}-{arm}.json").read_bytes())
        grades = []
        for case, ref, row in zip(cases, refs, rows, strict=True):
            item = items[int(case["id"])]
            schemas = {
                f["function"]["name"]: f["function"]["parameters"]
                for f in functions(item)
            }
            ids = row["token_ids"]
            if arm in ("direct", "suffix", "mtp") and ids != ref:
                raise ValueError("unexpected native output")
            if arm == "suffix":
                check_schedule(case["request"], ref, row, table, preferred=None)
            text = tk.decode(ids, skip_special_tokens=False)
            grades.append(
                {
                    "id": case["id"],
                    "exact_direct": ids == ref,
                    "strict": status(case["reference"], text, schemas, "native"),
                    "blocks": status(
                        case["reference"], call_blocks(text), schemas, "native"
                    ),
                }
            )
        outcomes[f"{i}-{arm}"] = {
            "counts": {
                k: dict(Counter(r[k] for r in grades)) for k in ("strict", "blocks")
            },
            "rows": grades,
        }
    steps = prepare([(c["request"], ref) for c, ref in zip(cases, refs, strict=True)])
    write(output / "coverage.json", coverage(steps, table))
    write(output / "quality.json", outcomes)


def coverage(steps, table):
    totals = Counter()
    oracle = []
    category = {
        (True, True): "both",
        (True, False): "local_only",
        (False, True): "table_only",
        (False, False): "neither",
    }
    for cap, rows in steps:
        choices = []
        for pos, (history, copy, gold) in enumerate(rows):
            learned = lookup(history, table)
            correct = None
            if pos + 2 < cap and gold is not None:
                local_hit = copy == gold
                learned_hit = learned == gold
                totals[category[local_hit, learned_hit]] += 1
                if local_hit or learned_hit:
                    correct = gold
            choices.append((history, correct, gold))
        oracle.append((cap, choices))
    best = replay(oracle, {})
    return {
        "eligible_positions": sum(totals.values()),
        "coverage": dict(totals),
        "minimum_rounds": best["rounds"],
        "oracle_accepted": best["accepted"],
    }


def check_schedule(request, ref, row, table, preferred):
    check = replay(prepare([(request, ref)]), table, preferred=preferred)
    if row["token_ids"] != ref or any(
        row["stats"][k] != check[k]
        for k in ("rounds", "copied", "proposed", "accepted")
    ):
        raise ValueError("output or suffix counters differ from replay")
    return check


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "engine",
        "comparator",
        "target",
        "public",
        "tendem",
        "four",
        "suffix",
        "source",
        "plan",
        "confirmation",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
