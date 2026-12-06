"""Time the existing independent Qwen4 schedule against native MTP, public DFlash2 and direct."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from calibrate import CONFIG, PARENT
from compact_mtp import INDEX, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from native_anchor_live import FROZEN_PAIRS, predicted_counts
from native_pair import write
from native_request_pointer import validate_tokenizer
from native_request_pointer_holdout import PLAN, check_direct_tokens
from native_tool_candidates import fragment_ids
from native_tool_panel import functions
from suffix_abstention import COUNTERS
from suffix_comparators import crossover
from suffix_precedence import SUFFIX
from toolcall_panel import SOURCE
from toolcall_structure import call_blocks, status


def task_quality(rows, cases, items, tokenizer):
    strict, blocks = Counter(), Counter()
    capped = 0
    for row, case in zip(rows, cases, strict=True):
        item = items[int(case["id"])]
        expected = item["conversations"][1]["value"].strip()
        schemas = {
            tool["function"]["name"]: tool["function"]["parameters"]
            for tool in functions(item)
        }
        tokens = row["token_ids"]
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        strict[status(expected, text, schemas, "native")] += 1
        blocks[status(expected, call_blocks(text), schemas, "native")] += 1
        capped += len(tokens) == case["request"]["max_new_tokens"]
    return {"strict": dict(strict), "blocks": dict(blocks), "at_cap": capped}


def run(engine, comparator, target, public, four, model, source, plan, receipt, output):
    from transformers import AutoTokenizer

    if output.exists():
        raise FileExistsError(output)
    validate_target(target)
    validate_tokenizer(target)
    if (
        digest(public / "model.safetensors") != PARENT
        or digest(public / "config.json") != CONFIG
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
        or digest(source) != SOURCE
    ):
        raise ValueError("unmatched target, tool data or comparator")
    cases = archived(plan, PLAN)
    rec = json.loads(receipt.read_bytes())
    if (
        rec["plan"] != PLAN
        or rec["ids"] != [c["id"] for c in cases]
        or rec["requests"] != [c["request"] for c in cases]
    ):
        raise ValueError(
            "new references do not match the frozen plan and direct engine"
        )
    check_direct_tokens(rec["output_ids"])
    items = json.loads(source.read_bytes())
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    # Check the grader on the pinned target output before starting eight timed launches.
    direct_grade = task_quality(
        [{"token_ids": ids} for ids in rec["output_ids"]], cases, items, tk
    )
    table = {tuple(k): v for k, v in archived(model, SUFFIX)["entries"]}
    counts = []
    for case, ids in zip(cases, rec["output_ids"], strict=True):
        fragments = fragment_ids(functions(items[int(case["id"])]), tk)
        counts.append(
            predicted_counts(case["request"], ids, table, fragments, dict(FROZEN_PAIRS))
        )
        case["request"] = dict(case["request"], schema_fragments=fragments)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "runs"
        staged.mkdir()
        anchors = staged / "anchors.json"
        write(
            anchors,
            {
                "schema": "ax-tendem.qwen4-suffix.v1",
                "target_index": INDEX,
                "width": 5,
                "entries": [([k], v) for k, v in FROZEN_PAIRS],
            },
        )
        arms = {
            "direct": (engine, ["direct"], False),
            "public": (comparator, ["public", public], False),
            "anchors": (engine, ["schema-tool-anchors", model, anchors], True),
            "mtp": (engine, ["original512-affine4", four], True),
        }
        live = staged / "live"
        crossover(
            arms,
            cases,
            rec["output_ids"],
            [("anchors", a) for a in arms if a != "anchors"],
            target,
            live,
            measure_memory=True,
            omit_request_fields={
                a: ("schema_fragments",) for a in arms if a != "anchors"
            },
        )
        summary = json.loads((live / "summary.json").read_bytes())
        for i, arm in enumerate(summary["order"]):
            if arm == "anchors":
                name = f"{i}-{arm}.json"
                for row, pred in zip(
                    archived(live / name, summary["raw_sha256"][name]),
                    counts,
                    strict=True,
                ):
                    if any(row["stats"][k] != pred[k] for k in COUNTERS):
                        raise ValueError("native scheduling differs from replay")
        grades = {}
        for i, arm in enumerate(summary["order"]):
            name = f"{i}-{arm}.json"
            rows = archived(live / name, summary["raw_sha256"][name])
            grades[name] = task_quality(rows, cases, items, tk)
            if arm == "direct" and grades[name] != direct_grade:
                raise ValueError(
                    "measured direct grade differs from the frozen reference"
                )
        write(staged / "quality.json", grades)
        staged.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "engine",
        "comparator",
        "target",
        "public",
        "four",
        "model",
        "source",
        "plan",
        "receipt",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
