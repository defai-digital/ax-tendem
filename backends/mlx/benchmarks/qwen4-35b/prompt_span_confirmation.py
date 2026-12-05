"""Time the span policies on six fresh edits with pinned, behavior-tested references."""

import argparse
import json
from pathlib import Path

from compact_handoff import counts
from compact_mtp import HERE, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from feature_prefix_copy import PARENT
from native_pair import invoke, write
from native_task_crossover import measure_tasks
from original512_affine4 import Q4
from prompt_spans import check_branches, replay
from repository_edits import TOKENIZER, prepare, reference_ast
from transformers import AutoTokenizer

PANEL = "6893c089180c1632f2a5d8985fd6dee652178c3e1b42a726a4e7f5e5c58a9b53"
SOURCE = HERE / "prompt-span-edits.json"


def reviewed_function(code, name):
    """Load the local reference or a hand-reviewed alternative for fixture testing."""
    namespace = {
        "__builtins__": {
            "dict": dict,
            "min": min,
            "max": max,
            "len": len,
            "range": range,
        }
    }
    exec(code, namespace)  # noqa: S102
    return namespace[name]


def check_fixtures(source=SOURCE, expected_digest=PANEL):
    if digest(source) != expected_digest:
        raise ValueError("unexpected reference code")
    for case in json.loads(source.read_bytes()):
        for field in ("before", "expected"):
            fn = reviewed_function(case[field], case["id"])
            passed = []
            for args, expected in case["tests"]:
                try:
                    actual = fn(*args)
                except (ValueError, KeyError):
                    passed.append(False)
                else:
                    passed.append(actual == expected)
            if all(passed) != (field == "expected"):
                raise ValueError(f"behavioral fixtures do not distinguish {case['id']}")


def run(
    engine, compatible_engine, target, four, parent, public, tendem, span_audit, output
):
    validate_target(target)
    check_fixtures()
    if (
        digest(target / "tokenizer.json") != TOKENIZER
        or digest(parent / "token_fit.safetensors") != PARENT
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
    ):
        raise ValueError("unexpected tokenizer or native checkpoint")
    baseline = json.loads(span_audit.read_bytes())
    if len(baseline["probes"]) != 34 or len(baseline["cap_requests"]) != 136:
        raise ValueError("expected the complete 17-task span audit")
    raw = invoke(
        engine, target, ["prompt-span-audit-deferred"], baseline["probes"], True
    )
    check_branches(raw)
    if raw != baseline["branches"]:
        raise ValueError(
            "deferred verifier differs from staged checkpoints or continuation tokens"
        )
    cap_rows = invoke(
        engine, target, ["prompt-span2-deferred"], baseline["cap_requests"], True
    )
    for r, ref, old, req in zip(
        cap_rows,
        baseline["cap_direct"],
        baseline["cap_span"],
        baseline["cap_requests"],
        strict=True,
    ):
        if (
            r["token_ids"] != ref["token_ids"]
            or counts(r) != counts(old)
            or counts(r) != replay(req, r["token_ids"], 2)
        ):
            raise ValueError("deferred verifier differs on a boundary request")
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    cases = prepare(tokenizer, path=SOURCE, panel_digest=PANEL)
    old = {tuple(c["request"]["token_ids"]) for c in prepare(tokenizer)}
    for c in cases:
        ids = tuple(c["request"]["token_ids"])
        if ids in old:
            raise ValueError("repeated code-edit request")
        old.add(ids)
    args = {
        "direct": ["direct"],
        "public": ["public", public],
        "feature-span2": ["feature-prompt-span2", parent],
        Q4: [Q4, four],
        "tendem": ["tendem", tendem],
        "copy-only": ["target-copy", "234"],
        "prompt-span2": ["prompt-span2"],
        "deferred": ["prompt-span2-deferred"],
    }
    measure_tasks(
        engine,
        compatible_engine,
        target,
        cases,
        tokenizer,
        args,
        "prompt-span2",
        PANEL,
        output,
        additional_native=("feature-span2", "copy-only", "deferred"),
        grader=reference_ast,
        proposal_widths={"prompt-span2": 2, "feature-span2": 2, "deferred": 2},
        extra_comparisons=(
            ("prompt-span2", "copy-only"),
            ("feature-span2", "prompt-span2"),
            ("deferred", "prompt-span2"),
            ("deferred", "copy-only"),
        ),
    )
    summary = json.loads((output / "summary.json").read_bytes())
    hashes = summary["raw_sha256"]
    for arm in ("prompt-span2", "deferred"):
        launches = [n for n in hashes if n.endswith(f"-{arm}.json")]
        if len(launches) != 2:
            raise ValueError("missing confirmation launch")
        for name in launches:
            rows = archived(output / name, hashes[name])
            for case, row in zip(cases, rows, strict=True):
                if counts(row) != replay(case["request"], row["token_ids"], 2):
                    raise ValueError(
                        f"proposal schedule mismatch on {arm} {case['id']}"
                    )
    write(
        output / "deferred-audit.json",
        {"reference_sha256": digest(span_audit), "branches": raw, "cap_rows": cap_rows},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for n in (
        "engine",
        "compatible-engine",
        "target",
        "four",
        "parent",
        "public",
        "tendem",
        "span-audit",
        "output",
    ):
        parser.add_argument("--" + n, type=Path, required=True)
    run(**vars(parser.parse_args()))
