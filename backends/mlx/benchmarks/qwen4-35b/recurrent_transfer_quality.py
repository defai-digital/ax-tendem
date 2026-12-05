"""Compare transfer outputs with reviewed Python ASTs and exercise their published examples."""

import argparse
import ast
import inspect
import json
from pathlib import Path

from compact_mtp import digest
from compact_prepacked_study import archived
from native_pair import write
from recurrent_student_live import SOURCE, TRANSFER
from repository_edits import TOKENIZER
from tokenizers import Tokenizer


# Reviewed implementations corresponding to observed responses. Never execute decoded model text.
def event_pairs(events):
    stack = []
    pairs = []
    for i, event in enumerate(events):
        if event == "open":
            stack.append(i)
        elif event == "close":  # noqa: SIM102 - preserve the reviewed response AST
            if stack:
                pairs.append([stack.pop(), i])
    return pairs


def cap_changes(xs, limit):
    if not xs:
        return []
    result = [xs[0]]
    for val in xs[1:]:
        prev = result[-1]
        diff = val - prev
        if diff > limit:
            diff = limit
        elif diff < -limit:
            diff = -limit
        result.append(prev + diff)
    return result


def split_fares(fares, cap):
    result = []
    remaining = cap
    for fare in fares:
        if remaining <= 0:
            result.append(0)
        elif fare <= remaining:
            result.append(fare)
            remaining -= fare
        else:
            result.append(remaining)
            remaining = 0
    return result


def stable_badges(names):
    seen = {}
    result = []
    for name in names:
        if name not in seen:
            seen[name] = len(seen) + 1
        result.append(seen[name])
    return result


def stride_totals(values, width):
    buckets = [0] * width
    for i, v in enumerate(values):
        buckets[i % width] += v
    return buckets


def grade(text, task):
    raw = text.strip()
    wrapped = raw.startswith("```python\n") and raw.endswith("\n```")
    body = raw[len("```python\n") : -len("\n```")] if wrapped else raw
    result = {
        "fenced": raw.startswith("```"),
        "complete_function": False,
        "raw_function": False,
        "reviewed": False,
        "examples": [],
    }
    try:
        tree = ast.parse(body)
    except (SyntaxError, ValueError):
        return result
    if (
        len(tree.body) != 1
        or not isinstance(tree.body[0], ast.FunctionDef)
        or tree.body[0].name != task["function"]
    ):
        return result
    result.update(complete_function=True, raw_function=not wrapped)
    known = {
        f.__name__: f
        for f in (event_pairs, cap_changes, split_fares, stable_badges, stride_totals)
    }
    fn = known.get(task["function"])
    if fn and ast.dump(tree) == ast.dump(ast.parse(inspect.getsource(fn))):
        result.update(
            reviewed=True,
            examples=[fn(*args) == answer for args, answer in task["cases"]],
        )
    return result


def run(live, tokenizer, output):
    if digest(TRANSFER) != SOURCE or digest(tokenizer) != TOKENIZER:
        raise ValueError("unexpected tokenizer or fixtures")
    tokenizer = Tokenizer.from_file(str(tokenizer))
    shas = json.loads((live / "summary.json").read_bytes())["raw_sha256"]
    cases = archived(live / "plan.json", shas["plan.json"])
    tasks = {
        v["id"]: v
        for line in TRANSFER.read_text().splitlines()
        if (v := json.loads(line))
    }
    if {c["id"] for c in cases if c["panel"] == "function-transfer"} != tasks.keys():
        raise ValueError("missing function")
    reports = {}
    for n, h in shas.items():
        if n == "plan.json":
            continue
        rows = archived(live / n, h)
        reports[n] = {
            c["id"]: grade(
                tokenizer.decode(v["token_ids"], skip_special_tokens=False),
                tasks[c["id"]],
            )
            for c, v in zip(cases, rows, strict=True)
            if c["panel"] == "function-transfer"
        }
    write(output, reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("live", "tokenizer", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    run(**vars(p.parse_args()))
