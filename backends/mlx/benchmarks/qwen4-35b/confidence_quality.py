"""Score the observed complete MBPP functions using reviewed local implementations."""

import argparse
import ast
import cmath
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from compact_mtp import digest
from compact_prepacked_study import archived
from confidence_comparators import PLAN
from native_pair import write
from repository_edits import TOKENIZER


def power(a, b):
    result = 1
    for _ in range(b):
        result *= a
    return result


def add_nested_tuples(left, right):
    return tuple(
        tuple(sum(pair) for pair in zip(i, j, strict=False))
        for i, j in zip(left, right, strict=False)
    )


def change_date_format(dt):
    y, m, d = dt.split("-")
    return f"{d}-{m}-{y}"


# Each entry identifies the reviewed decoded AST and reproduces its behavior on literal fixtures.
REVIEWED = {
    "angle_complex": (
        "15eb9fcb830f81b03ade9cbfed8d0525a3f34fe0d5d56cecadbf3185bc0651f1",
        lambda a, b: math.atan2(b, a),
    ),
    "power": (
        "e6db17e7cce4c4aee3575b50c1ef43a4f345049475699c3deaf6dbdfa8ce4c37",
        power,
    ),
    "convert": (
        "4f4182fbbf276c3994e3c1b0f4160c5f7944bfd023d2f4bfda97905eed55a429",
        lambda numbers: [(abs(z), cmath.phase(z)) for z in numbers],
    ),
    "add_nested_tuples": (
        "75358f2d7eb807d9a47e3f94a08372786472dbe0158a1440376d136042eecd22",
        add_nested_tuples,
    ),
    "check_tuplex": (
        "57bb6e47e4ad9bcea7b1242dd247103991aac80657b3180543fc87073614af58",
        lambda tuplex, tuple1: tuple1 in tuplex,
    ),
    "sum_of_digits": (
        "32e6c3e3f4d9a40425adc8816ee7873363650b4b9c9bf01c926b2ebc8bdb0600",
        lambda nums: [sum(int(d) for d in str(n)) for n in nums],
    ),
    "neg_nos": (
        "45682f17288ab1c335b4f5565725d8fb37a0318f4ed9fe00b79f107de9d21bda",
        lambda nums: [x for x in nums if x < 0],
    ),
    "upper_ctr": (
        "a1b01b625301a25679827d8a772903040972cc1975394f740085ded5ab92928c",
        lambda text: sum(ch.isupper() for ch in text),
    ),
    "change_date_format": (
        "7f675ec18e9cff334d3453f19b2fe1f77385976e392e1bb806896c2c8664f69e",
        change_date_format,
    ),
    "extract_freq": (
        "c35fab6f4fbd4b483a6d9217b4a32531bee5c8366a744c2891995d5126d881cb",
        lambda items: len(Counter(items)),
    ),
    "rectangle_area": (
        "a3eee17633785a9716b4c8b4d461007178581493342a7876b00b84fa9dd173fb",
        lambda length, b: length * b,
    ),
}


def check_example(example, name, fn):
    (stmt,) = ast.parse(example).body
    if not isinstance(stmt, ast.Assert):
        raise TypeError("expected MBPP assertion")
    expr = stmt.test
    if (
        isinstance(expr, ast.Compare)
        and len(expr.ops) == 1
        and isinstance(expr.ops[0], ast.Eq)
    ):
        call, expected = expr.left, ast.literal_eval(expr.comparators[0])
        close = False
    elif (
        isinstance(expr, ast.Call)
        and ast.unparse(expr.func) == "math.isclose"
        and len(expr.args) == 2
        and len(expr.keywords) == 1
        and expr.keywords[0].arg == "rel_tol"
        and ast.literal_eval(expr.keywords[0].value) == 0.001
    ):
        call, expected = expr.args[0], ast.literal_eval(expr.args[1])
        close = True
    else:
        raise ValueError("unrecognized example in the pinned MBPP panel")
    if (
        not isinstance(call, ast.Call)
        or not isinstance(call.func, ast.Name)
        or call.func.id != name
        or call.keywords
    ):
        raise ValueError("unexpected MBPP function call")
    args = [ast.literal_eval(arg) for arg in call.args]
    try:
        result = fn(*args)
        return (
            math.isclose(result, expected, rel_tol=0.001)
            if close
            else result == expected
        )
    except (TypeError, ValueError):
        return False


def run(live, tokenizer, source, output):
    from pyarrow import ipc
    from tokenizers import Tokenizer

    if (
        digest(tokenizer) != TOKENIZER
        or digest(source)
        != "6c9863a9ff3f38516ecc59837f0cbdd0eca9bc3b474c2eb6d2d29f0449c30f1b"
    ):
        raise ValueError("unexpected tokenizer or MBPP test source")
    tasks = {r["task_id"]: r for r in ipc.open_stream(source).read_all().to_pylist()}
    cases = archived(live / "plan.json", PLAN)
    hashes = json.loads((live / "summary.json").read_bytes())["raw_sha256"]
    refs = archived(live / "0-direct.json", hashes["0-direct.json"])
    tok = Tokenizer.from_file(str(tokenizer))
    quality = {}
    for c, v in zip(cases, refs, strict=True):
        name = c["name"]
        text = tok.decode(v["token_ids"]).strip()
        tests = tasks[int(c["id"].removeprefix("mbpp-"))]["test_list"]
        completed = text.startswith("```python\n") and text.endswith("\n```")
        passed = [False] * len(tests)
        if completed:
            tree = ast.parse(text.removeprefix("```python\n").removesuffix("\n```"))
            sha = hashlib.sha256(ast.dump(tree).encode()).hexdigest()
            if name not in REVIEWED or sha != REVIEWED[name][0]:
                raise ValueError(f"unreviewed completion for {name}")
            passed = [check_example(test, name, REVIEWED[name][1]) for test in tests]
        quality[c["id"]] = {
            "complete_fenced_function": completed,
            "at_cap": len(v["token_ids"]) == c["request"]["max_new_tokens"],
            "passed": passed,
        }
    write(output, quality)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("live", "tokenizer", "source", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
