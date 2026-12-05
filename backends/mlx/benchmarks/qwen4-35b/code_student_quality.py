"""Grade complete held-out MBPP snippets against reviewed functions and upstream examples."""

import argparse
import ast
import contextlib
import inspect
import io
import json
from pathlib import Path

from compact_mtp import digest
from native_pair import write
from repository_edits import TOKENIZER


# These reviewed functions mirror the target's completed code, including its mistakes.
def freq_count(list1):
    freq = {}
    for item in list1:
        freq[item] = freq.get(item, 0) + 1
    return freq


def max_length(list1):
    return max(list1, key=len)


def test_duplicate(arraynums):
    return len(arraynums) != len(set(arraynums))


def filter_oddnumbers(nums):
    return [num for num in nums if num % 2 != 0]


def start_withp(words):
    return [word for word in words if word.startswith("p")][:2]


def find_remainder(arr, n):
    product = 1
    for num in arr:
        product = (product * num) % n
    return product


def sort_sublists(input_list):
    return [sorted(sublist) for sublist in input_list]


def round_and_sum(list1):
    rounded = [round(x) for x in list1]
    total_sum = sum(rounded)
    print(total_sum * len(list1))


def swap_numbers(a, b):
    return (b, a)


def and_tuples(test_tup1, test_tup2):
    return tuple(x and y for x, y in zip(test_tup1, test_tup2))


def frequency(a, x):
    return a.count(x)


def count(lst):
    return sum(1 for x in lst if x is True)


REVIEWED = {
    f.__name__: f
    for f in (
        freq_count,
        max_length,
        test_duplicate,
        filter_oddnumbers,
        start_withp,
        find_remainder,
        sort_sublists,
        round_and_sum,
        swap_numbers,
        and_tuples,
        frequency,
        count,
    )
}


def grade(text, name, tests):
    raw = text.strip()
    fenced = raw.startswith("```python\n")
    body, fence, tail = (
        raw.removeprefix("```python\n").partition("\n```") if fenced else (raw, "", "")
    )
    result = {
        "raw_function": False,
        "completed": False,
        "reviewed": False,
        "extra_prose": bool(tail.strip()),
        "passed": [False] * len(tests),
    }
    if fenced and not fence:
        return result
    try:
        tree = ast.parse(body)
    except (SyntaxError, ValueError):
        return result
    if (
        len(tree.body) != 1
        or not isinstance(tree.body[0], ast.FunctionDef)
        or tree.body[0].name != name
    ):
        return result
    result.update(completed=True, raw_function=not fenced)
    fn = REVIEWED.get(name)
    if fn is None or ast.dump(ast.parse(inspect.getsource(fn))) != ast.dump(tree):
        return result
    result["reviewed"] = True
    for i, case in enumerate(tests):
        (stmt,) = ast.parse(case).body
        if not isinstance(stmt, ast.Assert) or not isinstance(stmt.test, ast.Compare):
            raise TypeError("unexpected MBPP example")
        comp = stmt.test
        call = comp.left
        if (
            len(comp.ops) != 1
            or not isinstance(comp.ops[0], ast.Eq)
            or not isinstance(call, ast.Call)
            or not isinstance(call.func, ast.Name)
            or call.func.id != name
            or call.keywords
        ):
            raise ValueError("unexpected MBPP assertion")
        args = [ast.literal_eval(v) for v in call.args]
        with contextlib.redirect_stdout(io.StringIO()):
            result["passed"][i] = fn(*args) == ast.literal_eval(comp.comparators[0])
    return result


def run(plan, source, receipt, tokenizer, output):
    from code_student import PLAN
    from compact_mtp import INDEX
    from pyarrow import ipc
    from tokenizers import Tokenizer

    study = json.loads(plan.read_bytes())
    if (
        digest(plan) != PLAN
        or digest(source) != study["file_sha256"]["test"]
        or digest(tokenizer) != TOKENIZER
    ):
        raise ValueError("unexpected MBPP plan, source or tokenizer")
    tasks = study["splits"]["test"]
    data = json.loads(receipt.read_bytes())
    if data["target_index"] != INDEX or data["requests"] != [
        t["request"] for t in tasks
    ]:
        raise ValueError("reference and MBPP test prompts differ")
    rows = {r["task_id"]: r for r in ipc.open_stream(source).read_all().to_pylist()}
    tok = Tokenizer.from_file(str(tokenizer))
    write(
        output,
        {
            str(t["id"]): grade(tok.decode(ids), t["name"], rows[t["id"]]["test_list"])
            for t, ids in zip(tasks, data["output_ids"], strict=True)
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "source", "receipt", "tokenizer", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(**vars(p.parse_args()))
