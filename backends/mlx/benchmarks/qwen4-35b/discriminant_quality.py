"""Score the 16 Python programs in the v0.3.34 serving panel against MBPP examples."""

import argparse
import ast
import inspect
import json
from pathlib import Path

from compact_mtp import digest
from compact_prepacked_study import archived
from confidence_quality import check_example
from native_pair import write
from repository_edits import TOKENIZER

PLAN = "84d21a93db96f7150b4363023336a81e62d63516ddc33905594b1890e31bfdb1"
SOURCE = "6c9863a9ff3f38516ecc59837f0cbdd0eca9bc3b474c2eb6d2d29f0449c30f1b"


# These functions preserve the target's decoded programs, including their mistakes.
def even_Power_Sum(n):
    return sum((2 * i) ** 5 for i in range(1, n + 1))


def tuple_intersection(test_list1, test_list2):
    result = [
        val
        for val in test_list1
        if tuple(sorted(val)) in [tuple(sorted(sub)) for sub in test_list2]
    ]
    return result


def check_value(dict, n):
    return len(set(dict.values())) == 1


def sort_counter(dict1):
    sorted_items = sorted(dict1.items(), key=lambda x: x[1])
    return dict(sorted_items)


def largest_neg(list1):
    negatives = [x for x in list1 if x < 0]
    if not negatives:
        return None
    return max(negatives)


def cube_nums(nums):
    return [x**3 for x in nums]


def even_binomial_Coeff_Sum(n):
    return 2 ** (n - 1)


def find_star_num(n):
    return 6 * n * (n - 1) + 1


def extract_nth_element(list1, n):
    return [item[n] for item in list1]


def add_lists(test_list, test_tup):
    result = test_tup + tuple(test_list)
    return result


def max_occurrences(nums):
    return max(set(nums), key=nums.count)


REVIEWED = {
    f.__name__: f
    for f in (
        even_Power_Sum,
        tuple_intersection,
        check_value,
        sort_counter,
        largest_neg,
        cube_nums,
        even_binomial_Coeff_Sum,
        find_star_num,
        extract_nth_element,
        add_lists,
        max_occurrences,
    )
}


def score(text, name, tests):
    text = text.strip()
    if text.startswith("```python\n"):
        text, closed, _ = text.removeprefix("```python\n").partition("\n```")
        if not closed:
            return False, [False] * len(tests)
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False, [False] * len(tests)
    fn = REVIEWED.get(name)
    if fn is None or ast.dump(tree) != ast.dump(ast.parse(inspect.getsource(fn))):
        raise ValueError(f"review completed function before scoring {name}")
    return True, [check_example(test, name, fn) for test in tests]


def run(live, tokenizer, source, output):
    from pyarrow import ipc
    from tokenizers import Tokenizer

    if digest(tokenizer) != TOKENIZER or digest(source) != SOURCE:
        raise ValueError("unexpected tokenizer or sanitized MBPP test split")
    cases = archived(live / "plan.json", PLAN)
    tasks = {r["task_id"]: r for r in ipc.open_stream(source).read_all().to_pylist()}
    tok = Tokenizer.from_file(str(tokenizer))
    summary = json.loads((live / "summary.json").read_bytes())
    results = {}
    cache = {}
    for i, arm in enumerate(summary["order"]):
        key = f"{i}-{arm}.json"
        rows = archived(live / key, summary["raw_sha256"][key])
        scores = {}
        for case, row in zip(cases, rows, strict=True):
            if case["panel"] != "code-transfer":
                continue
            request = case["id"]
            ids = tuple(row["token_ids"])
            if (request, ids) not in cache:
                tests = tasks[int(request.removeprefix("mbpp-"))]["test_list"]
                complete, passed = score(tok.decode(list(ids)), case["name"], tests)
                cache[request, ids] = {"complete": complete, "passed": passed}
            scores[request] = cache[request, ids]
        results[key] = scores
    write(
        output,
        {"source_sha256": SOURCE, "tokenizer_sha256": TOKENIZER, "runs": results},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("live", "tokenizer", "source", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
