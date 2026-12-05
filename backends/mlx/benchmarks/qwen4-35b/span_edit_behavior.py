"""Check archived outputs against reviewed Python implementations and frozen fixtures."""

import argparse
import json
from pathlib import Path

from compact_prepacked_study import archived
from native_pair import write
from prompt_span_confirmation import check_fixtures, reviewed_function
from repository_edits import reference_ast
from tokenizers import Tokenizer


# Observed alternative ASTs were reviewed after decoding.
# Only pinned references or these locally constructed functions are executed.
def implementation(case, decoded):
    reference = case["expected"]
    if reference_ast(decoded, reference):
        return reference
    if case["id"] == "visible_files":
        alternate = reference.replace(
            ".endswith(extension)", ".endswith(extension.lower())"
        )
    elif case["id"] == "split_pages":
        alternate = reference.replace(
            "    if size <= 0:\n        return []\n    pages = []",
            "    pages = []\n    if size <= 0:\n        return pages",
        )
    elif case["id"] == "columns_for":
        alternate = reference.replace("return columns[:-1]", "return columns[:-1][:]")
    elif case["id"] == "queue_batches":
        alternate = reference.replace(
            "    if limit <= 0:\n        return []\n", ""
        ).replace(
            "    batches = []",
            "    if not items or limit <= 0:\n        return []\n    batches = []",
        )
    else:
        return None
    return alternate if reference_ast(decoded, alternate) else None


def run(directory, tokenizer, output, *, gated=False):
    from compact_mtp import digest
    from prompt_span_confirmation import PANEL, SOURCE
    from repository_edits import TOKENIZER

    if gated:
        from gated_prompt_spans import PANEL, SOURCE
    check_fixtures(SOURCE, PANEL)
    summary = json.loads((directory / "summary.json").read_bytes())
    if summary["panel_sha256"] != PANEL or digest(tokenizer) != TOKENIZER:
        raise ValueError("unexpected confirmation inputs")
    tokenizer = Tokenizer.from_file(str(tokenizer))
    hashes = summary["raw_sha256"]
    cases = archived(directory / "plan.json", hashes["plan.json"])
    pinned = json.loads(SOURCE.read_bytes())
    # Use only locally pinned cases for executable references.
    if [c["id"] for c in pinned] != [c["id"] for c in cases]:
        raise ValueError("unexpected task order")
    result = {}
    for name, sha in hashes.items():
        if name == "plan.json":
            continue
        rows = archived(directory / name, sha)
        values = []
        for case, row in zip(pinned, rows, strict=True):
            code = implementation(
                case, tokenizer.decode(row["token_ids"], skip_special_tokens=False)
            )
            if code is None:
                values.append({"id": case["id"], "reviewed": False})
                continue
            fn = reviewed_function(code, case["id"])
            values.append(
                {
                    "id": case["id"],
                    "reviewed": True,
                    "passed": [fn(*args) == value for args, value in case["tests"]],
                }
            )
        result[name] = values
    write(output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("directory", "tokenizer", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument(
        "--gated", action="store_true", help="check the eight-edit gated-span panel"
    )
    run(**vars(p.parse_args()))
