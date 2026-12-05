"""Test an abstention where the target commits token ID zero at the output boundary."""

import argparse
import json
import subprocess
from pathlib import Path

from compact_mtp import digest, serving_env
from native_pair import invoke, write
from repository_edits import TOKENIZER
from transformers import AutoTokenizer


def run(engine, reference, target, bundle, output):
    if digest(target / "tokenizer.json") != TOKENIZER:
        raise ValueError("unexpected tokenizer")
    tok = AutoTokenizer.from_pretrained(target, local_files_only=True)
    words = ("Hello", "Yes", "Bravo", "A", "Done", "Wow")
    plans = []
    for word in words:
        prompt = f"Repeat exactly the following text, including punctuation. Output only the text.\n{word}!"
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        plans.append({"token_ids": list(ids), "max_new_tokens": 2})
    rows = invoke(reference, target, ["direct"], plans, False)
    matches = [
        (req, row["token_ids"])
        for req, row in zip(plans, rows, strict=True)
        if len(row["token_ids"]) == 2 and row["token_ids"][1] == 0
    ]
    if not matches:
        raise ValueError("no direct request exercised token zero on its final step")
    req, ids = matches[0]
    proc = subprocess.run(
        [engine, target, "--try-confident-feature", bundle],
        input=json.dumps(req),
        text=True,
        env=serving_env(),
        capture_output=True,
        check=True,
    )
    result = json.loads(proc.stdout)
    if (
        result["route"] != "confident-feature"
        or result["token_ids"] != ids
        or result["draft"]["proposed"] != 0
        or result["draft"]["accepted"] != 0
        or result["draft"]["rounds"] != 1
    ):
        raise ValueError("singleton step failed to commit target token zero")
    write(
        output,
        {
            "engine": digest(engine),
            "reference": digest(reference),
            "request": req,
            "direct_ids": ids,
            "result": result,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "reference", "target", "bundle", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
