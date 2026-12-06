"""Freeze train-split prompts for Qwen4 draft-induced teacher supervision."""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel

SOURCES = (
    (
        "coding",
        "d95f8ad6d2fff08fe4826122d6e3e31f75716825d0c5c340d297aca5e9e0de0e",
        "prompt",
        48,
    ),
    (
        "math",
        "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
        "question",
        48,
    ),
    (
        "chat",
        "afa8fa7426081b2a0e732fb50dbb5cd402a28ad5f0dbe66c0d996d63e7220727",
        "prompt",
        32,
    ),
)


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("coding", "math", "chat", "tokenizer", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--exclude", type=Path, nargs="+", required=True)
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    tok_sha = panel.digest(a.tokenizer / "tokenizer.json")
    seen = set()
    for path in a.exclude:
        doc = json.loads(path.read_bytes())
        if doc["tokenizer_sha256"] != tok_sha:
            raise ValueError("excluded panel uses a different tokenizer")
        seen.update(tuple(r["request"]["token_ids"]) for r in doc["cases"])
    plan = {
        "tokenizer_sha256": tok_sha,
        "source_sha256": {},
        "excluded_sha256": [panel.digest(path) for path in a.exclude],
        "train": [],
        "validation": [],
    }
    for domain, sha, col, n in SOURCES:
        path = getattr(a, domain)
        if panel.digest(path) != sha:
            raise ValueError(f"wrong {domain} source split")
        plan["source_sha256"][domain] = sha
        prompts = pq.read_table(path, columns=[col]).column(0)
        idx = list(range(len(prompts)))
        random.Random(20261206).shuffle(idx)
        kept = 0
        for i in idx:
            prompt = prompts[i].as_py().strip()
            if not prompt or len(prompt) > 4000:
                continue
            prefix = {
                "coding": "Write a Python function for this task. Return Python code only.\n\n",
                "math": "Solve this problem. Finish with the numeric answer.\n\n",
                "chat": "",
            }[domain]
            ids = tuple(
                tok.apply_chat_template(
                    [{"role": "user", "content": prefix + prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_dict=False,
                )
            )
            if ids in seen or len(ids) > 256:
                continue
            seen.add(ids)
            plan["train" if kept < n else "validation"].append(
                {
                    "domain": domain,
                    "source_row": i,
                    "token_ids": ids,
                    "max_new_tokens": 64,
                }
            )
            kept += 1
            if kept == n + 8:
                break
        if kept != n + 8:
            raise ValueError("insufficient distinct prompts")
    a.output.write_text(json.dumps(plan, indent=2) + "\n")


if __name__ == "__main__":
    main()
