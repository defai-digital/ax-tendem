"""Test extra Qwen4 proposals copied only from the current user turn."""

import argparse
from collections import Counter
import json
from pathlib import Path

from compact_prepacked_study import archived
from native_pair import write
from native_tool_candidates import simulate
from repository_edits import TOKENIZER
from suffix_precedence import RECEIPTS, SUFFIX
from suffix_student import digest, lookup, prepare
from toolcall_panel import SOURCE


def user_successors(tokens):
    """A terminal occurrence or conflicting successors veto a copy."""
    index = {}
    for end in range(1, len(tokens) + 1):
        following = tokens[end] if end < len(tokens) else None
        for width in range(1, min(end, 4) + 1):
            key = tuple(tokens[end - width : end])
            if key not in index:
                index[key] = following
            elif index[key] != following:
                index[key] = None
    return index


def proposal(output_history, index):
    for width in range(min(4, len(output_history)), 0, -1):
        key = tuple(output_history[-width:])
        if key in index:
            return width, index[key]
    return 0, None


def run(model, target, source, output):
    from transformers import AutoTokenizer

    if digest(source) != SOURCE or digest(target / "tokenizer.json") != TOKENIZER:
        raise ValueError("unexpected ToolACE source or Qwen tokenizer")
    items = json.loads(source.read_bytes())
    table = {tuple(k): v for k, v in archived(model / "suffix.json", SUFFIX)["entries"]}
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    report = {}
    selected = 0
    for split in ("validation", "test", "confirmation"):
        receipt = archived(model / (split + ".json"), RECEIPTS[split])
        widths = range(5) if split == "validation" else sorted({0, selected})
        counts = {w: Counter() for w in widths}
        for case, req, ids in zip(
            receipt["ids"], receipt["requests"], receipt["output_ids"], strict=True
        ):
            user = items[int(case)]["conversations"][0]["value"]
            index = user_successors(tk.encode(user, add_special_tokens=False))
            cap, steps = prepare([(req, ids)])[0]
            augmented = []
            for pos, (history, copy, gold) in enumerate(steps):
                base = copy if copy is not None else lookup(history, table)
                width, token = (
                    proposal(ids[max(0, pos - 3) : pos + 1], index)
                    if base is None else (0, None)
                )
                augmented.append((base, width, token, gold, copy is not None))
            for w in widths:
                counts[w].update(simulate(cap, augmented, w))
        if split == "validation":
            selected = min(
                widths,
                key=lambda w: (counts[w]["rounds"], counts[w]["rejected"], w != 0, -w),
            )
        report[split] = counts
    passed = all(
        report[s][selected]["rounds"] <= 0.99 * report[s][0]["rounds"]
        and report[s][selected]["extra"] > 0
        and report[s][selected]["extra_hit"] >= 0.8 * report[s][selected]["extra"]
        for s in ("test", "confirmation")
    )
    write(output, {"selected": selected, "passed": passed, "panels": report})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "target", "source", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
