"""Test whether copying declared tool identifiers adds verifiable proposals."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from native_pair import write
from native_tool_panel import functions
from suffix_precedence import RECEIPTS, SUFFIX
from suffix_student import digest, lookup, prepare
from toolcall_panel import SOURCE


def fragment_ids(tools, tokenizer):
    texts = set()
    for t in tools:
        if (
            not isinstance(t, dict)
            or t.get("type") != "function"
            or not isinstance(t.get("function"), dict)
        ):
            raise ValueError("expected native function schemas")
        f = t["function"]
        if not isinstance(f.get("name"), str) or not f["name"]:
            raise ValueError("a function name is required")
        texts.add("<tool_call>\n<function=" + f["name"] + ">\n")
        parameters = f.get("parameters")
        if parameters is None:
            continue
        if not isinstance(parameters, dict) or not isinstance(
            parameters.get("properties", {}), dict
        ):
            raise TypeError("expected object schema with named properties")
        for k in parameters.get("properties", {}):
            texts.add("<parameter=" + k + ">\n")
            texts.add("\n<parameter=" + k + ">\n")
    return [tokenizer.encode(text, add_special_tokens=False) for text in sorted(texts)]


def successors(fragments):
    choices = defaultdict(set)
    for ids in fragments:
        for i in range(1, len(ids)):
            choices[tuple(ids[:i])].add(ids[i])
        choices[tuple(ids)].add(None)
    return {key: next(iter(v)) if len(v) == 1 else None for key, v in choices.items()}


def matches(output_prefix, choices, max_width):
    for i in range(min(max_width, len(output_prefix)), 0, -1):
        key = tuple(output_prefix[-i:])
        if key in choices:
            return i, choices[key]
    return 0, None


def transitions(req, out, table, frags):
    choices = successors(frags)
    max_width = max(map(len, frags), default=0)
    cap, steps = prepare([(req, out)])[0]
    augmented = []
    for j, (hist, copy, gold) in enumerate(steps):
        guess = copy if copy is not None else lookup(hist, table)
        width, token = (
            matches(out[max(0, j + 1 - max_width) : j + 1], choices, max_width)
            if guess is None
            else (0, None)
        )
        augmented.append((guess, width, token, gold, copy is not None))
    return cap, augmented


def simulate(cap, augmented, w):
    c = Counter(
        rounds=0, rejected=0, accepted=0, proposed=0, copied=0, extra=0, extra_hit=0
    )
    j = 0
    while j < len(augmented):
        base, width, token, gold, copied = augmented[j]
        extra = (
            w > 0 and base is None and width >= w and token is not None and j + 2 < cap
        )
        proposal = (token if extra else base) if j + 2 < cap else None
        hit = proposal is not None and proposal == gold
        c["rounds"] += 1
        c["accepted"] += int(hit)
        c["proposed"] += int(proposal is not None)
        c["copied"] += int(copied and proposal is not None)
        c["rejected"] += int(proposal is not None and not hit)
        c["extra"] += int(extra)
        c["extra_hit"] += int(extra and hit)
        j += 1 + int(hit)
    return c


def run(target, source, model, dest):
    from transformers import AutoTokenizer

    if digest(source) != SOURCE or digest(model / "suffix.json") != SUFFIX:
        raise ValueError("expected frozen ToolACE and v0.3.40 table")
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    items = json.loads(source.read_bytes())
    table = {
        tuple(k): v
        for k, v in json.loads((model / "suffix.json").read_bytes())["entries"]
    }
    report = {}
    selected = 0
    for split in ("validation", "test", "confirmation"):
        file = model / (split + ".json")
        if digest(file) != RECEIPTS[split]:
            raise ValueError("unexpected native tool receipt")
        rec = json.loads(file.read_bytes())
        policies = (0, 1, 2, 3, 4) if split == "validation" else (0, selected)
        counts = {
            w: Counter(rounds=0, rejected=0, extra=0, extra_hit=0) for w in policies
        }
        for case, req, out in zip(
            rec["ids"], rec["requests"], rec["output_ids"], strict=True
        ):
            frags = fragment_ids(functions(items[int(case)]), tk)
            cap, augmented = transitions(req, out, table, frags)
            for width, counter in counts.items():
                counter.update(simulate(cap, augmented, width))
        if split == "validation":
            selected = min(
                counts,
                key=lambda w: (
                    counts[w]["rounds"],
                    counts[w]["rejected"],
                    counts[w]["extra"],
                    -5 if w == 0 else -w,
                ),
            )
        report[split] = counts
    gate = all(
        report[s][selected]["rounds"] <= 0.99 * report[s][0]["rounds"]
        and report[s][selected]["extra"] > 0
        and report[s][selected]["extra_hit"] >= 0.8 * report[s][selected]["extra"]
        for s in ("test", "confirmation")
    )
    write(dest, {"selected": selected, "passed": gate, "panels": report})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("target", "source", "model", "dest"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
