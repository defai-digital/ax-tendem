"""Prepare and capture tool-disjoint first-turn ToolACE requests for Qwen4."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from compact_mtp import digest, validate_target
from direct_features import capture, read

SOURCE = "ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e"
PLAN = "3cf1cf08af9986478b89e340cab161429f5076826cbcf24b8af628608f241d9e"
CONFIRMATION = "28db8ecee2b37a9afaa88ae13c3e4fd2dbf868c65e5c0ba0ca62b3198a226635"
TOPIC = re.compile(
    r"\b(weather|forecasts?|temperatures?|rainfall|cities|hotels?|flights?|airport|trains?|transit|"
    r"trips?|tourist|tourism|landmarks?|museums?|movies?|films?|actors?|music|songs?|albums?|"
    r"artists?|books?|libraries|library|recipes?|dishes|desserts?|ingredients?|restaurants?|birds?|"
    r"planets?|astronomy|galaxies|tennis|football|soccer|basketball|baseball|volleyball|cricket|"
    r"league|tournaments?|sports?|mountains?|parks?|languages?|words?|translation|translate)\b",
    re.IGNORECASE,
)
MARKER = "Here is a list of functions in JSON format that you can invoke:"


def eligible(cases):
    indices = list(range(len(cases)))
    random.Random(94103).shuffle(indices)
    for i in indices:
        case = cases[i]
        system, turns = case["system"], case["conversations"]
        if (
            len(turns) < 2
            or turns[0]["from"] != "user"
            or turns[1]["from"] != "assistant"
        ):
            continue
        prompt = turns[0]["value"]
        answer = turns[1]["value"].strip()
        if (
            not TOPIC.search(prompt)
            or not re.fullmatch(r"\[[^\n\[\]]{2,200}\]", answer)
            or MARKER not in system
        ):
            continue
        try:
            tools, _ = json.JSONDecoder().raw_decode(
                system.split(MARKER, 1)[1].lstrip()
            )
        except ValueError:
            continue
        if not isinstance(tools, list) or not tools:
            continue
        names = sorted({re.sub(r"[^a-z0-9]", "", x["name"].casefold()) for x in tools})
        if not all(names):
            continue
        yield i, prompt, system, names, answer


def prepare(source, target, output, confirmation=False):
    from transformers import AutoTokenizer

    if digest(source) != SOURCE:
        raise ValueError("expected pinned ToolACE data.json")
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    cases = json.loads(source.read_bytes())
    pool = []
    seen = set()
    for i, prompt, system, names, answer in eligible(cases):
        if prompt.casefold() in seen:
            continue
        msgs = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        tokens = tk.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if not 0 < len(tokens) <= 448:
            continue
        seen.add(prompt.casefold())
        pool.append(
            {
                "id": i,
                "tools": names,
                "request": {"token_ids": list(tokens), "max_new_tokens": 64},
                "reference": answer,
            }
        )
    used = set()
    parts = {}
    for split, count in (
        ("train", 96),
        ("validation", 32),
        ("test", 32),
        ("confirmation", 32),
    ):
        parts[split] = []
        for case in pool:
            if used.isdisjoint(case["tools"]):
                parts[split].append(case)
                used.update(case["tools"])
            if len(parts[split]) == count:
                break
        if len(parts[split]) != count:
            raise ValueError(f"insufficient disjoint tool names for {split}")
    fresh = parts.pop("confirmation")
    payload = (
        json.dumps(fresh if confirmation else parts, indent=2, allow_nan=False) + "\n"
    ).encode()
    if hashlib.sha256(payload).hexdigest() != (CONFIRMATION if confirmation else PLAN):
        raise ValueError("tokenizer or source produced a different frozen plan")
    output.write_bytes(payload)


def load_plan(path, expected=PLAN):
    if digest(path) != expected:
        raise ValueError("expected frozen ToolACE plan")
    return json.loads(path.read_bytes())


def capture_panel(engine, target, plan, output, confirmation=False):
    validate_target(target)
    output.mkdir(exist_ok=True, parents=True)
    parts = (
        {"confirmation": load_plan(plan, CONFIRMATION)}
        if confirmation
        else load_plan(plan)
    )
    for split, cases in parts.items():
        requests = [c["request"] for c in cases]
        dest = output / split
        if dest.exists():
            if json.loads((dest / "features.json").read_bytes())["engine"] != digest(
                engine
            ):
                raise ValueError("capture belongs to another executable")
            read(dest, "features", requests)
        else:
            capture(engine, target, dest, {"features": requests})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, fn, keys in (
        ("prepare", prepare, "source target output"),
        ("capture", capture_panel, "engine target plan output"),
    ):
        cmd = sub.add_parser(name)
        cmd.set_defaults(fn=fn)
        cmd.add_argument("--confirmation", action="store_true")
        for key in keys.split():
            cmd.add_argument("--" + key, type=Path, required=True)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
