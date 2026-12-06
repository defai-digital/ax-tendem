"""Train and time the independent suffix drafter on native Qwen tool prompts."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from compact_mtp import digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from native_pair import invoke, write
from original512_prepacked import measure
from suffix_student import INDEX, prepare, replay, train_receipts
from toolcall_panel import CONFIRMATION, MARKER, SOURCE, load_plan
from trained_feature_manifest import export

EXPANDED = "bb6565258af8199670f84ac4da2d36896b728a0e59a1ca6af68f04189988d19a"


def normalize_schema(value):
    aliases = {
        "dict": "object",
        "list": "array",
        "str": "string",
        "int": "integer",
        "bool": "boolean",
        "float": "number",
    }
    if not isinstance(value, dict):
        return value
    result = dict(value)
    if isinstance(result.get("type"), str):
        result["type"] = aliases.get(result["type"], result["type"])
    if isinstance(result.get("properties"), dict):
        result["properties"] = {
            k: normalize_schema(v) for k, v in result["properties"].items()
        }
    if "items" in result:
        result["items"] = normalize_schema(result["items"])
    return result


def functions(item):
    tools, _ = json.JSONDecoder().raw_decode(
        item["system"].split(MARKER, 1)[1].lstrip()
    )
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": normalize_schema(
                    t.get("parameters") or {"type": "object", "properties": {}}
                ),
            },
        }
        for t in tools
    ]


def native_requests(cases, items, tokenizer, *, cap=64, context_limit=512):
    if type(cap) is not int or not 1 <= cap <= 128:
        raise ValueError("expected an output budget in [1, 128]")
    if type(context_limit) is not int or not cap <= context_limit <= 2048:
        raise ValueError("invalid text context budget")
    rows, skipped = [], []
    for c in cases:
        item = items[c["id"]]
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["conversations"][0]["value"]}],
            tools=functions(item),
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=False,
        )
        if len(ids) + cap > context_limit:
            skipped.append(c["id"])
            continue
        rows.append(
            {
                "id": str(c["id"]),
                "panel": "native-tool",
                "domain": "tool",
                "request": {"token_ids": list(ids), "max_new_tokens": cap},
            }
        )
    return rows, skipped


def run(engine, target, source, plan, confirmation, expanded, four, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "run"
        collect(engine, target, source, plan, confirmation, expanded, four, staged)
        staged.rename(output)


def collect(engine, target, source, plan, confirmation, expanded, four, output):
    from transformers import AutoTokenizer

    validate_target(target)
    if digest(source) != SOURCE:
        raise ValueError("unexpected ToolACE source")
    if digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4:
        raise ValueError("unexpected native MTP bundle")
    if export(expanded, 64, 224).stem != EXPANDED:
        raise ValueError("unexpected expanded feature student")
    items = json.loads(source.read_bytes())
    parts = dict(load_plan(plan), confirmation=load_plan(confirmation, CONFIRMATION))
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    output.mkdir(parents=True, exist_ok=False)
    captures = {}
    for split in ("train", "validation", "test", "confirmation"):
        cases = parts[split]
        rows, skipped = native_requests(cases, items, tokenizer)
        if not rows:
            raise ValueError(f"empty native tool split {split}")
        requests = [c["request"] for c in rows]
        direct = invoke(engine, target, ["direct"], requests, False)
        receipt = output / (split + ".json")
        write(
            receipt,
            {
                "target_index": INDEX,
                "engine": digest(engine),
                "source": SOURCE,
                "template": digest(target / "chat_template.jinja"),
                "ids": [c["id"] for c in rows],
                "skipped": skipped,
                "requests": requests,
                "output_ids": [r["token_ids"] for r in direct],
            },
        )
        captures[split] = receipt
        print(split, len(rows), "excluded", len(skipped), flush=True)
        if split == "validation":
            train_receipts([captures["train"]], receipt, output)
        if split == "confirmation":
            commands = {
                "direct": ["direct"],
                "expanded": ["gated-feature", expanded, expanded, "64", "224"],
                "suffix": ["suffix-copy", output / "suffix.json"],
                "mtp": ["original512-affine4", four],
            }
            measure(
                engine,
                target,
                rows,
                direct,
                None,
                tuple(commands),
                commands,
                [("suffix", a) for a in commands if a != "suffix"],
                output / "live",
            )

    audit(output)


def audit(output):
    model = json.loads((output / "suffix.json").read_bytes())
    table = {tuple(k): v for k, v in model["entries"]}
    fit = json.loads((output / "fit.json").read_bytes())
    if digest(output / "suffix.json") != fit["weights"]:
        raise ValueError("unexpected suffix table")
    report = {}
    for split in ("validation", "test", "confirmation"):
        receipt = json.loads((output / (split + ".json")).read_bytes())
        rows = list(zip(receipt["requests"], receipt["output_ids"], strict=True))
        steps = prepare(rows)
        report[split] = {"copy": replay(steps, {}), "trained": replay(steps, table)}
        if split == "confirmation":
            live = output / "live"
            summary = json.loads((live / "summary.json").read_bytes())
            for name, sha in summary["raw_sha256"].items():
                if digest(live / name) != sha:
                    raise ValueError("serving archive differs")
            keys = ("rounds", "accepted", "proposed", "copied")
            for j, arm in enumerate(summary["launch_order"]):
                if arm == "suffix":
                    batch = json.loads((live / f"{j}-{arm}.json").read_bytes())
                    for row, step, (_, ids) in zip(batch, steps, rows, strict=True):
                        expected = replay([step], table)
                        if row["token_ids"] != ids or any(
                            expected[k] != row["stats"][k] for k in keys
                        ):
                            raise ValueError(
                                "serving output or schedule differs from replay"
                            )
    write(output / "replay.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "engine",
        "target",
        "source",
        "plan",
        "confirmation",
        "expanded",
        "four",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
