"""Time frozen suffix proposals, verify their exact schedules, and compare training coverage."""

import argparse
import json
from pathlib import Path

from compact_mtp import HERE, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from direct_features import prompts
from feature_basis import extra_plans
from feature_prefix_copy import PARENT
from native_pair import invoke, write
from original512_prepacked import measure
from repository_edits import TOKENIZER
from suffix_student import EDIT_RECEIPT, prepare, replay
from transformers import AutoTokenizer

CHAT = HERE.parent / "results/ax-draft-scale/fitted-prospective-short-chat.jsonl"
CHAT_SHA = "77dc6be8a56ca032f7bf8309943bbce954bd34e05c9b28204fad6ca928f318b9"


def crosscheck(output, plans, direct, tables):
    live = json.loads((output / "summary.json").read_bytes())
    result = {}
    for arm, table in tables.items():
        paths = [p for p in live["raw_sha256"] if p.endswith("-" + arm + ".json")]
        if len(paths) != 2:
            raise ValueError("expected two launches")
        rows = [archived(output / p, live["raw_sha256"][p]) for p in paths]
        report = []
        for i, (case, ref) in enumerate(zip(plans, direct, strict=True)):
            v = replay(prepare([(case["request"], ref["token_ids"])]), table)
            for batch in rows:
                if batch[i]["token_ids"] != ref["token_ids"] or any(
                    batch[i]["stats"][k] != v[k]
                    for k in ("rounds", "proposed", "copied", "accepted")
                ):
                    raise ValueError(f"live schedule differs: {arm}/{case['id']}")
            report.append({"id": case["id"], "panel": case["panel"], **v})
        result[arm] = report
    write(output / "replay.json", result)


def run(engine, target, models, parent, four, edits, previous, output):
    validate_target(target)
    if any(
        digest(path) != sha
        for path, sha in (
            (target / "tokenizer.json", TOKENIZER),
            (edits, EDIT_RECEIPT),
            (CHAT, CHAT_SHA),
            (parent / "token_fit.safetensors", PARENT),
            (four / "mtp.safetensors", ORIGINAL_PACKED_Q4),
        )
    ):
        raise ValueError("unexpected pinned input")
    prior = json.loads((HERE / "recurrent-student-results.json").read_bytes())[
        "serving"
    ]["raw_sha256"]
    cases = archived(previous / "plan.json", prior["plan.json"])
    direct = archived(previous / "0-direct.json", prior["0-direct.json"])
    new = [
        {
            "id": f"confirmation-{i}",
            "domain": "mixed",
            "panel": "confirmation",
            "request": req,
        }
        for i, req in enumerate(extra_plans()["confirmation"])
    ]
    tok = AutoTokenizer.from_pretrained(target, local_files_only=True)
    for line in CHAT.read_text().splitlines():
        task = json.loads(line)
        ids = tok.apply_chat_template(
            task["messages"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        new.append(
            {
                "id": task["id"],
                "domain": "chat",
                "panel": "multiturn",
                "request": {"token_ids": list(ids), "max_new_tokens": 64},
            }
        )
    cases += new
    train = (
        prompts("train")
        + extra_plans()["extra_train"]
        + json.loads(edits.read_bytes())["requests"]
    )
    seen = {tuple(v["token_ids"]) for v in train + prompts("validation")}
    for c in cases:
        ids = tuple(c["request"]["token_ids"])
        if ids in seen or len(ids) + c["request"]["max_new_tokens"] > 512:
            raise ValueError("repeated or oversized request")
        seen.add(ids)
    fit = json.loads((models / "fit.json").read_bytes())
    tables = {"copy": {}}
    for arm, name in (("suffix", "base_sha256"), ("suffix-edits", "augmented_sha256")):
        payload = archived(models / (arm + ".json"), fit[name])
        tables[arm] = {tuple(key): token for key, token in payload["entries"]}
    direct += invoke(engine, target, ["direct"], [c["request"] for c in new], False)
    commands = {
        "direct": ["direct"],
        "suffix": ["suffix-copy", models / "suffix.json"],
        "mtp": ["original512-affine4", four],
        "copy": ["target-copy", "234"],
        "parent": ["feature-prefix", parent, "234"],
        "suffix-edits": ["suffix-copy", models / "suffix-edits.json"],
    }
    comparisons = [
        (a, b)
        for a in ("suffix", "suffix-edits")
        for b in ("copy", "direct", "parent", "mtp")
    ]
    comparisons.append(("suffix-edits", "suffix"))
    measure(
        engine,
        target,
        cases,
        direct,
        None,
        tuple(commands),
        commands,
        comparisons,
        output,
    )
    crosscheck(output, cases, direct, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "engine",
        "target",
        "models",
        "parent",
        "four",
        "edits",
        "previous",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
