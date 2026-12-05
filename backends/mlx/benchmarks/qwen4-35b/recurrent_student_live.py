"""Compare recurrent, memoryless and cleared students on paired Qwen4 requests."""

import argparse
import json
from pathlib import Path

from compact_mtp import HERE, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from direct_features import prompts
from feature_basis import extra_plans
from feature_prefix_copy import PARENT
from native_pair import invoke
from original512_prepacked import measure
from repository_edits import TOKENIZER
from transformers import AutoTokenizer

TRANSFER = HERE.parent / "results/ax-draft-scale/resident-transfer-functions.jsonl"
SOURCE = "cdc6d9c06652a8820e81655bac5bbb117d6b295716a904ccafaf21f19685186e"


def run(engine, target, parent, four, models, reference, output):
    validate_target(target)
    for file, sha in (
        (target / "tokenizer.json", TOKENIZER),
        (parent / "token_fit.safetensors", PARENT),
        (four / "mtp.safetensors", ORIGINAL_PACKED_Q4),
        (TRANSFER, SOURCE),
    ):
        if digest(file) != sha:
            raise ValueError(f"unexpected {file.name}")
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    hashes = json.loads((HERE / "gated-span-results.json").read_bytes())["raw_sha256"]
    cases = archived(reference / "plan.json", hashes["plan.json"])
    direct = archived(reference / "0-direct.json", hashes["0-direct.json"])
    extra = []
    for line in TRANSFER.read_text().splitlines():
        v = json.loads(line)
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": v["question"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if len(ids) + 128 > 512:
            raise ValueError("transfer request exceeds context")
        extra.append(
            {
                "id": v["id"],
                "domain": "code",
                "panel": "function-transfer",
                "request": {"token_ids": list(ids), "max_new_tokens": 128},
            }
        )
    seen = {
        tuple(p["token_ids"]) for p in prompts("train") + extra_plans()["extra_train"]
    }
    for c in cases + extra:
        ids = tuple(c["request"]["token_ids"])
        if ids in seen:
            raise ValueError("repeated training or crossover request")
        seen.add(ids)
    direct += invoke(engine, target, ["direct"], [c["request"] for c in extra], False)
    fit = json.loads((models / "summary.json").read_bytes())
    # The primary comparison uses the first seed independently of validation selection.
    reset, carry = models / "reset-7351", models / "carry-7351"
    for folder, mode in ((reset, False), (carry, True)):
        m = json.loads((folder / "history.json").read_bytes())
        if (
            m["carry"] is not mode
            or m["seed"] != 7351
            or m["updates"] != 96
            or fit["requests"] != 96
        ):
            raise ValueError("wrong first-seed experiment")
    commands = {
        "direct": ["direct"],
        "reset": ["history-copy", parent, reset, "trained"],
        "carry": ["history-copy", parent, carry, "trained"],
        "mtp": ["original512-affine4", four],
        "clear": ["history-copy", parent, carry, "clear"],
        "copy": ["target-copy", "234"],
        "parent": ["feature-prefix", parent, "234"],
    }
    measure(
        engine,
        target,
        cases + extra,
        direct,
        None,
        tuple(commands),
        commands,
        [
            ("carry", ref)
            for ref in ("reset", "clear", "parent", "mtp", "copy", "direct")
        ],
        output,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "parent", "four", "models", "reference", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
