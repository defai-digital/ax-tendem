"""Collect untimed first-rejection training and validation traces from a fixed panel."""

import argparse
import hashlib
import json
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.compare_drafters import check_draft_load, check_quantized_artifacts


def collect(url, cases, control, log, *, quantized=True):
    check_draft_load(log, lane="ranked", quantized=quantized)
    responses = []
    for row in cases:
        rid = row["rid"]
        data = json.loads(
            panel.query(
                url,
                "/generate",
                {
                    "rid": rid,
                    "input_ids": row["token_ids"],
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": row["max_new_tokens"],
                    },
                },
            )
        )
        meta = data["meta_info"]
        if meta["id"] != rid or len(data["output_ids"]) != meta["completion_tokens"]:
            raise ValueError("response does not match the request")
        responses.append(
            {
                "rid": rid,
                "output": data["output_ids"],
                "rounds": meta["spec_verify_ct"],
                "histogram": meta["spec_correct_drafts_histogram"],
            }
        )
    return responses


def main():
    p = argparse.ArgumentParser()
    for key in ["target", "parent", "basis", "calibration", "output"]:
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--quantized", type=Path)
    p.add_argument(
        "--soft-teacher",
        action="store_true",
        help="collect the mixed training panel with full-vocabulary top-32 and tail mass",
    )
    p.add_argument("--port", type=int, default=31465)
    p.add_argument("--bf16-target", action="store_true")
    p.add_argument("--verified-ple", action="store_true")
    args = p.parse_args()
    args.paired_shortlist = None
    args.block_size = 8
    panel.validate_artifacts(args)
    if args.quantized:
        check_quantized_artifacts(args.quantized)
    elif not (args.soft_teacher and args.bf16_target):
        p.error("this capture requires --quantized or the mixed BF16 teacher")
    if panel.digest(args.calibration) != (
        "fd796ffd89f2889b9d089ef722ade59a4134746e024f137c232182a829622044"
        if args.soft_teacher
        else "508da1e60fb1a2cfc0d96ccf96555c31a3677635df66631a16a790da99fcfc10"
    ):
        raise ValueError("unexpected calibration split")
    data = json.loads(args.calibration.read_bytes())
    if (
        panel.digest(args.target / "tokenizer-compat/tokenizer.json")
        != data["tokenizer_sha256"]
    ):
        raise ValueError("wrong tokenizer")
    cases = []
    seen = set()
    for split in ("train", "validation"):
        for i, row in enumerate(data[split]):
            ids = tuple(row["token_ids"])
            if ids in seen or not ids or len(ids) + row["max_new_tokens"] > 1024:
                raise ValueError("duplicate, empty or overlong prompt")
            seen.add(ids)
            cases.append(dict(**row, rid=f"axverify-{split}-{i:03d}"))
    args.output.mkdir()
    sub = args.output / "rounds"
    sub.mkdir()
    provenance = {
        "calibration": panel.digest(args.calibration),
        "target_index": panel.digest(args.target / "model.safetensors.index.json"),
        "target": "bf16" if args.bf16_target else "nvfp4_experts",
        "draft_sha256": panel.digest(
            (args.quantized or args.parent) / "model.safetensors"
        ),
        "cases": {
            r["rid"]: hashlib.sha256(json.dumps(r["token_ids"]).encode()).hexdigest()
            for r in cases
        },
    }
    if args.soft_teacher:
        provenance.update(
            teacher_top_k=32, draft_precision="w4a16" if args.quantized else "bf16"
        )
    if args.verified_ple:
        provenance["ple_features"] = ["pre", "delta", "post"]
    (args.output / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    os.environ.update(
        AX_TENDEM_SOFT_TEACHER=str(int(args.soft_teacher)),
        AX_TENDEM_PLE_CAPTURE=str(int(args.verified_ple)),
        AX_TENDEM_VERIFY_TRACE=str(sub.resolve()),
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
        TENDEM_DRAFT_QUANT=str(int(bool(args.quantized))),
        TENDEM_DRAFT_CHECK_QWEN35=str(int(bool(args.quantized))),
    )
    quantized = bool(args.quantized)
    args.parent = args.quantized or args.parent
    panel.run(
        args,
        "ranked",
        cases,
        measurement=partial(collect, quantized=quantized),
        fp8_nomination=quantized,
    )


if __name__ == "__main__":
    main()
