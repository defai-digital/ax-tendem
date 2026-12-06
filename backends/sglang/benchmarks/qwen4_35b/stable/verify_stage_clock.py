"""Profile width four and eight on identical Qwen4 requests with CUDA events."""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.compare_drafters import check_draft_load, check_quantized_artifacts
from stable.ple_placement import PLAN


def collect(url, cases, control, log, *, quantized, reverse):
    check_draft_load(log, lane="ranked", quantized=quantized)
    for case in cases:
        panel.generate(url, case, 8)
    rows = []
    for case in reversed(cases) if reverse else cases:
        rid = f"axclock-{case['domain']}-{case['id']}"
        answer = json.loads(
            panel.query(
                url,
                "/generate",
                {
                    "rid": rid,
                    "input_ids": case["request"]["token_ids"],
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 64,
                        "ignore_eos": True,
                    },
                },
            )
        )
        meta = answer["meta_info"]
        if (
            meta["id"] != rid
            or len(answer["output_ids"]) != 64
            or meta["completion_tokens"] != 64
        ):
            raise ValueError("incomplete clock response")
        rows.append(
            {
                "rid": rid,
                "output": answer["output_ids"],
                "rounds": meta["spec_verify_ct"],
                "histogram": meta["spec_correct_drafts_histogram"],
            }
        )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("target", "parent", "basis", "output", "plan"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--quantized", type=Path)
    p.add_argument("--bf16-target", action="store_true")
    p.add_argument(
        "--expert-routes",
        action="store_true",
        help="trace routed experts on the physical width-eight path",
    )
    p.add_argument("--port", type=int, default=31465)
    a = p.parse_args()
    panel.validate_artifacts(a)
    if a.quantized:
        check_quantized_artifacts(a.quantized)
        a.parent = a.quantized
    data = json.loads(a.plan.read_bytes())
    if (
        panel.digest(a.plan) != PLAN
        or panel.digest(a.target / "tokenizer-compat/tokenizer.json")
        != data["tokenizer_sha256"]
    ):
        raise ValueError("unexpected requests or target tokenizer")
    cases = [
        case
        for dom in dict.fromkeys(c["domain"] for c in data["cases"])
        for case in [c for c in data["cases"] if c["domain"] == dom][:2]
    ]
    a.paired_shortlist = None
    a.output.mkdir()
    for k in (
        "AX_TENDEM_VERIFY_TRACE",
        "AX_TENDEM_BOUNDED_QSA",
        "TENDEM_DRAFT_CALIB",
        "TENDEM_DRAFT_CHECK_W4A4",
    ):
        os.environ.pop(k, None)
    os.environ.update(
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
        SGLANG_OPT_DFLASH_AUX_OVERLAP="0",
        SGLANG_RAGGED_VERIFY_MODE="static",
        TENDEM_DRAFT_QUANT=str(int(bool(a.quantized))),
        TENDEM_DRAFT_CHECK_QWEN35=str(int(bool(a.quantized))),
    )
    widths = (8, 8) if a.expert_routes else (4, 8, 8, 4)
    for i, width in enumerate(widths):
        a.block_size = width
        panel.run(
            a,
            f"ranked-{i}-w{width}",
            cases,
            fp8_nomination=bool(a.quantized),
            measurement=partial(
                collect, quantized=bool(a.quantized), reverse=i >= len(widths) // 2
            ),
        )


if __name__ == "__main__":
    main()
