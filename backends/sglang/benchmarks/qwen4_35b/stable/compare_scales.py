"""Isolate W4A16 scale calibration at fixed target, precision and runtime."""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.compare_drafters import check_quantized_artifacts, measure_draft


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("target", "parent", "basis", "quantized", "refined", "plan", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--port", type=int, default=31465)
    p.add_argument("--bf16-target", action="store_true")
    args = p.parse_args()
    args.block_size = 8
    args.paired_shortlist = None
    panel.validate_artifacts(args)
    check_quantized_artifacts(args.quantized)
    check_quantized_artifacts(args.refined, refined=True)
    if (
        panel.digest(args.plan)
        != "3135a5818b349a620fa619ba3420f726aaf7801d9b9e13846893d622cbc054d4"
    ):
        raise ValueError("incorrect confirmation panel")
    plan = json.loads(args.plan.read_bytes())
    if (
        panel.digest(args.target / "tokenizer-compat/tokenizer.json")
        != plan["tokenizer_sha256"]
    ):
        raise ValueError("incorrect tokenizer")
    cases = [dict(c, panel=args.plan.stem) for c in plan["cases"]]
    args.output.mkdir()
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
        TENDEM_DRAFT_QUANT="1",
        TENDEM_DRAFT_CHECK_QWEN35="1",
    )
    for rep, scale in enumerate(("rtn", "refined", "refined", "rtn")):
        args.parent = args.quantized if scale == "rtn" else args.refined
        panel.run(
            args,
            f"ranked-{rep}-{scale}",
            cases,
            measurement=partial(measure_draft, rep=rep, lane="ranked", quantized=True),
            fp8_nomination=True,
        )


if __name__ == "__main__":
    main()
