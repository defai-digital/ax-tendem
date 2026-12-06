"""Test one fitted draft scale against the frozen quantized draft on development requests."""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.compare_drafters import check_draft_load, check_quantized_artifacts
from stable.evolution_panel import measure


def measure_graded(url, cases, control, log, *, reverse):
    check_draft_load(log, lane="ranked", quantized=True)
    return measure(url, cases, control, log, reverse=reverse)


def main():
    p = argparse.ArgumentParser()
    for k in (
        "target",
        "parent",
        "quantized",
        "basis",
        "fitted",
        "calibration",
        "output",
    ):
        p.add_argument("--" + k, required=True, type=Path)
    p.add_argument("--bf16-target", action="store_true")
    p.add_argument("--port", type=int, default=31465)
    args = p.parse_args()
    panel.validate_artifacts(args)
    fit = json.loads((args.fitted / "fit.json").read_bytes())
    if fit["target_index"] != panel.digest(
        args.target / "model.safetensors.index.json"
    ) or fit["calibration"] != panel.digest(args.calibration):
        raise ValueError("fitted scale target or calibration set differs")
    check_quantized_artifacts(args.quantized)
    if panel.digest(args.quantized / "config.json") != panel.digest(
        args.fitted / "config.json"
    ):
        raise ValueError("candidate runtime configuration changed")
    import torch
    from safetensors import safe_open

    with (
        safe_open(args.quantized / "model.safetensors", framework="pt") as before,
        safe_open(args.fitted / "model.safetensors", framework="pt") as after,
    ):
        names = before.keys()
        if names != after.keys() or [
            k
            for k in names
            if not torch.equal(before.get_tensor(k), after.get_tensor(k))
        ] != ["norm.weight"]:
            raise ValueError("candidate must change only norm.weight")
    args.output.mkdir()
    args.paired_shortlist = None
    args.block_size = 8
    if (
        panel.digest(args.calibration)
        != "508da1e60fb1a2cfc0d96ccf96555c31a3677635df66631a16a790da99fcfc10"
    ):
        raise ValueError("unexpected calibration split")
    data = json.loads(args.calibration.read_bytes())
    if (
        panel.digest(args.target / "tokenizer-compat/tokenizer.json")
        != data["tokenizer_sha256"]
    ):
        raise ValueError("wrong tokenizer")
    cases = [
        {"id": str(i), "domain": "multilingual", "request": r}
        for i, r in enumerate(data["validation"])
    ]
    os.environ.pop("AX_TENDEM_VERIFY_TRACE", None)
    os.environ.update(
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
        TENDEM_DRAFT_QUANT="1",
        TENDEM_DRAFT_CHECK_QWEN35="1",
    )
    for i, variant in enumerate(("frozen", "fitted", "fitted", "frozen")):
        args.parent = args.quantized if variant == "frozen" else args.fitted
        panel.run(
            args,
            f"ranked-{i}-{variant}",
            cases,
            measurement=partial(measure_graded, reverse=i >= 2),
            fp8_nomination=True,
        )


if __name__ == "__main__":
    main()
