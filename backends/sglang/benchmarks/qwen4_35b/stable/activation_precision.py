"""SM120 activation-scale calibration and matched W4A4/W4A16/public trials."""

import argparse
import json
import math
import os
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.compare_drafters import check_draft_load, check_quantized_artifacts
from stable.evolution_panel import measure
from stable.ple_placement import PLAN


def check_activation_scales(original, candidate):
    import torch
    from safetensors import safe_open

    with (
        safe_open(original / "model.safetensors", framework="pt") as a,
        safe_open(candidate / "model.safetensors", framework="pt") as b,
    ):
        keys = a.keys()
        if keys != b.keys():
            raise ValueError("activation precision changed the tensor inventory")
        scales = 0
        for key in keys:
            x, y = a.get_tensor(key), b.get_tensor(key)
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"changed tensor layout: {key}")
            if key.endswith(".input_scale"):
                if y.numel() != 1 or not 0 < float(y) < math.inf:
                    raise ValueError(f"invalid activation scale: {key}")
                scales += 1
            elif not torch.equal(
                x.reshape(-1).view(torch.uint8), y.reshape(-1).view(torch.uint8)
            ):
                raise ValueError(f"activation precision changed weight bytes: {key}")
        if scales != 15:
            raise ValueError("expected 15 calibrated activation scales")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("calibrate", "measure"))
    p.add_argument("--target", type=Path, default=Path("target"))
    p.add_argument("--parent", type=Path, default=Path("draft"))
    p.add_argument("--basis", type=Path, default=Path("basis.safetensors"))
    p.add_argument("--quantized", type=Path, default=Path("quantized"))
    p.add_argument("--w4a4", type=Path, default=Path("supervision/w4a4-weights"))
    p.add_argument(
        "--calibration", type=Path, default=Path("supervision/calibration.json")
    )
    p.add_argument(
        "--plan", type=Path, default=Path("bench/ranked-head-confirmation.json")
    )
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    a.port = 31465
    a.paired_shortlist = None
    a.block_size = 8
    panel.validate_artifacts(a)
    check_quantized_artifacts(a.quantized)
    if (
        panel.digest(a.calibration)
        != "508da1e60fb1a2cfc0d96ccf96555c31a3677635df66631a16a790da99fcfc10"
        or panel.digest(a.plan) != PLAN
    ):
        raise ValueError("unexpected prompts")
    for k in (
        "AX_TENDEM_VERIFY_TRACE",
        "TENDEM_DRAFT_CALIB",
        "TENDEM_DRAFT_QUANT",
        "TENDEM_DRAFT_CHECK_QWEN35",
        "TENDEM_DRAFT_CHECK_W4A4",
    ):
        os.environ.pop(k, None)
    os.environ.update(
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
    )
    if a.output is None:
        a.output = Path("supervision") / (
            "w4a4-cal" if a.action == "calibrate" else "w4a4-timing"
        )
    a.output.mkdir()
    if a.action == "calibrate":
        data = json.loads(a.calibration.read_bytes())
        cases = [
            {"id": str(i), "domain": "calibration", "request": r}
            for i, r in enumerate(data["train"])
        ]
        prefix = a.output.resolve() / "activation"
        os.environ["TENDEM_DRAFT_CALIB"] = str(prefix)

        def collect(url, cases, control, log):
            prefix.with_suffix(".reset").touch()
            for _ in range(45):
                if prefix.with_suffix(".ready").exists():
                    break
                time.sleep(1)
            else:
                raise RuntimeError("calibration reset did not complete")
            rows = [panel.generate(url, c) for c in cases]
            prefix.with_suffix(".dump").touch()
            for _ in range(45):
                paths = list(a.output.glob("activation.*.json"))
                if len(paths) == 1:
                    break
                time.sleep(1)
            else:
                raise RuntimeError("no scale capture")
            stats = json.loads(paths[0].read_bytes())
            if len(stats["layers"]) != 5 or not all(
                math.isfinite(v) and v > 0
                for r in stats["layers"]
                for v in (r["down_input"], r["mlp_input"])
            ):
                raise ValueError("invalid activation ranges")
            (a.output / "ranges.json").write_text(json.dumps(stats, indent=2))
            return rows

        panel.run(
            a, "ranked-calibration", cases, measurement=collect, fp8_nomination=True
        )
        return
    original = a.parent
    check_activation_scales(a.quantized, a.w4a4)
    receipt = json.loads((a.w4a4 / "conversion.json").read_bytes())
    if (
        receipt["algo"] != "NVFP4"
        or len(receipt["tensors"]) != 15
        or receipt["source_sha256"] != panel.PARENT
        or receipt["output_sha256"] != panel.digest(a.w4a4 / "model.safetensors")
    ):
        raise ValueError("wrong W4A4 checkpoint")
    data = json.loads(a.plan.read_bytes())["cases"]
    cases = [
        case
        for dom in dict.fromkeys(c["domain"] for c in data)
        for case in [c for c in data if c["domain"] == dom][:2]
    ]
    for i, arm in enumerate(("w4a4", "public", "w4a16", "w4a16", "public", "w4a4")):
        lane = "stock" if arm == "public" else "ranked"
        a.parent = {"w4a4": a.w4a4, "w4a16": a.quantized, "public": original}[arm]
        os.environ.update(
            TENDEM_DRAFT_CHECK_W4A4=str(int(arm == "w4a4")),
            TENDEM_DRAFT_CHECK_QWEN35=str(int(arm != "public")),
            TENDEM_DRAFT_QUANT=str(int(arm != "public")),
        )

        def timed(url, cases, control, log, *, arm, reverse):
            if arm == "w4a4":
                if (
                    "TENDEM_QUANT_MLP 5 ModelOptFp4LinearMethod" not in log.read_text()
                    or "quant_algo=NVFP4," not in log.read_text()
                ):
                    raise ValueError("real W4A4 MLP not loaded")
            else:
                check_draft_load(
                    log,
                    lane="ranked" if arm == "w4a16" else "stock",
                    quantized=arm == "w4a16",
                )
            return measure(url, cases, control, log, reverse=reverse)

        panel.run(
            a,
            f"{lane}-{i}-{arm}",
            cases,
            measurement=partial(timed, arm=arm, reverse=i >= 3),
            fp8_nomination=arm != "public",
        )


if __name__ == "__main__":
    main()
