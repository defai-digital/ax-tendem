"""Screen the BF16 Qwen4 width-eight gate/up GEMM tile on matched serving requests."""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.ple_placement import PLAN, measure_lane

NAME = "E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition.json"


def width_eight_override(table):
    old = {int(k): v for k, v in table.items()}
    if not {4, 8, 16} <= old.keys() or old[4] == old[8]:
        raise ValueError("expected distinct upstream width-four and width-eight tiles")
    # The runtime chooses the nearest key, with ties resolved in file order.
    # Fill the intervening sizes before replacing M=8 to preserve prefill behavior.
    result = dict(old)
    for m in range(1, 16):
        result[m] = old[min(old, key=lambda k: abs(k - m))]
    result[8] = old[4]
    return result


def make_view(src, dst):
    versions = src / "configs"
    current = "triton_3_8_0"
    orig = versions / "triton_3_6_0" / NAME
    if (versions / current / NAME).exists() or not orig.is_file():
        raise ValueError("expected the measured 3.8.0 to 3.6.0 fallback")
    dest = dst / "configs" / current
    dest.mkdir(parents=True)
    for v in versions.iterdir():
        if v.name != current:
            (dest.parent / v.name).symlink_to(
                v.resolve(), target_is_directory=v.is_dir()
            )
    for f in (versions / current).iterdir():
        (dest / f.name).symlink_to(f.resolve(), target_is_directory=f.is_dir())
    (dest / NAME).write_text(
        json.dumps(width_eight_override(json.loads(orig.read_bytes())))
    )
    return dest / NAME


def tile_launches(public_control):
    order = (("ranked", False), ("ranked", True))
    if public_control:
        order = (("ranked", False), ("stock", True), ("stock", False), ("ranked", True))
    for i, (lane, tuned) in enumerate((*order, *reversed(order))):
        label = f"{lane}-{i}-{'tuned' if tuned else 'default'}"
        yield label, lane, tuned, i >= len(order)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "parent", "basis", "plan", "output", "config-root"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--port", default=31465, type=int)
    p.add_argument(
        "--public-control",
        action="store_true",
        help="interleave public DFlash2 and Tendem at both tile settings",
    )
    a = p.parse_args()
    a.bf16_target = True
    a.block_size = 8
    a.paired_shortlist = None
    panel.validate_artifacts(a)
    plan = json.loads(a.plan.read_bytes())
    if (
        panel.digest(a.plan) != PLAN
        or panel.digest(a.target / "tokenizer-compat/tokenizer.json")
        != plan["tokenizer_sha256"]
    ):
        raise ValueError("unexpected prompts or tokenizer")
    a.output.mkdir()
    root = (a.output / "tile-control").resolve()
    config = make_view(a.config_root, root)
    cases = [
        c
        for domain in dict.fromkeys(c["domain"] for c in plan["cases"])
        for c in [c for c in plan["cases"] if c["domain"] == domain][:2]
    ]
    if len(cases) != 8:
        raise ValueError("expected two requests from each of four domains")
    for key in (
        "AX_TENDEM_VERIFY_TRACE",
        "AX_TENDEM_BOUNDED_QSA",
        "TENDEM_DRAFT_QUANT",
        "TENDEM_DRAFT_CALIB",
        "TENDEM_DRAFT_CHECK_W4A4",
    ):
        os.environ.pop(key, None)
    os.environ.update(
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
    )
    for label, lane, tuned, reverse in tile_launches(a.public_control):
        os.environ["SGLANG_MOE_CONFIG_DIR"] = str(
            root if tuned else a.config_root.resolve()
        )
        panel.run(
            a,
            label,
            cases,
            measurement=partial(measure_lane, lane=lane, reverse=reverse),
        )
        log = (a.output / (label + ".log")).read_text()
        marker = f"Using MoE kernel config from {config}."
        if (marker in log) != tuned or (
            not tuned and f"triton_3_6_0/{NAME}." not in log
        ):
            raise ValueError(
                "serving did not load the intended gate/up GEMM tile table"
            )


if __name__ == "__main__":
    main()
