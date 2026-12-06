"""Compare Qwen4 host and device PLE lookup with byte-identical target weights."""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.compare_drafters import check_draft_load
from stable.evolution_panel import measure

PLAN = "3135a5818b349a620fa619ba3420f726aaf7801d9b9e13846893d622cbc054d4"
ORDER = (
    ("direct", "device"),
    ("stock", "pinned"),
    ("ranked", "device"),
    ("direct", "pinned"),
    ("stock", "device"),
    ("ranked", "pinned"),
)


def measure_lane(base, cases, control, log, *, lane, reverse):
    if lane != "direct":
        check_draft_load(log, lane=lane, quantized=False)
    return measure(base, cases, control, log, reverse=reverse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "parent", "basis", "plan", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--port", type=int, default=31465)
    args = parser.parse_args()
    args.paired_shortlist = None
    args.block_size = 8
    panel.validate_artifacts(args)
    plan = json.loads(args.plan.read_bytes())
    if (
        panel.digest(args.plan) != PLAN
        or panel.digest(args.target / "tokenizer-compat/tokenizer.json")
        != plan["tokenizer_sha256"]
    ):
        raise ValueError("unexpected frozen requests or tokenizer")
    cases = []
    for domain in dict.fromkeys(c["domain"] for c in plan["cases"]):
        cases.extend([c for c in plan["cases"] if c["domain"] == domain][:2])
    args.output.mkdir()
    for var in (
        "AX_TENDEM_BOUNDED_QSA",
        "TENDEM_DRAFT_QUANT",
        "TENDEM_DRAFT_CALIB",
        "TENDEM_DRAFT_CHECK_QWEN35",
        "AX_TENDEM_VERIFY_TRACE",
    ):
        os.environ.pop(var, None)
    os.environ.update(
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
    )
    for i, (lane, placement) in enumerate((*ORDER, *reversed(ORDER))):
        args.ple_placement = placement
        label = f"{lane}-{i:02d}-{placement}"
        panel.run(
            args,
            label,
            cases,
            measurement=partial(measure_lane, lane=lane, reverse=i >= len(ORDER)),
            fp8_nomination=lane == "ranked",
        )
        print(label, flush=True)


if __name__ == "__main__":
    main()
