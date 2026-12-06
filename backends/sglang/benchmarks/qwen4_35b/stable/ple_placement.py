"""Compare Qwen4 host and device PLE lookup with byte-identical target weights."""

import argparse
import json
import os
import sys
import tempfile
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


def conditions(precision):
    if not precision:
        return ORDER
    candidate = "int8" if precision == "int8" else "fp8"
    return tuple(
        (lane, candidate if place == "device" else "bf16") for lane, place in ORDER
    )


def make_precision_view(source, directory, *, row_int8=False):
    config = json.loads((source / "config.json").read_bytes())
    current = config["text_config"].get("ple_embedding_dtype")
    if current not in (None, "bfloat16"):
        raise ValueError("precision control requires a BF16 source PLE table")
    config["text_config"]["ple_embedding_dtype"] = (
        "ax_int8_row" if row_int8 else "float8_e4m3fn"
    )
    for member in source.iterdir():
        if member.name != "config.json":
            (directory / member.name).symlink_to(
                member.resolve(), target_is_directory=member.is_dir()
            )
    (directory / "config.json").write_text(json.dumps(config))


def measure_lane(base, cases, control, log, *, lane, reverse, quantized=False):
    if lane != "direct":
        check_draft_load(log, lane=lane, quantized=quantized)
    return measure(base, cases, control, log, reverse=reverse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "parent", "basis", "plan", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--port", type=int, default=31465)
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument(
        "--precision",
        action="store_true",
        help="compare pinned BF16 and FP8 PLE at unit scale",
    )
    precision.add_argument(
        "--row-int8",
        action="store_const",
        dest="precision",
        const="int8",
        help="compare pinned BF16 with the experimental row-scaled INT8 kernel",
    )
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
    source = args.target
    order = conditions(args.precision)
    with tempfile.TemporaryDirectory() as tmp:
        if args.precision:
            make_precision_view(source, Path(tmp), row_int8=args.precision == "int8")
        for i, (lane, condition) in enumerate((*order, *reversed(order))):
            args.target = Path(tmp) if condition in ("fp8", "int8") else source
            args.ple_placement = "pinned" if args.precision else condition
            label = f"{lane}-{i:02d}-{condition}"
            panel.run(
                args,
                label,
                cases,
                measurement=partial(measure_lane, lane=lane, reverse=i >= len(order)),
                fp8_nomination=lane == "ranked",
            )
            print(label, flush=True)


if __name__ == "__main__":
    main()
