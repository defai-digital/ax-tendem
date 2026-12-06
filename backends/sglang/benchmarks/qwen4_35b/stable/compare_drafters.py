"""Compare one standalone Tendem variant with public DFlash2 on four fresh servers."""

import argparse
import json
import os
import sys
import tempfile
from contextlib import nullcontext
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from bounded.crossover import measure


def check_draft_load(log, *, lane, quantized):
    header = log.read_text()
    gathered = (
        lane == "ranked" and os.environ.get("AX_TENDEM_CUDA_GATHERED_PROJECTION") == "1"
    )
    if ("TENDEM_GATHERED_PROJECTION_ACTIVE" in header) != gathered:
        raise RuntimeError(f"unexpected gathered projection activation in {lane}")
    expected = quantized and lane == "ranked"
    loads = [
        line.split("type=DFlash2DraftModel,", 1)[1]
        for line in header.splitlines()
        if "Load weight end." in line and "type=DFlash2DraftModel," in line
    ]
    load_prefix = (
        "quant=modelopt_fp4, quant_algo=W4A16_NVFP4, avail mem="
        if expected
        else "avail mem="
    )
    if not loads or any(not load.lstrip().startswith(load_prefix) for load in loads):
        raise RuntimeError(f"missing or unexpected drafter weight load in {lane}")
    for marker in (
        "TENDEM_DRAFT_QUANT live: DFlash2DraftModel.supports_quantization=True",
        "TENDEM_QUANT_MLP 5 ModelOptNvFp4A16LinearMethod",
    ):
        if (marker in header) != expected:
            raise RuntimeError(f"unexpected drafter quantization in {lane}: {marker}")
    if "TENDEM_DRAFT_CALIB live:" in header:
        raise RuntimeError("draft calibration was active during timing")


def check_quantized_artifacts(path, *, refined=False):
    expected = (
        "3a784fc2814e2c18011911bed356585180abdd2100349ea7e64ef9e11c252202"
        if refined
        else "9fdd116be15fa7caf7e6d0aa813147a770ad3f437ff642e27b5de42a8fe5bd49"
    )
    if (
        panel.digest(path / "model.safetensors") != expected
        or panel.digest(path / "config.json") != QUANT_CONFIG
    ):
        raise ValueError("unexpected weight-only drafter")


def materialize_fusion(base, fitted, target, directory):
    """Copy the measured checkpoint with only its validated fusion matrix replaced."""
    from safetensors.torch import load_file, save_file

    report = json.loads((fitted / "result.json").read_bytes())
    weight = fitted / "fusion.safetensors"
    if (
        report["target_index_sha256"]
        != panel.digest(target / "model.safetensors.index.json")
        or report["draft_sha256"] != panel.digest(base / "model.safetensors")
        or report["weight_sha256"] != panel.digest(weight)
    ):
        raise ValueError("fitted fusion does not belong to this target and draft")
    updated = load_file(weight)
    original = load_file(base / "model.safetensors")
    if set(updated) != {"fc.weight"}:
        raise ValueError("expected a single fitted fusion matrix")
    matrix = updated["fc.weight"]
    if (
        matrix.shape != original["fc.weight"].shape
        or matrix.dtype != original["fc.weight"].dtype
        or not matrix.isfinite().all()
    ):
        raise ValueError("fitted fusion shape, dtype or values are invalid")
    for f in base.iterdir():
        if f.name != "model.safetensors":
            (directory / f.name).symlink_to(f.resolve(), target_is_directory=f.is_dir())
    original["fc.weight"] = matrix
    save_file(original, directory / "model.safetensors")


def measure_draft(base, cases, control, log, *, rep, lane, quantized):
    check_draft_load(log, lane=lane, quantized=quantized)
    rows = measure(base, cases, control, log, rep)
    for row in rows:
        row["arm"] = lane
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "parent", "basis", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--folded-fusion",
        type=Path,
        help="validated folded fc.weight and training receipt",
    )
    p.add_argument("--quantized", type=Path, help="W4A16 draft in the Tendem lane")
    p.add_argument(
        "--refined-scales",
        action="store_true",
        help="use the calibrated W4A16 down projections",
    )
    head = p.add_mutually_exclusive_group()
    head.add_argument(
        "--bf16-head", action="store_true", help="BF16 nomination in the Tendem lane"
    )
    head.add_argument(
        "--fp8-head", action="store_true", help="FP8 nomination in the Tendem lane"
    )
    p.add_argument("--fp8-rank", type=int, choices=(256, 512), default=512)
    p.add_argument("--fp8-nominees", type=int, choices=(512, 1024), default=1024)
    p.add_argument("--plans", type=Path, nargs=2, required=True)
    p.add_argument(
        "--paired-request-order",
        action="store_true",
        help="use the same prompt and stop-mode order within each adjacent AB or BA pair",
    )
    p.add_argument("--port", type=int, default=31465)
    p.add_argument("--stable-target", action="store_true")
    p.add_argument(
        "--ple-placement",
        choices=("pinned", "device"),
        help="place the same target PLE table in pinned host memory or on the GPU",
    )
    p.add_argument(
        "--bf16-target",
        action="store_true",
        help="check the official BF16 target weights instead of the AX Quant NVFP4 pack",
    )
    p.add_argument(
        "--block-size",
        type=int,
        choices=(4, 8),
        default=8,
        help="shared DFlash2 verification width for stock and Tendem",
    )
    args = p.parse_args()
    if not (args.quantized or args.fp8_head or args.bf16_head):
        p.error("select --bf16-head, --fp8-head or --quantized")
    if not args.fp8_head and (args.fp8_rank, args.fp8_nominees) != (512, 1024):
        p.error("custom FP8 rank and nomination width require --fp8-head")
    panel.validate_artifacts(args)
    if args.refined_scales and not args.quantized:
        p.error("--refined-scales requires a calibrated --quantized checkpoint")
    if args.refined_scales:
        check_quantized_artifacts(args.quantized, refined=True)
    elif args.quantized:
        check_quantized_artifacts(args.quantized)
    args.paired_shortlist = None
    args.output.mkdir()
    os.environ.pop("AX_TENDEM_BOUNDED_QSA", None)
    os.environ.pop("TENDEM_DRAFT_CALIB", None)
    for key in (
        "AX_TENDEM_STABLE_HC",
        "AX_TENDEM_STABLE_NVFP4_ROUTES",
        "AX_TENDEM_ORDERED_NVFP4_REDUCE",
    ):
        os.environ.pop(key, None)
        if args.stable_target:
            os.environ[key] = "1"
    cases = []
    for path in args.plans:
        plan = json.loads(path.read_text())
        if (
            panel.digest(args.target / "tokenizer-compat/tokenizer.json")
            != plan["tokenizer_sha256"]
        ):
            raise ValueError("tokenizer differs from frozen requests")
        cases.extend(dict(r, panel=path.stem) for r in plan["cases"])
    identities = {(c["panel"], c["domain"], c["id"]) for c in cases}
    if len(identities) != len(cases) or any(
        len(c["request"]["token_ids"]) + max(64, c["request"]["max_new_tokens"]) > 1024
        for c in cases
    ):
        raise ValueError("duplicate request or request exceeds the tested context")
    if args.quantized:
        suffix = "combined" if args.fp8_head else "weightonly"
    else:
        suffix = "fp8" if args.fp8_head else "bf16"
    order_ids = [0, 0, 1, 1] if args.paired_request_order else [0, 1, 2, 3]
    (args.output / "regime.json").write_text(
        json.dumps(
            {
                "target_precision": "bf16"
                if args.bf16_target
                else "nvfp4_experts_w4a16",
                "target_index_sha256": panel.digest(
                    args.target / "model.safetensors.index.json"
                ),
                "block_size": args.block_size,
                "drafter_precision": "w4a16_mlp" if args.quantized else "bf16",
                "nomination": "fp8" if args.fp8_head else "bf16",
                "ranked_projection": "gathered_sm120"
                if os.environ.get("AX_TENDEM_CUDA_GATHERED_PROJECTION") == "1"
                else "gather_then_linear",
                "stable_target": args.stable_target,
                "request_order_ids": order_ids,
                "ple_placement": args.ple_placement or "runtime_default",
                **(
                    {"down_projection_scales": "activation_second_moment"}
                    if args.refined_scales
                    else {}
                ),
            },
            indent=2,
        )
        + "\n"
    )
    storage = tempfile.TemporaryDirectory() if args.folded_fusion else nullcontext(None)
    with storage as tmp:
        fitted = Path(tmp) if tmp else None
        if fitted:
            materialize_fusion(
                args.quantized or args.parent, args.folded_fusion, args.target, fitted
            )
            (args.output / "fitted.json").write_text(
                json.dumps(
                    {
                        "receipt_sha256": panel.digest(
                            args.folded_fusion / "result.json"
                        ),
                        "serving_sha256": panel.digest(fitted / "model.safetensors"),
                    },
                    indent=2,
                )
                + "\n"
            )
        for rep, lane in enumerate(("ranked", "stock", "stock", "ranked")):
            os.environ.pop("TENDEM_DRAFT_CHECK_W4A4", None)
            os.environ.pop("TENDEM_DRAFT_QUANT", None)
            os.environ.pop("TENDEM_DRAFT_CHECK_QWEN35", None)
            if args.quantized and lane == "ranked":
                os.environ["TENDEM_DRAFT_QUANT"] = "1"
                os.environ["TENDEM_DRAFT_CHECK_QWEN35"] = "1"
            label = f"{lane}-{rep}-{suffix}"
            launch_args = argparse.Namespace(**vars(args))
            if args.quantized and lane == "ranked":
                launch_args.parent = args.quantized
            if fitted and lane == "ranked":
                launch_args.parent = fitted
            panel.run(
                launch_args,
                label,
                cases,
                measurement=partial(
                    measure_draft,
                    rep=order_ids[rep],
                    lane=lane,
                    quantized=bool(args.quantized),
                ),
                fp8_nomination=args.fp8_head and lane == "ranked",
            )
            print(label, flush=True)


QUANT_CONFIG = "3c8d1fb1c758a3322b076adf281419649e0ea88683e5e6c965f5707ade162e39"
if __name__ == "__main__":
    main()
