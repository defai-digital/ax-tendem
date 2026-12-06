"""Refine five AX Quant W4A16 draft down projections on recorded MLP inputs."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from axquant.nvfp4 import Nvfp4Tensor, dequantize_nvfp4
from axquant.nvfp4_refinement import refine_nvfp4_scales
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.compare_drafters import check_quantized_artifacts


def activations(directory, layer, receipt):
    path = directory / f"layer-{layer}.bf16"
    count = sum(receipt["rounds"]) * 8 * 6144
    if path.stat().st_size != 2 * count:
        raise ValueError("MLP activation count differs from serving capture")
    return torch.from_file(str(path), dtype=torch.bfloat16, size=count).view(-1, 6144)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "quantized", "traces", "calibration", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    check_quantized_artifacts(args.quantized)
    if panel.digest(args.parent / "model.safetensors") != panel.PARENT:
        raise ValueError("unexpected BF16 source drafter")
    plan = json.loads(args.calibration.read_bytes())
    splits = {}
    for s in ("train", "validation"):
        receipt = json.loads((args.traces / s / "receipt.json").read_bytes())
        if receipt["requests"] != plan[s] or receipt["parent_sha256"] != panel.PARENT:
            raise ValueError("on-policy calibration prompts or parent mismatch")
        splits[s] = receipt
    if {tuple(r["token_ids"]) for r in plan["train"]} & {
        tuple(r["token_ids"]) for r in plan["validation"]
    }:
        raise ValueError("overlapping trace splits")
    weights = load_file(args.parent / "model.safetensors")
    packed = load_file(args.quantized / "model.safetensors")
    changes = {}
    scores = {}
    for i in range(5):
        stem = f"layers.{i}.mlp.down_proj"
        w = weights[stem + ".weight"].float()
        train, valid = (
            activations(args.traces / s, i, splits[s]) for s in ("train", "validation")
        )
        moment = train.float().square().mean(0).double().numpy()
        raw = packed[stem + ".weight"]
        scale = packed[stem + ".weight_scale"]
        # ModelOpt stores the reciprocal of AX Quant's inverse global scale.
        inv = 1.0 / float(packed[stem + ".weight_scale_2"])
        baseline = Nvfp4Tensor(
            raw.numpy(),
            scale.view(torch.uint8).numpy(),
            inv,
            tuple(w.shape),
            "modelopt",
        )
        fitted = refine_nvfp4_scales(w.numpy(), baseline, moment)
        metrics = {}
        for label, tensor in (("rtn", baseline), ("refined", fitted)):
            error = torch.from_numpy(dequantize_nvfp4(tensor)) - w
            metrics[label] = {
                "weight_sse": float(error.double().square().sum()),
                "validation_output_sse": sum(
                    float((x.float() @ error.T).double().square().sum())
                    for x in valid.split(128)
                ),
            }
        changes[stem + ".weight"] = torch.from_numpy(fitted.packed)
        changes[stem + ".weight_scale"] = torch.from_numpy(fitted.scale_bytes).view(
            torch.float8_e4m3fn
        )
        scores[stem] = metrics
    args.output.mkdir()
    packed.update(changes)
    shutil.copyfile(args.quantized / "config.json", args.output / "config.json")
    save_file(packed, args.output / "model.safetensors", metadata={"format": "pt"})
    result = {
        "parent_sha256": panel.PARENT,
        "baseline_sha256": panel.digest(args.quantized / "model.safetensors"),
        "fitted_sha256": panel.digest(args.output / "model.safetensors"),
        "layers": scores,
        "traces": {s: panel.digest(args.traces / s / "receipt.json") for s in splits},
    }
    (args.output / "fit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
