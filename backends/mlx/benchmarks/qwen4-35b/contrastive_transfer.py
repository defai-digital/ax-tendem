"""Compare the validation-selected Qwen4 contrastive drafter with deployed alternatives."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from compact_mtp import digest, validate_target
from contrastive_confirmation import requests
from direct_features import read
from discriminant_confirmation import bundle
from discriminant_rank import FISHER
from discriminant_rank_live import validate_base
from folded_comparators import validate_weights
from hard_negative_readout import SEEDS
from safetensors.torch import load_file
from suffix_comparators import crossover
from trained_feature_manifest import export


def select(calibration, validation):
    parent = calibration["parent"]
    if parent["sha256"] != FISHER:
        raise ValueError("calibration identifies another parent")
    best = {}
    for mode in ("tail", "full"):
        ratios = []
        for seed in SEEDS:
            arm = calibration[f"{mode}-{seed}"]
            measured = validation["results"][str(seed)]["metrics"][mode]["chat"]
            if any(
                measured[k] < validation["parent"]["chat"][k] for k in ("top1", "top16")
            ):
                break
            if arm["ratio"] > 0.99 * parent["ratio"] or any(
                costs[str(arm["margin"])]
                > 1.01 * parent["grid"][p][str(parent["margin"])]
                for p, costs in arm["grid"].items()
            ):
                break
            ratios.append(arm["ratio"])
        if len(ratios) == len(SEEDS):
            best[mode] = max(ratios)
    if not best:
        raise ValueError("no full-vocabulary alternative qualified on validation")
    return min(best, key=best.__getitem__)


def deploy(base, fitted, calibration, output):
    validate_base(base)
    settings = json.loads(calibration.read_bytes())
    mode = select(settings, json.loads((fitted / "validation.json").read_bytes()))
    name = f"{mode}-{SEEDS[0]}"
    checkpoint = fitted / (name + ".safetensors")
    if digest(checkpoint) != settings[name]["sha256"]:
        raise ValueError("calibration identifies another checkpoint")
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "bundle"
        bundle(base, load_file(checkpoint), staged, name)
        manifest = export(staged, settings[name]["margin"], 224)
        staged.rename(output)
    return mode, output / manifest.name


def serve(
    engine,
    comparator,
    target,
    public,
    tendem,
    four,
    folded,
    base,
    fitted,
    calibration,
    plan,
    capture,
    output,
):
    validate_target(target)
    validate_weights(public, tendem, four, folded)
    cases = requests(plan)
    read(capture, "features", [c["request"] for c in cases])
    refs = json.loads((capture / "features.json").read_bytes())["output_ids"]
    settings = json.loads(calibration.read_bytes())
    with TemporaryDirectory(dir=output.parent) as tmp:
        model = Path(tmp) / "student"
        mode, manifest = deploy(base, fitted, calibration, model)
        m = json.loads(manifest.read_bytes())["margin"]
        arms = {
            "direct": (engine, ["direct"], False),
            "parent": (
                engine,
                ["gated-feature", base, base, str(settings["parent"]["margin"]), "224"],
                True,
            ),
            mode: (engine, ["gated-feature", model, model, str(m), "224"], True),
            "mtp": (engine, ["original512-affine4", four], True),
            "public": (comparator, ["public", public], False),
            "tendem": (comparator, ["tendem", tendem], False),
        }
        crossover(
            arms,
            cases,
            refs,
            [(mode, k) for k in arms if k != mode],
            target,
            output,
            measure_memory=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    for fn, keys in (
        (deploy, "base fitted calibration output"),
        (
            serve,
            "engine comparator target public tendem four folded base fitted calibration plan capture output",
        ),
    ):
        cmd = sub.add_parser(fn.__name__)
        cmd.set_defaults(fn=fn)
        for key in keys.split():
            cmd.add_argument("--" + key, type=Path, required=True)
    args = vars(p.parse_args())
    result = args.pop("fn")(**args)
    if result:
        print(result[1])
