"""Freeze admission margins, capture new Qwen4 requests and measure the registered crossover."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from chat_scale_capture import chunks
from chat_scale_student import dataset, traces
from compact_mtp import digest, validate_target
from compact_prepacked_study import archived
from confidence_student import replay
from direct_features import capture as capture_rows
from direct_features import read
from discriminant_confirmation import bundle
from discriminant_copy import copy_tags, with_mask
from discriminant_rank import FISHER, WIDE_IDS
from discriminant_rank_live import validate_base
from hard_negative_readout import MARGINS, SEEDS, cost
from native_pair import write
from original512_prepacked import measure
from safetensors.torch import load_file
from stream_capture import splits

FRESH = "9fd008a128853a328e5f7404b4f75cfa33dfaa1e006b7e4733a3dc7cbf40236d"
EXTENDED = (*MARGINS, 48, 64, 96, 128, 192, 256, 512, 1000000)
MODES = ("parent", "uniform", "hard", "tail", "full")


def checkpoints(fisher, fitted):
    if digest(fisher) != FISHER:
        raise ValueError("unexpected parent")
    yield "parent", fisher
    for seed in SEEDS:
        for mode in MODES[1:]:
            name = f"{mode}-{seed}"
            yield name, fitted / (name + ".safetensors")


def calibrate(plan, rows, original, extra, study, fisher, fitted, wide, output):
    torch.set_num_threads(3)
    if digest(wide) != WIDE_IDS:
        raise ValueError("unexpected token list")
    ids = torch.tensor(json.loads(wide.read_bytes()))
    old = splits(original, extra, study)
    sources = {
        "chat": (rows / "val", "features", chunks(plan)["val"]),
        "code": old["code-validation"],
        "mixed": old["mixed-validation"],
    }
    panels = {p: (dataset([src]), copy_tags(src)) for p, src in sources.items()}
    results = {}
    for name, path in checkpoints(fisher, fitted):
        w = load_file(path)
        grid = {}
        for panel, (data, tags) in panels.items():
            groups = with_mask(traces(data, w["encoder"], w, ids), tags, 224)
            grid[panel] = {str(m): cost(replay(groups, m)) for m in EXTENDED}
        if name == "parent":
            reference = {p: v["32"] for p, v in grid.items()}

        costs = {
            m: sum(grid[p][str(m)] / ref for p, ref in reference.items())
            / len(reference)
            for m in EXTENDED
        }
        margin = min(EXTENDED, key=costs.__getitem__)
        results[name] = {
            "sha256": digest(path),
            "margin": margin,
            "ratio": costs[margin],
            "grid": grid,
        }
    write(output, results)


def requests(plan):
    return [
        {"id": c["id"], "domain": "chat", "panel": "chat", "request": c["request"]}
        for c in archived(plan, FRESH)
    ]


def capture(engine, target, plan, output):
    validate_target(target)
    capture_rows(
        engine, target, output, {"features": [c["request"] for c in requests(plan)]}
    )


def serve(engine, target, base, fitted, calibration, plan, capture, output):
    validate_target(target)
    validate_base(base)
    cases = requests(plan)
    read(capture, "features", [c["request"] for c in cases])
    reference = [
        {"token_ids": v}
        for v in json.loads((capture / "features.json").read_bytes())["output_ids"]
    ]
    settings = json.loads(calibration.read_bytes())
    with TemporaryDirectory(dir=output.parent) as workdir:
        commands = {"direct": ["direct"]}
        for route in ("parent", "uniform", "hard"):
            model = base
            name = "parent" if route == "parent" else route + "-7351"
            if route != "parent":
                checkpoint = fitted / (name + ".safetensors")
                if digest(checkpoint) != settings[name]["sha256"]:
                    raise ValueError("calibration identifies another checkpoint")
                model = Path(workdir) / name
                bundle(base, load_file(checkpoint), model, name)
            elif settings[name]["sha256"] != FISHER:
                raise ValueError("calibration identifies another parent")
            commands[route] = [
                "gated-feature",
                model,
                model,
                str(settings[name]["margin"]),
                "224",
            ]
        measure(
            engine,
            target,
            cases,
            reference,
            None,
            tuple(commands),
            commands,
            [
                ("hard", "uniform"),
                ("hard", "parent"),
                ("uniform", "parent"),
                ("parent", "direct"),
                ("hard", "direct"),
                ("uniform", "direct"),
            ],
            output,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    for fn, keys in (
        (calibrate, "plan rows original extra study fisher fitted wide output"),
        (capture, "engine target plan output"),
        (serve, "engine target base fitted calibration plan capture output"),
    ):
        cmd = sub.add_parser(fn.__name__)
        cmd.set_defaults(fn=fn)
        for key in keys.split():
            cmd.add_argument("--" + key, type=Path, required=True)
    args = vars(p.parse_args())
    args.pop("fn")(**args)
