"""Export the validated extra token rows and compare them on unseen ToolACE calls."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import torch
from compact_mtp import digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from direct_features import read
from history_pointer import MANIFEST
from native_pair import write
from native_task_crossover import validate_comparators
from safetensors.torch import load_file, save_file
from suffix_comparators import crossover
from toolcall_panel import CONFIRMATION, load_plan
from toolcall_vocabulary import extend
from trained_feature_manifest import export

FIT = "aba98330c37f04b4dcd7b647ee68a6a05b2592622478b35cec43a251849e0a80"


def deploy(bundle, fitted, output):
    report = archived(fitted / "result.json", FIT)
    if not report["advance"] or digest(export(bundle, 64, 224)) != MANIFEST:
        raise ValueError("unexpected parent or unsuccessful fit")
    choice = report["seeds"]["7351"]
    path = fitted / "7351.safetensors"
    if choice["offset"] == "off" or digest(path) != choice["weights"]:
        raise ValueError("unexpected confirmation weights")
    added = load_file(path)
    old_ids = torch.tensor(json.loads((bundle / "ids.json").read_bytes()))
    ids, params = extend(
        load_file(bundle / "readout.safetensors"),
        old_ids,
        added["rows"],
        added["bias"],
        report["new_ids"],
        int(choice["offset"]),
    )
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "expanded"
        root.mkdir()
        for name in ("token_fit.safetensors", "student.json"):
            copyfile(bundle / name, root / name)
        write(root / "ids.json", ids.tolist())
        save_file(params, str(root / "readout.safetensors"))
        config = json.loads((bundle / "readout.json").read_bytes())
        config.update(
            rows=len(ids),
            ids=digest(root / "ids.json"),
            weights=digest(root / "readout.safetensors"),
        )
        write(root / "readout.json", config)
        manifest = export(root, 64, 224)
        root.rename(output)
    return output / manifest.name


def compare(
    engine,
    comparator,
    target,
    four,
    public,
    tendem,
    bundle,
    fitted,
    plan,
    capture,
    output,
):
    validate_target(target)
    validate_comparators(public, tendem)
    if digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4:
        raise ValueError("unexpected native MTP weights")
    cases = [
        dict(c, panel="tool", domain="tool", id=str(c["id"]))
        for c in load_plan(plan, CONFIRMATION)
    ]
    read(capture, "features", [c["request"] for c in cases])
    refs = json.loads((capture / "features.json").read_bytes())["output_ids"]
    with TemporaryDirectory(dir=output.parent) as tmp:
        expanded = Path(tmp) / "expanded"
        deploy(bundle, fitted, expanded)
        arms = {
            "direct": (engine, ["direct"], False),
            "public": (comparator, ["public", public], False),
            "tail": (engine, ["gated-feature", bundle, bundle, "64", "224"], True),
            "retuned": (engine, ["gated-feature", bundle, bundle, "192", "224"], True),
            "expanded": (
                engine,
                ["gated-feature", expanded, expanded, "64", "224"],
                True,
            ),
            "tendem": (comparator, ["tendem", tendem], False),
            "mtp": (engine, ["original512-affine4", four], True),
        }
        crossover(
            arms,
            cases,
            refs,
            [("expanded", a) for a in arms if a != "expanded"],
            target,
            output,
            measure_memory=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for name, fn, keys in (
        ("deploy", deploy, "bundle fitted output"),
        (
            "compare",
            compare,
            "engine comparator target four public tendem bundle fitted plan capture output",
        ),
    ):
        cmd = sub.add_parser(name)
        cmd.set_defaults(fn=fn)
        for key in keys.split():
            cmd.add_argument("--" + key, type=Path, required=True)
    args = vars(parser.parse_args())
    result = args.pop("fn")(**args)
    if result is not None:
        print(result)
