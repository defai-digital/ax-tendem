"""Capture the pinned UltraChat scaling panel with the deployed Qwen4 MXFP4 target."""

import argparse
import json
from pathlib import Path

from compact_mtp import digest, validate_target
from direct_features import capture, read

PLAN = "170f905e7bce49b80ab656b57ef6d11e468649dd12ddb6c4d9ecd2620037b63b"


def chunks(plan):
    if digest(plan) != PLAN:
        raise ValueError("unexpected chat scaling plan")
    splits = json.loads(plan.read_bytes())["splits"]
    result = {}
    for key, cases in (("val", splits["validation"]), ("test", splits["test"])):
        result[key] = [c["request"] for c in cases]
    for i in range(16):
        result[f"train-{i:02d}"] = [
            c["request"] for c in splits["train"][64 * i : 64 * (i + 1)]
        ]
    return result


def run(engine, target, plan, output):
    validate_target(target)
    engine_hash = digest(engine)
    output.mkdir(parents=True, exist_ok=True)
    for name, requests in chunks(plan).items():
        dest = output / name
        if dest.exists():
            read(dest, "features", requests)
            if (
                json.loads((dest / "features.json").read_bytes())["engine"]
                != engine_hash
            ):
                raise ValueError(f"capture engine differs in {name}")
        else:
            capture(engine, target, dest, {"features": requests})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "target", "plan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
