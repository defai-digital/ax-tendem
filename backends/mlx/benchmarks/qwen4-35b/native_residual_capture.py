"""Capture native direct ToolACE features and check them against archived target streams."""

import argparse
import json
from pathlib import Path

from compact_prepacked_study import archived
from direct_features import capture, read
from native_parameter_slot import TRAIN
from suffix_precedence import RECEIPTS
from suffix_student import digest


def run(engine, target, model, output):
    output.mkdir(parents=True, exist_ok=True)
    for split, sha in {"train": TRAIN, **RECEIPTS}.items():
        receipt = archived(model / (split + ".json"), sha)
        dest = output / split
        if not dest.exists():
            capture(engine, target, dest, {"features": receipt["requests"]})
        data = json.loads((dest / "features.json").read_bytes())
        if (
            data["engine"] != digest(engine)
            or data["output_ids"] != receipt["output_ids"]
        ):
            raise ValueError(
                f"{split} feature capture differs from the pinned teacher or executable"
            )
        read(dest, "features", receipt["requests"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "model", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
