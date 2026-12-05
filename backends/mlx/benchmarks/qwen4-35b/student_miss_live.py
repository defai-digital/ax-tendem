"""Run the first prespecified continuation seed and both released controls on eight edits."""

import argparse
import json
from pathlib import Path

from compact_mtp import HERE, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from feature_prefix_copy import PARENT
from feature_student import SEED
from original512_prepacked import measure
from student_miss_fit import STEPS


def run(engine, target, parent, four, models, reference, output):
    validate_target(target)
    if (
        digest(parent / "token_fit.safetensors") != PARENT
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
    ):
        raise ValueError("unexpected control weights")
    hashes = json.loads((HERE / "gated-span-results.json").read_bytes())["raw_sha256"]

    def load(n):
        return archived(reference / n, hashes[n])

    commands = {
        "parent": ["feature-prefix", parent, "234"],
        "mtp": ["original512-affine4", four],
        "uniform": ["feature-prefix", models / f"uniform-{SEED}", "234"],
        "copy": ["target-copy", "234"],
        "abstention": ["feature-prefix", models / f"abstention-{SEED}", "234"],
        "direct": ["direct"],
    }
    for arm in ("uniform", "abstention"):
        folder = commands[arm][1]
        meta = json.loads((folder / "student.json").read_bytes())
        c = meta["continuation"]
        if (
            meta["parent"] != PARENT
            or (c["seed"], c["updates"], c["loss_weight"]) != (SEED, STEPS, arm)
            or digest(folder / "token_fit.safetensors") != meta["weights"]["token_fit"]
        ):
            raise ValueError("unexpected continuation")
    measure(
        engine,
        target,
        load("plan.json"),
        load("0-direct.json"),
        None,
        tuple(commands),
        commands,
        [
            (a, b)
            for a, b in (
                ("abstention", "uniform"),
                ("abstention", "parent"),
                ("uniform", "parent"),
                ("parent", "mtp"),
                ("parent", "copy"),
                ("parent", "direct"),
            )
        ],
        output,
        counts_by_arm={
            "mtp": load("4-original512-affine4.json"),
            "copy": load("5-copy-only.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "parent", "four", "models", "reference", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
