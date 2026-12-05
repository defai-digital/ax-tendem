"""Time the first paired seed of the four-stream and final-mixer students."""

import argparse
from pathlib import Path

from compact_mtp import digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from folded_comparators import CODE_ENCODER, SHORT_IDS, SHORT_ROWS
from original512_prepacked import measure

PLAN = "b7c90f2b798772ef1feec95f61150aa4fed29717998e2e07dd55d11b8ffb2018"
STREAMS = "b6089fcf0d50f2cf3d42b66910b217ee47424d5df937cdd64a1fe3e87a8179c3"
MIXED = "2c5752b08b3584a4e9ccb92fab7d77aac0600ef512ce0e9ca34468bf1581b30d"


def run(engine, target, bundle, adapters, four, plan, output):
    validate_target(target)
    cases = archived(plan, PLAN)
    separated = adapters / "streams-7351.safetensors"
    mixed = adapters / "mixed-7351.safetensors"
    for file, want in (
        (bundle / "token_fit.safetensors", CODE_ENCODER),
        (bundle / "readout.safetensors", SHORT_ROWS),
        (bundle / "ids.json", SHORT_IDS),
        (separated, STREAMS),
        (mixed, MIXED),
        (four / "mtp.safetensors", ORIGINAL_PACKED_Q4),
    ):
        if digest(file) != want:
            raise ValueError(f"unexpected benchmark asset {file}")
    arms = {
        "direct": ["direct"],
        "streams": ["stream-project", bundle, separated],
        "confidence": ["gated-feature", bundle, bundle, "1.5"],
        "mixed": ["mixed-project", bundle, mixed],
        "mtp": ["original512-affine4", four],
    }
    comparisons = [("streams", arm) for arm in arms if arm != "streams"] + [
        ("mixed", "confidence")
    ]
    measure(engine, target, cases, None, None, tuple(arms), arms, comparisons, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "bundle", "adapters", "four", "plan", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(**vars(p.parse_args()))
