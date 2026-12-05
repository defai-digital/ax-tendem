"""Compare the code-adapted shortlist with public DFlash2 and compatible Tendem."""

import argparse
from pathlib import Path

from calibrate import CONFIG, PARENT
from code_student_live import code_test
from compact_mtp import digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from fit_ranked_head import AFFINE_CONFIG, RELEASE_ARTIFACT
from suffix_comparators import crossover

CODE_ENCODER = "0fc8b9533897802e85e234d26c2e31a7532bfe514234c20bc9959e73c5d10999"
SHORT_ROWS = "bcb2c4505c3f59387645748220b8b19956917f5aa81a574b3e2b39db4f196d2d"
SHORT_IDS = "72dd39f78469fbe2b375594e1c0178833826a7efd8fd7a321979e1124c24f5c6"


def validate_weights(public, tendem, four, bundle):
    for folder, file, want in (
        (public, "config.json", CONFIG),
        (public, "model.safetensors", PARENT),
        (tendem, "config.json", AFFINE_CONFIG),
        (tendem, "model.safetensors", RELEASE_ARTIFACT["weights"]),
        (four, "mtp.safetensors", ORIGINAL_PACKED_Q4),
        (bundle, "token_fit.safetensors", CODE_ENCODER),
        (bundle, "readout.safetensors", SHORT_ROWS),
        (bundle, "ids.json", SHORT_IDS),
    ):
        if digest(folder / file) != want:
            raise ValueError(f"unexpected weights or configuration in {folder / file}")


def run(engine, comparator, target, public, tendem, four, bundle, plan, rows, output):
    validate_target(target)
    validate_weights(public, tendem, four, bundle)
    cases, refs = code_test(plan, rows)
    arms = {
        "direct": (engine, ["direct"], False),
        "public": (comparator, ["public", public], False),
        "adapted-short": (engine, ["folded-feature", bundle, bundle], True),
        "tendem": (comparator, ["tendem", tendem], False),
        "mtp": (engine, ["original512-affine4", four], True),
    }
    crossover(
        arms,
        cases,
        [row["token_ids"] for row in refs],
        [("adapted-short", k) for k in arms if k != "adapted-short"],
        target,
        output,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "engine",
        "comparator",
        "target",
        "public",
        "tendem",
        "four",
        "bundle",
        "plan",
        "rows",
        "output",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    run(**vars(p.parse_args()))
