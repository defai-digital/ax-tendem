"""Measure the gated shortlist on held-out MBPP prompts with a zero-margin control."""

import argparse
import json
from pathlib import Path

from compact_mtp import digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from confidence_comparators import MARGIN, PLAN
from folded_comparators import CODE_ENCODER, SHORT_IDS, SHORT_ROWS
from folded_student_live import launches
from native_pair import write
from original512_prepacked import measure

COUNTS = ("rounds", "accepted", "proposed", "copied")


def verify(output):
    meta = json.loads((output / "summary.json").read_bytes())
    shas = meta["raw_sha256"]
    plans = archived(output / "plan.json", PLAN)
    by_arm = {
        a: [archived(output / k, shas[k]) for k in launches(shas, a)]
        for a in ("always", "short", "confidence")
    }
    for left, right in [
        *zip(by_arm["always"], by_arm["short"], strict=True),
        by_arm["confidence"],
    ]:
        for c, v, w in zip(plans, left, right, strict=True):
            if v["token_ids"] != w["token_ids"] or any(
                v["stats"][k] != w["stats"][k] for k in COUNTS
            ):
                raise ValueError(f"proposal schedule differs on {c['id']}")
    write(
        output / "parity.json",
        {
            "zero_margin_requests_per_launch": len(plans),
            "confidence_repeat_requests": len(plans),
            "counters": list(COUNTS),
        },
    )


def run(engine, target, bundle, four, plan, calibration, output):
    validate_target(target)
    cases = archived(plan, PLAN)
    margin = json.loads(calibration.read_bytes())["selected_margin"]
    if (
        margin != MARGIN
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
        or digest(bundle / "token_fit.safetensors") != CODE_ENCODER
        or digest(bundle / "ids.json") != SHORT_IDS
        or digest(bundle / "readout.safetensors") != SHORT_ROWS
    ):
        raise ValueError("unexpected calibrated configuration")
    arms = {
        "direct": ["direct"],
        "confidence": ["gated-feature", bundle, bundle, str(margin)],
        "copy": ["target-copy", "234"],
        "mtp": ["original512-affine4", four],
        "short": ["folded-feature", bundle, bundle],
        "always": ["gated-feature", bundle, bundle, "0"],
    }
    measure(
        engine,
        target,
        cases,
        None,
        None,
        tuple(arms),
        arms,
        [("confidence", a) for a in arms if a != "confidence"],
        output,
    )
    verify(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "bundle", "four", "plan", "calibration", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
