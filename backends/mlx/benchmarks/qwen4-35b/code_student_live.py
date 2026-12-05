"""Compare three equal-budget continuations against the same direct Qwen4 outputs."""

import argparse
import json
from pathlib import Path

from code_student import PLAN
from compact_mtp import digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from direct_features import read
from feature_prefix_copy import PARENT
from original512_prepacked import measure


def code_test(plan, rows):
    if digest(plan) != PLAN:
        raise ValueError("unexpected pinned MBPP plan")
    tasks = json.loads(plan.read_bytes())["splits"]["test"]
    requests = [v["request"] for v in tasks]
    read(rows, "test", requests)
    direct = json.loads((rows / "test.json").read_bytes())["output_ids"]
    cases = [
        {
            "panel": "mbpp-test",
            "domain": "code",
            "id": f"mbpp-{v['id']}",
            "request": v["request"],
        }
        for v in tasks
    ]
    return cases, [{"token_ids": ids} for ids in direct]


def run(engine, target, parent, four, models, plan, rows, output):
    validate_target(target)
    if (
        digest(parent / "token_fit.safetensors") != PARENT
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
    ):
        raise ValueError("unexpected reference weights")
    cases, refs = code_test(plan, rows)
    arms = {
        "direct": ["direct"],
        "miss-code": ["feature-prefix", models / "miss-code-7351", "234"],
        "parent": ["feature-prefix", parent, "234"],
        "mtp": ["original512-affine4", four],
        "previous": ["feature-prefix", models / "previous-7351", "234"],
        "copy": ["target-copy", "234"],
        "all-code": ["feature-prefix", models / "all-code-7351", "234"],
    }
    measure(
        engine,
        target,
        cases,
        refs,
        None,
        tuple(arms),
        arms,
        [("miss-code", a) for a in arms if a != "miss-code"],
        output,
    )
    reference = json.loads((models / "summary.json").read_bytes())["panels"][
        "code-test"
    ]
    measured = json.loads((output / "summary.json").read_bytes())["panels"][
        "mbpp-test"
    ]["arms"]
    for arm in ("parent", "previous", "all-code", "miss-code"):
        want = reference[arm if arm == "parent" else arm + "-7351"]
        for key, counts in measured[arm]["counts_by_launch"].items():
            if (
                key in ("rounds", "proposed", "accepted", "copied")
                and counts != [want[key]] * 2
            ):
                raise ValueError(
                    f"{arm} serving differs from training replay for {key}"
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "parent", "four", "models", "plan", "rows", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
