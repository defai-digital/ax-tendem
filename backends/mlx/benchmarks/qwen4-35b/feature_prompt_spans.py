"""Compare the released feature copy policy with two-token prompt spans and learned fallback."""

import argparse
import json
from pathlib import Path

from compact_mtp import digest, validate_target
from compact_prepacked_study import archived
from feature_prefix_copy import PARENT
from original512_prepacked import measure
from prompt_spans import inputs, replay


def run(engine, target, parent, repository, workflows, output):
    validate_target(target)
    if digest(parent / "token_fit.safetensors") != PARENT:
        raise ValueError("unexpected feature checkpoint")
    cases, refs = inputs(repository, workflows)
    args = {
        "feature-copy": ["feature-prefix", parent, "234"],
        "prompt-span2": ["prompt-span2"],
        "feature-span2": ["feature-prompt-span2", parent],
    }
    measure(
        engine,
        target,
        cases,
        refs,
        None,
        tuple(args),
        args,
        [("feature-span2", "feature-copy"), ("feature-span2", "prompt-span2")],
        output,
        proposal_widths={"feature-span2": 2, "prompt-span2": 2},
    )
    summary = json.loads((output / "summary.json").read_bytes())
    seen = {}
    for i, arm in enumerate(summary["launch_order"]):
        name = f"{i}-{arm}.json"
        rows = archived(output / name, summary["raw_sha256"][name])
        copied = [r["stats"]["copied"] for r in rows]
        if arm in seen and seen[arm] != copied:
            raise ValueError("copy count differs across launches")
        seen[arm] = copied
        for r, c in zip(rows, cases, strict=True):
            stats = r["stats"]
            if (
                type(stats["copied"]) is not int
                or not 0 <= stats["copied"] <= stats["proposed"]
            ):
                raise ValueError("invalid copy count")
            if arm == "prompt-span2" and (
                stats["rounds"],
                stats["copied"],
                stats["accepted"],
            ) != replay(c["request"], r["token_ids"], 2):
                raise ValueError("target-only span schedule differs from measured IDs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "target", "parent", "repository", "workflows", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
