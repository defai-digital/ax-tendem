"""Time the calibrated folded student on disjoint code requests and graded JSON workflows."""

import argparse
import json
from pathlib import Path

from compact_mtp import HERE, digest, validate_target
from compact_prepacked_study import archived
from compact_workflow import grade
from folded_comparators import validate_weights
from native_pair import write
from repository_edits import TOKENIZER
from suffix_comparators import crossover

PLAN = "0be4051b6b3f4517aef5440c0c4ca3de8f048e503485058261c7ac7fe8230e44"
MARGIN = 1.5


def run(
    engine, comparator, target, public, tendem, four, bundle, live, workflow, output
):
    from tokenizers import Tokenizer

    validate_target(target)
    validate_weights(public, tendem, four, bundle)
    code_sha = json.loads((live / "summary.json").read_bytes())["raw_sha256"]
    work_sha = json.loads((HERE / "compact-workflow-results.json").read_bytes())[
        "ranks"
    ]["workflow_sha256"]
    cases = archived(live / "plan.json", PLAN)
    rows = archived(live / "0-direct.json", code_sha["0-direct.json"])
    cases += archived(workflow / "plan.json", work_sha["plan.json"])
    rows += archived(workflow / "00-direct.json", work_sha["00-direct.json"])
    refs = [r["token_ids"] for r in rows]
    if (
        len(cases) != len({tuple(c["request"]["token_ids"]) for c in cases})
        or digest(target / "tokenizer.json") != TOKENIZER
    ):
        raise ValueError("expected disjoint requests and pinned tokenizer")
    arms = {
        "direct": (engine, ["direct"], False),
        "tendem": (comparator, ["tendem", tendem], False),
        "confidence": (engine, ["gated-feature", bundle, bundle, str(MARGIN)], True),
        "public": (comparator, ["public", public], False),
        "mtp": (engine, ["original512-affine4", four], True),
    }
    crossover(
        arms,
        cases,
        refs,
        [("confidence", k) for k in arms if k != "confidence"],
        target,
        output,
    )
    tok = Tokenizer.from_file(str(target / "tokenizer.json"))
    summary = json.loads((output / "summary.json").read_bytes())
    quality = {}
    for i, arm in enumerate(summary["order"]):
        file = f"{i}-{arm}.json"
        batch = archived(output / file, summary["raw_sha256"][file])
        quality[file] = {
            c["id"]: grade(tok.decode(r["token_ids"]), c["expected"])
            for c, r in zip(cases, batch, strict=True)
            if "expected" in c
        }
    write(output / "workflow-quality.json", quality)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "engine",
        "comparator",
        "target",
        "public",
        "tendem",
        "four",
        "bundle",
        "live",
        "workflow",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
