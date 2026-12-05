"""Confirm a minimum two-token source match for second proposals on new editing requests."""

import argparse
import json
from pathlib import Path

from compact_handoff import counts
from compact_mtp import HERE, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from feature_prefix_copy import PARENT
from native_task_crossover import measure_tasks
from original512_affine4 import Q4
from prompt_span_confirmation import PANEL as PRIOR
from prompt_span_confirmation import SOURCE as PRIOR_SOURCE
from prompt_span_confirmation import check_fixtures
from prompt_spans import replay
from repository_edits import TOKENIZER, prepare, reference_ast
from transformers import AutoTokenizer

PANEL = "0ebc10f784d185d93194aa6f441b4fa4160d10a3cc9bdf4fcb0c833df3749caa"
SOURCE = HERE / "gated-span-edits.json"


def run(engine, compatible_engine, target, four, parent, public, tendem, output):
    validate_target(target)
    check_fixtures(SOURCE, PANEL)
    if (
        digest(target / "tokenizer.json") != TOKENIZER
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
        or digest(parent / "token_fit.safetensors") != PARENT
    ):
        raise ValueError("unexpected tokenizer or native weights")
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    prior = prepare(tokenizer) + prepare(
        tokenizer, path=PRIOR_SOURCE, panel_digest=PRIOR
    )
    seen = {tuple(c["request"]["token_ids"]) for c in prior}
    cases = prepare(tokenizer, path=SOURCE, panel_digest=PANEL)
    for c in cases:
        ids = tuple(c["request"]["token_ids"])
        if ids in seen:
            raise ValueError("repeated editing input")
        seen.add(ids)
        c["domain"] = c["edit_kind"]
    args = {
        "direct": ["direct"],
        "public": ["public", public],
        "feature-span2": ["feature-prompt-span2", parent],
        "gated": ["gated-span2"],
        Q4: [Q4, four],
        "copy-only": ["target-copy", "234"],
        "tendem": ["tendem", tendem],
        "feature-gated": ["feature-gated-span2", parent],
        "one": ["prompt-span1"],
        "two": ["prompt-span2"],
    }
    measure_tasks(
        engine,
        compatible_engine,
        target,
        cases,
        tokenizer,
        args,
        "gated",
        PANEL,
        output,
        additional_native=("feature-gated", "feature-span2", "copy-only", "one", "two"),
        proposal_widths=dict.fromkeys(
            ("gated", "two", "feature-span2", "feature-gated"), 2
        ),
        grader=reference_ast,
        extra_comparisons=(
            ("gated", "two"),
            ("gated", "one"),
            ("gated", "copy-only"),
            ("feature-gated", "feature-span2"),
            ("feature-gated", "gated"),
        ),
    )
    summary = json.loads((output / "summary.json").read_bytes())
    hashes = summary["raw_sha256"]
    for arm, width, min_match in (("gated", 2, 2), ("one", 1, 1), ("two", 2, 1)):
        files = [n for n in hashes if n.split("-", 1)[-1] == arm + ".json"]
        if len(files) != 2:
            raise ValueError("missing gate crossover")
        for name in files:
            for c, r in zip(cases, archived(output / name, hashes[name]), strict=True):
                if (
                    counts(r)
                    != replay(
                        c["request"], r["token_ids"], width, min_double_match=min_match
                    )
                    or r["stats"]["copied"] != r["stats"]["proposed"]
                ):
                    raise ValueError("live proposal schedule differs from replay")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in (
        "engine",
        "compatible-engine",
        "target",
        "four",
        "parent",
        "public",
        "tendem",
        "output",
    ):
        p.add_argument("--" + n, type=Path, required=True)
    run(**vars(p.parse_args()))
