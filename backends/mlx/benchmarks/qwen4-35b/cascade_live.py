"""Reproduce the verification, throughput and long-input JSON comparisons."""

import argparse
from pathlib import Path

from compact_mtp import digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from compact_workflow import grade
from folded_comparators import CODE_ENCODER, SHORT_IDS, SHORT_ROWS
from native_pair import write
from original512_prepacked import measure
from tokenizers import Tokenizer

CODE = "1dc52f9ffbc54b6a454981cbe0133bfb1ceecc366ac9440f79833fd525b98ea1"
LONG = "8826ec838bb25abe6e7ae5d9ad0d7b4a460bd68403d1b806aa8b627a6e2176c4"
TABLE = "70979fd09c9fa95a9cca5466af5c2fb0ad3635deb74ee23a57c1a836c71a9251"
PRIOR = "2321fa9c6ff8330e1d5a6ef5854c0389c54532f22ec6cffe3c2ccf55ed82fd78"


def run(engine, target, bundle, table, prior, four, plan, panel, output):
    validate_target(target)
    long = panel == "long"
    cases = archived(plan, LONG if long else CODE)
    for path, want in (
        (table, TABLE),
        (four / "mtp.safetensors", ORIGINAL_PACKED_Q4),
        (bundle / "ids.json", SHORT_IDS),
        (bundle / "token_fit.safetensors", CODE_ENCODER),
        (bundle / "readout.safetensors", SHORT_ROWS),
    ):
        if digest(path) != want:
            raise ValueError(f"unexpected artifact {path}")
    arms = {
        "direct": ["direct"],
        "cascade": ["cascade-feature", bundle, table],
        "confidence": ["gated-feature", bundle, bundle, "1.5"],
        "copy": ["target-copy", "234"],
        "mtp": ["original512-affine4", four],
    }
    if long:
        order = ("direct", "cascade", "copy", "confidence", "mtp")
        extra = [("confidence", "direct")]
    else:
        if prior is None or digest(prior) != PRIOR:
            raise ValueError("original suffix table required")
        arms.update(
            {"table": ["suffix-copy", table], "released-table": ["suffix-copy", prior]}
        )
        order = (
            "direct",
            "cascade",
            "table",
            "confidence",
            "mtp",
            "released-table",
            "copy",
        )
        extra = [("table", "released-table"), ("table", "direct")]
    measure(
        engine,
        target,
        cases,
        None,
        None,
        order,
        arms,
        [("cascade", a) for a in order if a != "cascade"] + extra,
        output,
    )
    if long:
        import json

        meta = json.loads((output / "summary.json").read_bytes())
        tok = Tokenizer.from_file(str(target / "tokenizer.json"))
        grades = {
            file: {
                c["id"]: grade(tok.decode(row["token_ids"]), c["expected"])
                for c, row in zip(cases, archived(output / file, sha), strict=True)
            }
            for file, sha in meta["raw_sha256"].items()
            if file != "plan.json"
        }
        write(output / "quality.json", grades)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "bundle", "table", "four", "plan", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--prior", type=Path)
    p.add_argument("--panel", choices=("code", "long"), required=True)
    run(**vars(p.parse_args()))
