"""Exercise the buffered Qwen4 text context feature and native tool renderer."""

import argparse
import json
from pathlib import Path
import subprocess

from compact_mtp import digest, serving_env
from compact_prepacked_study import archived
from native_pair import write
from native_tool_candidates import simulate, transitions
from native_tool_context import LONG_PLAN
from native_tool_panel import functions
from native_tool_request import render
from suffix_abstention import COUNTERS
from suffix_precedence import SUFFIX
from suffix_student import prepare, replay
from toolcall_panel import SOURCE


def run(cli, default, target, model, source, study, output):
    from transformers import AutoTokenizer

    if digest(source) != SOURCE:
        raise ValueError("unexpected tool source")
    table = {tuple(k): v for k, v in archived(model, SUFFIX)["entries"]}
    cases = archived(study / "plan.json", LONG_PLAN)
    refs = json.loads((study / "reference.json").read_bytes())
    i = max(range(len(cases)), key=lambda j: len(cases[j]["request"]["token_ids"]))
    case, ref = cases[i], refs[i]
    item = json.loads(source.read_bytes())[int(case["id"])]
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    wire = render(
        tk,
        [{"role": "user", "content": item["conversations"][0]["value"]}],
        functions(item),
        128,
        context_limit=2048,
    )
    req = {k: v for k, v in wire.items() if k != "schema_fragments"}
    if req != case["request"]:
        raise ValueError("buffered renderer differs from real measured request")

    def call(binary, args, payload):
        return subprocess.run(
            [binary, target, *args],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            env=serving_env(),
        )

    results = {}
    for label, args, payload in [
        ("direct", [], req),
        ("suffix-copy", ["--try-suffix-copy", model], req),
        ("tool-suffix", ["--try-tool-suffix", model], wire),
    ]:
        proc = call(cli, args, payload)
        proc.check_returncode()
        row = json.loads(proc.stdout)
        if row["token_ids"] != ref:
            raise ValueError(f"wrong buffered continuation for {label}")
        if label != "direct":
            if row["route"] != label:
                raise ValueError("wrong buffered route")
            expected = (
                replay(prepare([(req, ref)]), table)
                if label == "suffix-copy"
                else simulate(
                    *transitions(req, ref, table, wire["schema_fragments"]), 4
                )
            )
            if any(row["draft"][k] != expected[k] for k in COUNTERS):
                raise ValueError("long request proposal counts differ")
            if (
                label == "suffix-copy"
                and row["draft"]["direct_suffix_steps"]
                != expected["rounds"] - expected["proposed"]
            ):
                raise ValueError("wrong number of direct singleton steps")
        results[label] = row
    edge = dict(
        token_ids=req["token_ids"] + [198] * (2047 - len(req["token_ids"])),
        max_new_tokens=1,
    )
    for label, binary, payload, limit in [
        ("default", default, req, 512),
        ("over", cli, dict(edge, token_ids=edge["token_ids"] + [198]), 2048),
    ]:
        proc = call(binary, [], payload)
        if (
            proc.returncode == 0
            or proc.stdout.strip()
            or f"at most {limit} total tokens" not in proc.stderr
        ):
            raise ValueError(f"{label} build accepted an out-of-range input")
        results[label] = proc.stderr.strip()
    direct = call(cli, [], edge)
    direct.check_returncode()
    draft = call(cli, ["--try-suffix-copy", model], edge)
    draft.check_returncode()
    row = json.loads(draft.stdout)
    if (
        row["route"] != "suffix-copy"
        or row["token_ids"] != json.loads(direct.stdout)["token_ids"]
        or row["draft"]["rounds"] != 0
    ):
        raise ValueError("2048-token boundary differs from direct")
    results["boundary"] = row
    write(
        output,
        {
            "id": case["id"],
            "cli": digest(cli),
            "default": digest(default),
            "results": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("cli", "default", "target", "model", "source", "study", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    run(**vars(parser.parse_args()))
