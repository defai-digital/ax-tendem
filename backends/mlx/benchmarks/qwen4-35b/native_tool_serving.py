"""Check the public buffered tool route, regular suffix fallback, and direct retry."""

import argparse
import json
import subprocess
from pathlib import Path

from compact_mtp import digest, serving_env
from native_pair import write
from native_tool_candidates import simulate, transitions
from native_tool_panel import functions
from native_tool_replication import PANEL, SUFFIX
from native_tool_request import render
from toolcall_panel import SOURCE


def run(cli, target, source, model, study, live, output):
    from transformers import AutoTokenizer

    if (
        digest(source) != SOURCE
        or digest(model) != SUFFIX
        or digest(study / "plan.json") != PANEL
    ):
        raise ValueError("unexpected source, table or prompt panel")
    items = json.loads(source.read_bytes())
    cases = json.loads((live / "live/plan.json").read_bytes())
    refs = json.loads((study / "reference.json").read_bytes())
    proof = json.loads((live / "counters.json").read_bytes())["1-schema"]
    table = {tuple(k): v for k, v in json.loads(model.read_bytes())["entries"]}
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    for case, ref, counts in zip(cases, refs, proof, strict=True):
        if counts["extra_hit"] > 0:
            break
    else:
        raise ValueError("missing measured schema proposal")
    item = items[int(case["id"])]
    req = render(
        tk,
        [{"role": "user", "content": item["conversations"][0]["value"]}],
        functions(item),
        case["request"]["max_new_tokens"],
    )
    if req != case["request"]:
        raise ValueError("user-facing input differs from timed request")
    outputs = {}

    def check(label, request, route, expected_diag=None):
        proc = subprocess.run(
            [cli, target, "--try-tool-suffix", model],
            input=json.dumps(request),
            text=True,
            capture_output=True,
            env=serving_env(),
            check=True,
        )
        answer = json.loads(proc.stdout)
        ids = ref[: request["max_new_tokens"]]
        if (
            answer["token_ids"] != ids
            or answer["route"] != route
            or (expected_diag and expected_diag not in proc.stderr)
        ):
            raise ValueError("buffered output or route differs")
        if route == "tool-suffix":
            steps = transitions(request, ids, table, request["schema_fragments"])
            expected = simulate(*steps, 4)
            if any(
                answer["draft"][k] != expected[k]
                for k in ("rounds", "accepted", "proposed", "copied")
            ):
                raise ValueError("buffered schema schedule differs")
        outputs[label] = answer

    check("native", req, "tool-suffix")
    for cap in (1, 2, 3):
        check(f"cap-{cap}", dict(req, max_new_tokens=cap), "tool-suffix")
    check("empty", dict(req, schema_fragments=[]), "tool-suffix")
    check(
        "invalid",
        dict(req, max_new_tokens=4, schema_fragments=[[248046]]),
        "direct",
        "invalid native tool fragment",
    )
    write(output, {"case": case["id"], "engine": digest(cli), "results": outputs})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cli", "target", "source", "model", "study", "live", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
