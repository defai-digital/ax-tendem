"""Compare both proposal policies in one executable, then verify the buffered CLI."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from compact_mtp import digest, serving_env, validate_target
from compact_prepacked_study import archived
from native_pair import write
from native_tool_replication import PANEL, SUFFIX, check_schedule
from original512_prepacked import measure


def run(engine, cli, target, model, study, screen, output):
    validate_target(target)
    control = archived(model, SUFFIX)
    cases = archived(study / "plan.json", PANEL)
    summary = json.loads((study / "live/summary.json").read_bytes())
    direct = archived(
        study / "live/0-direct.json", summary["raw_sha256"]["0-direct.json"]
    )
    if summary["order"][0] != "direct" or digest(study / "live/plan.json") != PANEL:
        raise ValueError("expected the replication direct baseline")
    selection = archived(
        screen, "38e970509295e6901f6abe9f01688e1e171d55257fe2c8b4df4c4ddcae97dfb9"
    )
    width = selection["min_override_width"]
    if (
        not selection["passed"]
        or type(width) is not int
        or not 1 <= width <= control["width"]
    ):
        raise ValueError(
            "expected a validation-selected policy that passed both replay gates"
        )
    output.mkdir(parents=True, exist_ok=False)
    first = output / "suffix-first.json"
    write(
        first,
        dict(
            control, schema="ax-tendem.qwen4-suffix-first.v1", min_override_width=width
        ),
    )
    table = {tuple(k): v for k, v in control["entries"]}
    overrides = {key: token for key, token in table.items() if len(key) >= width}
    routes = {
        "local-first": ["suffix-copy", model],
        "learned-first": ["suffix-copy", first],
    }
    measure(
        engine,
        target,
        cases,
        direct,
        None,
        tuple(routes),
        routes,
        [("learned-first", "local-first")],
        output / "live",
    )
    summary = json.loads((output / "live/summary.json").read_bytes())
    audits = {}
    for i, arm in enumerate(summary["launch_order"]):
        rows = json.loads((output / "live" / f"{i}-{arm}.json").read_bytes())
        preferred = overrides if arm == "learned-first" else None
        audits[f"{i}-{arm}"] = [
            check_schedule(c["request"], old["token_ids"], row, table, preferred)
            for c, old, row in zip(cases, direct, rows, strict=True)
        ]
    write(output / "counters.json", audits)
    # Select a fixture on which the policies use different verifier schedules.
    for i, (old, new) in enumerate(
        zip(audits["0-local-first"], audits["1-learned-first"], strict=True)
    ):
        if old["rounds"] != new["rounds"]:
            break
    else:
        raise ValueError("no measured policy disagreement to check on the serving CLI")
    c = cases[i]
    ref = direct[i]["token_ids"]
    served = {}

    def invoke(path, request):
        result = subprocess.run(
            [cli, target, "--try-suffix-copy", path],
            input=json.dumps(request),
            env=serving_env(),
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(result.stdout), result.stderr

    def verify(name, path, request, ids, preferred):
        answer, _ = invoke(path, request)
        if answer["route"] != "suffix-copy":
            raise ValueError("buffered CLI fell back")
        check_schedule(
            request,
            ids,
            {"token_ids": answer["token_ids"], "stats": answer["draft"]},
            table,
            preferred,
        )
        served[name] = answer

    verify("local-first", model, c["request"], ref, None)
    verify("learned-first", first, c["request"], ref, overrides)
    for cap in (1, 2, 3):
        verify(
            f"cap-{cap}",
            first,
            dict(c["request"], max_new_tokens=cap),
            ref[:cap],
            overrides,
        )
    with TemporaryDirectory(dir=output) as tmp:
        fixture = Path(tmp) / "fixture.json"
        config = json.loads(first.read_bytes())
        write(fixture, dict(config, min_override_width=3))
        verify(
            "minimum-width-3",
            fixture,
            c["request"],
            ref,
            {k: v for k, v in table.items() if len(k) >= 3},
        )
        write(fixture, dict(config, min_override_width=0))
        answer, diagnostic = invoke(fixture, dict(c["request"], max_new_tokens=3))
        if (
            answer["route"] != "direct"
            or answer["token_ids"] != ref[:3]
            or "unexpected Qwen4 suffix table schema or override width"
            not in diagnostic
        ):
            raise ValueError(
                "invalid model did not fall back to equivalent direct decoding"
            )
        served["invalid-width"] = answer
    write(
        output / "serving.json",
        {"id": c["id"], "binary": digest(cli), "answers": served},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "cli", "target", "model", "study", "screen", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
