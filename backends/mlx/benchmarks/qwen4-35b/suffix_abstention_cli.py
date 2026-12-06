"""Check the buffered suffix worker's singleton counter, cap boundaries and fallback."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from compact_mtp import serving_env
from compact_prepacked_study import archived
from native_pair import write
from native_tool_replication import PANEL
from suffix_abstention import COUNTERS, REFERENCE
from suffix_precedence import SUFFIX
from suffix_student import prepare, replay


def run(cli, target, model, first, study, output):
    cases = archived(study / "plan.json", PANEL)
    refs = archived(study / "live/0-direct.json", REFERENCE)
    table = {tuple(k): v for k, v in archived(model, SUFFIX)["entries"]}
    archived(first, "14005ba85f68edb0f8ed0e7756b2380214196297a99ec2e3e68de6a8b45d9332")
    case, ref = cases[0], refs[0]["token_ids"]
    results = {}

    def call(label, flag, path, cap, route, *, fragments=False, preferred=None):
        req = dict(case["request"], max_new_tokens=cap)
        ids = ref[:cap]
        stats = replay(prepare([(req, ids)]), table, preferred=preferred)
        if fragments:
            req["schema_fragments"] = []
        proc = subprocess.run(
            [cli, target, flag, path],
            input=json.dumps(req),
            env=serving_env(),
            text=True,
            capture_output=True,
            check=True,
        )
        row = json.loads(proc.stdout)
        if row["route"] != route or row["token_ids"] != ids:
            raise ValueError(f"wrong buffered route or stream for {label}")
        if route == "direct":
            if "suffix-copy decoding failed" not in proc.stderr:
                raise ValueError("missing invalid-model fallback diagnostic")
        else:
            draft = row["draft"]
            if any(draft[k] != stats[k] for k in COUNTERS):
                raise ValueError("proposal schedule differs from expected counts")
            direct_suffix = (
                route in ("suffix-copy", "tool-suffix") and preferred is None
            )
            if ("direct_suffix_steps" in draft) != direct_suffix:
                raise ValueError("unexpected singleton telemetry for this route")
            if (
                direct_suffix
                and draft["direct_suffix_steps"] != stats["rounds"] - stats["proposed"]
            ):
                raise ValueError("singleton counter differs from actual abstentions")
        results[label] = row

    for cap in (1, 2, 3, 4, case["request"]["max_new_tokens"]):
        call(f"regular-{cap}", "--try-suffix-copy", model, cap, "suffix-copy")
    call(
        "learned-first", "--try-suffix-copy", first, 16, "suffix-copy", preferred=table
    )
    call("empty-schema", "--try-tool-suffix", model, 16, "tool-suffix", fragments=True)
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "invalid.json"
        bad.write_text("{}")
        call("fallback", "--try-suffix-copy", bad, 4, "direct")
    write(output, {"id": case["id"], "results": results})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cli", "target", "model", "first", "study", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
