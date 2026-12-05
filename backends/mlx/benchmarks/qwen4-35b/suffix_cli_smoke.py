"""Exercise the deployed suffix route, token caps, and retry on invalid model data."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from compact_mtp import digest, serving_env
from compact_prepacked_study import archived
from native_pair import write
from suffix_student import lookup, prepare, replay


def run(engine, target, models, live, output):
    shas = json.loads((live / "summary.json").read_bytes())["raw_sha256"]
    cases = archived(live / "plan.json", shas["plan.json"])
    direct = archived(live / "0-direct.json", shas["0-direct.json"])
    fit = json.loads((models / "fit.json").read_bytes())
    tested = {}

    def call(name, req, path, ids, route, stats=None, diagnostic=None):
        result = subprocess.run(
            [engine, target, "--try-suffix-copy", path],
            input=json.dumps(req),
            capture_output=True,
            text=True,
            env=serving_env(),
            check=True,
        )
        answer = json.loads(result.stdout)
        if (
            answer["route"] != route
            or answer["token_ids"] != ids
            or (diagnostic and diagnostic not in result.stderr)
        ):
            raise ValueError(f"{name} route, response or diagnostic differs")
        if stats is not None and any(
            answer["draft"][k] != stats[k]
            for k in ("rounds", "copied", "accepted", "proposed")
        ):
            raise ValueError(f"{name} verifier schedule differs")
        tested[name] = answer

    for arm, sha in (("suffix", "base_sha256"), ("suffix-edits", "augmented_sha256")):
        path = models / (arm + ".json")
        model = archived(path, fit[sha])
        table = {tuple(k): v for k, v in model["entries"]}
        for case, row in zip(cases, direct, strict=True):
            req = case["request"]
            ids = row["token_ids"]
            stats = replay(prepare([(req, ids)]), table)
            if min(stats["copied"], stats["table_hit"], stats["table_miss"]) > 0:
                break
        else:
            raise ValueError("missing request exercising both sources and a rejection")
        call(arm, req, path, ids, "suffix-copy", stats)
        if arm == "suffix":
            # Preserve the original prefill while testing a known first-anchor suffix hit.
            for item, result in zip(cases, direct, strict=True):
                boundary_request = item["request"]
                boundary_ids = result["token_ids"]
                if len(boundary_ids) >= 3:
                    hist, copy, gold = prepare([(boundary_request, boundary_ids)])[0][
                        1
                    ][0]
                    if copy is None and lookup(hist, table) == gold:
                        break
            else:
                raise ValueError("no first-anchor suffix hit")
            for cap in (1, 2, 3):
                short = dict(boundary_request, max_new_tokens=cap)
                ref = boundary_ids[:cap]
                expected = replay(prepare([(short, ref)]), table)
                call(f"table-cap-{cap}", short, path, ref, "suffix-copy", expected)
                if expected["table_hit"] != int(cap == 3):
                    raise ValueError(
                        "cap boundary does not exercise the intended proposal"
                    )

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "invalid.json"
        # Reject ambiguous keys before model opening. The buffered route can retry the same request.
        model["entries"].append(model["entries"][0])
        write(path, model)
        call(
            "duplicate-key",
            short,
            path,
            ref,
            "direct",
            diagnostic="duplicate suffix table key",
        )
    write(output, {"engine": digest(engine), "cases": tested})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "models", "live", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
