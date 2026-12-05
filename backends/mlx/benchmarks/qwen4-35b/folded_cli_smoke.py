"""Exercise the buffered folded route, token budget boundaries and direct fallback."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from compact_mtp import digest, serving_env
from compact_prepacked_study import archived
from native_pair import write


def run(engine, target, bundle, live, output, confident=False):
    route = "confident-feature" if confident else "folded-feature"
    arm = "confidence" if confident else "adapted-short"
    panel = "code-confirmation" if confident else "mbpp-test"
    hashes = json.loads((live / "summary.json").read_bytes())["raw_sha256"]
    lookup = lambda key: archived(live / key, hashes[key])
    cases = lookup("plan.json")
    rows = lookup(next(k for k in hashes if k.partition("-")[2] == arm + ".json"))
    i = next(
        i
        for i, c in enumerate(cases)
        if c["panel"] == panel
        and rows[i]["stats"]["accepted"] > 0
        and (
            not confident
            or rows[i]["stats"]["rounds"] - rows[i]["stats"]["proposed"] > 1
        )
    )
    case, reference = cases[i]["request"], rows[i]
    tested = {}

    def test(label, path, cap, expected_route, diagnostic=None):
        p = subprocess.run(
            [engine, target, "--try-" + route, path],
            env=serving_env(),
            input=json.dumps(dict(case, max_new_tokens=cap)),
            capture_output=True,
            text=True,
            check=True,
        )
        v = json.loads(p.stdout)
        if (
            v["route"] != expected_route
            or v["token_ids"] != reference["token_ids"][:cap]
            or (diagnostic and diagnostic not in p.stderr)
        ):
            raise ValueError(f"{label}: route, tokens or fallback diagnostic differs")
        tested[label] = v
        return v.get("draft")

    stats = test("matched-request", bundle, case["max_new_tokens"], route)
    for k in ("rounds", "proposed", "copied", "accepted"):
        if stats[k] != reference["stats"][k]:
            raise ValueError(f"buffered proposal schedule differs for {k}")
    for cap in (1, 2, 3):
        test(f"cap-{cap}", bundle, cap, route)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        for f in bundle.iterdir():
            if f.is_file():
                shutil.copyfile(f, path / f.name)
        file = path / "readout.json"
        meta = json.loads(file.read_bytes())
        write(file, dict(meta, basis="0" * 64))
        test("wrong-basis", path, 3, "direct", "basis mismatch")
        write(file, meta)
        (path / "ids.json").write_text("[]")
        test(
            "wrong-token-map",
            path,
            3,
            "direct",
            "calibrated confidence bundle" if confident else "map mismatch",
        )
    write(output, {"engine": digest(engine), "cases": tested})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "bundle", "live", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--confident", action="store_true")
    run(**vars(p.parse_args()))
