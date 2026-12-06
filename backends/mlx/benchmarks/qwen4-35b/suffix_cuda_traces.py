"""Replay MLX-trained suffix proposals on archived CUDA direct token streams."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from suffix_student import EOS, digest, prepare, replay, write

PANELS = {
    "mixed24": (
        "ranked-head-confirmation",
        "3135a5818b349a620fa619ba3420f726aaf7801d9b9e13846893d622cbc054d4",
        "e086762037e30d2f984084e0c58bedfd3d7186b1ed31135af34ebe0d581be849",
    ),
    "fresh36": (
        "ranked-head-holdout",
        "acf9e788230755b2f9461269918b5f589bf18ae556955bf363bc82fd4efdf062",
        "da85d6dfb4cd26858eb0bf9960b6b46c1cc327debb55ea0b5869e8c456d6748d",
    ),
}


def completion(row, cap):
    ids = row["token_ids"]
    meta = row["meta"]
    stop = meta["finish_reason"]
    if len(ids) != meta["completion_tokens"] or not 0 < len(ids) <= cap:
        raise ValueError("token count differs")
    if stop["type"] == "stop" and ids[-1] in EOS and stop["matched"] == ids[-1]:
        return ids[:-1]
    if (
        stop["type"] == "length"
        and len(ids) == cap
        and stop["length"] == cap
        and not any(t in EOS for t in ids)
    ):
        return ids
    raise ValueError("unrecognized CUDA termination")


def run(model, traces, output):
    if (
        digest(model)
        != "b7ced2a863e194f4805a9694f8daf97f5833e837bea1c7e447ad24500484d26d"
    ):
        raise ValueError("expected frozen native tool table")
    table = {tuple(k): v for k, v in json.loads(model.read_bytes())["entries"]}
    summary = {}
    for panel, (name, plan_sha, trace_sha) in PANELS.items():
        path = Path(__file__).parent / (name + ".json")
        capture = traces / ("direct-" + panel + "-rep.json")
        if digest(path) != plan_sha or digest(capture) != trace_sha:
            raise ValueError("CUDA plans or archived streams differ")
        cases = json.loads(path.read_bytes())["cases"]
        requests = {(c["domain"], c["id"]): c["request"] for c in cases}
        results = defaultdict(list)
        seen = set()
        for row in json.loads(capture.read_bytes()):
            key = (row["domain"], row["id"])
            rep = row["rep"]
            if (rep, key) in seen or rep not in range(6) or row["arm"] != "direct":
                raise ValueError("duplicate or unexpected CUDA trace")
            seen.add((rep, key))
            request = requests[key]
            ids = completion(row, request["max_new_tokens"])
            steps = prepare([(request, ids)])
            costs = {
                k: replay(steps, v, preferred=p)
                for k, v, p in (
                    ("copy", {}, None),
                    ("local-first", table, None),
                    ("learned-first", table, table),
                )
            }
            results[rep].append(
                {
                    "id": row["id"],
                    "domain": row["domain"],
                    "tokens": len(ids),
                    "policies": costs,
                }
            )
        if len(seen) != 6 * len(requests):
            raise ValueError("missing CUDA traces")
        summary[panel] = dict(results)
    write(output, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "traces", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
