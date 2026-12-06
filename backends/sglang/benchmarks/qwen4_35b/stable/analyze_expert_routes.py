"""Measure layer-local routed-expert reuse on verified Qwen4 trajectories."""

import argparse
import base64
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable.analyze_stage_clock import reconcile


def prefix_expert_counts(ids):
    """Count distinct (layer, expert) pairs for every leading row of one round."""
    if ids.shape != (8, 40, 8) or ids.dtype != np.uint8:
        raise ValueError("expected eight routed IDs per layer and row")
    if np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0):
        raise ValueError("duplicate routed expert for a token and layer")
    seen = np.zeros((40, 256), dtype=bool)
    result = []
    layers = np.arange(40)[:, None]
    for row in ids:
        seen[layers, row] = True
        result.append(int(seen.sum()))
    return result


def load(directory, launch):
    src = directory / launch
    events = defaultdict(list)
    for line in src.with_suffix(".log").read_text().splitlines():
        if "AX_VERIFY_CLOCK {" in line:
            event = json.loads(line.split("AX_VERIFY_CLOCK ", 1)[1])
            events[event["rid"]].append(event)
    responses = json.loads(src.with_suffix(".json").read_bytes())
    if (
        len(responses) != 8
        or {r["rid"] for r in responses} != set(events)
        or len(events) != 8
    ):
        raise ValueError("expected eight distinct requests with round traces")
    runs = {}
    for response in responses:
        rid = response["rid"]
        reconcile(response, events[rid], 8)
        runs[rid] = events[rid][: response["rounds"]]
    return runs


def analyze(directory, controls):
    reports = []
    first_pass = {}
    identical = 0
    profiles = []
    for trace_id, baseline_id in ((0, 1), (1, 2)):
        run = load(directory, f"ranked-{trace_id}-w8")
        baseline = load(controls, f"ranked-{baseline_id}-w8")
        if run.keys() != baseline.keys():
            raise ValueError("instrumented and baseline request sets differ")
        by_domain = defaultdict(Counter)
        for rid, events in run.items():
            other = baseline[rid]
            tape = [
                (e["draft"], e["accepted"], e["bonus"], e["routed_experts_u8"])
                for e in events
            ]
            if trace_id == 0:
                first_pass[rid] = tape
            else:
                identical += tape == first_pass[rid]
            # Require exact correspondence before associating original timings.
            if len(events) != len(other):
                raise ValueError(f"{rid} changed verification counts")
            for event, ref in zip(events, other, strict=True):
                if any(event[k] != ref[k] for k in ("accepted", "draft", "bonus")):
                    raise ValueError(f"{rid} changed draft or verifier decisions")
                if "cuda_activity_us_by_name" in event:
                    activity = event["cuda_activity_us_by_name"]
                    if any(not math.isfinite(t) or t < 0 for t in activity.values()):
                        raise ValueError("invalid CUDA activity duration")
                    profiles.append(
                        {
                            "pass": trace_id,
                            "rid": rid,
                            "draft": event["draft"],
                            "accepted": event["accepted"],
                            "baseline_target_ms": ref["ms"][3],
                            "cuda_activity_us_by_name": activity,
                        }
                    )
                ids = np.frombuffer(
                    base64.b64decode(event["routed_experts_u8"], validate=True),
                    dtype=np.uint8,
                )
                counts = prefix_expert_counts(ids.reshape(8, 40, 8))
                stats = {
                    "rounds": 1,
                    "distinct_layer_experts_width8": counts[7],
                    "distinct_layer_experts_first4": counts[3],
                    "distinct_layer_experts_consumed": counts[event["accepted"]],
                    "consumed_input_rows": event["accepted"] + 1,
                    "baseline_target_forward_ms": ref["ms"][3],
                }
                for key in ("all", rid.split("-")[1]):
                    by_domain[key].update(stats)
        for row in by_domain.values():
            total = row["distinct_layer_experts_width8"]
            row["fraction_exclusive_to_rows_after_first4"] = (
                1 - row["distinct_layer_experts_first4"] / total
            )
            row["fraction_exclusive_to_rows_after_accepted_prefix"] = (
                1 - row["distinct_layer_experts_consumed"] / total
            )
        reports.append(dict(by_domain))
    return {
        "passes": reports,
        "identical_expert_and_token_traces": identical,
        "requests": len(first_pass),
        "profiled_rounds": profiles,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--controls", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory, args.controls), indent=2))
