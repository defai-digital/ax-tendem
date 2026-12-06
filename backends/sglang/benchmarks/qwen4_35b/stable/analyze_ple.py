"""Compare device and pinned PLE placements within each Qwen4 serving route."""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from paired.analyze import estimate
from stable.ple_placement import conditions


def analyze(directory, precision=False):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    files = {}
    memory = defaultdict(list)
    token_capacity = defaultdict(list)
    order = conditions(precision)
    control, candidate = ("bf16", "fp8") if precision else ("pinned", "device")
    if precision == "int8":
        candidate = "int8"
    for i, (lane, place) in enumerate((*order, *reversed(order))):
        label = f"{lane}-{i:02d}-{place}"
        path = directory / (label + ".json")
        rows = json.loads(path.read_bytes())
        if len(rows) != 8 or len({(r["domain"], r["id"]) for r in rows}) != 8:
            raise ValueError(f"{label} needs eight distinct requests")
        for row in rows:
            meta = row["meta"]
            rounds = meta.get("spec_verify_ct", 0)
            if (
                (rounds > 0) != (lane != "direct")
                or not row["token_ids"]
                or len(row["token_ids"]) != meta["completion_tokens"]
                or row["ns"] <= 0
            ):
                raise ValueError(f"{label} has invalid request counters")
            meta["spec_verify_ct"] = rounds
            groups[lane][row["domain"], row["id"]][place].append(row)
        files[path.name] = panel.digest(path)
        log = (directory / (label + ".log")).read_text()
        pinned = precision or place == "pinned"
        if f"'ple_offload_embedding': {pinned}," not in log or (
            pinned and "'ple_offload_backend': 'pinned'" not in log
        ):
            raise ValueError(f"{label} has inconsistent PLE runtime settings")
        if precision and ("downcasting is lossy" in log) != (place == "fp8"):
            raise ValueError(f"{label} has unexpected PLE table precision")
        if precision and ("AX PLE row INT8 storage:" in log) != (place == "int8"):
            raise ValueError(f"{label} has inconsistent row INT8 storage")
        loaded = re.findall(
            r"Load weight end\.[^\n]*type=Qwen4ExpForConditionalGeneration,[^\n]*mem usage=([0-9.]+) GB\.",
            log,
        )
        if len(loaded) != 1:
            raise ValueError(f"{label} missing a unique target load")
        memory[f"{lane}-{place}"].append(float(loaded[0]))
        capacity = re.findall(r"max_total_num_tokens=(\d+), chunked_prefill_size=", log)
        if len(capacity) != 1:
            raise ValueError(f"{label} missing a unique scheduler token capacity")
        token_capacity[f"{lane}-{place}"].append(int(capacity[0]))
    results = {}
    keys = set(groups["direct"])
    for lane, pairs in groups.items():
        if (
            len(keys) != 8
            or set(pairs) != keys
            or any(
                len(p[arm]) != 2 for p in pairs.values() for arm in (control, candidate)
            )
        ):
            raise ValueError("unmatched requests or launch")
        stats = estimate(pairs, candidate, control, 42)
        for arm in (control, candidate):
            rows = [r for pair in pairs.values() for r in pair[arm]]
            stats[arm] = {
                "tokens_per_second": sum(len(r["token_ids"]) for r in rows)
                * 1e9
                / sum(r["ns"] for r in rows),
                "tokens_per_second_by_launch": [
                    sum(len(pair[arm][rep]["token_ids"]) for pair in pairs.values())
                    * 1e9
                    / sum(pair[arm][rep]["ns"] for pair in pairs.values())
                    for rep in (0, 1)
                ],
                "output_tokens": sum(len(r["token_ids"]) for r in rows),
                "rounds": sum(r["meta"]["spec_verify_ct"] for r in rows),
                "load_weight_memory_gb_as_logged": memory[f"{lane}-{arm}"],
                "scheduler_token_capacity": token_capacity[f"{lane}-{arm}"],
                "repeat_matches": sum(
                    p[arm][0]["token_ids"] == p[arm][1]["token_ids"]
                    for p in pairs.values()
                ),
            }
        agreement = (
            "exact_between_precisions_per_launch"
            if precision
            else "exact_between_placements_per_launch"
        )
        stats[agreement] = [
            sum(
                p[candidate][rep]["token_ids"] == p[control][rep]["token_ids"]
                for p in pairs.values()
            )
            for rep in (0, 1)
        ]
        results[lane] = stats
    same_target = {}
    for arm in (control, candidate):
        pairs = {
            key: {lane: groups[lane][key][arm] for lane in ("ranked", "stock")}
            for key in sorted(keys)
        }
        same_target[arm] = estimate(pairs, "ranked", "stock", 42)
    return {
        "routes": results,
        "ranked_vs_stock_same_target": same_target,
        "capture_sha256": files,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--precision", action="store_true")
    group.add_argument(
        "--row-int8", dest="precision", action="store_const", const="int8"
    )
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory, args.precision), indent=2))
