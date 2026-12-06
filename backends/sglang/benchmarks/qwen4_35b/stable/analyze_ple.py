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
from stable.ple_placement import ORDER


def analyze(directory):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    files = {}
    memory = defaultdict(list)
    token_capacity = defaultdict(list)
    for i, (lane, place) in enumerate((*ORDER, *reversed(ORDER))):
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
        if f"'ple_offload_embedding': {place == 'pinned'}," not in log or (
            place == "pinned" and "'ple_offload_backend': 'pinned'" not in log
        ):
            raise ValueError(f"{label} has inconsistent PLE runtime settings")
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
                len(p[arm]) != 2 for p in pairs.values() for arm in ("pinned", "device")
            )
        ):
            raise ValueError("unmatched requests or launch")
        stats = estimate(pairs, "device", "pinned", 42)
        for arm in ("pinned", "device"):
            rows = [r for pair in pairs.values() for r in pair[arm]]
            stats[arm] = {
                "tokens_per_second": sum(len(r["token_ids"]) for r in rows)
                * 1e9
                / sum(r["ns"] for r in rows),
                "rounds": sum(r["meta"]["spec_verify_ct"] for r in rows),
                "load_weight_memory_gb_as_logged": memory[f"{lane}-{arm}"],
                "scheduler_token_capacity": token_capacity[f"{lane}-{arm}"],
                "repeat_matches": sum(
                    p[arm][0]["token_ids"] == p[arm][1]["token_ids"]
                    for p in pairs.values()
                ),
            }
        stats["exact_between_placements_per_launch"] = [
            sum(
                p["device"][rep]["token_ids"] == p["pinned"][rep]["token_ids"]
                for p in pairs.values()
            )
            for rep in (0, 1)
        ]
        results[lane] = stats
    return {"routes": results, "capture_sha256": files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(analyze(parser.parse_args().directory), indent=2))
