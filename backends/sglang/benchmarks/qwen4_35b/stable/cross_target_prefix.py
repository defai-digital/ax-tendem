"""Compare Qwen4 draft decisions on identical causal prefixes across target precisions."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.fit_verify_norm import load_positions


def decisions(directory):
    starts = defaultdict(list)
    data, tally = load_positions(
        directory, "cpu", include_path=True, round_starts=starts
    )
    responses = {
        r["rid"]: r["output"]
        for r in json.loads((directory / "ranked.json").read_bytes())
    }
    points = {}
    for split, records in starts.items():
        h, pool, gold, prev, chosen = data[split]
        for j, (idx, rid, anchor) in enumerate(records):
            stop = records[j + 1][0] if j + 1 < len(records) else len(gold)
            output = responses[rid]
            for slot, i in enumerate(range(idx, stop)):
                pos = anchor + slot + 1
                if int(prev[i]) != output[pos - 1] or int(gold[i]) != output[pos]:
                    raise ValueError(
                        "gold or predecessor mismatches the returned history"
                    )
                key = (rid, tuple(output[:pos]))
                if key in points:
                    raise ValueError("duplicate causal prefix")
                points[key] = (
                    slot,
                    int(gold[i]),
                    int(chosen[i]),
                    set(pool[i].tolist()),
                    h[i],
                )
    return points, tally


def compare(bf16, nvfp4):
    provenance = [
        json.loads((p / "provenance.json").read_bytes()) for p in (bf16, nvfp4)
    ]
    if (
        [p["target"] for p in provenance] != ["bf16", "nvfp4_experts"]
        or provenance[0]["target_index"] == provenance[1]["target_index"]
        or any(
            provenance[0][k] != provenance[1][k]
            for k in ("calibration", "draft_sha256", "cases")
        )
    ):
        raise ValueError(
            "need matched calibration, prompts and draft across two distinct target packs"
        )
    (bf, bcounts), (nv, ncounts) = [decisions(p) for p in (bf16, nvfp4)]
    stats = defaultdict(Counter)
    for key in sorted(bf.keys() & nv.keys()):
        rid, _ = key
        s = stats[rid.split("-")[1]]
        a, ga, ca, pa, ha = bf[key]
        b, gb, cb, pb, hb = nv[key]
        s["matched_causal_prefixes"] += 1
        s["same_target_choice"] += ga == gb
        if a != b:
            continue
        s["matched_prefix_and_slot"] += 1
        s["same_target_choice_at_matched_slot"] += ga == gb
        s["same_draft_choice"] += ca == cb
        s["both_correct"] += ca == ga and cb == gb
        s["bf16_only_correct"] += ca == ga and cb != gb
        s["nvfp4_only_correct"] += ca != ga and cb == gb
        s["bf16_gold_in_bf16_pool"] += ga in pa
        s["nvfp4_gold_in_nvfp4_pool"] += gb in pb
        s["common_candidate_ids"] += len(pa & pb)
        s["hidden_cosine_sum"] += float(
            torch.nn.functional.cosine_similarity(ha.float(), hb.float(), dim=0)
        )
    for name, s in stats.items():
        if not s["matched_prefix_and_slot"]:
            raise ValueError(f"no matched draft states for {name}")
        s["mean_hidden_cosine"] = (
            s.pop("hidden_cosine_sum") / s["matched_prefix_and_slot"]
        )
    return {
        "response_sha256": [panel.digest(p / "ranked.json") for p in (bf16, nvfp4)],
        "targets": [p["target_index"] for p in provenance],
        "all_reached": {"bf16": bcounts, "nvfp4": ncounts},
        "matched": stats,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bf16", required=True, type=Path)
    p.add_argument("--nvfp4", required=True, type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.bf16, args.nvfp4), indent=2))
