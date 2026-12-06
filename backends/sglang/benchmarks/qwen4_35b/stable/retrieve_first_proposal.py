"""Score a first-proposal retrieval memory on request-disjoint verifier captures."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.fit_verify_norm import load_positions


def read_rounds(folder, calibration, *, budgets=None):
    provenance = json.loads((folder / "provenance.json").read_bytes())
    if panel.digest(calibration) != provenance["calibration"]:
        raise ValueError("calibration does not match captured prompts")
    plan = json.loads(calibration.read_bytes())
    starts = defaultdict(list)
    data, _ = load_positions(folder, "cpu", include_path=True, round_starts=starts)
    outputs = {
        r["rid"]: r["output"] for r in json.loads((folder / "ranked.json").read_bytes())
    }
    result = defaultdict(list)
    seen = set()
    for split, rows in starts.items():
        hidden, _, gold, anchor, chosen = data[split]
        for i, (start, rid, offset) in enumerate(rows):
            number = int(rid.split("-")[-1])
            prompt = plan[split][number]["token_ids"]
            if offset == 0:
                digest = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
                if digest in seen or digest != provenance["cases"][rid]:
                    raise ValueError("duplicate or mismatched prompt")
                seen.add(digest)
            end = rows[i + 1][0] if i + 1 < len(rows) else len(gold)
            first_miss = (gold[start:end] != chosen[start:end]).nonzero().flatten()
            accepted = int(first_miss[0]) if len(first_miss) else end - start
            remaining = len(outputs[rid]) - offset - 1
            if remaining <= 0 or not 1 <= end - start <= 7:
                raise ValueError("invalid round boundary")
            group = (
                split
                if split != "train"
                else ("calibration" if number % 4 == 0 else "memory")
            )
            if budgets is not None:
                # The anchor at offset is already committed. Only the declared
                # request limit, not the eventual stop, is known at this point.
                left = plan[split][number]["max_new_tokens"] - offset - 1
                if left < remaining:
                    raise ValueError("recorded completion exceeds the request limit")
                budgets.setdefault(group, []).append(left)
            result[group].append(
                (
                    hidden[start],
                    gold[start],
                    anchor[start],
                    chosen[start],
                    accepted,
                    remaining,
                )
            )
    return {
        group: tuple(
            torch.stack(col) if isinstance(col[0], torch.Tensor) else torch.tensor(col)
            for col in zip(*items, strict=True)
        )
        for group, items in result.items()
    }


def nearest(memory, queries, int8=False):
    keys, labels, anchors, *_ = memory
    query, _, current, *_ = queries
    keys = keys.float()
    if int8:
        # Positive row scales cancel under cosine normalization.
        scale = keys.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
        keys = (keys / scale).round().clamp(-127, 127).to(torch.int8).float()
    cosines = F.normalize(query.float()) @ F.normalize(keys).T
    cosines.masked_fill_(current[:, None] != anchors, -torch.inf)
    similarity, idx = cosines.max(1)
    return similarity, labels[idx]


def score(rows, nearest_id, similarity, threshold):
    _, gold, _, chosen, accepted, remaining = rows
    switch = (similarity >= threshold) & (chosen != nearest_id)
    fixed = switch & (chosen != gold) & (nearest_id == gold)
    broken = switch & (chosen == gold)
    # The target emits a bonus on rejection. At an output cap, an additional
    # correct proposal may yield no extra committed token in the current round.
    lost = torch.minimum(accepted, remaining - 1)[broken].sum().item()
    gained = (fixed & (remaining > 1)).sum().item()
    return {
        "rounds": len(gold),
        "switches": int(switch.sum()),
        "rescues": int(fixed.sum()),
        "breaks": int(broken.sum()),
        "credited_extra_tokens": int(gained),
        "lost_tokens": int(lost),
        "net": int(gained - lost),
    }


def run(folder, plan):
    data = read_rounds(folder, plan)
    memory = data["memory"]
    result = {}
    for mode in ("bf16", "row_int8"):
        calibration = data["calibration"]
        sim, pred = nearest(memory, calibration, int8=mode == "row_int8")
        # Include abstention. On a tie choose the stricter threshold.
        thresholds = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, float("inf"))
        threshold = max(
            thresholds, key=lambda t: (score(calibration, pred, sim, t)["net"], t)
        )
        section = {"threshold": threshold if threshold != float("inf") else None}
        for name in ("calibration", "validation"):
            rows = data[name]
            sim, pred = nearest(memory, rows, int8=mode == "row_int8")
            section[name] = score(rows, pred, sim, threshold)
            section[name]["unconditional"] = score(rows, pred, sim, -1.0)
        result[mode] = section
    return {
        "calibration_sha256": panel.digest(plan),
        "capture_sha256": panel.digest(folder / "ranked.json"),
        "memory_rows": len(memory[0]),
        "modes": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("plan", type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(run(args.capture, args.plan), indent=2, allow_nan=False))
