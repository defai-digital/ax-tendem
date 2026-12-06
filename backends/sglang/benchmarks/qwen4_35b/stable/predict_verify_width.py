"""Learn a scalar verification-width score from the first available draft row."""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.retrieve_first_proposal import read_rounds
from stable.width_budget import measured_costs, score


def fit(train):
    h = F.normalize(train[0].float())
    accepted, remaining = train[-2:]
    committed = torch.minimum(accepted + 1, remaining)
    # Historical output length is used only to fit the label. Count tokens
    # of logged tokens a four-row verifier could not return in this round.
    loss = (committed - 4).clamp_min(0).float()
    x = h - h.mean(0)
    y = loss - loss.mean()
    gram = x @ x.T
    gram.diagonal().add_(1.0)
    weight = x.T @ torch.linalg.solve(gram, y)
    return weight, loss.mean() - h.mean(0) @ weight


def evaluate(rows, take_short, short, wide):
    accepted, remaining = rows[-2:]
    count = torch.minimum(accepted + 1, remaining)
    pairs = torch.stack((accepted, count), 1).numpy()
    return score(pairs, take_short.numpy(), short, wide)


def run(capture, plan, save_policy=None):
    target = json.loads((capture / "provenance.json").read_bytes())["target"]
    lane = {"bf16": "bf16", "nvfp4_experts": "nvfp4"}[target]
    clocks = Path(__file__).with_name(f"stage-clock-{lane}.json")
    budgets = {}
    data = read_rounds(capture, plan, budgets=budgets)
    weight, bias = fit(data["memory"])
    short, wide = measured_costs(json.loads(clocks.read_bytes()))
    results = {}
    for name in ("calibration", "validation"):
        rows = data[name]
        pred = F.normalize(rows[0].float()) @ weight + bias
        if name == "calibration":
            # Search all distinct cutoffs, including the unchanged width-eight
            # policy. On equal utility, prefer to shorten fewer rounds.
            threshold = max(
                [-float("inf"), *sorted(set(pred.tolist()))],
                key=lambda t: evaluate(rows, pred <= t, short, wide)[
                    "modeled_gain_percent"
                ],
            )
        learned = pred <= threshold
        capped = torch.tensor(budgets[name]) <= 4
        outcome = evaluate(rows, learned, short, wide)
        outcome["request_cap_only"] = evaluate(rows, capped, short, wide)
        outcome["request_cap_or_frozen_score"] = evaluate(
            rows, capped | learned, short, wide
        )
        fraction_short = outcome["short_rounds"] / outcome["rounds"]
        average_cost = short * fraction_short + wide * (1 - fraction_short)
        outcome["break_even_overhead_ms_per_round"] = (
            wide * outcome["retained_commits"] / outcome["logged_commits"]
            - average_cost
        )
        results[name] = outcome
    if save_policy:
        from safetensors.torch import save_file

        save_file(
            {
                "weight": weight,
                "bias": bias.reshape(1),
                "threshold": torch.tensor([threshold]),
            },
            str(save_policy),
            metadata={
                "capture": panel.digest(capture / "ranked.json"),
                "clocks": panel.digest(clocks),
                "calibration": panel.digest(plan),
                "feature": "first_draft_hidden_row_fp32_l2_normalized",
            },
        )
    return {
        "calibration_sha256": panel.digest(plan),
        "capture_sha256": panel.digest(capture / "ranked.json"),
        "clocks_sha256": panel.digest(clocks),
        "training_rounds": len(data["memory"][0]),
        "cutoff": threshold if threshold != -float("inf") else None,
        "width4_verify_modeled_round_ms": short,
        "width8_measured_round_ms": wide,
        "splits": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "plan"):
        p.add_argument(name, type=Path)
    p.add_argument("--save-policy", type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(run(a.capture, a.plan, a.save_policy), indent=2, allow_nan=False))
