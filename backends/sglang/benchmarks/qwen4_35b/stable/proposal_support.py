"""Locate first rejections and bound teacher mass in the deployed draft shortlist."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.fusion_replay import load_requests


def support_counts(pool, reached, proposed, gold, teacher_ids, teacher_logp):
    """Count only positions reached before or at the first verified mismatch."""
    rows, slots, _ = pool.shape
    local_hit = pool.eq(gold[:, :, None]).any(-1)
    any_hit = pool.reshape(rows, 1, -1).eq(gold[:, :, None]).any(-1)
    adjacent_hit = torch.zeros_like(reached)
    adjacent_hit[:, 1:] |= pool[:, :-1].eq(gold[:, 1:, None]).any(-1)
    adjacent_hit[:, :-1] |= pool[:, 1:].eq(gold[:, :-1, None]).any(-1)
    miss = reached & proposed.ne(gold)
    if (miss.sum(1) > 1).any() or slots != 7:
        raise ValueError("expected the reached prefix of a seven-proposal round")
    # An unknown shortlist ID has probability at most the teacher's kth entry.
    overlap = teacher_ids[:, :, :, None].eq(pool[:, :, None, :]).any(-1)
    prob = teacher_logp.double().exp()
    lower = (prob[:, :, :-1] * overlap).sum(-1)
    unseen_ids = pool.shape[-1] - overlap.sum(-1)
    upper = lower + torch.minimum(unseen_ids * prob[:, :, -2], prob[:, :, -1])
    chosen = teacher_ids.eq(proposed[:, :, None])
    known_prob = (prob[:, :, :-1] * chosen).sum(-1)
    chosen_upper = torch.where(
        chosen.any(-1), known_prob, prob[:, :, [-2, -1]].amin(-1)
    )
    twice_chosen = prob[:, :, 0] >= 2 * chosen_upper
    return Counter(
        rounds=rows,
        reached=int(reached.sum()),
        accepted=int((reached & ~miss).sum()),
        first_rejections=int(miss.sum()),
        inside_own_pool=int((miss & local_hit).sum()),
        only_in_other_pool=int((miss & ~local_hit & any_hit).sum()),
        in_neighbor_but_not_own=int((miss & ~local_hit & adjacent_hit).sum()),
        outside_all_pools=int((miss & ~any_hit).sum()),
        first_rejections_with_target_at_least_twice_chosen=int(
            (miss & twice_chosen).sum()
        ),
        inside_own_pool_with_target_at_least_twice_chosen=int(
            (miss & local_hit & twice_chosen).sum()
        ),
        first_rejections_with_chosen_outside_teacher_top32=int(
            (miss & ~chosen.any(-1)).sum()
        ),
        rejected_pool_mass_lower_sum=float(lower[miss].sum()),
        rejected_pool_mass_upper_sum=float(upper[miss].sum()),
    )


def sibling_counts(num_ids, offsets, pool, reached, proposed, gold):
    """Trade the seventh proposal for one sibling of a node on the first six."""
    remaining = num_ids - offsets - 1
    accepted = (reached & proposed.eq(gold)).sum(1)
    committed = torch.minimum(accepted + 1, remaining)
    observed = torch.cat((offsets[1:] - offsets[:-1], remaining[-1:]))
    if (remaining < 1).any() or not torch.equal(observed, committed):
        raise ValueError("round offsets do not reconstruct the committed tokens")

    # A sibling leaf can add at most one token. Reaching the natural stop or
    # length cap with the original bonus leaves no additional token to earn.
    recoverable = (accepted < 6) & (committed < remaining)
    row = torch.arange(len(offsets), device=offsets.device)
    slot = accepted.clamp(max=6)
    nominees = pool[row, slot]
    expected = gold[row, slot]
    original = proposed[row, slot]
    first_rival = torch.where(
        nominees[:, 0] == original, nominees[:, 1], nominees[:, 0]
    )
    return Counter(
        logged_commits=int(committed.sum()),
        lost_seventh_tokens_if_always_branch=int((committed == 8).sum()),
        oracle_sibling_any_token=int(recoverable.sum()),
        oracle_sibling_from_pool=int(
            (recoverable & nominees.eq(expected[:, None]).any(1)).sum()
        ),
        oracle_sibling_first_other_nominee=int(
            (recoverable & first_rival.eq(expected)).sum()
        ),
    )


def analyze(directory, calibration):
    provenance = json.loads((directory / "provenance.json").read_bytes())
    if provenance.get("teacher_top_k") != 32:
        raise ValueError("expected a deployed top-32 soft-teacher capture")
    plan = json.loads(calibration.read_bytes())
    requests = json.loads((directory / "ranked.json").read_bytes())
    ordered = defaultdict(list)
    for row in requests:
        _, split, number = row["rid"].split("-")
        ordered[split].append(plan[split][int(number)]["domain"])
    results = {}
    for split, samples in load_requests(directory, calibration).items():
        groups = defaultdict(Counter)
        for domain, sample in zip(ordered[split], samples, strict=True):
            tokens, _, offsets, pool, reached, _, proposed, ids, logp, gold, _ = sample
            counts = support_counts(pool, reached, proposed, gold, ids, logp)
            counts.update(
                sibling_counts(len(tokens), offsets, pool, reached, proposed, gold)
            )
            groups[domain].update(counts)
            groups["all"].update(counts)
        for counts in groups.values():
            for key in ("lower", "upper"):
                mass = counts.pop(f"rejected_pool_mass_{key}_sum")
                counts[f"mean_rejected_pool_mass_{key}"] = (
                    mass / counts["first_rejections"]
                    if counts["first_rejections"]
                    else None
                )
        results[split] = groups
    return {
        "target": provenance["target"],
        "request_capture_sha256": panel.digest(directory / "ranked.json"),
        "calibration_sha256": provenance["calibration"],
        "splits": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(analyze(args.capture, args.calibration), indent=2))
