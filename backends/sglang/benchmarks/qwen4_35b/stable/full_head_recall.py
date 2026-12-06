"""Locate reached verifier labels in the full draft vocabulary at fixed histories."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.fit_verify_norm import load_positions


@torch.inference_mode()
def rank_counts(data, weight, selector):
    hidden, pool, gold, predecessors, deployed = data
    proj, prior, successor = selector
    walks = {}
    ranks = (16, 32, 64, 128, 1024)
    counts = {}
    for h, p, g, prev, actual in zip(
        *(x.split(32) for x in (hidden, pool, gold, predecessors, deployed)),
        strict=True,
    ):
        # Accumulate in float32, then round to the deployed BF16 logit format.
        # Gather the label from the very same output matrix for consistent ties.
        logits = (h.float() @ weight.T).bfloat16()
        # Preserve the actual 16 nominees including the serving tie choices.
        # Expand only from other full-head logits. Condition each comparison
        # on the same predecessor that the deployed drafter actually reached.
        query = (h.float() @ proj.T).bfloat16() * prior[prev]
        original = logits.gather(1, p)
        alternatives = logits.float().scatter_(1, p, -torch.inf).topk(112).indices
        ids = torch.cat((p, alternatives), 1)
        unary = torch.cat((original, logits.gather(1, alternatives)), 1).float()
        edges = (query.float()[:, None] * successor[ids].float()).sum(2).bfloat16()
        scores = unary + edges.float()
        for k in (16, 32, 64, 128):
            chosen = ids.gather(1, scores[:, :k].argmax(1, keepdim=True)).flatten()
            result = walks.setdefault(
                k, {"same_as_deployed": 0, "recovered": 0, "lost": 0}
            )
            result["same_as_deployed"] += int((chosen == actual).sum())
            result["recovered"] += int(((actual != g) & (chosen == g)).sum())
            result["lost"] += int(((actual == g) & (chosen != g)).sum())
        score = logits.gather(1, g[:, None])
        better = (logits > score).sum(1)
        tied_or_better = (logits >= score).sum(1)
        inside = (p == g[:, None]).any(1)
        for name, selected in (
            ("in_served_pool", inside),
            ("outside_served_pool", ~inside),
        ):
            group = counts.setdefault(name, {"slots": 0, "ranks": {}})
            group["slots"] += int(selected.sum())
            for k in ranks:
                bound = group["ranks"].setdefault(k, {"guaranteed": 0, "possible": 0})
                bound["guaranteed"] += int((selected & (tied_or_better <= k)).sum())
                bound["possible"] += int((selected & (better < k)).sum())
    return {"coverage": counts, "selector": walks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), required=True)
    args = parser.parse_args()
    provenance = json.loads((args.capture / "provenance.json").read_bytes())
    index = args.target / "model.safetensors.index.json"
    if panel.digest(index) != provenance["target_index"]:
        raise ValueError("target differs from verifier capture")
    shard = json.loads(index.read_bytes())["weight_map"]["lm_head.weight"]
    torch.set_float32_matmul_precision("highest")
    with safe_open(args.target / shard, framework="pt") as f:
        head = f.get_tensor("lm_head.weight")
        if head.dtype != torch.bfloat16 or head.shape != (248320, 2048):
            raise ValueError("unexpected target head")
        weight = head.to(device=args.device, dtype=torch.float32)
    draft = args.draft / "model.safetensors"
    if panel.digest(draft) != provenance["draft_sha256"]:
        raise ValueError("draft differs from verifier capture")
    with safe_open(draft, framework="pt") as f:
        selector = tuple(
            f.get_tensor("candidate_selector." + key).to(args.device)
            for key in (
                "hidden_projection.weight",
                "predecessor_codebook",
                "successor_codebook",
            )
        )
    selector = (selector[0].float(), *selector[1:])
    data, tally = load_positions(args.capture, args.device, include_path=True)
    results = {
        split: rank_counts(rows, weight, selector) for split, rows in data.items()
    }
    for split, counts in results.items():
        if (
            counts["coverage"]["outside_served_pool"]["slots"]
            != tally[split]["rejected_outside"]
        ):
            raise ValueError("rank population differs from reached verifier decisions")
    print(
        json.dumps(
            {
                "device": args.device,
                "torch": torch.__version__,
                "target_index_sha256": provenance["target_index"],
                "capture_responses_sha256": panel.digest(args.capture / "ranked.json"),
                "splits": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
