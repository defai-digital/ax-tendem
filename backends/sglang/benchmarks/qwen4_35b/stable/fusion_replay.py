"""Fit and fold a low-rank fusion update with the deployed W4A16 draft weights."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from axquant.nvfp4 import Nvfp4Tensor, dequantize_nvfp4
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.modeling import build_draft_model
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.compare_drafters import check_quantized_artifacts
from stable.fit_verify_norm import load_positions


def load_requests(folder, calibration):
    load_positions(folder, "cpu")
    manifest = json.loads((folder / "provenance.json").read_bytes())
    if panel.digest(calibration) != manifest["calibration"]:
        raise ValueError("calibration differs from capture")
    plan = json.loads(calibration.read_bytes())
    events = defaultdict(list)
    for path in sorted((folder / "rounds").glob("*.safetensors")):
        with safe_open(path, framework="pt") as f:
            events[f.metadata()["rid"]].append(
                {
                    name: f.get_tensor(name)
                    for name in (
                        "draft",
                        "hidden",
                        "committed_taps",
                        "pool",
                        "accepted",
                        "target",
                    )
                }
            )
    data = defaultdict(list)
    for r in json.loads((folder / "ranked.json").read_bytes()):
        rid = r["rid"]
        _, split, index = rid.split("-")
        prompt = plan[split][int(index)]["token_ids"]
        prefix = (
            folder
            / "prefixes"
            / (hashlib.sha256(rid.encode()).hexdigest() + ".safetensors")
        )
        with safe_open(prefix, framework="pt") as f:
            taps = f.get_tensor("taps")
            if (
                f.metadata()["rid"] != rid
                or f.get_tensor("ids").tolist() != prompt
                or int(f.get_tensor("anchor").item()) != r["output"][0]
                or taps.shape != (len(prompt), 10240)
            ):
                raise ValueError("unmatched target prefill")
        if (
            hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
            != manifest["cases"][rid]
        ):
            raise ValueError("prompt differs from capture receipt")
        ids = torch.tensor(prompt + r["output"])
        offsets, rows, pools, valid, references, proposed = [], [taps], [], [], [], []
        start = len(prompt)
        for event in events[rid][: r["rounds"]]:
            n = int(event["accepted"].item())
            committed = event["committed_taps"]
            count = min(n + 1, len(ids) - start)
            reached = min(n + 1, len(ids) - start - 1, 7)
            if (
                committed.shape != (n + 1, 10240)
                or reached < 1
                or not torch.equal(event["draft"][:count], ids[start : start + count])
                or not torch.equal(
                    event["target"][:reached], ids[start + 1 : start + 1 + reached]
                )
            ):
                raise ValueError(
                    "target feature or reached label is off its verified prefix"
                )
            offsets.append(start)
            rows.append(committed[:count])
            pools.append(event["pool"])
            valid.append(torch.arange(7) < reached)
            references.append(event["hidden"])
            proposed.append(event["draft"][1:])
            start += n + 1
        features = torch.cat(rows)
        if (
            len(features) not in (len(ids) - 1, len(ids))
            or features.dtype != torch.bfloat16
            or not features.isfinite().all()
        ):
            raise ValueError("incomplete or nonfinite target features")
        # An unconsumed last bonus has no target row. All anchors mask it.
        features = F.pad(features, (0, 0, 0, len(ids) - len(features)))
        data[split].append(
            (
                ids,
                features,
                torch.tensor(offsets),
                torch.stack(pools),
                torch.stack(valid),
                torch.stack(references),
                torch.stack(proposed),
            )
        )
    return data


def model_for_replay(args):
    config = SpecForgeDraftConfig.from_json_file(args.canonical / "config.json").draft
    model = build_draft_model(config, device="cpu", dtype=torch.bfloat16)
    canonical = args.canonical / "model.safetensors"
    if (
        panel.digest(canonical)
        != "001d2354230219159bbb4291c768688da6983a1f81ab94a9960b210c6ba1788f"
    ):
        raise ValueError("unexpected canonical Qwen4-35B drafter")
    state = load_file(canonical)
    check_quantized_artifacts(args.draft)
    with safe_open(args.draft / "model.safetensors", framework="pt") as f:
        if not torch.equal(f.get_tensor("fc.weight"), state["fusion.fc.weight"]):
            raise ValueError("canonical and serving fusion differ")
        for i in range(5):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                stem = f"layers.{i}.mlp.{proj}"
                key = "backbone." + stem + ".weight"
                packed = Nvfp4Tensor(
                    f.get_tensor(stem + ".weight").numpy(),
                    f.get_tensor(stem + ".weight_scale").view(torch.uint8).numpy(),
                    1 / float(f.get_tensor(stem + ".weight_scale_2").item()),
                    tuple(state[key].shape),
                    "modelopt",
                )
                state[key] = torch.from_numpy(dequantize_nvfp4(packed)).bfloat16()
    model.load_state_dict(state, strict=True)
    target_index = args.target / "model.safetensors.index.json"
    manifest = json.loads((args.capture / "provenance.json").read_bytes())
    if (
        panel.digest(target_index) != manifest["target_index"]
        or panel.digest(args.draft / "model.safetensors") != manifest["draft_sha256"]
    ):
        raise ValueError("artifact mismatch with training capture")
    index = json.loads(target_index.read_bytes())["weight_map"]
    for module, key in (
        (model.embed_tokens, "model.language_model.embed_tokens.weight"),
        (model.lm_head, "lm_head.weight"),
    ):
        with safe_open(args.target / index[key], framework="pt") as f:
            module.load_target_weight(f.get_tensor(key))
    return model.eval().requires_grad_(False).to(args.device), config


class FusionAdapter(torch.nn.Module):
    def __init__(self, linear, rank):
        super().__init__()
        self.linear = linear
        out_dim, in_dim = linear.weight.shape
        self.down = torch.nn.Parameter(
            torch.randn(rank, in_dim, device=linear.weight.device) / in_dim**0.5
        )
        self.up = torch.nn.Parameter(
            torch.zeros(out_dim, rank, device=linear.weight.device)
        )

    def forward(self, x):
        update = F.linear(F.linear(x.float(), self.down), self.up)
        return self.linear(x) + update.to(x.dtype)

    def fold(self):
        with torch.no_grad():
            self.linear.weight.copy_(self.linear.weight.float() + self.up @ self.down)
        return self.linear


def calculate(model, config, sample, device, *, evaluate):
    ids, features, anchors, pool, reached, reference, proposed = (
        x.to(device) for x in sample
    )
    valid = torch.ones_like(ids)[None]
    b = prepare_blocks(
        config,
        {
            "input_ids": ids[None],
            "loss_mask": valid,
            "anchors": anchors[None],
            "anchor_keep": torch.ones_like(anchors[None], dtype=torch.bool),
        },
    )
    hidden = model(
        b.input_ids, features[None], b.layer_inputs, output_logits=False
    ).hidden_states.reshape(-1, 8, 2048)[:, 1:]
    gold = b.labels[0, :, 1:]
    prev = b.predecessors[0, :, 1:]
    h, p, g, prev = hidden[reached], pool[reached], gold[reached], prev[reached]
    candidates = torch.cat((p, g[:, None]), dim=1)
    unaries = (
        (model.lm_head.weight[candidates].float() * h.float()[:, None])
        .sum(-1)
        .bfloat16()
    )
    logits = model.candidate_selector.score_candidates(
        candidate_ids=candidates,
        unary_logits=unaries.float(),
        hidden_states=h,
        predecessor_ids=prev,
    ).float()
    matched = candidates == g[:, None]
    logits = logits.masked_fill(
        torch.cat(
            (torch.zeros_like(matched[:, :-1]), matched[:, :-1].any(1, keepdim=True)), 1
        ),
        -torch.inf,
    )
    label = matched.long().argmax(1)
    if not evaluate:
        return F.cross_entropy(logits, label)
    # Score a fresh full-head shortlist as well as the fixed captured pool.
    scores, nominees = model.compute_logits(h).topk(16)
    fresh = model.candidate_selector.score_candidates(
        candidate_ids=nominees,
        unary_logits=scores,
        hidden_states=h,
        predecessor_ids=prev,
    )
    ref = reference[reached].float()
    fixed_choice = p.gather(1, logits[:, :16].argmax(1, keepdim=True)).flatten()
    fresh_choice = nominees.gather(1, fresh.argmax(1, keepdim=True)).flatten()
    prefix_hits = torch.zeros_like(reached)
    prefix_hits[reached] = fresh_choice == g
    return Counter(
        slots=len(h),
        rounds=len(anchors),
        fixed_correct=int((fixed_choice == g).sum()),
        fresh_correct=int((fresh_choice == g).sum()),
        fresh_prefix_correct=int(prefix_hits.long().cumprod(dim=1).sum()),
        fixed_served_agreement=int((fixed_choice == proposed[reached]).sum()),
        fresh_served_agreement=int((fresh_choice == proposed[reached]).sum()),
        fresh_covered=int((nominees == g[:, None]).any(1).sum()),
        cosine_sum=F.cosine_similarity(h.float(), ref).double().sum().item(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("canonical", "target", "draft", "capture", "calibration", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    data = load_requests(args.capture, args.calibration)
    model, config = model_for_replay(args)

    def evaluate():
        with torch.no_grad():
            per = [
                dict(calculate(model, config, s, args.device, evaluate=True))
                for s in data["validation"]
            ]
        total = sum((Counter(v) for v in per), Counter())
        total["hidden_mean_cosine"] = total.pop("cosine_sum") / total["slots"]
        return {"totals": dict(total), "per_request": per}

    frozen = evaluate()
    if frozen["totals"]["hidden_mean_cosine"] < 0.95:
        raise ValueError(
            f"replay hidden states differ from serving: {frozen['totals']}"
        )
    model.fusion.fc = FusionAdapter(model.fusion.fc, rank=8)
    optimizer = torch.optim.AdamW([model.fusion.fc.up, model.fusion.fc.down], lr=0.0001)
    for i in torch.randperm(len(data["train"])).tolist():
        optimizer.zero_grad()
        loss = calculate(model, config, data["train"][i], args.device, evaluate=False)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite fusion objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([model.fusion.fc.up, model.fusion.fc.down], 1.0)
        optimizer.step()
    model.fusion.fc = model.fusion.fc.fold()
    folded = evaluate()
    args.output.mkdir()
    weight = args.output / "fusion.safetensors"
    save_file(
        {"fc.weight": model.fusion.fc.weight.detach().cpu().contiguous()}, str(weight)
    )
    report = {
        "frozen": frozen,
        "folded": folded,
        "seed": args.seed,
        "train_requests": len(data["train"]),
        "validation_requests": len(data["validation"]),
        "target_index_sha256": panel.digest(
            args.target / "model.safetensors.index.json"
        ),
        "capture_sha256": panel.digest(args.capture / "ranked.json"),
        "capture_manifest_sha256": panel.digest(args.capture / "provenance.json"),
        "calibration_sha256": panel.digest(args.calibration),
        "draft_sha256": panel.digest(args.draft / "model.safetensors"),
        "weight_sha256": panel.digest(weight),
    }
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
