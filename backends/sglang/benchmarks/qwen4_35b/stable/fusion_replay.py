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
    soft = manifest.get("teacher_top_k") == 32
    extras = ("teacher_ids", "teacher_logp") if soft else ()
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
                        *extras,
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
        teacher_ids, teacher_logp, teacher_gold, eligible = [], [], [], []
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
            if soft:
                k, lp = event["teacher_ids"].long(), event["teacher_logp"]
                g = event["target"][:7]
                if (
                    k.shape != (7, 32)
                    or lp.shape != (7, 33)
                    or int(k.min()) < 0
                    or int(k.max()) >= 248320
                    or k.sort(1).values.diff(dim=1).eq(0).any()
                    or not torch.isfinite(lp).all()
                    or lp[:, :32].diff(dim=1).gt(0).any()
                    or lp.logsumexp(1).abs().max() > 1e-4
                ):
                    raise ValueError("invalid top-32 teacher distribution")
                # Ties at the shortlist cutoff may omit the runtime argmax ID.
                selected = k.eq(g[:, None])
                if not (
                    (selected & lp[:, :32].eq(lp[:, :1])).any(1)
                    | (~selected.any(1) & lp[:, 31].eq(lp[:, 0]))
                ).all():
                    raise ValueError("soft teacher and deployed verifier disagree")
                teacher_ids.append(k)
                teacher_logp.append(lp)
                teacher_gold.append(g)
                limit = (
                    plan[split][int(index)]["max_new_tokens"]
                    - (start - len(prompt))
                    - 1
                )
                # Predicting a stop token is valid. A consumed stop token ends the branch.
                predecessors = event["draft"][:7]
                alive = (
                    ~(predecessors.eq(248044) | predecessors.eq(248046))
                    .int()
                    .cumsum(0)
                    .bool()
                )
                eligible.append((torch.arange(7) < limit) & alive)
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
                *(
                    (
                        torch.stack(teacher_ids),
                        torch.stack(teacher_logp),
                        torch.stack(teacher_gold),
                        torch.stack(eligible),
                    )
                    if soft
                    else ()
                ),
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
    manifest = json.loads((args.capture / "provenance.json").read_bytes())
    bf16 = manifest.get("draft_precision") == "bf16"
    if bf16:
        if manifest["draft_sha256"] != panel.PARENT:
            raise ValueError("unexpected BF16 serving drafter")
    else:
        check_quantized_artifacts(args.draft)
    with safe_open(args.draft / "model.safetensors", framework="pt") as f:
        if not torch.equal(f.get_tensor("fc.weight"), state["fusion.fc.weight"]):
            raise ValueError("canonical and serving fusion differ")
        for i in range(5):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                stem = f"layers.{i}.mlp.{proj}"
                key = "backbone." + stem + ".weight"
                if bf16:
                    if not torch.equal(state[key], f.get_tensor(stem + ".weight")):
                        raise ValueError(f"canonical and served {key} differ")
                    continue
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


def branch_mask(reached, eligible, seed):
    """Exchange at most one quarter of positions without changing the gradient-token budget."""
    mask = reached.flatten().clone()
    off = (eligible & ~reached).flatten().nonzero().flatten()
    on = mask.nonzero().flatten()
    n = min(len(off), len(on) // 4)
    rng = torch.Generator(device=mask.device).manual_seed(seed)
    mask[on[torch.randperm(len(on), generator=rng, device=mask.device)[:n]]] = False
    mask[off[torch.randperm(len(off), generator=rng, device=mask.device)[:n]]] = True
    return mask.reshape_as(reached)


def teacher_loss(scores, ids, logp):
    """Cross entropy over top teacher IDs and the remaining probability mass."""
    student = scores.float().log_softmax(-1)
    selected = student.gather(1, ids)
    tail = student.scatter(1, ids, -torch.inf).logsumexp(dim=1, keepdim=True)
    return -(logp.exp() * torch.cat((selected, tail), dim=1)).sum(1).mean()


def calculate(
    model, config, sample, device, *, evaluate, objective="nominees", mask_seed=0
):
    ids, features, anchors, pool, reached, reference, proposed = (
        x.to(device) for x in sample[:7]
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
    if not evaluate and objective != "nominees":
        teacher_ids, teacher_logp, teacher_gold, eligible = (
            x.to(device) for x in sample[7:]
        )
        if not torch.equal(gold[reached], teacher_gold[reached]):
            raise ValueError("reached supervision disagrees with returned sequence")
        mask = (
            branch_mask(reached, eligible, mask_seed)
            if objective == "soft_branch"
            else reached
        )
        # The first predecessor is the confirmed anchor. Later rows saw draft tokens.
        branch_previous = torch.cat((ids[anchors, None], proposed[:, :-1]), dim=1)
        previous = branch_previous[mask]
        if not torch.equal(prev[reached], branch_previous[reached]):
            raise ValueError("reached predecessor differs from deployed draft")
        head = model.candidate_selector
        h = hidden[mask]
        transition = head.hidden_projection(h) * head.predecessor_codebook[previous]
        scores = (
            model.compute_logits(h).float()
            + (transition @ head.successor_codebook.T).float()
        )
        if objective == "hard":
            return F.cross_entropy(scores, teacher_gold[mask])
        return teacher_loss(scores, teacher_ids[mask], teacher_logp[mask])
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
    p.add_argument(
        "--objective",
        choices=("nominees", "hard", "soft", "soft_branch"),
        default="nominees",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("highest")
    data = load_requests(args.capture, args.calibration)
    if args.objective != "nominees" and len(data["train"][0]) != 11:
        p.error("distributional objectives require a --soft-teacher capture")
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
        loss = calculate(
            model,
            config,
            data["train"][i],
            args.device,
            evaluate=False,
            objective=args.objective,
            mask_seed=args.seed + i,
        )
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
        "objective": args.objective,
        "training_positions": sum(int(s[4].sum()) for s in data["train"]),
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
