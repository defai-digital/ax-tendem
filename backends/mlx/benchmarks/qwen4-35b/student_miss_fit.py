"""Continue the independent Qwen4 student, controlling only copy-abstention loss weights."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from compact_mtp import digest
from direct_features import EOS, prompts
from feature_basis import extra_plans, inputs
from feature_prefix_copy import PARENT, replay, trajectories
from feature_student import SEED, features, pairs, tensor, token_fit
from native_pair import write
from safetensors.torch import load_file, save_file
from student_miss_audit import released_copy

STEPS = 48
SEEDS = (SEED, SEED + 1)


def training_weights(groups, requests):
    weights = []
    for group, req in zip(groups, requests, strict=True):
        history = list(req["token_ids"])
        for offset, (anchor, gold) in enumerate(
            zip(group["token"][:-1], group["token"][1:], strict=True)
        ):
            history.append(int(anchor))
            eligible = offset + 2 < req["max_new_tokens"] and int(gold) not in EOS
            weights.append(2.0 if eligible and released_copy(history) is None else 1.0)
    return torch.tensor(weights)


def run(rows, extra, target, parent, output):
    if output.exists():
        raise FileExistsError(output)
    if digest(parent / "token_fit.safetensors") != PARENT:
        raise ValueError("unexpected initial checkpoint")
    torch.set_num_threads(4)
    splits, receipts, shard, key, head = inputs(rows, extra, target)
    plan = {
        k: prompts(k)
        for k in ("train", "validation", "evolution-panel", "ranked-head-holdout")
    }
    plan.update(extra_plans())
    groups = splits["train"] + splits["extra_train"]
    weights = training_weights(groups, plan["train"] + plan["extra_train"])
    before, after = pairs(groups)
    x, y = features(before, "joint"), tensor(after, "hidden")
    base = load_file(parent / "token_fit.safetensors")
    base_meta = json.loads((parent / "student.json").read_bytes())
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp) / "models"
        work.mkdir()
        models = {"parent": base}
        for seed in SEEDS:
            for name, w in (
                ("uniform", torch.ones_like(weights)),
                ("abstention", weights),
            ):
                model = token_fit(
                    x,
                    y,
                    after["token"],
                    base,
                    head,
                    shard,
                    key,
                    steps=STEPS,
                    seed=seed,
                    transition_weights=w,
                )
                arm = f"{name}-{seed}"
                path = work / arm
                path.mkdir()
                file = path / "token_fit.safetensors"
                save_file(model, file)
                write(
                    path / "student.json",
                    {
                        **base_meta,
                        "weights": {"token_fit": digest(file)},
                        "parent": PARENT,
                        "continuation": {
                            "seed": seed,
                            "updates": STEPS,
                            "loss_weight": name,
                            "training_data": {
                                k: receipts[k]["sha256"]
                                for k in ("train", "extra_train")
                            },
                        },
                    },
                )
                models[arm] = load_file(file)

        def evaluate(arm, split):
            return replay(
                trajectories(splits[split], plan[split], models[arm], head), 234
            )

        validation = {arm: evaluate(arm, "validation") for arm in models}
        # Prefer the released parent on a tie. Opt-in candidates must improve the validation round count.
        winner = min(validation, key=lambda a: validation[a]["rounds"])
        confirm = {
            s: {a: evaluate(a, s) for a in models}
            for s in ("confirmation", "evolution-panel", "ranked-head-holdout")
        }
        write(
            work / "scores.json",
            {
                "parent": PARENT,
                "training_requests": len(groups),
                "transitions": len(weights),
                "upweighted": int((weights == 2).sum()),
                "validation": validation,
                "winner": winner,
                "confirmation": confirm,
            },
        )
        work.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("rows", "extra", "target", "parent", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
