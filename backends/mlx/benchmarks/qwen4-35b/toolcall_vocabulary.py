"""Fit additional token rows on ToolACE target trajectories with a frozen AX head."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from chat_scale_capture import chunks
from chat_scale_student import dataset, traces
from compact_mtp import digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from confidence_student import replay
from direct_features import EOS, read
from discriminant_copy import copy_tags, with_mask
from hard_negative_readout import SEEDS, TEMPERATURE, cost
from history_pointer import MANIFEST
from native_pair import write
from original512_prepacked import measure
from safetensors.torch import load_file, save_file
from stream_capture import splits
from toolcall_panel import PLAN, load_plan
from trained_feature_manifest import export

BIAS_OFFSETS = (-64, -32, 0, 32, 64)


def added_ids(data, old):
    frequency = Counter()
    start = 0
    for _, steps in data["schedules"]:
        stop = start + len(steps)
        frequency.update(set(data["gold"][start:stop].tolist()) - old)
        start = stop
    if start != len(data["gold"]):
        raise ValueError("incomplete training request boundaries")
    return [
        k
        for k, n in sorted(frequency.items(), key=lambda p: (-p[1], p[0]))
        if n >= 2 and k < 248044
    ][:128]


def fit_rows(train, encoder, parent, new, seed):
    z = (train["x"] @ encoder).bfloat16()
    old = (z @ parent["rows"].T).float() + parent["bias"]
    base = (old / TEMPERATURE).logsumexp(1)
    mapping = {tok: i + 1 for i, tok in enumerate(new)}
    labels = torch.tensor([mapping.get(y, 0) for y in train["gold"].tolist()])
    center = z.float().mean(0)
    scale = z.float().std(0).clamp_min(1e-5)
    x = (z.float() - center) / scale
    # The first class pools all old rows and successors outside the extension.
    w = torch.zeros(len(new), len(center), requires_grad=True)
    bias = torch.full((len(new),), float(base.median()) - 4.0, requires_grad=True)
    opt = torch.optim.AdamW([w, bias], lr=0.012, weight_decay=0.002)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(384):
        batch = torch.randint(len(z), (128,), generator=rng)
        logits = torch.cat([base[batch, None], x[batch] @ w.T + bias], 1)
        loss = F.cross_entropy(logits, labels[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return deploy_rows(w.detach(), bias.detach(), center, scale)


def deploy_rows(w, bias, center, scale):
    rows = (w * (TEMPERATURE / scale)).bfloat16()
    offsets = bias * TEMPERATURE - rows.float() @ center
    if not rows.isfinite().all() or not offsets.isfinite().all():
        raise ValueError("nonfinite additional rows")
    return rows, offsets


def extend(parent, old_ids, rows, bias, new_ids, offset):
    ids = torch.cat([old_ids, torch.tensor(new_ids)])
    order = ids.argsort()
    return ids[order], {
        "rows": torch.cat([parent["rows"], rows])[order],
        "bias": torch.cat([parent["bias"], bias + offset])[order],
    }


def screen(data, tags, encoder, head, ids):
    groups = with_mask(traces(data, encoder, head, ids), tags, 224)
    row = replay(groups, 64)
    return {k: row[k] for k in ("rounds", "proposed", "accepted", "drafted")} | {
        "cost_ms": cost(row)
    }


def tool_source(plan, captures, split):
    return captures / split, "features", [c["request"] for c in plan[split]]


def coverage(data, old, new):
    labels = [y for y in data["gold"].tolist() if y not in EOS]
    return {
        "labels": len(labels),
        "old": sum(y in old for y in labels),
        "added": sum(y in new for y in labels),
    }


def run(plan, captures, chat_plan, chat_rows, original, extra, study, bundle, output):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if digest(export(bundle, 64, 224)) != MANIFEST:
        raise ValueError("expected the v0.3.37 tail head")
    parts = load_plan(plan)
    old_ids = torch.tensor(json.loads((bundle / "ids.json").read_bytes()))
    parent = load_file(bundle / "readout.safetensors")
    encoder = load_file(bundle / "token_fit.safetensors")["encoder"].float()
    train = dataset([tool_source(parts, captures, "train")])
    old = set(old_ids.tolist())
    new = added_ids(train, old)
    if not new:
        raise ValueError(
            "no repeated training successors outside the released vocabulary"
        )
    other = splits(original, extra, study)
    sources = {
        "validation": tool_source(parts, captures, "validation"),
        "tool": tool_source(parts, captures, "test"),
        "chat": (chat_rows / "test", "features", chunks(chat_plan)["test"]),
        "code": other["code-test"],
    }
    data = {k: dataset([s]) for k, s in sources.items()}
    tags = {k: copy_tags(s) for k, s in sources.items()}
    baseline = {
        k: screen(d, tags[k], encoder, parent, old_ids) for k, d in data.items()
    }
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "fit"
        staging.mkdir()
        arms = {}
        for seed in SEEDS:
            rows, biases = fit_rows(train, encoder, parent, new, seed)
            save_file(
                {"rows": rows, "bias": biases}, str(staging / f"{seed}.safetensors")
            )
            options = {"off": baseline["validation"]}
            for offset in BIAS_OFFSETS:
                ids, head = extend(parent, old_ids, rows, biases, new, offset)
                options[str(offset)] = screen(
                    data["validation"], tags["validation"], encoder, head, ids
                )
            selected = min(options, key=lambda k: options[k]["cost_ms"])
            ids, head = (
                (old_ids, parent)
                if selected == "off"
                else extend(parent, old_ids, rows, biases, new, int(selected))
            )
            panels = {
                k: screen(data[k], tags[k], encoder, head, ids)
                for k in ("tool", "chat", "code")
            }
            arms[seed] = {
                "offset": selected,
                "validation": options,
                "panels": panels,
                "ratio": {
                    k: v["cost_ms"] / baseline[k]["cost_ms"] for k, v in panels.items()
                },
                "weights": digest(staging / f"{seed}.safetensors"),
            }
        advance = all(
            v["ratio"]["tool"] <= 0.99
            and max(v["ratio"][k] for k in ("chat", "code")) <= 1.01
            for v in arms.values()
        )
        write(
            staging / "result.json",
            {
                "plan": PLAN,
                "parent": MANIFEST,
                "new_ids": new,
                "coverage": {
                    k: coverage(v, old, set(new))
                    for k, v in {"train": train, **data}.items()
                },
                "baseline": baseline,
                "seeds": arms,
                "advance": advance,
            },
        )
        staging.rename(output)


def serve(engine, target, four, bundle, plan, captures, output):
    validate_target(target)
    if (
        digest(export(bundle, 64, 224)) != MANIFEST
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
    ):
        raise ValueError("unexpected benchmark weights")
    cases = [
        dict(c, panel="tool", domain="tool", id=str(c["id"]))
        for c in load_plan(plan)["test"]
    ]
    read(captures / "test", "features", [c["request"] for c in cases])
    refs = json.loads((captures / "test/features.json").read_bytes())["output_ids"]
    commands = {
        "direct": ["direct"],
        "tail": ["gated-feature", bundle, bundle, "64", "224"],
        "mtp": ["original512-affine4", four],
    }
    measure(
        engine,
        target,
        cases,
        [{"token_ids": r} for r in refs],
        None,
        tuple(commands),
        commands,
        [("tail", "direct"), ("tail", "mtp"), ("mtp", "direct")],
        output,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    for name, fn, keys in (
        (
            "fit",
            run,
            "plan captures chat_plan chat_rows original extra study bundle output",
        ),
        ("serve", serve, "engine target four bundle plan captures output"),
    ):
        cmd = sub.add_parser(name)
        cmd.set_defaults(fn=fn)
        for key in keys.split():
            cmd.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    args = vars(p.parse_args())
    args.pop("fn")(**args)
