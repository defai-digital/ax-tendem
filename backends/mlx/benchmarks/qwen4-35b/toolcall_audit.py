"""Verify the reached native schedules and score the recorded ToolACE responses."""

import argparse
import json
from pathlib import Path

import torch
from chat_scale_student import dataset, traces
from compact_mtp import digest
from compact_prepacked_study import archived
from confidence_student import replay
from direct_features import read
from discriminant_copy import copy_tags, with_mask
from hard_negative_readout import cost
from history_pointer import MANIFEST
from native_pair import write
from repository_edits import TOKENIZER
from safetensors.torch import load_file
from toolcall_panel import CONFIRMATION, load_plan
from trained_feature_manifest import export

EXPANDED = "bb6565258af8199670f84ac4da2d36896b728a0e59a1ca6af68f04189988d19a"


def audit(plan, capture, live, bundle, expanded, tokenizer, output):
    from tokenizers import Tokenizer

    if digest(tokenizer) != TOKENIZER:
        raise ValueError("unexpected Qwen4 tokenizer")
    if (
        digest(export(bundle, 64, 224)) != MANIFEST
        or digest(export(expanded, 64, 224)) != EXPANDED
    ):
        raise ValueError("unexpected readout manifest")
    tok = Tokenizer.from_file(str(tokenizer))
    torch.set_num_threads(1)
    cases = load_plan(plan, CONFIRMATION)
    requests = [c["request"] for c in cases]
    src = (capture, "features", requests)
    read(*src)
    ref = json.loads((capture / "features.json").read_bytes())["output_ids"]
    summary = json.loads((live / "summary.json").read_bytes())
    measured = archived(live / "plan.json", summary["raw_sha256"]["plan.json"])
    expected = [dict(c, panel="tool", domain="tool", id=str(c["id"])) for c in cases]
    if measured != expected:
        raise ValueError("unexpected timed requests")
    d = dataset([src])
    tags = copy_tags(src)
    schedules = {}
    veto = None
    old = set(json.loads((bundle / "ids.json").read_bytes()))
    for name, model, margin in [
        ("tail", bundle, 64),
        ("retuned", bundle, 192),
        ("expanded", expanded, 64),
    ]:
        enc = load_file(model / "token_fit.safetensors")["encoder"]
        ids = torch.tensor(json.loads((model / "ids.json").read_bytes()))
        groups = with_mask(
            traces(d, enc, load_file(model / "readout.safetensors"), ids), tags, 224
        )
        schedules[name] = [replay([g], margin) for g in groups]
        if name == "expanded":
            masked = [
                (cap, [(y, c, p, m if p in old else -1) for y, c, p, m in rows])
                for cap, rows in groups
            ]
            veto = replay(masked, 64)
    orders = summary["order"]
    grades = {}
    previous = {}
    stats = {}
    for i, name in enumerate(orders):
        key = f"{i}-{name}.json"
        rows = archived(live / key, summary["raw_sha256"][key])
        outcome = []
        for j, (row, case, gold) in enumerate(zip(rows, cases, ref, strict=True)):
            tokens = row["token_ids"]
            if name not in ("tendem", "public") and tokens != gold:
                raise ValueError(f"direct stream changed on {name}/{j}")
            if name in schedules:
                counts = schedules[name][j]
                copies = counts["proposed"] - counts["feature_proposed"]
                if (
                    any(
                        row["stats"][k] != counts[k]
                        for k in ("rounds", "accepted", "proposed")
                    )
                    or row["stats"]["copied"] != copies
                ):
                    raise ValueError(f"live schedule differs on {name}/{j}")
            outcome.append(
                tok.decode(tokens, skip_special_tokens=True).strip()
                == case["reference"].strip()
            )
        grades[key] = outcome
        if name in previous and [r["token_ids"] for r in rows] != previous[name]:
            raise ValueError(f"token stream changed on repeat {name}")
        previous[name] = [r["token_ids"] for r in rows]
        stats[name] = {
            "strict_matches": sum(outcome),
            "exact_direct": sum(
                g == r["token_ids"] for g, r in zip(ref, rows, strict=True)
            ),
            "below_cap": sum(
                len(r["token_ids"]) < c["request"]["max_new_tokens"]
                for c, r in zip(cases, rows, strict=True)
            ),
        }
    write(
        output,
        {
            "summary": digest(live / "summary.json"),
            "plan": CONFIRMATION,
            "capture": digest(capture / "features.bin"),
            "tokenizer": TOKENIZER,
            "matches": grades,
            "arms": stats,
            "audited_counter_sets": sum(
                len(v) * orders.count(k) for k, v in schedules.items()
            ),
            "veto_only_estimated_ms": cost(veto),
            "estimated_ms": {k: sum(cost(r) for r in v) for k, v in schedules.items()},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "capture", "live", "bundle", "expanded", "tokenizer", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    audit(**vars(p.parse_args()))
