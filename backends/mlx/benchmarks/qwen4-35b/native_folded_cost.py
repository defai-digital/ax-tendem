"""Measure a native folded encoder at verified Qwen4 anchors on the validation panel."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from chat_scale_student import dataset, traces
from compact_mtp import digest, validate_target
from compact_prepacked_study import archived
from direct_features import EOS
from native_anchor_gate import verified_receipt
from native_pair import invoke, write
from native_residual_feature import base_schedules
from native_tool_scale_fit import with_anchors
from safetensors.torch import load_file
from suffix_precedence import RECEIPTS, SUFFIX
from toolcall_panel import SOURCE
from trained_feature_manifest import export


def control_positions(cap, path):
    positions = set()
    i = 0
    while i < len(path):
        tok, gold = path[i]
        if i + 2 < cap and tok is None:
            positions.add(i)
        i += 1 + (i + 2 < cap and tok is not None and tok == gold)
    return positions


def summarize(ns):
    if not ns or any(type(n) is not int or n <= 0 for n in ns):
        raise ValueError("invalid invocation timing")
    ms = np.array(ns) / 1e6
    return {
        "calls": len(ns),
        "mean_ms": float(ms.mean()),
        "median_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
    }


def run(output, **kwargs):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "measurement"
        measure(output=staged, **kwargs)
        staged.rename(output)


def measure(engine, target, source, model, capture, bundle, output):
    from transformers import AutoTokenizer

    validate_target(target)
    if (
        digest(source) != SOURCE
        or export(bundle, 32, 224).stem
        != "725f4191e7ca7651bbeb6fb3fc57f4d42db9b7ccf4d3e2051bf17333724543ad"
    ):
        raise ValueError("unexpected source or ranking student")
    rec = verified_receipt(model, capture, "validation", RECEIPTS["validation"])
    table = {tuple(k): v for k, v in archived(model / "suffix.json", SUFFIX)["entries"]}
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    base = with_anchors(
        base_schedules(rec, json.loads(source.read_bytes()), tk, table),
        rec["output_ids"],
    )
    torch.set_num_threads(2)
    data = dataset([(capture / "validation", "features", rec["requests"])])
    neural = traces(
        data,
        load_file(bundle / "token_fit.safetensors")["encoder"],
        load_file(bundle / "readout.safetensors"),
        torch.tensor(json.loads((bundle / "ids.json").read_bytes())),
    )
    output.mkdir(parents=True, exist_ok=False)
    order = list(range(len(base)))
    all_ns, selected_ns = [], []
    selected_hits = 0
    per_pass = []
    for n, idx in enumerate((order, order[::-1])):
        warm = dict(rec["requests"][0], max_new_tokens=4)
        warm_row, *batch = invoke(
            engine,
            target,
            ["folded-cost", bundle],
            [warm, *[rec["requests"][i] for i in idx]],
            batched=True,
        )
        if warm_row["token_ids"] != rec["output_ids"][0][:4]:
            raise ValueError("warm-up diverged")
        raw = []
        times = []
        for i, row in zip(idx, batch, strict=True):
            cap, path = base[i]
            if row["token_ids"] != rec["output_ids"][i]:
                raise ValueError("direct trajectory diverged")
            legal = neural[i][1][: max(0, cap - 2)]
            selected = control_positions(cap, path)
            for j, (call, (gold, _, token, margin)) in enumerate(
                zip(row["calls"], legal, strict=True)
            ):
                expected = token if margin >= 32 and token not in EOS else None
                if call["candidate"] != expected:
                    raise ValueError(
                        f"nomination mismatch for request {i} at position {j}"
                    )
                ns = call["ns"]
                all_ns.append(ns)
                if j in selected:
                    times.append(ns)
                    selected_hits += int(expected == gold)
            raw.append(
                {"id": rec["ids"][i], "eligible_positions": sorted(selected), **row}
            )
        selected_ns.extend(times)
        per_pass.append(summarize(times))
        write(output / f"pass-{n}.json", raw)
    write(
        output / "summary.json",
        {
            "engine": digest(engine),
            "manifest": export(bundle, 32, 224).stem,
            "all": summarize(all_ns),
            "control_abstentions": summarize(selected_ns),
            "by_pass": per_pass,
            "correct_at_control_abstentions": selected_hits,
            "passes": [digest(output / f"pass-{i}.json") for i in range(2)],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "source", "model", "capture", "bundle", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
