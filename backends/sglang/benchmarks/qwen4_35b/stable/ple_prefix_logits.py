"""Measure PLE precision at identical target prefixes and compare uncensored reference-token scores."""

import argparse
import json
import math
import os
import sys
import tempfile
from functools import partial
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.ple_placement import PLAN, make_precision_view

ANSWERS = "f705e2043c8e822d7fec12f1ef4d1a1c7ebc755cb858167cfd3756d97cd788ae"


def probabilities(entries):
    result = {token: float(lp) for lp, token, *_ in entries}
    if len(result) != len(entries) or any(
        not math.isfinite(lp) or lp > 1e-5 for lp in result.values()
    ):
        raise ValueError("invalid returned token log probabilities")
    return result


def collect(url, cases, control, log, *, prior, condition):
    header = log.read_text()
    if ("AX PLE row INT8 storage:" in header) != (condition == "int8") or (
        "downcasting is lossy" in header
    ) != (condition == "fp8"):
        raise ValueError("unexpected PLE storage in runtime log")
    records = []
    for case in cases:
        key = case["key"]
        ref = prior.get(key)
        wanted = sorted({case["gold"], *(ref["top_ids"] if ref else [])})
        data = json.loads(
            panel.query(
                url,
                "/generate",
                {
                    "input_ids": case["ids"],
                    "return_logprob": True,
                    "logprob_start_len": -1,
                    "top_logprobs_num": 32,
                    "token_ids_logprob": wanted,
                    "sampling_params": {
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": -1,
                        "max_new_tokens": 1,
                    },
                },
            )
        )
        meta = data["meta_info"]
        if meta["completion_tokens"] != 1:
            raise ValueError("expected one scored output position")
        top = probabilities(meta["output_top_logprobs"][0])
        top = dict(sorted(top.items(), key=lambda item: (-item[1], item[0])))
        selected = probabilities(meta["output_token_ids_logprobs"][0])
        if len(top) != 32 or set(selected) != set(wanted):
            raise ValueError("incomplete top-32 or reference-ID scores")
        if any(abs(top[t] - selected[t]) > 1e-5 for t in top.keys() & selected.keys()):
            raise ValueError("top and queried scores use different normalization")
        records.append(
            {
                "key": key,
                "gold": case["gold"],
                "top_ids": list(top),
                "top_logp": list(top.values()),
                "query_ids": wanted,
                "query_logp": [selected[t] for t in wanted],
            }
        )
    return records


def summarize(ref, rows):
    if [r["key"] for r in ref] != [r["key"] for r in rows] or not ref:
        raise ValueError("unmatched fixed prefixes")
    metrics = []
    for a, b in zip(ref, rows, strict=True):
        p = dict(zip(a["top_ids"], a["top_logp"], strict=True))
        q = dict(zip(b["query_ids"], b["query_logp"], strict=True))
        qref = dict(zip(a["query_ids"], a["query_logp"], strict=True))
        p1 = [math.exp(p[t]) for t in p]
        p2 = [math.exp(q[t]) for t in p]
        s1, s2 = math.fsum(p1), math.fsum(p2)
        if max(s1, s2) > 1.00001 or a["gold"] != b["gold"]:
            raise ValueError("inconsistent distribution or reference")
        # Tail mass is a single category; this TV lower-bounds full-vocabulary TV.
        tv = (
            math.fsum(abs(x - y) for x, y in zip(p1, p2, strict=True)) + abs(s1 - s2)
        ) / 2
        # Score the original decoded token on the fixed prefix. Prefill and
        # incremental decode can choose differently even at the same precision.
        gold = a["gold"]
        ref_gap = a["top_logp"][0] - qref[gold]
        measured_gap = b["top_logp"][0] - q[gold]
        if min(ref_gap, measured_gap) < -1e-5:
            raise ValueError("reference-token score exceeds the reported maximum")
        metrics.append(
            {
                "key": a["key"],
                "argmax_equal": a["top_ids"][0] == b["top_ids"][0],
                "reference_top1_top2_margin_nats": a["top_logp"][0] - a["top_logp"][1],
                "reference_gold_gap_nats": max(0.0, ref_gap),
                "measured_gold_gap_nats": max(0.0, measured_gap),
                "top32_plus_tail_tv": tv,
                "reference_token_delta_nll": qref[gold] - q[gold],
            }
        )
    return {
        "prefixes": len(rows),
        "same_argmax": sum(r["argmax_equal"] for r in metrics),
        "mean_top32_plus_tail_tv": mean(r["top32_plus_tail_tv"] for r in metrics),
        "mean_reference_token_delta_nll": mean(
            r["reference_token_delta_nll"] for r in metrics
        ),
        "per_prefix": metrics,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("target", "parent", "basis", "plan", "answers", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--port", type=int, default=31465)
    a = p.parse_args()
    panel.validate_artifacts(a)
    if panel.digest(a.plan) != PLAN or panel.digest(a.answers) != ANSWERS:
        raise ValueError("wrong panel or BF16-table reference outputs")
    plan = json.loads(a.plan.read_bytes())
    if plan["tokenizer_sha256"] != panel.digest(
        a.target / "tokenizer-compat/tokenizer.json"
    ):
        raise ValueError("wrong tokenizer")
    prompts = {(c["domain"], c["id"]): c["request"]["token_ids"] for c in plan["cases"]}
    cases = []
    for r in json.loads(a.answers.read_bytes()):
        for j in (0, 8, 16, 32):
            if j < len(r["token_ids"]):
                cases.append(
                    {
                        "key": f"{r['domain']}/{r['id']}/{j}",
                        "ids": prompts[r["domain"], r["id"]] + r["token_ids"][:j],
                        "gold": r["token_ids"][j],
                    }
                )
    a.output.mkdir()
    a.ple_placement = "pinned"
    a.paired_shortlist = None
    os.environ.update(
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
    )
    src = a.target
    prior = {}
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i, condition in enumerate(("bf16", "fp8", "int8", "bf16")):
            a.target = src
            if condition != "bf16":
                a.target = Path(tmp) / condition
                a.target.mkdir()
                make_precision_view(src, a.target, row_int8=condition == "int8")
            label = f"direct-{i}-{condition}"
            panel.run(
                a,
                label,
                cases,
                measurement=partial(collect, prior=prior, condition=condition),
            )
            rows = json.loads((a.output / (label + ".json")).read_bytes())
            if not prior:
                prior = {r["key"]: r for r in rows}
                if len(prior) != len(cases):
                    raise ValueError("duplicated capture key")
            else:
                result[label] = summarize(list(prior.values()), rows)
            print(label, flush=True)
    (a.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
