"""Compare native and MTP proposals at the same verified Qwen4 tool prefixes."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from compact_handoff import counts
from compact_mtp import digest, validate_target
from compact_prefix_attribution import replay
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from native_anchor_gate import publish_report
from native_anchor_live import FROZEN_PAIRS
from native_pair import invoke
from native_request_pointer import validate_tokenizer
from native_request_pointer_holdout import PLAN, check_direct_tokens
from native_tool_candidates import fragment_ids, transitions
from native_tool_gaps import REGIONS, region
from native_tool_panel import functions
from suffix_precedence import SUFFIX
from toolcall_panel import SOURCE

SUMMARY = "0df772f14901d1f7121c27087debb543c7d3af6b52c45d828651e52d455075a9"


def walk(guesses, gold, cap):
    """Yield actual visited offsets. A capped final offset cannot start a pair."""
    i = 0
    while i < len(gold):
        guess = guesses[i] if i + 2 < cap else None
        hit = guess is not None and guess == gold[i]
        yield i, guess is not None, hit
        i += 1 + int(hit)


def schedule(visited):
    return len(visited), sum(x[1] for x in visited), sum(x[2] for x in visited)


def analyze(target, source, model, plan, serving, scores):
    from transformers import AutoTokenizer

    validate_tokenizer(target)
    if digest(source) != SOURCE:
        raise ValueError("unexpected ToolACE source")
    cases = archived(plan, PLAN)
    summary = archived(serving / "summary.json", SUMMARY)
    batches = {
        arm: [
            archived(serving / name, sha)
            for name, sha in summary["raw_sha256"].items()
            if name.endswith("-" + arm + ".json")
        ]
        for arm in ("anchors", "mtp")
    }
    if any(
        len(passes) != 2 or any(len(p) != len(cases) for p in passes)
        for passes in batches.values()
    ):
        raise ValueError("expected two complete launches per route")
    refs = [r["token_ids"] for r in batches["anchors"][0]]
    check_direct_tokens(refs)
    table = {tuple(k): v for k, v in archived(model, SUFFIX)["entries"]}
    items = json.loads(source.read_bytes())
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    anchor_pairs = dict(FROZEN_PAIRS)
    totals, alternatives = Counter(), Counter()
    by_region = defaultdict(Counter)
    sources = defaultdict(Counter)
    for n, (case, ids, trace) in enumerate(zip(cases, refs, scores, strict=True)):
        req = case["request"]
        fragments = fragment_ids(functions(items[int(case["id"])]), tk)
        cap, steps = transitions(req, ids, table, fragments)
        mtp_schedule = replay(trace, ids, cap)
        native, mtp, golds, regions, origins = [], [], [], [], []
        for i, ((base, width, schema, gold, copied), (_, _, best, _, _)) in enumerate(
            zip(steps, trace["anchors"], strict=True)
        ):
            origin = "copy" if copied else "table"
            if base is None:
                if width >= 4 and schema is not None:
                    base, origin = schema, "schema"
                else:
                    base = anchor_pairs.get(ids[i])
                    origin = "anchor" if base is not None else "abstain"
            native.append(base)
            mtp.append(best)
            golds.append(gold)
            origins.append(origin)
            label = region(tk.decode(ids[: i + 1], skip_special_tokens=False))
            regions.append(label)
            if i + 2 < cap and gold is not None:
                outcome = (
                    ("both" if base == gold else "mtp_only")
                    if best == gold
                    else ("native_only" if base == gold else "neither")
                )
                sources[origin][outcome] += 1
                by_region[label][outcome] += 1
        for arm, guesses in (("anchors", native), ("mtp", mtp)):
            visits = list(walk(guesses, golds, cap))
            observed = schedule(visits)
            if (arm == "mtp" and mtp_schedule != observed) or any(
                counts(batch[n]) != observed or batch[n]["token_ids"] != ids
                for batch in batches[arm]
            ):
                raise ValueError(
                    f"{case['id']}: {arm} differs from live counters or tokens"
                )
            totals[arm] += len(visits)
            for i, _, hit in visits:
                by_region[regions[i]][arm + "_live_hits"] += int(hit)
        for key in (*REGIONS, "abstain", "all"):
            choices = [
                m
                if key == "all"
                or key == label
                or (key == "abstain" and origin == "abstain")
                else a
                for m, a, label, origin in zip(
                    mtp, native, regions, origins, strict=True
                )
            ]
            alternatives[key] += sum(1 for _ in walk(choices, golds, cap))
    if (
        sum(r["mtp_live_hits"] - r["anchors_live_hits"] for r in by_region.values())
        != totals["anchors"] - totals["mtp"]
    ):
        raise ValueError("accepted-token differences do not reconcile to the round gap")
    return {
        "rounds": totals,
        "by_region": by_region,
        "by_native_source": sources,
        "rounds_with_mtp_substitution": alternatives,
    }


def capture(engine, target, four, plan, output):
    validate_target(target)
    if digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4:
        raise ValueError("unexpected MTP weights")
    cases = archived(plan, PLAN)
    rows = invoke(
        engine, target, ["mtp-scores", four], [c["request"] for c in cases], True
    )
    publish_report(output, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode, keys in (
        ("capture", "engine target four plan output"),
        ("analyze", "target source model plan serving scores output"),
    ):
        parser = sub.add_parser(mode)
        for k in keys.split():
            parser.add_argument("--" + k, required=True, type=Path)
    args = vars(p.parse_args())
    if args.pop("mode") == "capture":
        capture(**args)
    else:
        out = args.pop("output")
        score_path = args["scores"]
        args["scores"] = json.loads(score_path.read_bytes())
        report = analyze(**args)
        publish_report(out, {"trace_sha256": digest(score_path), **report})
