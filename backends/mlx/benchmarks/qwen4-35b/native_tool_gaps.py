"""Locate residual Qwen4 tool prediction gaps on the frozen longer-catalog panel."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compact_prepacked_study import archived
from native_pair import write
from native_tool_budget_audit import REFERENCE
from native_tool_candidates import fragment_ids, simulate, transitions
from native_tool_context import LONG_PLAN
from native_tool_panel import functions
from repository_edits import TOKENIZER
from suffix_precedence import SUFFIX
from suffix_student import digest
from toolcall_panel import SOURCE

REGIONS = (
    "outside",
    "function_header",
    "parameter_header",
    "parameter_value",
    "call_framing",
)


def region(prefix):
    """Label the verified prefix before the next decision, including incomplete tags."""
    _, start, body = prefix.rpartition("<tool_call>")
    if not start or "</tool_call>" in body:
        return "outside"
    if "<function=" not in body:
        return "call_framing"
    _, _, tail = body.rpartition("<function=")
    if ">" not in tail:
        return "function_header"
    _, _, tail = tail.partition(">")
    if "</function>" in tail:
        return "call_framing"
    _, opened, rest = tail.rpartition("<parameter=")
    if not opened or "</parameter>" in rest:
        return "call_framing"
    if ">" not in rest:
        return "parameter_header"
    return "parameter_value"


def run(model, study, target, source, output):
    from transformers import AutoTokenizer

    if digest(source) != SOURCE or digest(target / "tokenizer.json") != TOKENIZER:
        raise ValueError("unexpected corpus or tokenizer")
    items = json.loads(source.read_bytes())
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    cases = archived(study / "plan.json", LONG_PLAN)
    refs = archived(study / "reference.json", REFERENCE)
    table = {tuple(k): v for k, v in archived(model, SUFFIX)["entries"]}
    eligible = {r: Counter() for r in REGIONS}
    rounds = Counter()
    for case, ids in zip(cases, refs, strict=True):
        fragments = fragment_ids(functions(items[int(case["id"])]), tk)
        cap, steps = transitions(case["request"], ids, table, fragments)
        variants = {r: [] for r in ("baseline", *REGIONS, "everywhere")}
        for pos, (base, width, schema, gold, copied) in enumerate(steps):
            if base is None and width >= 4:
                base = schema
            label = region(tk.decode(ids[: pos + 1], skip_special_tokens=False))
            if gold is not None and pos + 2 < cap:
                eligible[label]["positions"] += 1
                if base is None:
                    eligible[label]["no_proposal"] += 1
                elif base == gold:
                    eligible[label]["correct"] += 1
                else:
                    eligible[label]["wrong"] += 1
            for r, vs in variants.items():
                # Perfect new source only on abstention; existing errors still reject.
                hint = gold if r in (label, "everywhere") else None
                vs.append((base, 1, hint, gold, copied))
        for r, vs in variants.items():
            rounds[r] += simulate(cap, vs, 1)["rounds"]
    write(output, {"eligible": eligible, "rounds": rounds})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "study", "target", "source", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    run(**vars(p.parse_args()))
