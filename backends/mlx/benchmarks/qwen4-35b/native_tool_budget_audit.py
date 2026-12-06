"""Check whether more output tokens can complete the truncated direct tool calls."""

import argparse
from collections import Counter
import json
from pathlib import Path

from compact_mtp import digest, validate_target
from compact_prepacked_study import archived
from native_pair import invoke, write
from native_tool_context import LONG_PLAN
from native_tool_panel import functions
from toolcall_panel import SOURCE
from toolcall_structure import call_blocks, status

REFERENCE = "f0852f0b25e5f2e1d719d04620652823c68aa05bef1af0961e95b0805b72446f"


def run(engine, target, study, source, output):
    from transformers import AutoTokenizer

    validate_target(target)
    cases = archived(study / "plan.json", LONG_PLAN)
    refs = archived(study / "reference.json", REFERENCE)
    if digest(source) != SOURCE:
        raise ValueError("unexpected tool corpus")
    items = json.loads(source.read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    # Recompute the last four reference decisions to audit the new prefill boundary.
    anchors = [i for i, (c, ref) in enumerate(zip(cases, refs, strict=True))
               if len(ref) == c["request"]["max_new_tokens"]]
    reqs = [dict(token_ids=cases[i]["request"]["token_ids"] + refs[i][:-4],
                 max_new_tokens=128) for i in anchors]
    rows = dict(zip(anchors, invoke(engine, target, ["direct"], reqs, False), strict=True))
    report = []
    for i, (case, ref) in enumerate(zip(cases, refs, strict=True)):
        out = ref
        row = rows.get(i)
        overlap_ok = True
        if row is not None:
            overlap_ok = row["token_ids"][:4] == ref[-4:]
            if overlap_ok:
                out = ref[:-4] + row["token_ids"]
        defs = {f["function"]["name"]: f["function"]["parameters"]
                for f in functions(items[int(case["id"])])}
        def score(ids):
            text = tokenizer.decode(ids, skip_special_tokens=False)
            return {k: status(case["reference"], val, defs, "native")
                    for k, val in (("strict", text), ("blocks", call_blocks(text)))}
        report.append(dict(id=case["id"], extended=row is not None, overlap_ok=overlap_ok,
                           original=score(ref), final=score(out) if overlap_ok else None,
                           extra=len(out)-len(ref), at_new_cap=len(out)==252,
                           resumed_ids=row["token_ids"] if row is not None else []))
    counts = {stage:{k:dict(Counter(r[stage][k] if r[stage] else "overlap_mismatch"
                                     for r in report)) for k in ("strict", "blocks")}
              for stage in ("original", "final")}
    write(output, dict(engine=digest(engine), plan=LONG_PLAN, reference=REFERENCE,
                       counts=counts, rows=report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "study", "source", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
