"""Compare public and direct on two pinned AX Quant packs, with admitted native controls."""

import argparse
import json
import random
from pathlib import Path

from calibrate import CONFIG, PARENT
from compact_mtp import digest
from compact_pair import aggregate, validate
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from native_pair import invoke, write
from native_pointer_baselines import task_quality
from toolcall_panel import SOURCE
from suffix_precedence import SUFFIX

PACKS = {
    "mxfp4": "b182d7c266fe7bccfc7e4a8ea3331de7a1cfe30795404152b7f1f170842fadd0",
    "mxfp8": "dbe524387c240dc494ab1b4ff338179d691eb2bdbb1b0d8c291e7176bdef3e19",
}
PLAN = "7ee753a77dbe0d6c1e7aa811d7e17b7ad2670c15303fd5c9b04f2f319ba95192"


def run(engine, mxfp4, mxfp8, public, four, table, live, source, output):
    from transformers import AutoTokenizer

    targets = {"mxfp4": mxfp4, "mxfp8": mxfp8}
    anchors = live.parent / "anchors.json"
    for path, expected in (
        *((t / "axquant_manifest.json", PACKS[k]) for k, t in targets.items()),
        (public / "model.safetensors", PARENT),
        (public / "config.json", CONFIG),
        (four / "mtp.safetensors", ORIGINAL_PACKED_Q4),
        (table, SUFFIX),
        (source, SOURCE),
    ):
        if digest(path) != expected:
            raise ValueError(f"unexpected weights or metadata: {path}")
    from native_anchor_live import FROZEN_PAIRS

    if json.loads(anchors.read_bytes())["entries"] != [
        [[k], v] for k, v in FROZEN_PAIRS
    ]:
        raise ValueError("unexpected anchor table")
    cases = archived(live / "plan.json", PLAN)[:8]
    items = json.loads(source.read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(mxfp4, local_files_only=True)
    grades = {}
    arms = {
        "direct": ["direct"],
        "public": ["public", public],
        "anchors": ["schema-tool-anchors", table, anchors],
        "mtp": ["original512-affine4", four],
    }
    output.mkdir(parents=True, exist_ok=False)
    pairs = [
        (label, arm)
        for i, arm in enumerate(arms)
        for label in (list(reversed(targets)) if i % 2 else targets)
        if label == "mxfp4" or arm in ("direct", "public")
    ]
    perm = list(range(len(cases)))
    random.Random(512).shuffle(perm)
    runs = {p: {a: [] for label, a in pairs if label == p} for p in targets}
    for i, (pack, arm) in enumerate([*pairs, *reversed(pairs)]):
        seq = perm if i < len(pairs) else perm[::-1]
        reqs = [dict(cases[0]["request"], max_new_tokens=4)]
        reqs.extend(dict(cases[j]["request"]) for j in seq)
        if arm != "anchors":
            for req in reqs:
                req.pop("schema_fragments")
        warm, *rows = invoke(
            engine, targets[pack], arms[arm], reqs, arm in ("anchors", "mtp")
        )
        validate(warm, arm, 4)
        rows = [row for _, row in sorted(zip(seq, rows, strict=True))]
        for row, case in zip(rows, cases, strict=True):
            validate(row, arm, case["request"]["max_new_tokens"])
        runs[pack][arm].append(rows)
        name = f"{i:02d}-{pack}-{arm}.json"
        write(output / name, rows)
        grades[name] = task_quality(rows, cases, items, tokenizer)
        print(i, pack, arm, flush=True)
    reports = {}
    for pack, lanes in runs.items():
        refs = [row["token_ids"] for row in lanes["direct"][0]]
        comparisons = (
            [("anchors", a) for a in lanes if a != "anchors"]
            if "anchors" in lanes
            else [("public", "direct")]
        )
        reports[pack] = aggregate(cases, lanes, comparisons, direct_ids=refs)
    write(
        output / "summary.json",
        {
            "engine_sha256": digest(engine),
            "target_manifests": PACKS,
            "plan_sha256": PLAN,
            "case_ids": [c["id"] for c in cases],
            "packs": reports,
            "task_quality": grades,
            "raw_sha256": {name: digest(output / name) for name in grades},
            "mxfp8_native_status": "the two-row verifier is unavailable for this pack",
            "cross_pack_direct_matches": sum(
                a["token_ids"] == b["token_ids"]
                for a, b in zip(
                    runs["mxfp4"]["direct"][0], runs["mxfp8"]["direct"][0], strict=True
                )
            ),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "engine",
        "mxfp4",
        "mxfp8",
        "public",
        "four",
        "table",
        "live",
        "source",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
