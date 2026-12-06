"""Prepare disjoint native tool training and testing data and capture target features."""

import argparse
import json
from pathlib import Path

from compact_mtp import digest, validate_target
from compact_prepacked_study import archived
from direct_features import capture, read
from native_pair import invoke, write
from native_tool_context import LONG_PLAN
from native_tool_panel import native_requests
from native_tool_replication import PANEL
from repository_edits import TOKENIZER
from toolcall_panel import CONFIRMATION, SOURCE, eligible, load_plan

TRAIN_PLAN = "d7aa4417a74029690f0603605b91084f66f68a128ab8be1c7420acaeeabc620a"
FRESH_PLAN = "ea1cb98ec044401bba19ebcd1c958341025486fc292093aba8a7d00dd5bc34c3"


def prepare(source, target, plan, confirmation, short, long, output):
    from transformers import AutoTokenizer

    if digest(source) != SOURCE or digest(target / "tokenizer.json") != TOKENIZER:
        raise ValueError("unexpected source or tokenizer")
    used = [c for group in load_plan(plan).values() for c in group]
    used.extend(load_plan(confirmation, CONFIRMATION))
    used.extend(archived(short, PANEL))
    used.extend(archived(long, LONG_PLAN))
    items = json.loads(source.read_bytes())
    users = {items[int(c["id"])]["conversations"][0]["value"].casefold() for c in used}
    names = {t for c in used for t in c["tools"]}
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    rows = []
    for idx, user, _, tools, _ in eligible(items):
        if user.casefold() in users or not names.isdisjoint(tools):
            continue
        fresh, _ = native_requests([{"id": idx}], items, tk)
        if fresh:
            rows.append(dict(fresh[0], tools=tools))
            names.update(tools)
            users.add(user.casefold())

    if len(rows) != 108:
        raise ValueError(f"found {len(rows)} independent native requests")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "train.json", rows[:76])
    write(output / "fresh.json", rows[76:])
    if (
        digest(output / "train.json") != TRAIN_PLAN
        or digest(output / "fresh.json") != FRESH_PLAN
    ):
        raise ValueError("expanded data differ from published plans")


def collect(engine, direct, target, plan, output):
    validate_target(target)
    output.mkdir(parents=True, exist_ok=True)
    for split, sha in (("train", TRAIN_PLAN), ("fresh", FRESH_PLAN)):
        cases = archived(plan / (split + ".json"), sha)
        reqs = [c["request"] for c in cases]
        dest = output / split
        if not dest.exists():
            capture(engine, target, dest, {"features": reqs})
        meta = json.loads((dest / "features.json").read_bytes())
        if meta["engine"] != digest(engine):
            raise ValueError("capture used another executable")
        read(dest, "features", reqs)
        rows = invoke(direct, target, ["direct"], reqs, False)
        if meta["output_ids"] != [r["token_ids"] for r in rows]:
            raise ValueError("target capture differs from independent direct decoding")
        write(
            dest / "receipt.json",
            {
                "ids": [c["id"] for c in cases],
                "requests": reqs,
                "output_ids": meta["output_ids"],
                "features": meta["sha256"],
                "plan": sha,
                "direct": digest(direct),
            },
        )
        print(split, len(reqs), sum(map(len, meta["output_ids"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    for fn, keys in (
        (prepare, "source target plan confirmation short long output"),
        (collect, "engine direct target plan output"),
    ):
        q = sub.add_parser(fn.__name__)
        q.set_defaults(fn=fn)
        for k in keys.split():
            q.add_argument("--" + k, required=True, type=Path)
    args = vars(p.parse_args())
    args.pop("fn")(**args)
