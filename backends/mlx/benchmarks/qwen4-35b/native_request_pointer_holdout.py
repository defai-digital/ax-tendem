"""Collect fresh longer tool requests and replay the frozen pointer policies."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from chat_scale_student import traces
from compact_mtp import digest
from compact_prepacked_study import archived
from direct_features import capture, read
from native_anchor_gate import publish_report
from native_embedding_parity import embedding_shard
from native_folded_cost import RANKED
from native_host_screen import SCREEN
from native_pair import invoke, write
from native_request_pointer import (
    CALL_MS,
    Pointer,
    coverage,
    panel,
    predictions,
    project,
    validate_tokenizer,
)
from native_residual_feature import screen
from native_tool_context import LONG_PLAN
from native_tool_panel import native_requests
from native_tool_replication import PANEL
from native_tool_scale_data import FRESH_PLAN, TRAIN_PLAN
from native_tool_scale_fit import oracle_cost
from safetensors.torch import load_file
from suffix_precedence import SUFFIX
from toolcall_panel import CONFIRMATION, SOURCE, eligible, load_plan
from trained_feature_manifest import export

PLAN = "aa5ab4d6f3c3010b367a36fd06e74c34e8ac013902d4703fb57e3a425950adc0"
FIT_REPORT = "d017dd034633078cb3d898cf606026db09804b9d3139d997ecf2c7492bd167ad"
CAPTURE_FEATURES = "a6ffbbb2b9c6bfd795d094cc6b7e25764c99719d72c8a91664821842be93f811"
DIRECT_TOKENS = "7d3d1b4685480f4f84ddffd38a694c77a10b0066c18a9589fd9074dd34da9597"


def check_direct_tokens(ids):
    raw = json.dumps(ids, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != DIRECT_TOKENS:
        raise ValueError("direct tokens differ from the confirmed capture")


def prepare(source, target, original, confirmation, short, long, scale, output):
    from transformers import AutoTokenizer

    if output.exists():
        raise FileExistsError(output)
    validate_tokenizer(target)
    if digest(source) != SOURCE:
        raise ValueError("unexpected source or tokenizer")
    used = [c for cases in load_plan(original).values() for c in cases]
    for path, sha in (
        (confirmation, CONFIRMATION),
        (short, PANEL),
        (long, LONG_PLAN),
        (scale / "train.json", TRAIN_PLAN),
        (scale / "fresh.json", FRESH_PLAN),
    ):
        used.extend(archived(path, sha))
    items = json.loads(source.read_bytes())
    users = {
        items[int(c["id"])]["conversations"][0]["value"].strip().casefold()
        for c in used
    }
    names = {n for c in used for n in c["tools"]}
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    cases = []
    for idx, user, _, tools, _ in eligible(items):
        key = user.strip().casefold()
        if key in users or not names.isdisjoint(tools):
            continue
        row, _ = native_requests([{"id": idx}], items, tk, cap=64, context_limit=1536)
        if row and len(row[0]["request"]["token_ids"]) >= 449:
            cases.append(dict(row[0], tools=tools))
            users.add(key)
            names.update(tools)
            if len(cases) == 32:
                break
    canonical = (json.dumps(cases, indent=2, allow_nan=False) + "\n").encode()
    if hashlib.sha256(canonical).hexdigest() != PLAN:
        raise ValueError("source produced a different pointer holdout")
    output.parent.mkdir(parents=True, exist_ok=True)
    publish_report(output, cases)


def collect(engine, direct, target, plan, output):
    cases = archived(plan, PLAN)
    requests = [c["request"] for c in cases]
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        dest = Path(temp) / "capture"
        capture(engine, target, dest, {"features": requests})
        meta = json.loads((dest / "features.json").read_bytes())
        read(dest, "features", requests)
        if meta["sha256"] != CAPTURE_FEATURES:
            raise ValueError("target features differ from the confirmed capture")
        check_direct_tokens(meta["output_ids"])
        check = invoke(direct, target, ["direct"], requests, False)
        if meta["output_ids"] != [x["token_ids"] for x in check]:
            raise ValueError("capture diverges from independent direct decoding")
        write(
            dest / "receipt.json",
            {
                "ids": [c["id"] for c in cases],
                "requests": requests,
                "output_ids": meta["output_ids"],
                "features": meta["sha256"],
                "plan": PLAN,
                "direct": digest(direct),
            },
        )
        dest.rename(output)


def savings_bounds(data, pred, vocab, costs, cheap_ms):
    """Retrospective upper bounds assuming free, perfect admission and ranking."""

    def savings_for(nominations):
        best = oracle_cost(data.base, nominations, costs, margin=0, call_ms=0)
        return 100 * (1 - best / cheap_ms)

    pools = [{i for i in row if i >= 0} for row in data.ids.tolist()]
    savings = {"pointer_top1": savings_for(pred)}
    for source, request_pools in (
        ("request", pools),
        ("fixed", [vocab] * len(pools)),
        ("union", [pool | vocab for pool in pools]),
        ("unrestricted", [None] * len(pools)),
    ):
        nominations = [
            (
                cap,
                [
                    (gold, copy, gold if pool is None or gold in pool else -1, 0)
                    for gold, copy, _, _ in path
                ],
            )
            for pool, (cap, path) in zip(request_pools, pred, strict=True)
        ]
        savings[source] = savings_for(nominations)
    return savings


def joint_nominations(pointer, fixed):
    """Give the retrospective oracle the correct top-one ID if either head proposed it."""
    joint = []
    for (cap, path), (other_cap, other) in zip(pointer, fixed, strict=True):
        if cap != other_cap:
            raise ValueError("unmatched proposal budgets")
        options = []
        for (gold, copy, token, _), (label, _, alt, _) in zip(path, other, strict=True):
            if label != gold:
                raise ValueError("unmatched direct teacher prefix")
            options.append((gold, copy, gold if gold in (alt, token) else -1, 0))
        joint.append((cap, options))
    return joint


def evaluate(target, source, model, plan, capture_dir, fit, release, oracle=False):
    from transformers import AutoTokenizer

    validate_tokenizer(target)
    cases = archived(plan, PLAN)
    rec = json.loads((capture_dir / "receipt.json").read_bytes())
    meta = json.loads((capture_dir / "features.json").read_bytes())
    if (
        rec["plan"] != PLAN
        or rec["requests"] != [c["request"] for c in cases]
        or rec["ids"] != [c["id"] for c in cases]
        or rec["output_ids"] != meta["output_ids"]
        or rec["features"] != meta["sha256"]
        or digest(source) != SOURCE
    ):
        raise ValueError("unmatched holdout receipt or tokenizer")
    if rec["features"] != CAPTURE_FEATURES:
        raise ValueError("unmatched holdout feature bytes")
    check_direct_tokens(rec["output_ids"])
    fitted = archived(fit / "report.json", FIT_REPORT)
    costs = archived(release / "fit/screen.json", SCREEN)["costs_ms"]
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    table = {tuple(k): v for k, v in archived(model / "suffix.json", SUFFIX)["entries"]}
    data = panel([(rec, capture_dir)], json.loads(source.read_bytes()), tk, table)
    shard = embedding_shard(target)
    torch.set_num_threads(2)
    result = {}
    for seed, sha in RANKED.items():
        parent = release / "fit" / ("rank-" + seed)
        if export(parent, 32, 224).stem != sha:
            raise ValueError("unexpected encoder")
        enc = load_file(parent / "token_fit.safetensors")["encoder"]
        feat = project(data, enc, shard)
        ids = json.loads((parent / "ids.json").read_bytes())
        vocab = set(ids)
        if oracle:
            fixed = traces(
                {
                    "x": data.state,
                    "gold": data.gold,
                    "schedules": [
                        (cap, [token for token, _ in path]) for cap, path in data.base
                    ],
                },
                enc,
                load_file(parent / "readout.safetensors"),
                torch.tensor(ids),
            )
        for mode in ("anchor", "state", "saving"):
            name = mode + "-" + seed
            cp = fit / (name + ".safetensors")
            if (
                digest(cp) != fitted[name]["weights"]
                or fitted[name]["encoder_manifest"] != sha
            ):
                raise ValueError("unexpected pointer weights")
            ptr = Pointer()
            ptr.load_state_dict(load_file(cp))
            pred = predictions(ptr, feat, mode != "anchor")
            threshold = fitted[name]["selected"][str(CALL_MS)]
            cheap = screen(data.base, pred, None, costs, call_ms=CALL_MS)
            arm = screen(data.base, pred, threshold, costs, call_ms=CALL_MS)
            result[name] = {
                "threshold": threshold,
                "cheap": cheap,
                "pointer": arm,
                "change_percent": 100 * (arm["modeled_ms"] / cheap["modeled_ms"] - 1),
                "coverage": coverage(data, pred, vocab),
            }
            if oracle:
                bounds = savings_bounds(data, pred, vocab, costs, cheap["modeled_ms"])
                for label, nominations in (
                    ("fixed_top1", fixed),
                    ("either_top1", joint_nominations(pred, fixed)),
                ):
                    best = oracle_cost(
                        data.base, nominations, costs, margin=0, call_ms=0
                    )
                    bounds[label] = 100 * (1 - best / cheap["modeled_ms"])
                result[name]["oracle_savings_pct"] = bounds
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    for fn, names in (
        (prepare, "source target original confirmation short long scale output"),
        (collect, "engine direct target plan output"),
        (evaluate, "target source model plan capture_dir fit release"),
    ):
        parser = sub.add_parser(fn.__name__)
        for k in names.split():
            parser.add_argument("--" + k.replace("_", "-"), type=Path, required=True)
        if fn is evaluate:
            parser.add_argument(
                "--oracle", action="store_true", help=savings_bounds.__doc__
            )
        parser.set_defaults(fn=fn)
    args = vars(p.parse_args())
    result = args.pop("fn")(**args)
    if result is not None:
        print(json.dumps(result, indent=2))
