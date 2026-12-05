"""Screen the validation-selected readout and new subspace on independent Qwen4 chat trajectories."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch
from chat_scale_student import dataset, traces
from compact_mtp import digest
from confidence_student import replay
from discriminant_student import count_by_group
from native_pair import write
from original512_prepacked import measure
from safetensors.torch import load_file, save_file

PLAN = "6d1bef67f257028a6de5ef9d81fa810546dabf2dcbc2eb52378d52171cbcf065"


def old_rate(row):
    group = row["all_anchors"]["existing"]
    return group["accepted"] / max(1, group["eligible"])


def validation_admission(result, reference):
    # Require new correct proposals, with bounded cost on existing workloads.
    chat, ref = result["panels"]["chat"], reference["panels"]["chat"]
    return (
        chat["by_gold"]["added"]["accepted"] >= ref["by_gold"]["added"]["accepted"] + 2
        and old_rate(chat) >= old_rate(ref) - 0.02
        and result["relative_cost"] < reference["relative_cost"]
        and all(
            result["panels"][k]["estimated_ms"]
            <= 1.01 * reference["panels"][k]["estimated_ms"]
            for k in ("code", "mixed")
        )
    )


def bundle(source, fitted, dest, name):
    dest.mkdir()
    enc = load_file(source / "token_fit.safetensors")
    enc["encoder"] = fitted["encoder"]
    save_file(enc, str(dest / "token_fit.safetensors"))
    save_file(
        {k: fitted[k] for k in ("rows", "bias")}, str(dest / "readout.safetensors")
    )
    copyfile(source / "ids.json", dest / "ids.json")
    student = json.loads((source / "student.json").read_bytes())
    student["discriminant"] = {
        "variant": name,
        "parent_encoder": digest(source / "token_fit.safetensors"),
    }
    student["weights"]["token_fit"] = digest(dest / "token_fit.safetensors")
    write(dest / "student.json", student)
    head = json.loads((source / "readout.json").read_bytes())
    head["weights"] = digest(dest / "readout.safetensors")
    write(dest / "readout.json", head)


def confirm(plan, capture, trained, models, old_bundle, output):
    if output.exists():
        raise FileExistsError(output)
    if digest(plan) != PLAN:
        raise ValueError("unexpected independent confirmation plan")
    torch.set_num_threads(4)
    result = json.loads((models / "validation.json").read_bytes())["selection"]
    parent = result["parent"]

    def choose(pool):
        return min(
            pool,
            key=lambda n: (
                not validation_admission(result[n], parent),
                result[n]["relative_cost"],
                n,
            ),
        )

    fixed = choose(["frozen-0.25", "frozen-0.5", "frozen-1.0"])
    subspace = choose(["fisher", "pca"])
    pool = [fixed, subspace]
    selected = choose(pool)
    amount = fixed.split("-", 1)[1]
    names = [
        "parent",
        fixed,
        "intercept-" + amount,
        "shuffled-" + amount,
        "prior-only",
        "fisher",
        "pca",
    ]
    cases = json.loads(plan.read_bytes())
    requests = [c["request"] for c in cases]
    panel = dataset([(capture, "features", requests)])
    source = trained / "models/chat1024-wide-7351"
    ids = torch.tensor(json.loads((source / "ids.json").read_bytes()))
    released = set(json.loads((old_bundle / "ids.json").read_bytes()))
    wide = set(ids.tolist())
    perf = {}
    per_request = {}
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "study"
        dest.mkdir()
        for name in names:
            fitted = load_file(models / (name + ".safetensors"))
            groups = traces(panel, fitted["encoder"], fitted, ids)
            margin = result[name]["margin"]
            rows = []
            for group in groups:
                row = replay([group], margin)
                row["estimated_ms"] = row["target_ms"] + 0.4 * row["drafted"]
                row["by_gold"] = count_by_group([group], margin, released, wide)
                rows.append(row)
            per_request[name] = rows
            row = replay(groups, margin)
            row["estimated_ms"] = row["target_ms"] + 0.4 * row["drafted"]
            row["by_gold"] = count_by_group(groups, margin, released, wide)
            row["all_anchors"] = count_by_group(
                groups, margin, released, wide, all_anchors=True
            )
            perf[name] = row
            if name in (selected, "parent"):
                bundle(source, fitted, dest / name, name)
        baseline = perf["parent"]
        candidate = perf[selected]
        a = np.array([r["estimated_ms"] for r in per_request[selected]])
        b = np.array([r["estimated_ms"] for r in per_request["parent"]])
        indices = np.random.default_rng(7351).integers(
            len(cases), size=(10000, len(cases))
        )
        interval = np.percentile(
            (a[indices].sum(1) / b[indices].sum(1) - 1) * 100, [2.5, 97.5]
        ).tolist()
        admissible = validation_admission(result[selected], parent)
        advance = (
            admissible
            and candidate["by_gold"]["added"]["accepted"]
            >= baseline["by_gold"]["added"]["accepted"] + 2
            and old_rate(candidate) >= old_rate(baseline) - 0.02
            and candidate["estimated_ms"] < baseline["estimated_ms"]
        )
        write(
            dest / "report.json",
            {
                "selected": selected,
                "fixed": fixed,
                "subspace": subspace,
                "validation_admitted": admissible,
                "margins": {n: result[n]["margin"] for n in names},
                "metrics": perf,
                "per_request": per_request,
                "estimated_cost_change_95_pct": interval,
                "advance_to_serving": advance,
            },
        )
        dest.rename(output)


def audit(output, live, receipt):
    """Match real schedules per request and bootstrap the change in new correct proposals."""
    report = json.loads((output / "report.json").read_bytes())
    summary = json.loads((live / "summary.json").read_bytes())
    selected = report["selected"]
    checks = {}
    for arm, model in (("candidate", selected), ("parent", "parent")):
        expected = report["per_request"][model]
        paths = sorted(live.glob(f"*-{arm}.json"))
        if len(paths) != 2:
            raise ValueError("expected two mirrored launches per route")
        for path in paths:
            if digest(path) != summary["raw_sha256"][path.name]:
                raise ValueError("serving record changed")
            rows = json.loads(path.read_bytes())
            differences = []
            for i, (ref, row) in enumerate(zip(expected, rows, strict=True)):
                stats = row["stats"]
                for key in ("rounds", "proposed", "accepted"):
                    if ref[key] != stats[key]:
                        differences.append(
                            {
                                "request": i,
                                "counter": key,
                                "replay": ref[key],
                                "mlx": stats[key],
                            }
                        )
            checks[path.name] = {
                "matched": len(rows) - len({d["request"] for d in differences}),
                "requests": len(rows),
                "errors": differences,
            }

    def gains(model):
        return np.array(
            [r["by_gold"]["added"]["accepted"] for r in report["per_request"][model]]
        )

    delta = gains(selected) - gains("parent")
    samples = np.random.default_rng(7351).choice(delta, (10000, len(delta)))
    write(
        receipt,
        {
            "schedules": checks,
            "new_correct_per_request": {
                "mean_change": float(delta.mean()),
                "improved_requests": int((delta > 0).sum()),
                "worse_requests": int((delta < 0).sum()),
                "paired_95_interval": np.percentile(
                    samples.mean(1), [2.5, 97.5]
                ).tolist(),
            },
        },
    )
    if any(r["errors"] for r in checks.values()):
        raise ValueError("real verifier counters differ from reference replay")


def serve(plan, capture, output, engine, target, four, live):
    report = json.loads((output / "report.json").read_bytes())
    if not report["advance_to_serving"]:
        raise ValueError("candidate did not pass confirmation")
    if digest(plan) != PLAN:
        raise ValueError("unexpected confirmation plan")
    cases = [
        {
            "id": v["id"],
            "domain": "chat",
            "panel": "fresh-chat",
            "request": v["request"],
        }
        for v in json.loads(plan.read_bytes())
    ]
    selected = report["selected"]

    def lane(n):
        return ["gated-feature", output / n, output / n, str(report["margins"][n])]

    args = {
        "direct": ["direct"],
        "candidate": lane(selected),
        "parent": lane("parent"),
        "mtp": ["original512-affine4", four],
    }
    ref = [
        {"token_ids": s}
        for s in json.loads((capture / "features.json").read_bytes())["output_ids"]
    ]
    measure(
        engine,
        target,
        cases,
        ref,
        None,
        tuple(args),
        args,
        [("candidate", a) for a in args if a != "candidate"],
        live,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn, keys in [
        (confirm, ("plan", "capture", "trained", "models", "old_bundle", "output")),
        (audit, ("output", "live", "receipt")),
        (serve, ("plan", "capture", "output", "engine", "target", "four", "live")),
    ]:
        p = sub.add_parser(fn.__name__)
        p.set_defaults(fn=fn)
        for key in keys:
            p.add_argument(
                "--" + key.replace("_", "-"), dest=key, type=Path, required=True
            )
    opts = vars(parser.parse_args())
    opts.pop("fn")(**opts)
