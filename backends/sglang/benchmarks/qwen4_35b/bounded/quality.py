"""Score natural-stop answers from the CUDA crossover launches."""

import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired.score_repeats import COUNTS, MLX, digest
from score import observed

SMALL_CONFIRMATION_LAYOUTS = ("ple", "ple_int8", "moe_tiles")


def launches(layout):
    direct = {f"direct-{i}-stable": ("direct",) for i in range(2)}
    if layout == "moe_tiles":
        from stable.verify_moe_tiles import tile_launches

        return {label: (lane,) for label, lane, _, _ in tile_launches(True)}
    if layout in ("ple", "ple_int8"):
        from stable.ple_placement import conditions

        order = conditions("int8" if layout == "ple_int8" else True)
        return {
            f"{lane}-{i:02d}-{precision}": (lane,)
            for i, (lane, precision) in enumerate((*order, *reversed(order)))
        }
    if layout == "direct":
        return direct
    if layout in ("nominees", "projection"):
        order = (
            (512, 1024, 1024, 512)
            if layout == "nominees"
            else ("fused", "original", "original", "fused")
        )
        return {f"ranked-{i}-{width}": (str(width),) for i, width in enumerate(order)}
    if layout == "stable":
        return {
            **{
                f"ranked-{i}-stable": ("stock", "ranked", "fp8_r512", "stock_repeat")
                for i in range(2)
            },
            **direct,
        }
    if layout in ("bf16", "weightonly", "fp8", "combined"):
        return {
            f"{arm}-{i}-{layout}": (arm,)
            for i, arm in enumerate(("ranked", "stock", "stock", "ranked"))
        }
    output = {}
    for i, target in enumerate(
        ("plain", "bounded", "bounded", "plain", "plain", "bounded")
    ):
        lane = "ranked" if i < 4 else "direct"
        output[f"{lane}-{i}-{target}"] = ("stock", "ranked") if i < 4 else ("direct",)
    return output


def score(args):
    from transformers import AutoTokenizer

    tokdir = args.target / "tokenizer-compat"
    tokenizer = AutoTokenizer.from_pretrained(tokdir, local_files_only=True)
    result = {}
    for path in args.plans:
        plan = json.loads(path.read_text())
        sha = digest(path)
        if digest(tokdir / "tokenizer.json") != plan["tokenizer_sha256"]:
            raise ValueError("unexpected tokenizer")
        rows = []
        cases = plan["cases"]
        if args.layout in SMALL_CONFIRMATION_LAYOUTS:
            from stable.ple_placement import PLAN

            if sha != PLAN:
                raise ValueError("unexpected eight-request development panel")
            cases = [
                case
                for domain in dict.fromkeys(c["domain"] for c in cases)
                for case in [c for c in cases if c["domain"] == domain][:2]
            ]
        identities = {(c["domain"], c["id"]) for c in cases}
        for launch, heads in launches(args.layout).items():
            records = json.loads((args.directory / (launch + ".json")).read_text())
            expected = {
                (arm, domain, idx) for arm in heads for domain, idx in identities
            }
            for row in records:
                if args.layout in SMALL_CONFIRMATION_LAYOUTS:
                    row = dict(row, arm=heads[0], panel=path.stem, mode="natural")
                if row["panel"] == path.stem and row["mode"] == "natural":
                    key = (row["arm"], row["domain"], row["id"])
                    if key not in expected:
                        raise ValueError(
                            f"unexpected or repeated answer in {launch}: {key}"
                        )
                    expected.remove(key)
                    rows.append(
                        dict(row, sample_id="/".join((launch, *key)), launch=launch)
                    )
            if expected:
                raise ValueError(f"missing natural answers in {launch}")
        counts = defaultdict(lambda: defaultdict(lambda: [0, 0]))
        with tempfile.TemporaryDirectory() as tmp:
            answers = Path(tmp) / "answers.json"
            answers.write_text(
                json.dumps(
                    {
                        "plan_sha256": sha,
                        "target_index_sha256": digest(
                            args.target / "model.safetensors.index.json"
                        ),
                        "engine_sha256": digest(args.engine),
                        "cases": rows,
                    }
                )
            )
            cmd = [
                sys.executable,
                str(MLX / "projection_quality.py"),
                "--direct",
                str(answers),
                "--tokenizer",
                str(tokdir),
            ]
            for key in ("target", "humaneval", "gsm8k", "image"):
                cmd += ["--" + key, str(getattr(args, key))]
            checked = json.loads(subprocess.check_output(cmd, text=True))["cases"][
                "direct"
            ]
        passed = {
            r["sample_id"]: r["passed"] for batch in checked.values() for r in batch
        }
        for r in rows:
            domain = r["domain"]
            if domain in ("coding", "math"):
                ok = passed[r["sample_id"]]
            elif domain == "chat" and r["id"] in COUNTS[sha]:
                constraint, n = COUNTS[sha][r["id"]]
                ok = (
                    observed(
                        constraint,
                        tokenizer.decode(r["token_ids"], skip_special_tokens=True),
                    )
                    == n
                )
            else:
                continue
            tally = counts[r["launch"] + "/" + r["arm"]][domain]
            tally[0] += ok
            tally[1] += 1
        result[path.stem] = counts
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "target", "engine", "humaneval", "gsm8k"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--plans", type=Path, nargs="+", required=True)
    p.add_argument(
        "--layout",
        choices=(
            "bounded",
            "stable",
            "bf16",
            "weightonly",
            "fp8",
            "combined",
            "direct",
            "nominees",
            "projection",
            "ple",
            "ple_int8",
            "moe_tiles",
        ),
        default="bounded",
    )
    p.add_argument("--image", required=True)
    print(json.dumps(score(p.parse_args()), indent=2))
