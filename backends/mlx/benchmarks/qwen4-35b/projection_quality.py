"""Score the frozen HumanEval and math outputs, with isolated execution for generated Python."""

import argparse
import json
import re
import subprocess
from decimal import Decimal, InvalidOperation
from functools import cache
from pathlib import Path

from calibrate import digest
from projection_panel import GSM8K, HUMANEVAL


def extract(text):
    fence = re.search(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)", text, re.DOTALL)
    return fence[1] if fence else text


def _after_fraction_bar(prefix):
    # A display wrapper can enclose the number inside the denominator.
    prefix = re.sub(r"(?:\\[A-Za-z]+\s*\{\s*)+$", "", prefix)
    if re.search(r"[/⁄∕][\s$({\[*]*$", prefix):
        return True
    prefix = prefix.rstrip()
    if not prefix.endswith("{"):
        return False
    numerator = prefix[:-1].rstrip()
    if not numerator.endswith("}"):
        return False
    # Find the start of the preceding LaTeX group, including nested braces.
    depth = 0
    for index in range(len(numerator) - 1, -1, -1):
        char = numerator[index]
        if char == "}":
            depth += 1
        elif char == "{":
            depth -= 1
            if depth == 0:
                return bool(re.search(r"\\[dt]?frac\s*$", numerator[:index]))
    return False


def numeric(text, gold):
    # Read one complete decimal literal, allowing closing math markup and punctuation.
    text = text.strip()
    match = re.search(
        r"(?<![\w.+\-−])(?<![\d,],)"
        r"([+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
        r"(?:[eE][+-]?\d+)?)"
        r"[$}*\\)\],.!\s]*$",
        text,
    )
    if not match:
        return False
    # A fraction's denominator is not the final answer on its own.
    if _after_fraction_bar(text[: match.start()]):
        return False
    try:
        return Decimal(match[1].replace(",", "")) == Decimal(gold.replace(",", ""))
    except InvalidOperation:
        return False


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("target", "humaneval", "gsm8k", "direct"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        help="local tokenizer override for target packs with a separate tokenizer directory",
    )
    for k in ("public", "candidate"):
        parser.add_argument("--" + k, type=Path)
    parser.add_argument(
        "--image", required=True, help="local immutable Python container image ID"
    )
    args = parser.parse_args()
    if bool(args.public) != bool(args.candidate):
        parser.error(
            "provide both public and candidate panels to score speculative outputs"
        )
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image):
        raise ValueError("pin the local Python image ID")
    if digest(args.humaneval) != HUMANEVAL or digest(args.gsm8k) != GSM8K:
        raise ValueError("wrong task dataset")
    tables = {
        k: pq.read_table(path).to_pylist()
        for k, path in (("coding", args.humaneval), ("math", args.gsm8k))
    }
    tok = AutoTokenizer.from_pretrained(
        args.tokenizer or args.target, local_files_only=True
    )

    @cache
    def score(domain, index, ids):
        answer = tok.decode(list(ids), skip_special_tokens=True)
        task = tables[domain][index]
        if domain == "math":
            return numeric(answer, task["answer"].split("####")[-1].strip())
        program = "\n".join(
            [
                task["prompt"],
                extract(answer),
                task["test"],
                f"check({task['entry_point']})",
                "print('CHECK_COMPLETE')",
            ]
        )
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-i",
                "--network=none",
                "--read-only",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--memory=256m",
                "--pids-limit=16",
                "--cpus=1",
                "--user=65534",
                "--ulimit",
                "cpu=5:6",
                args.image,
                "python",
                "-I",
                "-B",
                "-",
            ],
            input=program,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        if proc.returncode in (125, 126, 127):
            raise RuntimeError(proc.stderr[-600:])
        return proc.returncode == 0 and proc.stdout.rstrip().endswith("CHECK_COMPLETE")

    results = {}
    reference = None
    for lane in ("public", "candidate", "direct") if args.public else ("direct",):
        panel = json.loads(getattr(args, lane).read_text())
        if (
            digest(args.target / "model.safetensors.index.json")
            != panel["target_index_sha256"]
        ):
            raise ValueError("wrong target")
        identity = (
            panel["plan_sha256"],
            panel["engine_sha256"],
            [(r["domain"], r["id"]) for r in panel["cases"]],
        )
        if reference is not None and identity != reference:
            raise ValueError("unpaired quality samples")
        reference = identity
        results[lane] = {
            domain: [
                {
                    "id": r["id"],
                    **({"sample_id": r["sample_id"]} if "sample_id" in r else {}),
                    "passed": score(domain, int(r["id"]), tuple(r["token_ids"])),
                }
                for r in panel["cases"]
                if r["domain"] == domain
            ]
            for domain in tables
        }
    print(json.dumps({"image": args.image, "cases": results}, indent=2))


if __name__ == "__main__":
    main()
