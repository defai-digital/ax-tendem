"""Check the opt-in buffered copy routes using a pinned historical edit."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from compact_mtp import HERE, digest, serving_env
from compact_prepacked_study import archived
from native_pair import write


def run(engine, target, parent, public, reference, four):
    if any((target / n).exists() for n in ("mtp.safetensors", "mtplx_runtime.json")):
        raise ValueError("expected a trunk-only target")
    hashes = json.loads((HERE / "repository-edit-results.json").read_bytes())[
        "raw_sha256"
    ]
    req = archived(reference / "plan.json", hashes["plan.json"])[0]["request"]
    golden = archived(reference / "0-direct.json", hashes["0-direct.json"])[0][
        "token_ids"
    ]
    short = dict(req, max_new_tokens=16)
    cases = {}

    def call(req, args, override=None):
        env = serving_env()
        if override:
            env["AX_FLASH_NEXT_MTP_VERIFIER"] = override
        return subprocess.run(
            [engine, target, *args],
            input=json.dumps(req),
            text=True,
            capture_output=True,
            timeout=180,
            env=env,
        )

    def check(name, req, args, route, ids, override=None, diagnostic=None):
        proc = call(req, args, override)
        if proc.returncode:
            raise ValueError(f"{name}: {proc.stderr[-1000:]}")
        row = json.loads(proc.stdout)
        if (
            row.get("route") != route
            or (ids is not None and row["token_ids"] != ids)
            or (diagnostic and diagnostic not in proc.stderr)
        ):
            raise ValueError(
                f"{name}: route {row.get('route')}, output or fallback mismatch: {proc.stderr[-600:]}"
            )
        cases[name] = row
        return row

    check("direct", req, [], None, golden)
    for name, args in (
        ("feature-copy", ["--try-feature-copy", parent]),
        ("prefix-copy", ["--try-prefix-copy"]),
    ):
        full = check(name, req, [*args, public], name, golden)
        if not 0 < full["draft"]["copied"] <= full["draft"]["proposed"]:
            raise ValueError("expected a copied proposal")
        for cap in (1, 2, 3):
            capped = check(
                f"{name}-cap-{cap}",
                dict(req, max_new_tokens=cap),
                args if cap == 2 else [*args, public],
                name,
                golden[:cap],
            )
            if cap <= 2 and (
                capped["draft"]["proposed"] or capped["draft"]["rounds"] != cap - 1
            ):
                raise ValueError("unexpected verification work at the output cap")
        check(
            f"{name}-conflict",
            short,
            args,
            "direct",
            golden[:16],
            "canonical",
            "conflicts",
        )
        check(
            f"{name}-conflict-public",
            short,
            [*args, public],
            "public",
            golden[:16],
            "canonical",
            "conflicts",
        )
    feature = ["--try-feature-copy"]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        missing = folder / "missing"
        for label, paths, route in (
            ("missing", [missing], "direct"),
            ("public", [missing, public], "public"),
            ("missing-both", [missing, missing], "direct"),
        ):
            check(label, short, feature + paths, route, golden[:16])
        weight = "token_fit.safetensors"
        (folder / weight).symlink_to((parent / weight).resolve())
        meta = json.loads((parent / "student.json").read_bytes())
        write(folder / "student.json", {**meta, "target_index": "wrong"})
        check(
            "wrong-metadata",
            short,
            feature + [folder],
            "direct",
            golden[:16],
            diagnostic="unexpected feature student or target",
        )
        (folder / weight).unlink()
        data = bytearray((parent / weight).read_bytes())
        data[-1] ^= 1
        (folder / weight).write_bytes(data)
        meta["weights"]["token_fit"] = digest(folder / weight)
        write(folder / "student.json", meta)
        check(
            "wrong-weight",
            short,
            feature + [folder],
            "direct",
            golden[:16],
            diagnostic="unexpected released copy student weights",
        )
    check(
        "previous-mtp",
        short,
        ["--try-mtp-512-affine4", four],
        "mtp-512-affine4",
        golden[:16],
    )
    image = dict(
        placeholder_index=1,
        soft_token_count=1,
        patches=[0.0] * (4 * 1536),
        num_patches=4,
        patch_dim=1536,
        height=32,
        width=32,
        patch_size=16,
        spatial_merge_size=2,
    )
    visual = dict(
        token_ids=[248053, 248056, 248054, *req["token_ids"]],
        max_new_tokens=2,
        media={"images": [image]},
    )
    visual_ids = check("visual-direct", visual, [], None, None)["token_ids"]
    for name, args in (
        ("prefix", ["--try-prefix-copy", public]),
        ("feature", feature + [parent, public]),
    ):
        check("visual-" + name, visual, args, "direct", visual_ids)
    for cap in (0, 129):
        invalid = call(dict(short, max_new_tokens=cap), feature + [parent])
        if (
            not invalid.returncode
            or invalid.stdout.strip()
            or "1..128" not in invalid.stderr
        ):
            raise ValueError(f"invalid cap {cap} emitted a response or wrong error")
    return {
        "engine": digest(engine),
        "student": digest(parent / "token_fit.safetensors"),
        "cases": cases,
        "invalid_input_rejected": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "target", "parent", "public", "reference", "four", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    write(output, run(**args))
