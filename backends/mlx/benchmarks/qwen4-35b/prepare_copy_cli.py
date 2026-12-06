"""Prepare a fresh pinned AX Engine checkout with the buffered Qwen4 copy routes."""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "659eec944076add38c6ca033efb6c040e61bdfa0"
RUNTIME = "748c2381c41f8d0a2b04d954809020048680428773b6c0a676edb7e419c45953"
UPSTREAM = "https://github.com/defai-digital/ax-engine.git"


def prepare(runtime_patch, output, upstream=UPSTREAM):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"choose a fresh checkout directory: {output}")
    runtime_patch = runtime_patch.resolve()
    if hashlib.sha256(runtime_patch.read_bytes()).hexdigest() != RUNTIME:
        raise ValueError("unexpected base Qwen4 runtime patch")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        tree = Path(stage) / "engine"
        subprocess.run(["git", "init", "-q", tree], check=True)

        def git(*args):
            return subprocess.run(["git", "-C", tree, *args], check=True)

        def apply(name, *selection):
            git("apply", *selection, HERE / (name + ".patch"))

        git("fetch", "-q", "--depth=1", upstream, BASE)
        git("checkout", "-q", "--detach", BASE)
        git("apply", runtime_patch)
        src = tree / "crates/ax-engine-mlx/src"
        for patch, files in (
            ("native-mtp", ("native_mtp_probe.rs", "bin/qwen4_native_panel.rs")),
            ("feature-student", ("feature_student_probe.rs",)),
            ("native-pair", ("pair_probe.rs", "bin/qwen4_pair_panel.rs")),
        ):
            apply(patch)
            for dest in files:
                shutil.copyfile(HERE / Path(dest).name, src / dest)
        skip_bins = "--exclude=*/src/bin/*"
        for patch in (
            "selector-trace",
            "feature-trace",
            "projection-trace",
            "qwen4-tendem",
            "mlp-width",
            "ranked-head",
            "ranked-head-affine8",
        ):
            apply(patch, skip_bins)
        apply("conditional-pair")
        apply("qwen4-tendem", "--include=*/src/bin/qwen4_35b_infer.rs")
        for patch in ("request-fallback", "compact-deploy", "compact-prompt-cache"):
            apply(patch)
        shutil.copyfile(
            HERE / "qwen4_expert_precision.rs", src / "bin/qwen4_expert_precision.rs"
        )
        for patch in (
            "compact-width",
            "compact-expert-precision",
            "compact-prepacked",
            "compact-prepacked-cli",
            "compact-buffered-tail",
        ):
            apply(patch)
        for patch in (
            "original512-prepacked",
            "original512-affine4",
            "feature-prefix-copy",
            "target-prefix-copy",
        ):
            apply(patch, skip_bins)
        apply("original512-affine4-cli")
        apply("prefix-copy-cli")
        apply("suffix-table")
        apply("suffix-copy-cli")
        apply("folded-cli")
        apply("confidence-cli")
        apply("trained-feature-cli")
        apply("trained-abstention-cli")
        apply("suffix-precedence-table")
        apply("suffix-precedence-cli")
        apply("native-tool-candidates-table")
        apply("native-tool-candidates-cli")
        apply("suffix-abstention-cli")
        apply("compact-context")
        shutil.copyfile(HERE / "folded_readout.rs", src / "folded_readout.rs")
        tree.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-patch", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--upstream", default=UPSTREAM)
    prepare(**vars(p.parse_args()))
