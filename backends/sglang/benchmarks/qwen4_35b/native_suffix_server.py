"""Launch a pinned Qwen4 direct, stock NGRAM or AX NGRAM token-ID server."""

import argparse
import importlib.util
import os
from pathlib import Path
import sys

import panel
from native_suffix import TABLE_SHA256, TOKENIZER_SHA256, checked_bytes

WORKER = "0fc90f966ff096ef58a00fb1bd3c84d285f24414637766f208da6aa17b00e333"


def launch_args(target, model, port, batch_size, mode):
    if (mode == "native") != (model is not None):
        raise ValueError("supply the learned table only in native mode")
    if not 1 <= port <= 65535 or batch_size not in (1, 2):
        raise ValueError("expected a valid port and one or two concurrent requests")
    env = dict(os.environ, SGLANG_PLUGINS="benchmark-no-plugins", PYTHONSAFEPATH="1")
    env.pop("AX_TENDEM_NGRAM_SUFFIX", None)
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(target.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--tp-size",
        "1",
        "--trust-remote-code",
        "--context-length",
        "1024",
        "--mem-fraction-static",
        "0.83",
        "--max-running-requests",
        str(batch_size),
        "--cuda-graph-max-bs-decode",
        str(batch_size),
        "--disable-radix-cache",
        "--disable-flashinfer-autotune",
        "--disable-prefill-cuda-graph",
        "--skip-server-warmup",
        "--random-seed",
        "42",
        "--kv-cache-dtype",
        "bf16",
        "--skip-tokenizer-init",
    ]
    if mode != "direct":
        cmd += [
            "--speculative-algorithm",
            "NGRAM",
            "--speculative-num-draft-tokens",
            "2",
            "--speculative-ngram-min-bfs-breadth",
            "1",
            "--speculative-ngram-max-bfs-breadth",
            "1",
            "--speculative-ngram-max-trie-depth",
            "8",
        ]
    if mode == "native":
        checked_bytes(model, TABLE_SHA256)
        env["AX_TENDEM_NGRAM_SUFFIX"] = str(model.resolve())
    return cmd, env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("direct", "stock", "native"))
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--port", type=int, default=30135)
    p.add_argument("--batch-size", type=int, choices=(1, 2), default=1)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    cmd, env = launch_args(
        args.target, args.model, args.port, args.batch_size, args.mode
    )
    spec = importlib.util.find_spec("sglang")
    if spec is None or not spec.origin:
        raise RuntimeError("the serving interpreter must import the patched SGLang")
    root = Path(spec.origin).parent / "srt/speculative"
    checked_bytes(root / "ngram_worker.py", WORKER)
    if (root / "native_suffix.py").read_bytes() != Path(__file__).with_name(
        "native_suffix.py"
    ).read_bytes():
        raise ValueError("installed native_suffix.py differs from this checkout")
    shards = panel.validate_target(args.target, published_target=True)
    checked_bytes(args.target / "tokenizer-compat/tokenizer.json", TOKENIZER_SHA256)
    print(
        f"Verified {shards} target shards and the Qwen4 tokenizer for {args.mode}.",
        flush=True,
    )
    if not args.check_only:
        if panel.port_in_use(args.port):
            raise RuntimeError("selected server port is already in use")
        os.execve(sys.executable, cmd, env)


if __name__ == "__main__":
    main()
