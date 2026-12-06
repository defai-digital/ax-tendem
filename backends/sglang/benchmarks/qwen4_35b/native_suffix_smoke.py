"""Exercise direct, stock NGRAM and AX NGRAM through their localhost serving API."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

import panel
from native_suffix import checked_bytes

PLAN = "19a5b081852f0f50616413e797cb781dfafce353f5f9bfdcbf242f55c45ad09d"
LOADED = "Loaded AX Qwen4 native suffix table (620 entries)."


def capture(base, cases):
    rows = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for cap in (1, 2, 3, 32):
            pending = [
                pool.submit(panel.generate, base, case, cap) for case in cases[:2]
            ]
            for future in pending:
                row = future.result()
                stop = row["meta"]["finish_reason"]
                if (
                    stop.get("type") not in ("length", "stop")
                    or len(row["token_ids"]) > cap
                ):
                    raise ValueError("server violated a token cap or stop condition")
                if stop["type"] == "length" and len(row["token_ids"]) != cap:
                    raise ValueError("length stop differs from the requested cap")
                rows.append(dict(row, cap=cap))
    return rows


def run(target, model, plan, port, output):
    cases = json.loads(checked_bytes(plan, PLAN))
    output.mkdir(parents=True, exist_ok=False)
    (output / "runtime.json").write_text(
        json.dumps(panel.runtime(argparse.Namespace(target=target)), indent=2)
    )
    base = f"http://127.0.0.1:{port}"
    results = {}
    for mode in ("direct", "stock", "native"):
        if panel.port_in_use(port):
            raise RuntimeError("smoke port is already in use")
        path = output / (mode + ".log")
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("native_suffix_server.py")),
            mode,
            "--target",
            str(target),
            "--port",
            str(port),
            "--batch-size",
            "2",
        ]
        if mode == "native":
            cmd.extend(["--model", str(model)])
        with path.open("w") as log:
            server = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                deadline = time.monotonic() + 2400
                while time.monotonic() < deadline:
                    if server.poll() is not None:
                        raise RuntimeError(f"{mode} exited; see {path}")
                    try:
                        panel.query(base, "/health", timeout=2)
                        break
                    except OSError:
                        time.sleep(2)
                else:
                    raise TimeoutError(f"{mode} server startup timed out")
                rows = capture(base, cases)
                logs = path.read_text()
                if panel.EXPERT_SCHEME not in logs or (LOADED in logs) != (
                    mode == "native"
                ):
                    raise ValueError("target scheme or native worker identity differs")
                has_verify = any(r["meta"].get("spec_verify_ct", 0) > 0 for r in rows)
                if has_verify != (mode != "direct"):
                    raise ValueError("unexpected speculative verification counters")
                results[mode] = rows
                (output / (mode + ".json")).write_text(
                    json.dumps(rows, indent=2) + "\n"
                )
            finally:
                panel.stop(server)
    for mode in ("stock", "native"):
        matches = sum(
            r["token_ids"] == d["token_ids"]
            for r, d in zip(results[mode], results["direct"], strict=True)
        )
        print(f"{mode}: {matches}/{len(results[mode])} outputs equal to direct")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "model", "plan", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--port", type=int, default=30135)
    run(**vars(parser.parse_args()))
