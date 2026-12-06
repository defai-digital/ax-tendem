"""Compare the actual patched SGLang batch-preparation method to a C++ reference on CPU."""

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from native_suffix import NativeSuffix, TABLE_SHA256, checked_bytes

HERE = Path(__file__).resolve().parent
MLX = HERE.parents[2] / "mlx/benchmarks/qwen4-35b"
sys.path.insert(0, str(MLX))
from suffix_cuda_traces import PANELS, completion

LAYER = "6089b8ec08f1aca52a7f7ca842a05feb8d98386fcb05112b8ba6ca6b7f292ab9"
WORKER = Path("python/sglang/srt/speculative/ngram_worker.py")
CORE = Path("python/sglang/kernels/jit/csrc/ngram_corpus")
PLAN = "19a5b081852f0f50616413e797cb781dfafce353f5f9bfdcbf242f55c45ad09d"
REFERENCE = "cbfb2f6ef3d186e0e835f49a42446665381ddd4a8e9ad159e5c8e9f410c5d2f6"


def build(layer, tmp):
    with layer.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != LAYER:
            raise ValueError("unexpected SGLang image layer")
    with tarfile.open(layer) as archive:
        sources = [
            CORE / (name + ext)
            for name in ("ngram", "result", "trie", "suffix_automaton")
            for ext in (".cpp", ".h")
        ]
        for path in [WORKER, CORE / "param.h", CORE / "queue.h", *sources]:
            dest = tmp / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.extractfile("tmp/local_src/" + str(path)).read())
    subprocess.run(
        ["git", "apply", str(HERE / "native-suffix.patch")], cwd=tmp, check=True
    )
    subprocess.run(
        [
            "c++",
            "-std=c++20",
            "-O2",
            "-pthread",
            "-I",
            str(CORE),
            str(HERE / "native_suffix_trace.cpp"),
            *sorted((tmp / CORE).glob("*.cpp")),
            "-o",
            "trace",
        ],
        cwd=tmp,
        check=True,
    )
    # Import only the two CPU methods. GPU-specific imports stay in the serving environment.
    tree = ast.parse((tmp / WORKER).read_bytes())
    cls = next(
        c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "NGRAMWorker"
    )
    cls.bases = []
    cls.body = [
        m
        for m in cls.body
        if getattr(m, "name", "")
        in {"_prepare_draft_tokens", "_efficient_concat_last_n"}
    ]
    namespace = {}
    exec("from __future__ import annotations\n" + ast.unparse(cls), namespace)
    return namespace["NGRAMWorker"]


def load_cases(replication, traces):
    cases = {}
    plan = json.loads(checked_bytes(replication / "plan.json", PLAN))
    refs = json.loads(checked_bytes(replication / "reference.json", REFERENCE))
    for row, ids in zip(plan, refs, strict=True):
        req = row["request"]
        # The MLX receipt omits EOS identity. A negative sentinel denotes unknown EOS.
        output = ids + ([-1] if len(ids) < req["max_new_tokens"] else [])
        cases["tool/0/" + row["id"]] = req["token_ids"], output
    for panel, (name, plan_sha, trace_sha) in PANELS.items():
        plan = json.loads(checked_bytes(MLX / (name + ".json"), plan_sha))
        requests = {(r["domain"], r["id"]): r["request"] for r in plan["cases"]}
        rows = json.loads(
            checked_bytes(traces / ("direct-" + panel + "-rep.json"), trace_sha)
        )
        for row in rows:
            req = requests[row["domain"], row["id"]]
            completion(
                row, req["max_new_tokens"]
            )  # validate the recorded EOS or length stop
            key = f"{panel}/{row['rep']}/{row['domain']}:{row['id']}"
            if key in cases:
                raise ValueError("duplicate trace")
            cases[key] = req["token_ids"], row["token_ids"]
    return cases


class CorpusReceipt:
    def synchronize(self):
        pass

    def batch_get(self, ids, histories, lengths):
        if (ids, histories, lengths) != self.expected:
            raise ValueError("worker used different request histories or lengths")
        return self.drafts.copy(), self.mask


def worker_batch(worker, pending=False):
    # Collect the second request first. Its previous result is still in flight.
    reqs = [
        SimpleNamespace(
            rid="b",
            origin_input_ids_unpadded=[5],
            output_ids=[1],
            inflight_steps=2 if pending else 1,
        ),
        SimpleNamespace(
            rid="a", origin_input_ids_unpadded=[4], output_ids=[2], inflight_steps=1
        ),
    ]
    lens = [2, 2]
    histories = [[5, 1], [4, 2]]
    if pending:
        histories[0].extend([0, 3])
        lens[0] += 2
    tensor = lambda data: SimpleNamespace(is_cpu=True, tolist=lambda: data)
    batch = SimpleNamespace(
        reqs=reqs,
        spec_info=SimpleNamespace(
            accept_tokens=tensor([0, 3, 87, 88]), accept_lens=tensor([2, 2])
        ),
    )
    worker.ngram_corpus.expected = (["b", "a"], histories, lens)
    worker.ngram_corpus.drafts = np.array([histories[0][-1], 31, 2, 41])
    worker.ngram_corpus.mask = np.array([1, 0, 1, 1] * 2)
    worker.native_suffix = NativeSuffix({(2,): 0, (1,): 91, (0, 3): 92})
    drafts, mask = worker._prepare_draft_tokens(batch)
    if (
        drafts.tolist() != [histories[0][-1], 92 if pending else 91, 2, 0]
        or mask is not worker.ngram_corpus.mask
    ):
        raise ValueError("mixed worker batch differs")


def encode(tokens):
    return " ".join(map(str, [len(tokens), *tokens]))


def run(layer, model, replication, traces, output):
    table = json.loads(checked_bytes(model, TABLE_SHA256))["entries"]
    overlay = NativeSuffix({tuple(k): v for k, v in table})
    cases = load_cases(replication, traces)
    inputs = [str(len(table)), *(f"{encode(k)} {v}" for k, v in table)]
    inputs.extend(f"{key} {encode(p)} {encode(o)}" for key, (p, o) in cases.items())
    rows = defaultdict(Counter)
    with TemporaryDirectory() as temp:
        tmp = Path(temp)
        worker = build(layer, tmp)()
        worker.draft_token_num, worker.max_trie_depth = 2, 8
        corpus = worker.ngram_corpus = CorpusReceipt()
        for pending in (False, True):
            worker_batch(worker, pending)
        corpus.mask = np.array([1, 0, 1, 1])
        transcript = subprocess.run(
            [tmp / "trace"],
            input="\n".join(inputs) + "\n",
            capture_output=True,
            text=True,
            check=True,
        )
        next_pos = defaultdict(lambda: 1)
        for line in transcript.stdout.splitlines():
            key, mode, idx, stock, reference = line.split()
            pos, stock, reference = int(idx), int(stock), int(reference)
            prompt, tokens = cases[key]
            if pos != next_pos[key, mode] or not 0 < pos < len(tokens):
                raise ValueError("unexpected trajectory position")
            history = prompt + tokens[:pos]
            corpus.expected = ([key], [history[-8:]], [len(history)])
            corpus.drafts = np.array([history[-1], stock])
            req = SimpleNamespace(
                rid=key,
                origin_input_ids_unpadded=prompt,
                output_ids=tokens[:pos],
                inflight_steps=1,
            )
            worker.native_suffix = overlay if mode == "1" else None
            drafts, mask = worker._prepare_draft_tokens(SimpleNamespace(reqs=[req]))
            if drafts.tolist() != [history[-1], reference] or mask is not corpus.mask:
                raise ValueError(
                    "patched worker disagrees with independent C++ proposal"
                )
            hit = reference == tokens[pos]
            next_pos[key, mode] = pos + 1 + int(hit)
            rows[key, mode].update(
                rounds=1,
                accepted=int(hit),
                changed=int(reference != stock),
                recovered=int(hit and stock != reference),
                lost=int(stock == tokens[pos] and stock != reference),
            )
    summary = defaultdict(Counter)
    for key, (_, tokens) in cases.items():
        for mode in ("0", "1"):
            if next_pos[key, mode] < len(tokens):
                raise ValueError("incomplete replay")
            summary["/".join(key.split("/")[:2]) + "/" + mode].update(rows[key, mode])
    output.write_text(
        json.dumps(
            {
                "summary": summary,
                "requests": {k: {m: rows[k, m] for m in ("0", "1")} for k in cases},
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("layer", "model", "replication", "traces", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
