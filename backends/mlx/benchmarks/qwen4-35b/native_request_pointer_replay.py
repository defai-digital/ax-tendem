"""Check singleton pointer decisions from raw host features and per-request embeddings."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter_ns

import torch
from compact_mtp import digest
from compact_prepacked_study import archived
from direct_features import EOS, WIDTH, read
from feature_student import norm
from native_anchor_gate import verified_receipt
from native_embedding_parity import EMBEDDING, decode, embedding_shard
from native_folded_cost import RANKED, control_positions, summarize
from native_request_pointer import (
    THRESHOLDS,
    Pointer,
    candidate_pool,
    panel,
    project,
    validate_tokenizer,
)
from native_request_pointer import predictions as batch_predictions
from native_residual_feature import base_schedules, screen
from native_tool_candidates import fragment_ids
from native_tool_panel import functions
from native_tool_scale_fit import with_anchors
from safetensors import safe_open
from safetensors.torch import load_file
from suffix_precedence import RECEIPTS, SUFFIX
from toolcall_panel import SOURCE
from torch.nn import functional as F
from trained_feature_manifest import export


def projected_rows(raw, weight):
    return math.sqrt(128) * F.normalize(norm(raw) @ weight, dim=1)


class RequestReadout:
    def __init__(self, encoder, pointer, hidden, words, scales):
        self.h, self.e = encoder.float().split(WIDTH)
        self.pointer = pointer
        self.hidden = hidden
        self.words, self.scales = words, scales

    def embed(self, ids):
        features = torch.from_numpy(decode(self.words[ids], self.scales[ids])).float()
        return projected_rows(features, self.e)

    def prepare(self, ids, flags):
        keys = self.embed(ids) if ids else torch.empty(0, 128)
        return (
            ids,
            {token: i for i, token in enumerate(ids)},
            keys,
            torch.tensor(flags, dtype=torch.float32).reshape(1, -1, 3),
        )

    def predict(self, request, hidden, anchor):
        ids, positions, keys, flags = request
        if not ids:
            return None, 1.0
        h = (
            projected_rows(hidden.reshape(1, WIDTH), self.h)
            if self.hidden
            else torch.zeros(1, 128)
        )
        pos = positions.get(anchor)
        a = self.embed([anchor]) if pos is None else keys[pos : pos + 1]
        q = torch.cat((h, a), dim=1)
        logits = self.pointer(
            q, keys[None, :, :], flags, torch.ones(1, len(ids), dtype=torch.bool)
        )
        prob, cls = logits.softmax(1).max(1)
        index = cls.item()
        return (ids[index - 1] if index else None), prob.item()


@torch.inference_mode()
def run(target, source, model, capture, release, fit):
    from transformers import AutoTokenizer

    validate_tokenizer(target)
    if digest(source) != SOURCE:
        raise ValueError("unexpected source or tokenizer")
    rec = verified_receipt(model, capture, "validation", RECEIPTS["validation"])
    items = json.loads(source.read_bytes())
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    table = {tuple(k): v for k, v in archived(model / "suffix.json", SUFFIX)["entries"]}
    base = with_anchors(base_schedules(rec, items, tk, table), rec["output_ids"])
    groups = read(capture / "validation", "features", rec["requests"])
    reference = json.loads((fit / "report.json").read_bytes())
    torch.set_num_threads(1)
    result = {}
    shard = embedding_shard(target)
    validation = panel([(rec, capture / "validation")], items, tk, table)
    with safe_open(shard, framework="numpy") as f:
        words, scales = (f.get_tensor(EMBEDDING + k) for k in ("weight", "scales"))
        for name, arm in reference.items():
            mode, seed = name.split("-")
            bundle = release / "fit" / ("rank-" + seed)
            if (
                export(bundle, 32, 224).stem != RANKED[seed]
                or arm["encoder_manifest"] != RANKED[seed]
            ):
                raise ValueError("pointer parent differs")
            checkpoint = fit / (name + ".safetensors")
            if digest(checkpoint) != arm["weights"]:
                raise ValueError("pointer checkpoint differs")
            encoder = load_file(bundle / "token_fit.safetensors")["encoder"]
            pointer = Pointer(
                residual=mode if mode in ("hidden", "interaction") else None
            )
            pointer.load_state_dict(load_file(checkpoint))
            live = RequestReadout(encoder, pointer, mode != "anchor", words, scales)
            setup, elapsed = [], []
            predictions = []
            for i, ((cap, path), group) in enumerate(zip(base, groups, strict=True)):
                item = items[int(rec["ids"][i])]
                start = perf_counter_ns()
                user = tk.encode(
                    item["conversations"][0]["value"], add_special_tokens=False
                )
                pool = candidate_pool(
                    rec["requests"][i]["token_ids"],
                    user,
                    fragment_ids(functions(item), tk),
                    tk.all_special_ids,
                )
                req = live.prepare(*pool)
                setup.append(perf_counter_ns() - start)
                selected = control_positions(cap, path)
                seq = []
                for j, row in enumerate(group[:-1]):
                    anchor = int(row["token"])
                    h = torch.from_numpy(row["hidden"].copy())
                    start = perf_counter_ns()
                    token, prob = live.predict(req, h, anchor)
                    ns = perf_counter_ns() - start
                    if j in selected:
                        elapsed.append(ns)
                    seq.append(
                        (
                            int(group[j + 1]["token"]),
                            None,
                            EOS[0] if token is None else token,
                            prob,
                        )
                    )
                predictions.append((cap, seq))
            expected_seq = batch_predictions(
                pointer, project(validation, encoder, shard), mode != "anchor"
            )
            checked = 0
            for (cap, seq), (expected_cap, batch) in zip(
                predictions, expected_seq, strict=True
            ):
                if cap != expected_cap:
                    raise ValueError("request cap differs")
                for actual, expected in zip(seq, batch, strict=True):
                    if actual[:3] != expected[:3] or any(
                        (actual[3] >= m) != (expected[3] >= m)
                        for m in THRESHOLDS
                        if m is not None
                    ):
                        raise ValueError(
                            f"singleton decision differs from training replay for {name}"
                        )
                    checked += 1

            ref = arm["panels"]["validation"]["costs"]["0.134"]
            # All registered thresholds must reproduce every aggregate scheduling counter.
            for key, expected in ref.items():
                threshold = None if key == "None" else float(key)
                got = screen(base, predictions, threshold, [0, 0, 0])
                if any(got[k] != v for k, v in expected.items() if k != "modeled_ms"):
                    raise ValueError(
                        f"singleton schedule disagrees for {name} at {key}"
                    )
            result[name] = {
                "checked_positions": checked,
                "request_preparation": summarize(setup),
                "eligible_calls": summarize(elapsed),
            }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("target", "source", "model", "capture", "release", "fit"):
        p.add_argument("--" + k, type=Path, required=True)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
