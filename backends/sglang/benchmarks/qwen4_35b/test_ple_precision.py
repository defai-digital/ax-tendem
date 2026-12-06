import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stable.analyze_ple import analyze
from stable.ple_placement import conditions, make_precision_view


class TestPLEPrecision(unittest.TestCase):
    def test_row_int8_analysis_requires_both_tables_in_pinned_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            order = conditions("int8")
            for i, (route, storage) in enumerate((*order, *reversed(order))):
                label = f"{route}-{i:02d}-{storage}"
                rows = [
                    {
                        "domain": "math",
                        "id": j,
                        "ns": 100,
                        "token_ids": [42],
                        "meta": {
                            "completion_tokens": 1,
                            "spec_verify_ct": int(route != "direct"),
                        },
                    }
                    for j in range(8)
                ]
                (root / (label + ".json")).write_text(json.dumps(rows))
                log = (
                    "'ple_offload_embedding': True, 'ple_offload_backend': 'pinned'\n"
                    "Load weight end. type=Qwen4ExpForConditionalGeneration, mem usage=30.00 GB.\n"
                    "max_total_num_tokens=128, chunked_prefill_size=64\n"
                )
                if storage == "int8":
                    log += "AX PLE row INT8 storage: enabled\n"
                (root / (label + ".log")).write_text(log)
            with patch("stable.analyze_ple.estimate", side_effect=lambda *_: {}):
                report = analyze(root, "int8")
                self.assertEqual(
                    report["routes"]["direct"]["int8"]["repeat_matches"], 8
                )
                log = root / "stock-01-bf16.log"
                log.write_text(log.read_text().replace("True", "False"))
                with self.assertRaisesRegex(ValueError, "inconsistent PLE runtime"):
                    analyze(root, "int8")

    def test_fixed_prefix_distance_includes_tail_and_same_reference_token(self):
        from stable.ple_prefix_logits import summarize

        common = {"key": "math/7/8", "gold": 9}
        ref = dict(
            common,
            top_ids=[5, 8],
            top_logp=[math.log(0.5), math.log(0.3)],
            query_ids=[9],
            query_logp=[math.log(0.1)],
        )
        new = dict(
            common,
            top_ids=[8, 5],
            top_logp=[math.log(0.4), math.log(0.25)],
            query_ids=[5, 8, 9],
            query_logp=[math.log(0.25), math.log(0.4), math.log(0.05)],
        )
        report = summarize([ref], [new])
        self.assertEqual(report["same_argmax"], 0)
        self.assertAlmostEqual(report["mean_top32_plus_tail_tv"], 0.25)
        self.assertAlmostEqual(report["mean_reference_token_delta_nll"], math.log(2))
        prefix = report["per_prefix"][0]
        self.assertAlmostEqual(
            prefix["reference_top1_top2_margin_nats"], math.log(5 / 3)
        )
        self.assertAlmostEqual(prefix["reference_gold_gap_nats"], math.log(5))
        self.assertAlmostEqual(prefix["measured_gold_gap_nats"], math.log(8))
        with self.assertRaisesRegex(ValueError, "unmatched"):
            summarize([ref], [dict(new, key="math/7/16")])

    def test_precision_view_changes_only_ple_dtype(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source"
            view = Path(temp) / "fp8"
            source.mkdir()
            view.mkdir()
            config = {"text_config": {"hidden_size": 2048}, "model_type": "qwen4_exp"}
            (source / "config.json").write_text(json.dumps(config))
            (source / "model.safetensors").write_bytes(b"weights")
            (source / "tokenizer-compat").mkdir()
            make_precision_view(source, view)
            new = json.loads((view / "config.json").read_text())
            self.assertEqual(
                new["text_config"].pop("ple_embedding_dtype"), "float8_e4m3fn"
            )
            self.assertEqual(new, config)
            self.assertEqual(json.loads((source / "config.json").read_text()), config)
            int8 = Path(temp) / "row"
            int8.mkdir()
            make_precision_view(source, int8, row_int8=True)
            row_config = json.loads((int8 / "config.json").read_text())
            self.assertEqual(
                row_config["text_config"].pop("ple_embedding_dtype"), "ax_int8_row"
            )
            self.assertEqual(row_config, config)
            for name in ("model.safetensors", "tokenizer-compat"):
                self.assertTrue((source / name).samefile(view / name))
