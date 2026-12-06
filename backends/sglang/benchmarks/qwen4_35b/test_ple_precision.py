import json
import math
import tempfile
import unittest
from pathlib import Path

from stable.ple_placement import make_precision_view


class TestPLEPrecision(unittest.TestCase):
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
