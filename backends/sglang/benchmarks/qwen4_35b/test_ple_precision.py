import json
import tempfile
import unittest
from pathlib import Path

from stable.ple_placement import make_fp8_view


class TestPLEPrecision(unittest.TestCase):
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
            make_fp8_view(source, view)
            new = json.loads((view / "config.json").read_text())
            self.assertEqual(
                new["text_config"].pop("ple_embedding_dtype"), "float8_e4m3fn"
            )
            self.assertEqual(new, config)
            self.assertEqual(json.loads((source / "config.json").read_text()), config)
            for name in ("model.safetensors", "tokenizer-compat"):
                self.assertTrue((source / name).samefile(view / name))
