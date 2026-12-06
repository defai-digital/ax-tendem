import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from native_suffix import NativeSuffix
from native_suffix_server import launch_args
from native_suffix_smoke import capture


class SuffixTests(unittest.TestCase):
    def test_batch_root_zero_and_priority(self):
        inp = np.array([3, 9, 0, 81, 3, 9, 4, 0])
        model = NativeSuffix({(3,): 15, (2, 3): 0, (5, 0): 17})
        model.apply([[1, 2, 3], [5, 0], [3], [4]], inp)
        self.assertEqual(inp.tolist(), [3, 0, 0, 17, 3, 15, 4, 0])

    def test_invalid_batch_fails_before_any_child_is_replaced(self):
        model = NativeSuffix({(3,): 0})
        for tail in ([], [7]):
            buf = np.array([3, 9, 6, 1])
            with self.assertRaisesRegex(ValueError, "root"):
                model.apply([[3], tail], buf)
            self.assertEqual(buf.tolist(), [3, 9, 6, 1])
        with self.assertRaisesRegex(ValueError, "child"):
            model.apply([[3]], np.array([[3, 0]]))

    def test_startup_rejects_incompatible_namespace_and_width(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(model_path=root, skip_tokenizer_init=True)
            (root / "model.safetensors.index.json").write_text("{}")
            for stride, depth in ((1, 8), (3, 8), (2, 4)):
                with self.assertRaisesRegex(ValueError, "two verification rows"):
                    NativeSuffix.load(root / "model", args, stride, depth)
            with self.assertRaisesRegex(ValueError, "index.json"):
                NativeSuffix.load(root / "model", args, 2, 8)

    def test_tokenizer_override_and_substituted_table(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target"
            target.mkdir()
            (target / "model.safetensors.index.json").write_bytes(b"index")
            tok = root / "tok"
            tok.mkdir()
            (tok / "tokenizer.json").write_bytes(b"valid")
            model = root / "model"
            model.write_text('{"entries": [[[3], 0]]}')
            args = SimpleNamespace(
                model_path=target, tokenizer_path=tok, skip_tokenizer_init=False
            )
            with (
                patch(
                    "native_suffix.INDEX_SHA256", hashlib.sha256(b"index").hexdigest()
                ),
                patch(
                    "native_suffix.TOKENIZER_SHA256",
                    hashlib.sha256(b"valid").hexdigest(),
                ),
                patch(
                    "native_suffix.TABLE_SHA256",
                    hashlib.sha256(model.read_bytes()).hexdigest(),
                ),
            ):
                self.assertEqual(
                    NativeSuffix.load(model, args, 2, 8).entries, {(3,): 0}
                )
                model.write_text("{}")
                with self.assertRaisesRegex(ValueError, "/model$"):
                    NativeSuffix.load(model, args, 2, 8)
                (tok / "tokenizer.json").write_bytes(b"wrong")
                with self.assertRaisesRegex(ValueError, "tokenizer.json"):
                    NativeSuffix.load(model, args, 2, 8)

    def test_smoke_checks_length_per_request(self):
        def generate(base, case, cap):
            return dict(
                id=case,
                token_ids=[case] * cap,
                meta={"finish_reason": {"type": "length"}},
            )

        with patch("native_suffix_smoke.panel.generate", generate):
            rows = capture("fake", [1, 2])
            self.assertEqual(
                [(r["id"], r["cap"]) for r in rows],
                [(i, c) for c in (1, 2, 3, 32) for i in (1, 2)],
            )
        with patch(
            "native_suffix_smoke.panel.generate", return_value=generate("fake", 1, 1)
        ):
            with self.assertRaisesRegex(ValueError, "requested cap"):
                capture("fake", [1, 2])

    def test_control_process_cannot_inherit_enabled_environment(self):
        with patch.dict(os.environ, {"AX_TENDEM_NGRAM_SUFFIX": "wrong"}):
            for mode in ("direct", "stock"):
                cmd, env = launch_args(Path("."), None, 30135, 2, mode)
                self.assertNotIn("AX_TENDEM_NGRAM_SUFFIX", env)
                self.assertEqual("NGRAM" in cmd, mode == "stock")
            with self.assertRaisesRegex(ValueError, "table"):
                launch_args(Path("."), None, 30135, 1, "native")


if __name__ == "__main__":
    unittest.main()
