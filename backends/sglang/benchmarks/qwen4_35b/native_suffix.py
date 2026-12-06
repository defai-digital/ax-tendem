"""Single-child proposal overlay for the pinned Qwen4 SGLang NGRAM worker."""

import hashlib
import json
from pathlib import Path

TABLE_SHA256 = "14005ba85f68edb0f8ed0e7756b2380214196297a99ec2e3e68de6a8b45d9332"
INDEX_SHA256 = "63968d98280650ad301730b766d7b188eb6ae55100a58df08ddffc1187c9996e"
TOKENIZER_SHA256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
WIDTH = 5


def checked_bytes(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected Qwen4 file digest: {path}")
    return data


class NativeSuffix:
    def __init__(self, entries):
        self.entries = entries

    @classmethod
    def load(cls, path, args, stride, depth):
        if stride != 2 or depth < WIDTH:
            raise ValueError(
                "native suffix requires two verification rows and depth >= 5"
            )
        target = Path(args.model_path)
        tokenizer = (
            target / "tokenizer-compat"
            if args.skip_tokenizer_init
            else Path(args.tokenizer_path or target)
        )
        checked_bytes(target / "model.safetensors.index.json", INDEX_SHA256)
        checked_bytes(tokenizer / "tokenizer.json", TOKENIZER_SHA256)
        table = json.loads(checked_bytes(path, TABLE_SHA256))
        return cls({tuple(key): token for key, token in table["entries"]})

    def apply(self, histories, drafts):
        if drafts.shape != (2 * len(histories),):
            raise ValueError("expected one root and child per request")
        for row, history in enumerate(histories):
            if not history or history[-1] != drafts[2 * row]:
                raise ValueError("corpus root differs from verified request tail")
        for row, history in enumerate(histories):
            for width in range(min(WIDTH, len(history)), 0, -1):
                token = self.entries.get(tuple(history[-width:]))
                if token is not None:
                    drafts[2 * row + 1] = token
                    break
