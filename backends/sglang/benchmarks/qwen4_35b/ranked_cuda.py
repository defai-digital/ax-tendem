"""Learned full-vocabulary nomination and shared-pool BF16 reranking for a single request."""

import hashlib
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

BASIS = "f26c6f78c9298e53752416150c42412063186335bcb4b2b21bbe15f79f5c8760"


# Read once when the server imports the draft readout, before graph capture.
_USE_GATHERED_PROJECTION = os.environ.get("AX_TENDEM_CUDA_GATHERED_PROJECTION") == "1"


def rerank_union(hidden, weight, nominees, k):
    """Return each slot's top k distinct IDs from the shared nomination pool."""
    pool = nominees.flatten().sort().values
    duplicate = F.pad(pool[1:] == pool[:-1], (1, 0), value=False)
    if _USE_GATHERED_PROJECTION:
        from gathered_projection import project

        exact = project(hidden, weight, pool)
    else:
        exact = F.linear(hidden, weight.index_select(0, pool)).float()
    exact.masked_fill_(duplicate.unsqueeze(0), -torch.inf)
    scores, local = exact.topk(k)
    return pool[local], scores


class RankedReadout:
    def __init__(self, weight, basis):
        if (
            weight.shape != (248320, 2048)
            or basis.shape != (2048, 512)
            or weight.dtype != torch.bfloat16
            or weight.dtype != basis.dtype
        ):
            raise ValueError("expected Qwen4-35B BF16 target head and learned basis")
        if _USE_GATHERED_PROJECTION and (
            not weight.is_cuda
            or torch.cuda.get_device_capability(weight.device) != (12, 0)
        ):
            raise ValueError("the gathered projection requires an SM120 CUDA device")
        # The coarse table (about 245 MiB) is built on the first draft call, after SGLang
        # has reserved --mem-fraction-static for weights and KV cache, so it comes out
        # of the remaining headroom. Fail clearly rather than inside CUDA graph warmup.
        need = (
            (weight.shape[0] + weight.shape[1]) * basis.shape[1] * weight.element_size()
        )
        if weight.is_cuda and torch.cuda.mem_get_info(weight.device)[0] < 2 * need:
            raise MemoryError(
                f"ranked readout needs {need / 2**20:.0f} MiB outside SGLang's static "
                "pool; lower --mem-fraction-static"
            )
        self.basis = basis.to(device=weight.device).contiguous()
        self.coarse = (weight @ self.basis).contiguous()
        self.weight = weight
        if _USE_GATHERED_PROJECTION:
            print("TENDEM_GATHERED_PROJECTION_ACTIVE", flush=True)

    @classmethod
    def from_checkpoint(cls, head, path):
        path = Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != BASIS:
            raise ValueError("unexpected Tendem v0.2.15 basis")
        if (
            head.tp_size != 1
            or head.org_vocab_size != 248320
            or not head.weight.is_cuda
        ):
            raise ValueError(
                "expected a single CUDA shard with the full Qwen4 vocabulary"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("initialize the ranked readout during CUDA graph warmup")
        ranked = cls(head.weight, load_file(str(path))["tendem.readout_basis"])
        mode = os.environ.get("AX_TENDEM_CUDA_NOMINATION", "bf16")
        if mode == "fp8":
            from fp8_ranked import FP8Ranked

            rank = int(os.environ.get("AX_TENDEM_CUDA_FP8_RANK", "512"))
            count = int(os.environ.get("AX_TENDEM_CUDA_FP8_NOMINEES", "1024"))
            readout = FP8Ranked(ranked, rank, nominees=count)
            print(
                f"TENDEM_FP8_RANKED_HEAD_ACTIVE rank={readout.basis.shape[1]} "
                f"nominees={readout.nominees}",
                flush=True,
            )
            return readout
        if mode != "bf16":
            raise ValueError("AX_TENDEM_CUDA_NOMINATION must be bf16 or fp8")
        return ranked

    def __call__(self, hidden, k=16):
        if hidden.shape not in ((3, 2048), (7, 2048)) or k != 16:
            raise ValueError("expected three or seven positions and top-16")
        approx = F.linear(hidden @ self.basis, self.coarse)
        nominees = approx.topk(1024, sorted=False).indices
        return rerank_union(hidden, self.weight, nominees, k)
