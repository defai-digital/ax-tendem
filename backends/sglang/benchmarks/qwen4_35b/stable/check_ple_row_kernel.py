"""Check the patched pinned PLE gather on CUDA, including graph replay and shard boundaries."""

import json

import torch
from sglang.srt.models.qwen4_exp import _gather_ple_embedding_from_pinned_kernel


def main():
    torch.manual_seed(42)
    source = torch.randn(257, 128).bfloat16()
    source[0] = 0
    source[1, 2:5] = torch.tensor([17.125, -12.5, 0.03125])
    fp = source.float()
    scales = (fp.abs().amax(1, keepdim=True) / 127).bfloat16()
    divisor = torch.where(scales > 0, scales.float(), 1.0)
    codes = (fp / divisor).round().clamp(-127, 127).to(torch.int8).pin_memory()
    scales = scales.pin_memory()
    expected = (codes.float() * scales.float()).bfloat16()
    offset = 1 << 32
    inputs = torch.tensor([-1, 0, 1, 256, 257, 42, 17, 1], device="cuda") + offset
    out = torch.empty((len(inputs), 128), device="cuda", dtype=torch.bfloat16)

    def gather():
        _gather_ple_embedding_from_pinned_kernel[(len(inputs),)](
            codes.data_ptr(),
            inputs,
            out,
            embedding_dim=128,
            tp_vocab_start=offset,
            tp_vocab_end=offset + 257,
            is_fp8=False,
            row_scale_address=scales.data_ptr(),
            row_int8=True,
            BLOCK_D=128,
        )

    def check():
        ids = inputs.cpu() - offset
        rows = expected[ids.clamp(0, 256)].clone()
        rows[(ids < 0) | (ids >= 257)] = 0
        if not torch.equal(out.cpu(), rows):
            raise ValueError("pinned row INT8 CUDA gather differs from BF16 reference")

    gather()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gather()
    inputs.copy_(inputs.flip(0))
    graph.replay()
    check()
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "rows_per_pass": len(inputs),
                "channels": 128,
                "exact_eager": True,
                "exact_graph_replay": True,
            }
        )
    )


if __name__ == "__main__":
    main()
