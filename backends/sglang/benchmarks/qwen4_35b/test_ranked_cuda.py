import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
    from ranked_cuda import rerank_union
except ModuleNotFoundError as error:
    if error.name not in {"torch", "safetensors"}:
        raise
    missing = error.name
else:
    missing = None


@unittest.skipIf(missing, f"missing optional CUDA benchmark dependency: {missing}")
class TestUnion(unittest.TestCase):
    @unittest.skipUnless(missing is None and torch.cuda.is_available(), "requires CUDA")
    def test_gathered_projection_strides_tail_and_tied_rows(self):
        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("requires SM120")
        from gathered_projection import project

        rng = torch.Generator(device="cuda").manual_seed(17)
        # Small integers keep the dot products exactly representable independent
        # of reduction order. A partial output tile must not write past the pool.
        opts = {"device": "cuda", "dtype": torch.bfloat16, "generator": rng}
        w = torch.randint(-4, 5, (129, 4096), **opts)[:, ::2]
        w[1].copy_(w[0])
        pool = torch.arange(65, device="cuda")
        for rows in (3, 7):
            h = torch.randint(-4, 5, (rows, 4096), **opts)[:, ::2]
            wanted = torch.nn.functional.linear(h, w.index_select(0, pool)).float()
            self.assertTrue(torch.equal(project(h, w, pool), wanted))

    def test_duplicate_nominees_and_cross_slot_recovery(self):
        weight = torch.tensor([[4, 0], [9, 1], [3, 8], [20, 20]], dtype=torch.bfloat16)
        hidden = torch.eye(2, dtype=weight.dtype)
        # The second position supplies ID 1 for the first, which nominates it zero times.
        # ID 3 is deliberately outside the pool despite having the highest model scores.
        nominees = torch.tensor([[0, 2], [2, 1]])
        ids, vals = rerank_union(hidden, weight, nominees, 3)
        self.assertEqual(ids.tolist(), [[1, 0, 2], [2, 1, 0]])
        self.assertEqual(vals.tolist(), [[9, 4, 3], [8, 1, 0]])


@unittest.skipUnless(
    not missing
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (12, 0),
    "requires the SM120 CUDA serving environment",
)
class TestFP8Initialization(unittest.TestCase):
    def test_short_width_excludes_padded_nominees(self):
        import fp8_ranked

        with torch.no_grad():
            table = torch.randn((2048, 256), dtype=torch.bfloat16, device="cuda")
            ranked = SimpleNamespace(coarse=table, basis=table, weight=table)
            head = fp8_ranked.FP8Ranked(ranked, 256, nominees=512)
            for slots in (3, 7):
                hidden = torch.randn((slots, 2048), dtype=torch.bfloat16, device="cuda")
                with (
                    patch.object(
                        fp8_ranked, "radix_topk", wraps=fp8_ranked.radix_topk
                    ) as topk,
                    patch.object(
                        fp8_ranked, "rerank_union", side_effect=lambda h, w, ids, k: ids
                    ),
                ):
                    ids = head(hidden)
                scores, k = topk.call_args.args
                self.assertEqual(scores.shape, (slots, len(table)))
                self.assertEqual(ids.shape, (slots, k))
                # Nominee order and IDs tied at the boundary can vary across kernels.
                selected = scores.gather(1, ids.long()).sort(descending=True).values
                self.assertTrue(torch.equal(selected, scores.topk(k).values))
                sorted_ids = ids.sort().values
                self.assertFalse((sorted_ids[:, 1:] == sorted_ids[:, :-1]).any().item())

    def test_packed_table_matches_full_conversion_with_bounded_workspace(self):
        from fp8_ranked import FP8Ranked

        for rank, zero in ((512, False), (256, False), (512, True)):
            with self.subTest(rank=rank, zero=zero), torch.no_grad():
                # 8,193 rows exercise the last, single-row chunk. For the 256-wide
                # view, a larger value outside the selected columns must be ignored.
                table = torch.zeros((8193, 512), dtype=torch.bfloat16, device="cuda")
                if not zero:
                    table[:-1].uniform_(-1, 1)
                    table[-1, -1] = -16
                    if rank == 256:
                        table[0, 0] = 32
                ranked = SimpleNamespace(
                    coarse=table, basis=table[:2048], weight=table.new_empty(0)
                )
                torch.cuda.synchronize()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                packed = FP8Ranked(ranked, rank)
                torch.cuda.synchronize()
                extra = torch.cuda.max_memory_allocated() - base
                # Allow the destination, basis copy, one 8 MiB chunk and allocator rounding.
                self.assertLess(extra, 16 * 2**20)
                raw = table[:, -rank:].float()
                scale = raw.abs().max().clamp_min(1e-8) / 448
                ref = (raw / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
                self.assertTrue(torch.equal(scale, packed.scale_w))
                self.assertEqual(packed.table.stride(), (1, rank))
                self.assertTrue(
                    torch.equal(ref.view(torch.uint8), packed.table.T.view(torch.uint8))
                )
                del packed


if __name__ == "__main__":
    unittest.main()
