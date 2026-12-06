# Qwen4 contrastive drafter on Python and workflow requests

The v0.3.37 independent readout reached 45.03 tokens/s on 16 Python tasks and 39.55 on 18 structured workflow requests on one M2 Ultra. Direct decoding reached 43.89 and 39.80 respectively. [Trained weights and chat results](contrastive-results.md)

| Route | Python tokens/s | Workflow tokens/s |
| --- | ---: | ---: |
| Direct | 43.89 | 39.80 |
| Parent Fisher | 44.48 | 39.21 |
| Tail-corrected | 45.03 | 39.55 |
| Native Qwen affine4 MTP | 46.48 | 41.59 |

| Tail-corrected versus | Python change (paired 95% interval) | Workflow change (paired 95% interval) |
| --- | ---: | ---: |
| Direct | +2.58% (+1.70% to +3.56%) | -0.62% (-1.10% to -0.13%) |
| Parent Fisher | +1.23% (+0.35% to +2.06%) | +0.88% (+0.30% to +1.42%) |
| Native MTP | -3.12% (-4.40% to -1.68%) | -4.90% (-5.92% to -3.76%) |

Each route warmed up and ran the same 34 previously used transfer requests twice, reversing route and request order. Throughput includes prefill and decode and excludes model startup. All four routes matched the archived direct token stream on every request in both launches. 9 of the 16 Python requests and 13 of the 18 workflow requests stopped before their caps. The common outputs retain the archived task scores of 6/16 for Python and 5/18 for strict workflow JSON. [Task grading](discriminant-copy-results.md#task-outputs)

On Python the parent accepted 176 of 255 proposed tokens per pass, and the tail head accepted 174 of 224. On workflows the counts were 91/172 and 101/164. The margins were frozen from the earlier validation study. The small panels and one host limit inference about other workloads and hardware.

A separate CPU replay held the MLX target states fixed and substituted verified-token embeddings from the CUDA checkpoint. This changed 4/3,008 tail decisions on the 64-chat panel and 2/1,504 on the 32-chat panel. Live CUDA serving requires target states from the running CUDA model. [Embedding comparison and reproduction](../../../sglang/benchmarks/qwen4_35b/feature-readout.md#contrastive-head)

The paired intervals use 10,000 resamples of whole requests within each workload stratum, keeping both passes and both routes together. Tail throughput exceeded direct on Python in both pass orders and trailed direct on workflows in both. The native Qwen MTP took 383 rounds per pass on Python and 470 on workflows. The tail head took 563 and 788 respectively. Its aggregate draft time per pass was shorter (0.20 s and 0.27 s versus 0.78 s and 0.95 s), but its aggregate verification time was longer (12.35 s and 15.54 s versus 11.22 s and 13.70 s). These counters identify a concrete target for the next model, increasing accepted tokens per round on workflows.

## Reproduce

Use the v0.3.35 research executable, v0.3.33 Fisher bundle, v0.3.34 task references and the v0.3.37 released tail bundle. The executable validates the direct stream for every request before writing the summary.

```sh
B=backends/mlx/benchmarks/qwen4-35b
python "$B/contrastive_transfer.py" tasks --engine "$RUNTIME" --target "$TARGET" \
  --reference copy-admission/serving --base discriminant/fisher-bundle \
  --student contrastive/tail-student --four "$FOUR" --output measured
```

[Raw task timings](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.38)
