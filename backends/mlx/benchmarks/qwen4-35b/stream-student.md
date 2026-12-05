# Do Qwen4's four pre-mixer streams improve the independent drafter?

Qwen's native MTP sees four parallel target streams before the final mixer. The released AX feature drafter sees the single 2,048-wide final mixer output and the verified token's embedding. We tested whether giving a small AX adapter access to the four earlier streams improves the deployed drafter. On one M2 Ultra, the four-stream student ran at 42.53 tokens/s on code and 38.24 on workflows. The released student reached 42.49 and 38.41.

## Models and training

The frozen starting point is the [v0.3.28 confidence-gated feature student](confidence-student.md). Each trainable residual adds 262,144 weights to its 128 coordinates. The mixed control projects the normalized final mixer state into all 128 coordinates. The four-stream candidate independently normalizes each of four 2,048-wide streams and projects each into 32 distinct coordinates. The third control averages the four raw streams, normalizes once and projects into all 128 coordinates. This last control was evaluated offline. Coordinates still feed the same 2,333-row shortlist, 1.5 margin, copy policy and verifier.

We captured 9,658 rows from the pinned MXFP4 target. For each row the capture matched the earlier step, emitted token, post-mixer hidden vector and token embedding exactly. The four new streams are losslessly stored in BF16. The 192 training requests (96 mixed and 96 code) provide 7,356 within-request transitions. We trained each adapter for 96 AdamW updates with 96 transitions per minibatch, using seeds 7351 and 7352. All arms used the same examples in the same order within each seed. Training uses shortlist cross-entropy on covered tokens and penalizes a top-two logit gap above one on uncovered tokens. A coordinate penalty anchors each update to the parent. Each BF16 adapter is 524,376 bytes.

| Offline verifier rounds | Mixed validation | Code validation | Mixed confirmation | Code test |
| --- | ---: | ---: | ---: | ---: |
| Parent | 302 | 498 | 326 | 491 |
| Final mixer | 302 / 302 | 493 / 490 | 319 / 318 | 478 / 478 |
| Separate streams | 303 / 300 | 491 / 489 | 317 / 316 | 479 / 479 |
| Average of streams | 302 / 301 | 489 / 489 | 317 / 316 | 479 / 476 |

Paired values correspond to the two seeds. The same-size control also recovered code predictions. Each trained model attempted more pairs than the parent on mixed validation, increasing the estimated target time there. An offline reduction in rounds alone cannot tell whether the new features earn their cost.

## Serving on the 34-request panel

| Route | 16 Python tasks, tokens/s | 18 structured workflows, tokens/s |
| --- | ---: | ---: |
| Direct | 43.95 | 39.73 |
| Released AX feature model | 42.49 | 38.41 |
| Final-mixer residual | 42.52 | 38.31 |
| Separate-stream residual | 42.53 | 38.24 |
| Qwen native affine4 MTP | 46.51 | 41.48 |

The four-stream model changed code throughput by +0.09% (-0.35% to +0.58%) relative to the released student and +0.01% (-0.39% to +0.45%) relative to the final-mixer adapter. On workflows the changes were -0.46% (-0.67% to -0.24%) and -0.18% (-0.51% to +0.18%). Intervals use paired prompt resampling conditional on two mirrored launches. Each panel was disjoint from training but had been used in earlier serving studies. CPU compilation, reviewer processes and offline fitting overlapped parts of the measurements.

All five routes reproduced the same 744 code and 894 workflow tokens on both passes. All workflow outputs also matched the previously graded direct results, where 5 of 18 passed strict JSON checks. The first seed was chosen before training for serving. Measurements cover single-request greedy decoding on M2 Ultra only.

## Reproduction

Start from the [confidence research engine](confidence-student.md) and extract both release assets. Use the original [mixed target captures](feature-basis.md), the [v0.3.26 code study](code-student.md), and the [v0.3.27 folded model](folded-student.md). The training archive stores the extra pre-mixer values in little-endian BF16 during replay. Optionally recapture them using the same patched engine. The training command recreated all six adapters and the full offline report byte for byte on the test host.

```sh
git -C "$ENGINE" apply "$BENCH/stream-student.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_expert_precision)
python "$BENCH/stream_capture.py" --engine "$ENGINE_BIN" --target "$TARGET" --original "$ROWS" --extra "$EXTRA" --study study --output recaptured
python "$BENCH/stream_student.py" --original "$ROWS" --extra "$EXTRA" --study study --streams features --bundle folded/bundle --output trained
python "$BENCH/stream_live.py" --engine "$ENGINE_BIN" --target "$TARGET" --bundle folded/bundle --adapters trained --four "$FOUR" --plan streams/live/plan.json --output measured
```

[Checkpoints, captured features and measurements](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.31)
