# Training the independent Qwen4 readout against wrong tokens

On 32 new short chat requests on M2 Ultra, the tail-corrected readout reached **47.14 tokens/s**, compared with 46.65 for the parent Fisher model, 47.20 for direct decoding and 47.73 for Qwen's native affine4 MTP. The paired change was +1.05% (paired 95% interval +0.50% to +1.60%) against the parent and -0.13% (paired 95% interval -0.65% to +0.37%) against direct. The independent readout remains opt-in.

## End-to-end serving

The first mirrored comparison used the earlier training seed for both learned controls. Hard negatives changed throughput by +1.06% (paired 95% interval +0.40% to +1.78%) relative to the parent and +0.48% (paired 95% interval -0.01% to +1.02%) relative to uniform negatives. The three heads used validation margins 16 (parent), 48 (uniform) and 48 (hard).

| First comparison | Tokens/s | Exact direct requests, pass 1 / pass 2 |
| --- | ---: | ---: |
| Direct | 47.27 | 32 / 32 |
| Parent Fisher | 46.63 | 32 / 32 |
| Uniform negatives | 46.90 | 32 / 32 |
| Hard negatives | 47.13 | 32 / 32 |

A second mirrored comparison used the same prompts and included the selected tail model with the production alternatives. Relative to public DFlash2 the tail model changed throughput by +19.12% (paired 95% interval +17.77% to +20.37%). Relative to compatible Tendem the change was +14.24% (paired 95% interval +13.16% to +15.20%).

| Second comparison | Tokens/s | Exact direct requests, pass 1 / pass 2 |
| --- | ---: | ---: |
| Direct | 47.20 | 32 / 32 |
| Parent Fisher | 46.65 | 32 / 32 |
| Tail-corrected | 47.14 | 32 / 32 |
| Native Qwen affine4 MTP | 47.73 | 32 / 32 |
| Public DFlash2 | 39.57 | 32 / 32 |
| Compatible Tendem | 41.26 | 32 / 32 |

Measurements include prefill and decode on one M2 Ultra with one active request and greedy decoding. Each route received its own warm-up. Reversing both route and request order produced two launches per route. All 32 direct answers reached the cap of 48 tokens. The two crossovers have separate baselines.

## Prediction and correctness

The independent singleton MLX audit scored 1,504 non-EOS successors on the direct trajectories. The table uses seed 7351 for all training objectives. Top-1 and top-16 count every successor. Accepted and proposed count only rounds visited by each deployed policy, including suffix copies. Against the parent, the tail model's top-1 fraction changed by +4.65 percentage points (paired request-bootstrap 95% interval +3.12 to +6.18).

| Model | Top 1 | Top 16 | Accepted / proposed |
| --- | ---: | ---: | ---: |
| Parent Fisher | 336 | 588 | 120 / 209 |
| Uniform | 392 | 683 | 119 / 180 |
| Hard | 359 | 513 | 100 / 132 |
| Tail-corrected | 406 | 688 | 134 / 189 |
| Full softmax | 407 | 686 | 132 / 190 |

The audit reproduced all 320 per-request counter sets recorded for the timed learned models, including rounds, suffix copies, proposals and acceptances. The buffered CLI matched the target and research counters on a request with both a hit and a rejection. Additional checks exercised output limits of one and two and direct fallback. On 16 previously used Python tasks and 18 workflow requests, the tail model returned exactly the archived direct output, preserving its 6/16 Python and 5/18 strict workflow results. 9 Python requests and 13 workflow requests stopped before the cap. [Task grading](discriminant-copy-results.md#task-outputs)

Repeating the original multithreaded fit reproduced the validation JSON, but six sampled-negative checkpoints had small weight differences. Repeated token-row indices accumulated gradients in different orders. The trainer now enables deterministic PyTorch algorithms. Two independent runs reproduced all eight checkpoints and their validation JSON byte for byte on this host. On the 1,504 fresh chat positions, the resulting seed-7351 tail model differed from the timed checkpoint on 0 proposal decisions. The archive's `corrected/` and `tail-student/` directories contain the weights used for the published timings. The file `reproduction.json` records both sets of hashes.

On the separate 64-chat capture from v0.3.33, the PyTorch CPU port differed from MLX on 0 of 3,008 proposal decisions at batch 1 and 0 at batch 32. The new checkpoint's CUDA serving speed and M5 performance still require native measurements.

## Training and selection

The independent student reads the target's final hidden state and verified token embedding. The encoder, 128-coordinate representation, 4,096-token vocabulary and suffix-copy mask 224 came from the standalone Fisher model. Training updates the token rows and their biases. Neither training nor serving loads DFlash2 weights for this student.

Both data sources supplied 64 examples per optimizer step, drawn from 48,126 chat and 7,356 earlier mixed and Python transitions. Every fit used 256 updates. We compared four objectives with identical minibatches within each of two seeds.

| Objective | Wrong tokens included with the verified successor |
| --- | --- |
| Uniform | 16 distinct randomly drawn rows |
| Hard | The 16 wrong rows with the largest frozen-parent scores |
| Tail-corrected | Eight highest-scoring wrong rows plus eight distinct random rows from the remainder. The random rows represent the remaining tail mass in the softmax denominator. |
| Full | Every other row in the vocabulary |

The tail sample estimates the sum of exponentials outside the exact set. Taking its logarithm gives an approximate training loss. All four fits use the same loss on successors outside the vocabulary. It penalizes a positive corrected gap between the parent's first and second rows. At export, the training residual is folded into the deployed BF16 rows. The FP32 bias uses the *rounded* change in each row so its affine score at the training mean is preserved. At inference the same two matrix products and one bias produce scores for all 4,096 tokens.

Hard-only training reduced estimated cost but hurt broad candidate recall on chat. On 1,504 non-EOS chat validation transitions the parent placed 665 correct successors in its first 16. Hard-only placed 541 and 534 there for seeds 7351 and 7352. Tail-corrected training placed 727 and 723 there. It also increased first choices from 382 to 423 and 412. The preliminary margin sweep ended at 32, the selected boundary for every fitted variant. Extending the same validation grid for all models selected margin 64 for both tail-corrected models and lowered estimated cost relative to the parent by 1.51% and 1.40%. These calibration data include 32 chat, 12 mixed and 16 code requests. [Protocol and timing arms](contrastive-protocol.md)

## Reproduce

The release archive includes the deployment bundle, eight experimental checkpoints, training and calibration results, the fresh request plan and its captured direct target features. The fit uses the v0.3.32 training inputs and v0.3.33 standalone Fisher checkpoint. The v0.3.35 research executable advances the target directly on abstention. [Training inputs](discriminant-student.md#run-or-reproduce) · [Benchmark build](trained-abstention.md#use-and-reproduce)

To run the trained student from the archive, use the buffered endpoint from v0.3.35 onward. The deployment manifest selects the fitted rows, margin and copy policy.

```sh
B=backends/mlx/benchmarks/qwen4-35b
BUNDLE=contrastive/tail-student
MANIFEST=$(python "$B/trained_feature_manifest.py" --bundle "$BUNDLE" --margin 64 --copy-mask 224)
"$BIN" "$TARGET" --try-trained-feature "$MANIFEST" < request.json
```

To repeat training, the mirrored comparisons and the independent singleton audit, use new destinations for the generated weights and measurements. RUNTIME is the v0.3.35 research executable, PANEL the comparator executable and TARGET the pinned MXFP4 pack.

```sh
BASE=discriminant/fisher-bundle
FISHER=discriminant/models/fisher.safetensors
python "$B/hard_negative_readout.py" --plan chat-scale/plan.json --rows chat-scale/rows \
  --original "$ROWS" --extra "$EXTRA" --study study --fisher "$FISHER" --wide "$BASE/ids.json" --output fitted
python "$B/contrastive_confirmation.py" calibrate --plan chat-scale/plan.json --rows chat-scale/rows \
  --original "$ROWS" --extra "$EXTRA" --study study --fisher "$FISHER" --wide "$BASE/ids.json" \
  --fitted fitted --output calibration.json
python "$B/contrastive_confirmation.py" serve --engine "$RUNTIME" --target "$TARGET" \
  --base "$BASE" --fitted fitted --calibration calibration.json --plan contrastive/fresh.json \
  --capture contrastive/capture --output primary-measured
python "$B/contrastive_transfer.py" serve --engine "$RUNTIME" --comparator "$PANEL" --target "$TARGET" \
  --public "$PUBLIC" --tendem "$TENDEM" --four "$FOUR" --folded folded/bundle --base "$BASE" \
  --fitted fitted --calibration calibration.json --plan contrastive/fresh.json \
  --capture contrastive/capture --output product-measured
python "$B/contrastive_audit.py" --plan contrastive/fresh.json --capture contrastive/capture \
  --fisher "$FISHER" --fitted fitted --wide "$BASE/ids.json" --calibration calibration.json \
  --primary primary-measured --product product-measured --output audit.json
```

[Download the study and trained weights](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.37)
