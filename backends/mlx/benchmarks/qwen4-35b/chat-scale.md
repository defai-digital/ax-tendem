# Training the independent Qwen4 drafter on more short English conversations

The comparison asks whether the same training budget goes further on 1,024 distinct chat requests than on 128. A second comparison measures how many useful predictions are lost at the 2,333-token shortlist. The model starts from the independent AX feature student. Qwen supplies the target states, verified-token embeddings and greedy next-token labels.

## M2 Ultra serving results

The fixed-vocabulary 1,024-request student changed throughput by +0.03% (paired 95% interval -0.32% to +0.39%) on the 32 chat questions and -0.52% (paired 95% interval -0.79% to -0.26%) on the 16 Python transfer requests, relative to 128 requests. Both use margin 1.5. Only the first training seed was timed. Each route ran the same prompts twice in mirrored order, with a separate warm-up. Throughput divides total emitted tokens by total timed request duration.

| Route | Chat tokens/s | Python tokens/s | Peak process footprint, GiB¹ |
| --- | ---: | ---: | ---: |
| Direct | 47.43 | 43.84 | 21.77–21.77 |
| Public DFlash2 | 39.45 | 40.05 | 22.89–22.90 |
| Compatible Tendem | 41.42 | 40.84 | 23.28–23.29 |
| Qwen native affine4 MTP | 47.83 | 46.43 | 22.96–22.96 |
| Released AX student | 44.81 | 42.61 | 21.79–21.79 |
| Previous data only | 44.32 | 42.81 | 21.79–21.79 |
| 128 chat requests | 44.73 | 42.72 | 21.79–21.79 |
| 1,024 chat requests | 44.75 | 42.50 | 21.79–21.79 |
| Wider shortlist, calibrated | 44.77 | 42.41 | 21.79–21.79 |
| Wider shortlist, margin 1.5 | 44.69 | 42.54 | 21.79–21.79 |

¹ The process footprint includes the target, model and runtime. The range covers the two launches. The full report includes per-pass throughput, p50/p95 request latency and token counts.

At its validation-selected margin of 2, the wider model changed chat speed by +0.06% (paired 95% interval -0.20% to +0.33%) relative to the narrow 1,024-request model. With both models held at 1.5, the change was -0.13% (paired 95% interval -0.41% to +0.16%).

All ten routes reproduced every direct token on all 48 requests in both passes. At the fixed margin, the 128-request model made 392 proposals on chat and the 1,024-request model made 380. Both earned 140 accepted tokens. Offline CPU replay matched the MLX rounds, proposals and accepted counts on all 384 chat request-runs for the tested AX models.

On this host the calibrated wider AX model beat public DFlash2 on chat by 13.49%, but direct decoding was 47.43 tokens/s and native MTP reached 47.83. The independent model stays opt-in. These measurements cover short, greedy, single-request inference on one host.

## What changed in the predictor

The two training pools contain 6,016 and 48,126 usable within-request transitions. In seed 7351 the primary half of 192 minibatches touched 5,246 distinct transitions in 128 small-pool requests, and 10,872 in 1024 large-pool requests. The additional shortlist rows bring its size to 4,096.

The table uses all nonterminal, non-copy anchors with remaining proposal budget in the 32 chat test requests. The last two columns are replayed verifier rounds for seeds 7351 and 7352 at the same 1.5 margin. Coverage is the number of correct successors available to the head. Top-1 counts include predictions below the deployment margin.

| Recipe | Eligible anchors | Covered | Top-1, first seed | Correct at margin 1.5, first seed | Rounds 7351 | Rounds 7352 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| parent | 1104 | 625 | 130 | 33 | 1386 | 1386 |
| old-only | 1104 | 625 | 143 | 45 | 1377 | 1375 |
| chat128 | 1104 | 625 | 170 | 58 | 1364 | 1367 |
| chat1024 | 1104 | 625 | 169 | 59 | 1364 | 1365 |
| chat1024-wide | 1104 | 884 | 168 | 63 | 1361 | 1360 |

Of 259 eligible answers covered exclusively by the extra rows, the wider model ranked 0 first and admitted 0 at margin 1.5. `chat1024-7351` used 1364 replayed rounds. `chat1024-7351-wide-readout` used 1364 replayed rounds. `chat1024-wide-7351-short-readout` used 1361 replayed rounds. `chat1024-wide-7351` used 1361 replayed rounds. Among the 259 added-row test positions, 49 had labels never drawn in training and 63 had labels drawn at least five times. Counts include both the chat and previous-data halves of the first seed’s minibatches.

[Raw trajectories, student checkpoints, replay and measurements](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.32)

## Controlled comparisons

The public UltraChat source revision is `8049631c405ae6576f93f445c6b8166f76f5505a`. The study selected short, first-turn English questions on everyday topics. It sorted candidates by a salted hash of the source request ID before choosing 32 validation and 1,024 training requests from the official training split. Another 32 came from the official test split. Selection excluded duplicate IDs, identical tokenized prompts and shared eight-word spans with previous panels. The 128-request arm uses the first 128 training requests in that frozen ordering. All new requests allow up to 48 output tokens. The trajectory archive contains the original IDs, texts and exact tokenized inputs. [Source dataset](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a)

Each fitted encoder receives 192 AdamW updates with 128 sampled transitions per update. Half of each minibatch comes from the original mixed and code data. The other half comes from the same original data, 128 chat requests, or all 1,024 chat requests. Seeds 7351 and 7352 run every recipe. The report counts how many distinct requests and transitions the chat half actually visits. Increasing the pool also reduces repetition at this fixed budget. The comparison covers one nested subset.

The wider head preserves all 2,333 released rows and expands the shortlist to 4,096. Extra rows are ranked by the number of distinct training requests in which a token is a nonterminal successor. The initial emitted token has no preceding generated anchor and contributes no vote at that position. Training penalizes excess confidence when the successor lies outside the shortlist. Each model reports the number of reachable labels, the number ranked first and the number admitted at a common 1.5 margin. An oracle gives a ceiling for this shortlist and fixed copy policy. Offline swaps between the two heads and the two 1,024-request encoders isolate the effects of changing the deployed vocabulary and changing the fitted coordinates.

Deployment margin selection uses only chat, code and mixed validation panels. It minimizes the mean of their estimated time relative to the released student at margin 1.5, using previously measured pair-verification costs and 0.4 ms per feature calculation. Real serving measures the two data sizes at the same margin. If calibration selects another margin for the wider model, serving measures both margins. The candidate margin grid, seeds and choice of seed for timing were fixed before checking held-out performance. Peak RSS and process footprint come from macOS for every child launch. The output includes request-level differences between the CPU replay schedule and the actual MLX verifier counters.

## Use a trained checkpoint with the inference CLI

Build the buffered binary with this release's preparation script and extract the student archive. The trained route reads an explicit deployment manifest. Its filename pins the margin, model weights, token map and configurations. The loader takes a private snapshot of those files, checks their digests and opens the verified copy for the lifetime of the request. A failed load uses the existing public or direct fallback and the JSON response reports the route that completed the request. The same export command works with another locally fitted checkpoint in this feature-student format. [Build the CLI](prefix-copy-cli.md#build-and-run)

```sh
MANIFEST=$(python "$BENCH/trained_feature_manifest.py" \
  --bundle chat-scale/trained/models/chat1024-7351 --margin 1.5)
"$BIN" "$TARGET" --try-trained-feature "$MANIFEST" < request.json
```

## Reproduce

Use the direct-feature capture executable from the original feature study, the v0.3.28 gated serving executable and the public/compatible comparator. The old mixed and extra captures, MBPP study, folded model and full precomputed readout are the same inputs used in earlier releases. The CPU trainer checks the parent, full readout and tokenized plan hashes before fitting. The optional capture command resumes from verified whole chunks. [Mixed features](feature-basis.md) · [MBPP study](code-student.md) · [Folded weights and full readout export](folded-student.md) · [Gated serving engine](confidence-student.md) · [Python transfer panel](cascade-student.md)

```sh
python "$BENCH/chat_scale_capture.py" --engine "$CAPTURE_BIN" --target "$TARGET" \
  --plan chat-scale/plan.json --output captured
python "$BENCH/chat_scale_student.py" --original "$ROWS" --extra "$EXTRA" --study study \
  --bundle folded/bundle --full readouts/full --plan chat-scale/plan.json \
  --rows chat-scale/rows --output trained
python "$BENCH/chat_scale_exposure.py" --original "$ROWS" --extra "$EXTRA" --study study \
  --plan chat-scale/plan.json --rows chat-scale/rows --trained trained --output label-exposure.json
python "$BENCH/chat_scale_live.py" --engine "$GATED_BIN" --comparator "$PANEL_BIN" \
  --target "$TARGET" --public "$PUBLIC" --tendem "$TENDEM" --four "$FOUR" \
  --bundle folded/bundle --plan chat-scale/plan.json --rows chat-scale/rows \
  --transfer "$TRANSFER" --trained trained --output measured
```
