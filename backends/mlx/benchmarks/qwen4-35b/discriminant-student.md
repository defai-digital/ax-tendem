# Learning which additional Qwen4 tokens to propose

The independent AX drafter predicts one token from the final Qwen target state and the embedding of the newly verified token. With 4,096 output rows, the previous student covered more chat answers but rarely ranked the added rows first. This study fits the rows to the next token that the deployed MXFP4 target actually chose. The target still verifies every emitted token. Both the previous and fitted models use the same 128-coordinate readout.

## Measured speed on M2 Ultra

| Route | Combined tokens/s | Pass 1, pass 2 tokens/s |
| --- | ---: | ---: |
| Direct | 47.22 | 47.21, 47.24 |
| Previous wide student | 44.23 | 44.20, 44.25 |
| Blended discriminant | 44.58 | 44.53, 44.63 |
| Qwen affine4 MTP | 47.60 | 47.59, 47.61 |

The blended readout changed throughput by +0.81% (paired 95% interval +0.45% to +1.18%) against the previous student and -5.59% (paired 95% interval -6.06% to -5.11%) against direct decoding. Throughput divides all emitted tokens by total request wall time. The two warmed passes ran in mirrored order. Each of the four routes reproduced the direct reference for all 64 requests in both passes. The 28 newly correct proposals spanned 19 requests. Including copying and original vocabulary predictions, the verifier accepted 252 of 725 proposals, compared with 234 of 729 for the parent.

Across both passes, verification took 81.3% of the fitted model's measured request time and drafting took 1.2%. A singleton verification averaged 18.14 ms, a correct proposal 29.62 ms, and a rejected proposal 24.80 ms. On these mean costs, a hit saves about 6.66 ms relative to two singleton steps and a rejection adds about 6.66 ms relative to one. The aggregate hit rate was 34.8%. The learned head contributed 137 correct proposals out of 171 (80.1%), while suffix copying supplied 115 out of 554 (20.8%). Copying has priority over the head. These counts motivate measuring stricter copy admission across workloads.

The two models' replayed rounds, proposal counts and acceptance counts agreed with every one of the 256 model/request/pass measurements. The increase in correct added-row proposals averaged 0.44 per request (paired bootstrap 95% interval 0.27 to 0.63). Repeating training reproduced the 13 fitted weight files and validation results on this host.

Timing includes prefill on this one host, with one active greedy request. There is no cross-host, long-context or concurrency estimate in this comparison. The preceding 32-question experiment with public DFlash2 and compatible Tendem used different prompts. This four-arm comparison supplies a same-request direct and native-MTP reference.

## Training and confirmation

The fit uses all 48,126 chat transitions and 7,356 earlier mixed and code transitions from the v0.3.32 inputs. The two sources have equal total weight. Class means shrink toward the weighted population mean by eight effective observations. The linear discriminant uses a shared within-class covariance with a diagonal ridge and smoothed class frequencies. The outside-shortlist class contributes to the covariance. It has no deployed row. A small top-two gap makes the drafter abstain. An intercept-only control preserves the fitted population-average contribution, and a shuffled control preserves label frequencies within each source.

The primary candidate retains the previous encoder and blends the original and learned readouts equally. We also fitted a supervised Fisher subspace and an unsupervised PCA subspace. Margin and candidate selection used chat, code and mixed validation panels. On 254 eligible validation anchors whose answer fell in the added rows, the original model ranked one answer first, the blended readout ranked 50 first and Fisher ranked 54 first. At their respective deployment margins the counts are smaller.

The confirmation plan contains 64 previously unused short English questions from the UltraChat test split, capped at 48 output tokens. The IDs, tokenized requests and eight-word spans were checked against the earlier chat panels. Counting only actually visited positions where copying abstained, the previous model made zero correct added-row proposals, the blended model made 28 and both the intercept-only and shuffled-label controls made zero. The blended model also made 109 correct proposals from the original rows, compared with 116 for the parent. The exploratory Fisher model made 28 and 216 respectively. Its independent serving performance requires a separate comparison.

A separate calibration experiment applied a constant offset to all added rows. On 32 other questions this changed measured speed by +0.21% relative to the calibrated wide student (paired 95% interval −0.46% to +0.87%). Suppressing every added-row proposal left the offset model's replay schedule identical on that panel.

## Run or reproduce

Extract the study archive. The bundled deployment manifest records the trained weights, shortlist and selected margin. A newly exported manifest can also specify an integer copy mask from 0 to 255. Each bit admits a suffix-match bucket. Omitting the field reproduces the previously released mask of 234. Mask zero disables copy history and keeps the learned head available. A smaller set of permitted suffixes changes how often the learned head is called and needs its own serving measurement. The study's primary result uses 234. [Build the buffered CLI](prefix-copy-cli.md#build-and-run)

```sh
MODEL=discriminant/confirmation/frozen-0.5
MANIFEST=$(python "$BENCH/trained_feature_manifest.py" --bundle "$MODEL" --margin 6)
"$BIN" "$TARGET" --try-trained-feature "$MANIFEST" < request.json
```

The fit reuses the v0.3.32 training and validation captures and the earlier code, mixed and folded inputs. The archive supplies the separate 64-request feature capture, model fits, replay, raw timings, executable hashes, a second 32-request chat panel and the earlier Python/workflow direct reference. Paths below follow the archive layout. Use a fresh output path for each training or serving run. [Input archives and toolchain](chat-scale.md#reproduce) · [Gated research executable](confidence-student.md)

```sh
PARENT=chat-scale/trained/models/chat1024-wide-7351
python "$BENCH/discriminant_student.py" --plan chat-scale/plan.json --rows chat-scale/rows \
  --original "$ROWS" --extra "$EXTRA" --study study --trained chat-scale/trained \
  --bundle folded/bundle --output models
python "$BENCH/discriminant_confirmation.py" confirm --plan discriminant/confirmation-plan.json \
  --capture discriminant/capture --trained chat-scale/trained --models models \
  --old-bundle folded/bundle --output confirmation
python "$BENCH/discriminant_confirmation.py" serve --plan discriminant/confirmation-plan.json \
  --capture discriminant/capture --output confirmation --engine "$GATED_BIN" \
  --target "$TARGET" --four "$FOUR" --live measured
python "$BENCH/discriminant_confirmation.py" audit --output confirmation --live measured \
  --receipt schedules.json
```

To calibrate the suffix-copy mask, keep the previously selected margins fixed and evaluate the six masks on validation only. Compare both masks for each model in serving on the separate 32 chat, 16 Python and 18 workflow requests. The latter two panels have been used in earlier studies. For this run, apply `discriminant-copy.patch` to the gated research checkout, build `qwen4_expert_precision` and set `MASK_BIN` to the resulting executable. The endpoint below measures real per-request time and peak process memory in mirrored order.

```sh
python "$BENCH/discriminant_copy.py" screen --plan chat-scale/plan.json --rows chat-scale/rows \
  --original "$ROWS" --extra "$EXTRA" --study study --parent "$PARENT" \
  --models models --output masks.json
python "$BENCH/discriminant_copy.py" serve --engine "$MASK_BIN" --comparator "$PANEL_BIN" \
  --target "$TARGET" --public "$PUBLIC" --tendem "$TENDEM" --four "$FOUR" \
  --folded folded/bundle --parent "$PARENT" --models models --calibration masks.json \
  --chat discriminant/bias/fresh.json --chat-ref discriminant/bias/capture/features.json \
  --transfer discriminant/transfer --output mask-timings
```

[Download the study](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.33)

[Measured transfer results for the calibrated copy masks](discriminant-copy-results.md) · [Readout rank and verification follow-up](discriminant-followup.md)
