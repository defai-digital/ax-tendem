# A request-conditioned token pointer for native Qwen4 tools

Generate candidates from the full formatted request, the current user message and schema name fragments. Exclude special tokens. The question and tool declarations are available at request preparation time. Do not consult assistant messages, gold completions or later verified tokens when constructing the pool. Each candidate has an embedding from the pinned target and membership indicators for those three sources. This experiment can nominate tokens outside the released 4,207-token head.

Use the original 96 and additional 76 training requests with their direct target features. Train a small bilinear pointer with a learned abstention score after the cheap schema-and-anchor policy has no proposal. Include absent and terminal successors as explicit abstention labels. Compare a verified-hidden-plus-anchor query to an anchor-only query, using the same per-seed initialization, minibatch draws, source indicators and frozen projections. Use encoders and training seeds 7351 and 7352. Train for 192 updates with 64 draws per update. Save each fitted pointer.

Select the required probability from disabled, 0.95, 0.85, 0.70, 0.50 and 0.30 on validation using total modeled time and a 0.134 ms per-invocation charge. Count a call even when the pointer abstains. Apply each selected threshold to test, confirmation and the previously evaluated v0.3.47 panel. Also report fixed-threshold and zero-call-cost sensitivity, and distinguish coverage from the accuracy of actual nominations. Require consistent modeled gains over the cheap policy on all three evaluation panels for both state-conditioned seeds before a new live trial. The component cost is a screening assumption; request setup and live serving need separate measurement.

## Follow-up objective after the initial screen

The first fitted state pointers recovered 35 and 33 correct outside-vocabulary tokens on the previously evaluated panel at fixed baseline positions. Test a separate, matched change to the training labels. On training requests only, compute the exact remaining cost of the cheap policy from each verified position. When a gold token is in the request pool, compare the cheap cost of abstaining against accepting it and resuming the cheap policy two positions later. Label a non-saving acceptance as abstain. Train the same state pointers from the same initialization and draws, with all other settings and the validation policy unchanged. Store the baseline and alternative checkpoints separately. Validation and test use the original target tokens as truth in both arms. These are follow-up results on known panels.

## Independent longer requests

Before collecting new target outputs, freeze up to 32 additional ToolACE requests using the existing deterministic eligible-item order. Exclude all user texts and normalized tool names in the original train, validation, test, confirmation, short catalog, long catalog, additional-train and former fresh plans. Exclude repeats within the new panel. Keep inputs of 449–1,472 tokens under the native template and use a 64-token natural-stop cap. Capture only the direct target on M2 Ultra and compare its output with a separate direct binary. Replay all six saved pointers at their already selected thresholds, counting 0.134 ms per call. Report modeled cost and direct output counts. This is an independent test of transfer to larger catalogs. End-to-end pointer serving remains subject to the original gate.

## Reproduction

Start with the [v0.3.48 trained encoders](native-tool-ranking.md#reproduction) in RANKING, the v0.3.40 native tool receipts in MODEL and the v0.3.47 expanded plan and features in PLAN and EXTRA. For longer requests, build the capture binary from the same v0.3.47 research engine as RUNTIME, applying `direct-feature-capture.patch` and enabling `--features qwen4-context-probe`. CAPTURE contains the original train, validation, test and confirmation features. The pointer needs the pinned tokenizer, MXFP8 input embedding and parent encoder. It uses no DFlash2 weights or Qwen MTP weights.

```sh
python "$B/native_request_pointer.py" --target "$TARGET" --source "$TOOLACE" \
  --model "$MODEL" --capture "$CAPTURE" --extra "$EXTRA" --plan "$PLAN" \
  --release "$RANKING" --output fit
python "$B/native_request_pointer_replay.py" --target "$TARGET" --source "$TOOLACE" \
  --model "$MODEL" --capture "$CAPTURE" --release "$RANKING" --fit fit
python "$B/native_request_pointer_holdout.py" prepare --source "$TOOLACE" --target "$TARGET" \
  --original "$ORIGINAL_PLAN" --confirmation "$ORIGINAL_CONFIRMATION" \
  --short "$SHORT/plan.json" --long "$LONG/plan.json" --scale "$PLAN" --output unseen.json
python "$B/native_request_pointer_holdout.py" collect --engine "$CAPTURE_BIN" \
  --direct "$RUNTIME" --target "$TARGET" --plan unseen.json --output unseen-capture
python "$B/native_request_pointer_holdout.py" evaluate --source "$TOOLACE" --target "$TARGET" \
  --model "$MODEL" --plan unseen.json --capture-dir unseen-capture --fit fit --release "$RANKING"
```

The scoring module adds a 128-output linear query over the projected hidden and anchor features. Candidate keys reuse the frozen embedding half of the trained encoder. Candidate scores combine their query dot product with three learned membership weights. An additional learned score lets the pointer abstain. Each checkpoint contains 33,157 FP32 parameters (130 KiB including its manifest metadata). The candidate set and normalized keys change with the request. The anchor-only control zeroes the hidden projection at training and prediction time.

## Serving baselines on the same new requests

Separately time the existing schema-and-anchor drafter, public RadixArk DFlash2, native Qwen affine4 MTP and direct decoding on the 32 new requests. Use the same quantized target and the direct reference from the feature capture. Run all four routes and then their reverse, with mirrored request order, one warm-up per launch and one request at a time. Report end-to-end tokens per second including prefill, paired request-level confidence intervals, and exact token matches for every arm. Check every independent drafter's scheduling counter against replay. These timings establish the current serving baseline for evaluating future independent models.
