# A request-conditioned token pointer for native Qwen4 tools

Generate candidates from the full formatted request, the current user message and schema name fragments. Exclude special tokens. The question and tool declarations are available at request preparation time. Do not consult assistant messages, gold completions or later verified tokens when constructing the pool. Each candidate has an embedding from the pinned target and membership indicators for those three sources. This experiment can nominate tokens outside the released 4,207-token head.

Use the original 96 and additional 76 training requests with their direct target features. Train a small bilinear pointer with a learned abstention score after the cheap schema-and-anchor policy has no proposal. Include absent and terminal successors as explicit abstention labels. Compare a verified-hidden-plus-anchor query to an anchor-only query, using the same per-seed initialization, minibatch draws, source indicators and frozen projections. Use encoders and training seeds 7351 and 7352. Train for 192 updates with 64 draws per update. Save each fitted pointer.

Select the required probability from disabled, 0.95, 0.85, 0.70, 0.50 and 0.30 on validation using total modeled time and a 0.134 ms per-invocation charge. Count a call even when the pointer abstains. Apply each selected threshold to test, confirmation and the previously evaluated v0.3.47 panel. Also report fixed-threshold and zero-call-cost sensitivity, and distinguish coverage from the accuracy of actual nominations. Require consistent modeled gains over the cheap policy on all three evaluation panels for both state-conditioned seeds before a new live trial. The component cost is a screening assumption; request setup and live serving need separate measurement.

## Follow-up objective after the initial screen

The first fitted state pointers recovered 35 and 33 correct outside-vocabulary tokens on the previously evaluated panel at fixed baseline positions. Test a separate, matched change to the training labels. On training requests only, compute the exact remaining cost of the cheap policy from each verified position. When a gold token is in the request pool, compare the cheap cost of abstaining against accepting it and resuming the cheap policy two positions later. Label a non-saving acceptance as abstain. Train the same state pointers from the same initialization and draws, with all other settings and the validation policy unchanged. Store the baseline and alternative checkpoints separately. Validation and test use the original target tokens as truth in both arms. These are follow-up results on known panels.

## Independent longer requests

Before collecting new target outputs, freeze up to 32 additional ToolACE requests using the existing deterministic eligible-item order. Exclude all user texts and normalized tool names in the original train, validation, test, confirmation, short catalog, long catalog, additional-train and former fresh plans. Exclude repeats within the new panel. Keep inputs of 449–1,472 tokens under the native template and use a 64-token natural-stop cap. Capture only the direct target on M2 Ultra and compare its output with a separate direct binary. Replay all six saved pointers at their already selected thresholds, counting 0.134 ms per call. Report modeled cost and direct output counts. This is an independent test of transfer to larger catalogs. End-to-end pointer serving remains subject to the original gate.

## Results

The request-conditioned pointer recovered correct tokens outside the fixed 4,207-token readout. On 32 new longer tool requests, 93 of 160 missing successor tokens were available from the request. The two state-conditioned models ranked 34 and 32 of those tokens first, including the option to abstain.

On the known v0.3.47 panel there were 371 legal positions visited without a cheap proposal. The correct successor was outside the fixed vocabulary 111 times. The pool covered 78 of those positions. The standalone user-text tokens covered 28 and the rendered tool-name fragments covered 16, with possible overlap. In the full request tokenization all 78 were represented. State-conditioned seeds 7351 and 7352 correctly selected 35 and 33 outside-vocabulary tokens before confidence filtering. The anchor-only controls selected 1 and 30.

The pointers trained on 2,327 eligible positions across 172 requests. Of the 1,580 positions whose correct successor was available, the cost-aware relabeling retained 1,077 as positive training labels. The six fits reproduced all checkpoint files and their evaluation report byte for byte on a second run. The new panel had 451–1,017 input tokens and 1,914 emitted tokens. The instrumented capture and a separate direct launch agreed on every output. Of 32 direct responses, 27 reached the 64-token cap.

| Training arm | Frozen probability | Test time | Confirmation time | Known v0.3.47 time | New 32-request time | New correct / attempted additions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| anchor-7351 | disabled | +0.000% | +0.000% | +0.000% | +0.000% | 0/0 |
| state-7351 | disabled | +0.000% | +0.000% | +0.000% | +0.000% | 0/0 |
| saving-7351 | 0.3 | +0.233% | +0.720% | -0.020% | +0.571% | 64/119 |
| anchor-7352 | disabled | +0.000% | +0.000% | +0.000% | +0.000% | 0/0 |
| state-7352 | 0.85 | +0.063% | +0.114% | -0.004% | +0.090% | 36/38 |
| saving-7352 | 0.7 | -0.196% | -0.026% | -0.194% | -0.106% | 27/33 |

These are changes in total modeled decode time relative to the cheap schema-and-anchor policy. Negative changes mean less time. The model charges 0.134 ms every time the pointer is queried and uses the established verifier times. It excludes request preparation. One seed qualified on all three known evaluation panels under the cost-aware objective, and the other regressed on two. The registered two-seed criterion was missed.

On M2 Ultra, single-position scoring with host-resident features averaged 0.076–0.078 ms across the four state-conditioned checkpoints. Each request took 2.37–2.51 ms to tokenize the source fragments and prepare the candidate keys in Python. Each arm matched the batch replay at all 1,764 validation positions, including the proposed ID and the decisions at five confidence cutoffs. The timer excludes transferring the latest target hidden state and verifying a nomination.

With the checkpoints frozen, a retrospective calculation used the verified answers to bound how much a perfect decision could save. It assumes free admission, zero readout cost and the same cheap policy and verifier times. On the 32 new requests, picking perfectly from the request pool could save at most 5.55% of modeled decode time, from the fixed vocabulary 5.41%, and from their union 6.62%. With unrestricted vocabulary the ceiling was 7.03%. Keeping the actual top prediction from each ordinary state model reduced the ceiling to 1.70% and 1.79%, even with a perfect decision about when to use it. Improving the first prediction warrants a controlled comparison before spending more on confidence tuning. Pass `--oracle` to the holdout evaluation to reproduce these retrospective bounds.

## What the reference implementations change about the next experiment

The pinned RadixArk Qwen4-35B draft takes target features from layers 19, 23, 27, 31 and 35. Its five-layer draft uses an eight-position block, a two-tap convolution and a rank-256 selector over 16 candidates per slot. In the MLX implementation the first predecessor is the verified anchor. Each subsequent slot uses the previously selected token. Candidate scores combine the backbone's token score with a multiplicative interaction between predecessor, hidden state and successor. The AX pointer currently ranks standalone candidate embeddings and has an explicit abstention class. These architectures use different information and budgets. [Qwen4 draft configuration](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7/config.json) · [MLX selector](https://github.com/bstnxbt/dflash-mlx/blob/60803233af4589e18588b9bacbb03880801c828a/dflash_mlx/draft/dflash2.py#L325-L375)

SpecForge applies the main token objective even when the reference is missing from the proposed top-k. It applies the additional selector loss only where the correct candidate is available. Draft-OPD records accepted tokens, the first rejected token and the suffix after rejection separately. For this single-proposal AX experiment every input prefix is verified. Draft-induced suffix supervision becomes relevant when testing a second proposal after a possible mistake. It requires a teacher evaluation on that actual prefix. [SpecForge objective](https://github.com/sgl-project/SpecForge/blob/01ee4bd792fc03f449949442eea1172c21eb3ab6/specforge/algorithms/objectives/protocols/dflash2.py#L122-L179) · [Draft-OPD replay categories](https://github.com/Simplified-Reasoning/Draft-OPD/blob/d6f0ec859321959785c65b59eb311fd25f042158/verl/verl/trainer/ppo/replay_distribution.py#L14-L42)

Before fitting another selector, we compared the actual top token from the frozen fixed-vocabulary head with the actual top token from the frozen request pointer at the same verified position. We measured their individual and joint ceilings with free, perfect admission. This retrospective diagnostic uses the panel already opened above. The difference between the joint ceiling and the better single head measures the maximum additional value of choosing between their two outputs. The earlier two-prefix tap replay also shows why any new multi-layer input first needs parity with the serving runtime. [Training feature replay](README.md#training-feature-replay)

On this retrospective diagnostic, the better individual top-one head was the fixed head at 1.98% and 1.88% for the two seeds. Perfect routing between its prediction and the request pointer raised those bounds to 2.78% and 2.79%. This leaves only 0.81 and 0.91 percentage points for routing above the stronger single head, before charging for either evaluation. Candidate generation and richer target features merit investigation ahead of a router. The matched experiment below isolates the effect of adding a predecessor × hidden interaction to first-token scoring on the same candidates and training budget and tracks covered-token ranking and missing-token rates separately. Independent qualification requires a new panel. A reranking improvement on these previously measured requests alone cannot qualify a runtime change.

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

The scoring module adds a 128-output linear query over the projected hidden and anchor features. Candidate keys reuse the frozen embedding half of the trained encoder. Candidate scores combine their query dot product with three learned membership weights. An additional learned score lets the pointer abstain. Each checkpoint contains 33,156 FP32 parameters (130 KiB including its manifest metadata). The candidate set and normalized keys change with the request. The anchor-only control zeroes the hidden projection at training and prediction time.

## Serving baselines on the same new requests

Separately time the existing schema-and-anchor drafter, public RadixArk DFlash2, native Qwen affine4 MTP and direct decoding on the 32 new requests. Use the same quantized target and the direct reference from the feature capture. Run all four routes and then their reverse, with mirrored request order, one warm-up per launch and one request at a time. Report end-to-end tokens per second including prefill, paired request-level confidence intervals, and exact token matches for every arm. Check every independent drafter's scheduling counter against replay. These timings establish the current serving baseline for evaluating future independent models.

| Serving route | Output tokens/s | Exact direct outputs (pass 1, pass 2) | p50 / p95 request time (ms) |
| --- | ---: | ---: | ---: |
| Direct decoding | 34.94 | 32/32, 32/32 | 1,759 / 1,995 |
| Public DFlash2 | 30.26 | 32/32, 32/32 | 2,015 / 2,340 |
| Independent schema-and-anchor drafter | 35.74 | 32/32, 32/32 | 1,709 / 1,949 |
| Qwen native MTP (affine4) | 36.20 | 32/32, 32/32 | 1,699 / 1,927 |

With the existing schema-and-anchor policy, throughput changed by +2.29% (paired 95% interval +1.32% to +3.25%) versus direct, +18.11% (paired 95% interval +16.88% to +19.30%) versus public DFlash2 and -1.27% (paired 95% interval -1.96% to -0.54%) versus native Qwen MTP. These measurements include prefill and decode on one M2 Ultra at concurrency one. The new pointer did not qualify for serving measurement.

The downloaded per-pass counters help explain the remaining gap to Qwen MTP. Across the same 32 answers in each pass, the independent drafter accepted 566 of 785 proposals and ran 1,321 verifier rounds. Native MTP accepted 896 of 979 and ran 991 rounds. Summed over requests and averaged across launches, the independent drafter saved 2.11 seconds of drafting but spent 3.00 more seconds verifying. These are instrumented phase totals. The throughput table uses complete request times. Investigate which positions make up the 330 additional rounds before changing the backbone.

The direct target produced 3/32 strict reference matches and 4/32 ordered call matches after allowing leading narrative. 27/32 hit the 64-token limit. Two reference answers could not be scored under the declared tool schemas. All four routes had the same grading counts on both passes.

```sh
python "$B/native_pointer_baselines.py" --engine "$RUNTIME" --comparator "$DFLASH_BIN" \
  --target "$TARGET" --public "$PUBLIC_DFLASH2" --four "$AFFINE4_MTP" \
  --model "$MODEL/suffix.json" --source "$TOOLACE" --plan unseen.json \
  --receipt unseen-capture/receipt.json --output baselines
```

The [serving measurements and per-route tool grades](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.50/qwen4-35b-native-pointer-serving.tar.gz) contain 56,146 bytes. SHA-256 is `dd5d35acb4243b33a8cb48c6a70acdbd8468d8babdbe9fcf6064f3fa6dcb7a28`.

The [v0.3.50 pointer checkpoints and verified direct capture](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.50/qwen4-35b-native-request-pointer.tar.gz) contain 14,547,541 bytes. SHA-256 is `d879311978961357e7cc93380177323de700401b396a725daa0a6076692c3088`. Model parents are in the v0.3.48 archive.

## Matched first-proposal experiment

Compare a zero-initialized 128-channel residual in the pointer query. The control scales the projected hidden state per channel. The experimental arm scales its elementwise product with the projected, verified anchor embedding. Both retain the additive query, the same request keys, ordinary successor labels, 33,156 original parameters and 128 new parameters. Use the v0.3.50 data, seeds, fit budget, optimizer, initial weights and threshold selection unchanged. The residual starts at zero so both arms give the original scores before training. The experiment measures prediction at a verified prefix. It introduces no new target taps or second proposed token.

Compare both arms to the previously fitted ordinary state model, counting total scheduled time on all three known evaluation panels at 0.134 ms per eligible call. Require the interaction to beat both controls and the cheap policy on every panel for both seeds before collecting additional qualification data. Report include/exclude counts for the request pool separately from top-one hits. Live cost and throughput require their own measurement if the screen passes.

| Model and seed | Validation cutoff | Test time | Confirmation time | Known v0.3.47 time | Top-one hits on known v0.3.47 |
| --- | ---: | ---: | ---: | ---: | ---: |
| state-7351 | disabled | +0.000% | +0.000% | +0.000% | 91 |
| hidden-7351 | 0.85 | +0.080% | +0.023% | +0.079% | 91 |
| interaction-7351 | 0.85 | +0.098% | +0.023% | +0.062% | 89 |
| state-7352 | 0.85 | +0.063% | +0.114% | -0.004% | 101 |
| hidden-7352 | 0.85 | +0.018% | +0.114% | -0.065% | 102 |
| interaction-7352 | 0.85 | +0.063% | +0.114% | -0.021% | 102 |

The time columns show modeled change against the cheap policy at 0.134 ms per invocation. Both new arms use 33,284 parameters per seed. All four singleton replays agreed with the batch proposal and all five confidence decisions at 1,764 validation positions each. On the known v0.3.47 panel the correct token occurred in the request pool at 247 of 371 baseline abstentions. All models shared that pool. The predecessor interaction missed the two-seed gate. This experiment gives no basis for adding it to the serving path.

Fit this comparison with the same training command above and add `--compare-residuals`, using a separate output directory. Pass the resulting fit directory to the singleton replay. The [matched interaction checkpoints and verified replay](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.50/qwen4-35b-native-pointer-interaction.tar.gz) have SHA-256 `fb960ec7fcc5a53b1088cfae4dc5555ec6c87b9f93c5a1adec636109c8b4b370`.
