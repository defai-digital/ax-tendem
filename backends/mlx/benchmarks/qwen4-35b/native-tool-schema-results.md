# Independent Qwen4 tool drafting by parameter position and schema

The research tool-schema route now takes a direct target step whenever the local copy, learned table and schema all abstain. On one M2 Ultra with 16 larger tool catalogs, this change raised throughput from **37.68 to 37.92 output tokens/s**. The paired change was **+0.63%** (95% interval +0.42% to +0.85%). With the same direct-step schedule, adding schema proposals gained **0.92%** (+0.71% to +1.20%) over the plain independent table.

| Candidate source | Scheduling on an empty round | Output tokens/s | Verifier rounds per pass |
| --- | --- | ---: | ---: |
| Copy and learned table | Original verifier | 36.92 | 1,153 |
| Copy and learned table | Direct target step | 37.57 | 1,153 |
| Copy, table and tool schema | Original verifier | 37.68 | 1,145 |
| Copy, table and tool schema | Direct target step | 37.92 | 1,145 |

Under the original verifier, the schema source gained 2.08% (+1.77% to +2.40%) over plain. Without schema, direct steps gained 1.78% (+1.55% to +1.99%) over the original verifier. Each of 128 timed responses matched the frozen direct reference. All per-request proposal, acceptance, local-copy and round counts agreed with CPU replay. Request time includes prefill, validation and construction of the schema index inside inference. Client tokenization of schema fragments took a median 0.55 ms per request (maximum 1.38 ms); the table excludes that client cost. The two schema schedules used identical tokenized inputs. [Frozen four-route comparison](schema-abstention-protocol.md)

The 16 queries, native template, 128-token output cap and frozen 620-entry table come from v0.3.45. Two mirrored passes were run on one M2 Ultra with one active request. Public DFlash2, direct and Qwen native MTP were measured in the preceding release. This comparison supports using the faster empty-round schedule within the existing opt-in schema route. M5, CUDA and concurrent serving still require measurement. [Five-route benchmark](suffix-tool-context.md)

## Transferring from known positions to unseen tool names

The fitted rule identifies the currently verified function, tracks its still-unused parameters, and pools the training votes for parameter positions that imply the same next token. A function name must be complete before it can contribute. Tokenized headers must match the actual verified token IDs. Unavailable ranks stay in the probability denominator. The check runs only after request-local copying, the learned 620-entry table and the released four-token schema rule have all abstained.

The first parameter was the first declared property in 75 of 78 request-weighted votes. On validation, an 80% threshold won the tie with 60%. On the test split the selected rule made four additional correct proposals and saved one of 1,072 rounds (0.09%). On confirmation it made nine additional correct proposals and saved five of 1,155 rounds (0.43%). Some additional acceptances take the place of an acceptance the older schedule would have made one position later. Neither split met the 1% round-reduction threshold for a live trial. The current-function unanimous-only rule saved zero and one round respectively. [Frozen parameter-position experiment](native-parameter-slot-protocol.md)

## Where more candidates could help

On the v0.3.45 panel of 16 larger tool catalogs, the current schema route left 476 eligible positions without a proposal, and issued a wrong proposal at another 333. We labeled each position by the text already emitted. The hypothetical fallback below supplies the correct successor only when the existing policy abstains in that particular part of the output. Each row is replayed separately against the same 1,145-round control. The target's future decision is available only for computing this diagnostic bound.

| State of the verified prefix | Eligible positions | No proposal | Wrong proposal | Rounds with perfect fallback here |
| --- | ---: | ---: | ---: | ---: |
| Outside a tool block | 638 | 289 | 156 | 1,000 |
| Function name after the opening delimiter | 152 | 27 | 46 | 1,132 |
| Parameter name after the opening delimiter | 90 | 4 | 36 | 1,142 |
| Inside a parameter value | 331 | 129 | 39 | 1,084 |
| Other tool-call framing | 436 | 27 | 56 | 1,145 |

A perfect fallback across all five regions used 924 rounds. The regional savings do not add because each acceptance changes which position the drafter visits next. Even perfect new proposals on parameter-name abstentions alone save only three rounds here. Outside-block output and parameter values offer much more room for new proposals. The experiment measures target-faithful token prediction; the direct target's tool-call grades and the output-cap diagnostic are reported separately. [Direct references and quality results](suffix-tool-context.md)

## Training a feature drafter for the positions left open

We trained two rank-128 encoders from our independently trained v0.3.39 feature student. Each used a frozen 4,207-token head, 96 updates and the same 96 training requests. Half of each batch sampled positions where all three earlier sources abstained. The quantized target supplied the hidden state, verified token embedding and next-token label. We checked all 192 captured trajectories against the archived direct output before scoring. [Training and promotion protocol](native-residual-feature-protocol.md)

| Validation at margin 32 | Correct extra proposals / total | Neural calls | Verification rounds | Estimated time vs disabled |
| --- | ---: | ---: | ---: | ---: |
| Disabled | 0 / 0 | 0 | 1,201 | Reference |
| Frozen parent | 7 / 45 | 399 | 1,196 | +1.34% |
| Seed 7351 | 26 / 38 | 383 | 1,177 | +0.27% |
| Seed 7352 | 25 / 51 | 384 | 1,178 | +0.64% |

Both trained encoders made more correct proposals at this fixed threshold. At 0.4 ms per invocation, the validation cost model selected disabled for all three models across the registered thresholds. At margin 32, seed 7351 would break even at about 0.18 ms per call. Seed 7352's extra rejected proposals cost more than the work it saved even at zero invocation cost. Held-out evaluation therefore used the existing schema policy. The archive includes both experimental checkpoints and their full validation sweep. The live improvement reported above belongs to the schema scheduling change.

## Reproduction

Use the pinned target, ToolACE data and independent model directory from the [v0.3.40 training release](native-tool-results.md). LONG refers to the extracted suffix-tool-context/larger-catalog directory from [v0.3.45](suffix-tool-context.md). The schema timing runner uses the v0.3.45 research checkout with one additional patch. The timing archive includes each request and raw launch.

```sh
B="$PWD/backends/mlx/benchmarks/qwen4-35b"
python "$B/native_parameter_slot.py" --model "$MODEL" --target "$TARGET" \
  --source "$TOOLACE" --output slot-screen.json
python "$B/native_tool_gaps.py" --model "$MODEL/suffix.json" --target "$TARGET" \
  --source "$TOOLACE" --study "$LONG" --output gaps.json
git -C "$ENGINE" apply "$B/schema-abstention.patch"
(cd "$ENGINE" && cargo build --release --locked -p ax-engine-mlx \
  --features qwen4-context-probe --bin qwen4_expert_precision)
python "$B/schema_abstention.py" --engine "$RUNTIME" --target "$TARGET" \
  --source "$TOOLACE" --model "$MODEL/suffix.json" --study "$LONG" --output measured
```

The independent feature experiment uses the expanded v0.3.39 bundle, the direct-feature capture binary and the short-panel control timing from v0.3.45. Set TIMING to suffix-tool-context/short/live/summary.json in that release. The capture step regenerates the large hidden-state files. The archive contains the four corresponding metadata files and checksums. [Direct-feature build instructions](native-mtp.md#reproduce-the-feature-conditioned-student)

```sh
python "$B/native_residual_capture.py" --engine "$CAPTURE_BIN" --target "$TARGET" \
  --model "$MODEL" --output native-captures
python "$B/native_residual_feature.py" --model "$MODEL" --parent "$EXPANDED" \
  --capture native-captures --target "$TARGET" --source "$TOOLACE" \
  --timing "$TIMING" --output fit
```

The two encoder bundles each passed a four-token greedy smoke test through the standalone buffered runtime. The [v0.3.46 measurements and research checkpoints](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.46/qwen4-35b-native-tool-schema.tar.gz) contain 4,401,633 bytes. SHA-256 is `5e40339b1c6f3f0507f93369c52433a50e29f0d95a314beee260f68988090373`.
