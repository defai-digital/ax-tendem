# Qwen4 independent drafter on tool calls

The expanded Qwen4 drafter reached 34.51 tokens/s on 32 new ToolACE requests on M2 Ultra. Its paired change against the released tail was +0.36% (-0.18% to +0.90%) and against direct decoding -0.32% (-1.04% to +0.44%). The paired interval includes zero for the expanded versus released tail comparison. The expanded model adds 111 independently fitted token rows to the v0.3.37 readout and keeps its encoder, verifier and copy policy. This is an opt-in research checkpoint.

## Unseen tool names

| Route | Tokens/s | Paired change for expanded versus route (95% interval) | Exact direct streams | Strict reference texts |
| --- | ---: | ---: | ---: | ---: |
| Direct | 34.62 | -0.32% (-1.04% to +0.44%) | 32/32 | 2/32 |
| Released independent tail | 34.38 | +0.36% (-0.18% to +0.90%) | 32/32 | 2/32 |
| Released tail at margin 192 | 34.59 | -0.24% (-0.51% to +0.05%) | 32/32 | 2/32 |
| Expanded independent tail | 34.51 | — | 32/32 | 2/32 |
| Native Qwen affine4 MTP | 35.71 | -3.36% (-4.34% to -2.33%) | 32/32 | 2/32 |
| Public DFlash2 | 31.24 | +10.45% (+9.03% to +11.74%) | 32/32 | 2/32 |
| Compatible Tendem | 32.02 | +7.76% (+6.66% to +8.75%) | 32/32 | 2/32 |

All seven routes processed the same requests twice with reversed route and request order. The rate is total output tokens divided by total warmed request time, including prefill. Confidence intervals use 10,000 paired request resamples and combine both times for each request. The strict score compares trimmed decoded text with the single upstream assistant response. Equivalent argument formatting or different valid calls can score zero. No tools were executed. The fresh panel has 24 direct responses below the 64-token cap. Timings cover a single request at a time on one M2 Ultra.

The first held-out panel used another 32 requests with a disjoint set of tool names. Direct reached 35.98 tokens/s, released tail 35.87 and native MTP 37.27. The expanded route was subsequently timed on the new panel above. [Design, data provenance and confirmation criteria](toolcall-vocabulary-protocol.md)

The released tail completed the fresh panel in 923 verification rounds per pass, with 139 accepted out of 236 proposals. The expanded tail used 921 rounds and accepted 141/223. The retuned control used 944 rounds and accepted 118/177. The improvement in vocabulary coverage translated into few additional accepted proposals on these unseen requests.

## What changed

We used the quantized Qwen4 target to generate training trajectories on 96 synthetic first-turn ToolACE requests. We kept IDs appearing in its output on at least two training requests. Across all 192 training, validation, test and fresh requests, each normalized tool name belongs to just one request. For each first turn, the model saw only its system message and the user request. Training pooled the frozen vocabulary logits by summing their exponentials at temperature 16, then fitted additional rows. Rows were stored in BF16 with FP32 biases. The selected additive bias was 32 for both seeds. The expanded bundle has 4,207 output rows. Its two safetensors files total 2,671,164 bytes. Both fitting and inference use the AX student with the pinned Qwen target. The public DFlash2 weights are loaded only by the comparison route.

On the first held-out panel, the fraction of nonterminal target tokens represented in the vocabulary rose from 705/1183 (59.6%) to 907/1183 (76.7%). The two fitted seeds reduced estimated post-prefill time by 1.25% and 1.32%. Estimated Python time rose by 0.64% and 0.66%.

The first seed proposed an added ID on 39 reached rounds and the target accepted 25. The new rows also lower the confidence margin on some old predictions. Replaying the expanded scores while suppressing every winning new ID took an estimated 21.381 s, compared with 21.358 s using the whole extension and 21.628 s for the released tail. These are modeled costs for the first held-out panel.

Both fits reproduced their BF16 rows and FP32 biases in an independent refit. On all validation positions, the 99th-percentile absolute difference between deployed and fitted scores in training-temperature units was 0.020 and 0.020. CPU replay also reproduced rounds, copies, accepted tokens and proposals for all 192 request and route instances across the three trained-readout configurations on the fresh panel. The buffered CLI passed acceptance/rejection, one- and two-token caps, and direct fallback checks. Live CUDA and M5 serving have yet to be measured for this checkpoint.

## Earlier verified-prefix experiment

We also fitted a pointer that can propose up to one ID from the 16 most recent distinct out-of-vocabulary tokens in the last 128 verified tokens. Of 38,776 eligible training rows with candidates, 1,650 contained the reference successor. On 60 validation requests, two seeds for both the history-only and target-state-conditioned scorers chose to disable lookups at the modeled cost of 0.10 ms each. The released checkpoint uses the vocabulary expansion. [Pointer protocol](history-pointer-protocol.md)

## Reproduction

The release archive contains the opt-in expanded checkpoint, both fitted row tables, all four direct target captures, per-request measurements and the two frozen tokenized plans. The v0.3.37 archive supplies the parent bundle with its 4,096 rows. Use the same pinned target, v0.3.35 research and buffered executables, and affine4 MTP bundle as in the [parent study](contrastive-results.md). [Download the extension and measurements](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.39)

To train again, use the original mixed and Python capture roots from the parent study and the v0.3.32 chat scaling plan and rows. The ToolACE capture root below has train, validation and test subdirectories. The fitted directory must be new.

```sh
B=backends/mlx/benchmarks/qwen4-35b
W=toolcall
BASE=contrastive/tail-student
python "$B/toolcall_vocabulary.py" fit --plan "$W/toolace-plan.json" --captures "$W" \
  --chat-plan chat-scale/plan.json --chat-rows chat-scale/rows --original "$ROWS" --extra "$EXTRA" \
  --study study --bundle "$BASE" --output fitted
python "$B/toolcall_confirmation.py" deploy --bundle "$BASE" --fitted fitted --output expanded
python "$B/toolcall_confirmation.py" compare --engine "$RUNTIME" --comparator "$COMPARATOR" \
  --target "$TARGET" --public "$PUBLIC" --tendem "$TENDEM" --four "$FOUR" --bundle "$BASE" \
  --fitted fitted --plan "$W/confirmation.json" --capture "$W/fresh/confirmation" --output measured
python "$B/toolcall_audit.py" --plan "$W/confirmation.json" --capture "$W/fresh/confirmation" \
  --live measured --bundle "$BASE" --expanded expanded --tokenizer "$TARGET/tokenizer.json" --output audit.json
```

The buffered CLI accepts the released content-addressed manifest.

```sh
"$BIN" "$TARGET" --try-trained-feature \
  "$W/expanded/bb6565258af8199670f84ac4da2d36896b728a0e59a1ca6af68f04189988d19a.json" < request.json
```

To regenerate the input plans from upstream, use the dataset revision and SHA-256 in the [registered protocol](toolcall-vocabulary-protocol.md). The second invocation selects the next disjoint set of tool names.

```sh
python "$B/toolcall_panel.py" prepare --source data.json --target "$TARGET" --output train-validation-test.json
python "$B/toolcall_panel.py" prepare --source data.json --target "$TARGET" --output fresh.json --confirmation
python "$B/toolcall_panel.py" capture --engine "$CAPTURE" --target "$TARGET" --plan train-validation-test.json --output rows
python "$B/toolcall_panel.py" capture --engine "$CAPTURE" --target "$TARGET" --plan fresh.json --output rows --confirmation
```
