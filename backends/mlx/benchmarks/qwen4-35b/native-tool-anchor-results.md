# Qwen4 native tool drafting with two learned token pairs

After the existing copy, suffix and tool-schema sources abstain, a two-entry table can propose the next token. The fitted pairs are Qwen token 40 → 3172 (`I` → `'ll`) and 510 → 15704 (`</` → `parameter`). The target verifies each proposal and determines when generation stops. The table was selected on validation after training on 96 ToolACE requests.

## Serving on one M2 Ultra

| Panel | Direct tok/s | Schema tok/s | Schema + anchors tok/s | Native MTP tok/s | Anchors vs schema, paired 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| 32 short tool prompts | 44.90 | 45.75 | 46.24 | 45.75 | +1.08% (+0.35% to +1.85%) |
| 16 larger tool catalogs | 35.49 | 36.84 | 37.10 | 37.21 | +0.71% (-0.36% to +1.96%) |

On short requests, the table changed verifier rounds per pass from 1,716 to 1,681. Its paired throughput difference versus direct was +2.98% (+1.15% to +4.90%) and versus native Qwen affine4 MTP was +1.08% (-0.18% to +2.30%).

On larger catalogs, the table changed verifier rounds per pass from 1,145 to 1,125. Its paired throughput difference versus direct was +4.54% (+2.52% to +6.68%) and versus native Qwen affine4 MTP was -0.28% (-1.37% to +0.84%).

All 384 timed responses matched frozen direct reference IDs. Both schema routes matched independently replayed proposals, copied tokens, acceptances and verification rounds on every request in both passes. The four arms used one executable. Each processed 48 prompts after one warm-up, single-request greedy decoding with a 128-token cap. Throughput includes prefill and request-local schema indexing. Offline tokenization, model loading and warm-up are outside timed requests. The intervals resample paired prompts on one host. [Frozen fitting and timing protocol](native-anchor-gate.md)

## Choosing between neural calls and a token lookup

At each eligible position we tried deciding whether to call the trained encoder using only the verified anchor ID. At margin 32, always calling seed 7351 made 383 neural calls on validation. Its selected 11-anchor gate made 35 calls. On test and confirmation that gate added one correct proposal each. Its estimated costs increased by 0.05% and 0.13% compared with disabling the neural source. Seed 7352 selected disabled. The cheap table selected a minimum training support of 12 distinct requests. It made 29/29 and 31/33 correct extra proposals on the two held-out splits. The corresponding modeled costs fell by 0.55% and 0.38%. Neural inference costs in this screen are modeled at 0.4 ms per call.

## Does increasing the training data help?

Both training pools used the same parent, optimizer, rank-128 encoder, frozen 4,207-token head and 96 updates. The expanded pool contained 172 requests, including 76 new requests. Another 32 questions with unseen tool names were reserved for a fresh test. The published 96-request controls were also retrained and their weights matched byte for byte. All 108 new teacher captures were checked against a separate direct decode. [Dataset selection and training protocol](native-tool-data-scale.md)

| Fresh 32 requests at margin 32 | Correct extra / attempted | Neural evaluations | Verifier rounds | Estimated time vs schema + anchors | Optimistic maximum time saving with perfect admission |
| --- | ---: | ---: | ---: | ---: | ---: |
| 96 requests, seed 7351 | 21 / 35 | 359 | 1,106 | +0.44% | 0.45% |
| 172 requests, seed 7351 | 19 / 32 | 357 | 1,107 | +0.48% | 0.41% |
| 96 requests, seed 7352 | 20 / 36 | 359 | 1,106 | +0.47% | 0.48% |
| 172 requests, seed 7352 | 23 / 36 | 351 | 1,102 | +0.39% | 0.45% |

For both data sizes and both seeds, turning off neural calls gave the lowest estimated time on validation. The larger-data encoders did not qualify for a serving trial. The expanded checkpoints are research artifacts. The optimistic bound uses the actual future successor to decide whether to spend the 0.4 ms on a neural call. Estimated time includes verify work and the admitted calls. The estimate excludes prefill.

The extra anchor table remains a research route. Its paired interval against the existing schema drafter on larger catalogs includes zero. Both comparisons with native MTP also include zero.

## Which predictions still fail?

After publication we reloaded both expanded checkpoints from the release download. On the 32 fresh questions, the baseline visited 371 legal positions where copy, suffix, schema and both anchor pairs all abstained. The correct token lay outside the 4,207-entry vocabulary in 111 positions (29.9%). In the other 260 positions, the correct token was available. The two encoders ranked a different token first in 193 and 188 of these positions. They put the correct token first but fell below margin 32 in 44 and 45 positions. Only 23 and 27 correct predictions cleared the margin. These counts follow a fixed baseline path so every encoder sees identical prefixes. The serving replay above advances differently after an acceptance.

The larger source of missed tokens on this panel was ranking among existing candidates. A controlled change to the scoring objective can test whether target supervision distinguishes these candidates better. Enlarging the vocabulary alone can directly address at most the 111 missing-token positions.

## Reproduction

Use the target, research engine and data from [the preceding schema experiment](native-tool-schema-results.md). MODEL is the v0.3.40 native-tool directory. FIT is the v0.3.46 neural/fit directory. CAPTURE contains the four original direct feature captures. SHORT is the v0.3.41 replication directory and LONG is the v0.3.45 larger-catalog directory. TIMING is the v0.3.45 short/live/summary.json. FOUR is the original affine4 Qwen MTP bundle. EXPANDED is the v0.3.39 independent parent.

```sh
python "$B/native_anchor_gate.py" --model "$MODEL" --fit "$FIT" --capture "$CAPTURE" \
  --target "$TARGET" --source "$TOOLACE" --timing "$TIMING" --output screen.json
git -C "$ENGINE" apply "$B/schema-anchor-table.patch"
(cd "$ENGINE" && cargo build --release --locked -p ax-engine-mlx \
  --features qwen4-context-probe --bin qwen4_expert_precision)
python "$B/native_anchor_live.py" --engine "$RUNTIME" --target "$TARGET" --source "$TOOLACE" \
  --model "$MODEL/suffix.json" --screen screen.json --short "$SHORT" --long "$LONG" \
  --four "$FOUR" --output measured

python "$B/native_tool_scale_data.py" prepare --source "$TOOLACE" --target "$TARGET" \
  --plan "$MODEL/toolace-plan.json" --confirmation "$MODEL/original-plan.json" \
  --short "$SHORT/plan.json" --long "$LONG/plan.json" --output training-plan
python "$B/native_tool_scale_data.py" collect --engine "$CAPTURE_BIN" --direct "$RUNTIME" \
  --target "$TARGET" --plan training-plan --output extra
python "$B/native_tool_scale_fit.py" --model "$MODEL" --parent "$EXPANDED" --controls "$FIT" \
  --capture "$CAPTURE" --plan training-plan --extra extra --target "$TARGET" \
  --source "$TOOLACE" --timing "$TIMING" --output scale-fit
```

The [v0.3.47 data, timings and checkpoints](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.47/qwen4-35b-native-tool-anchors.tar.gz) contain 4,543,025 bytes. SHA-256 is `7e54aa5f3898e455fc9ad641fd1c0009a2ccf05e2efcabf752ec8b4f56dfec81`. The archive includes both new encoders and the metadata for regenerating the target features.
