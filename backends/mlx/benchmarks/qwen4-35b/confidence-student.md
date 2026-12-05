# Confidence-gated Qwen4 feature drafter

The independent code-trained AX student can now abstain when its two best token scores are close. On one M2 Ultra, the new route reached **42.57 tokens/s** on 16 previously unseen MBPP tasks. The v0.3.27 route reached 40.77, direct decoding 43.74 and native MTP 45.46. The improvement over the previous student was +4.44% (+2.51% to +6.43%), with a paired prompt-bootstrap 95% interval.

## How the decision works

Request-local copying gets the first opportunity. On a copy miss, the AX encoder scores the same 2,333 training-vocabulary rows as v0.3.27. A gap of at least 1.5 between the top two logits allows a proposal. With a smaller gap the target advances a single verified token. Ties use the original token order. The target determines every committed ID including at natural stop and the output cap. Every eligible copy miss still pays for scoring.

We chose the margin on 12 mixed and 16 code validation requests, weighting the two panels equally after normalizing to the always-propose route. Historical M2 measurements supplied estimated target times of 17.26 ms for a singleton, 25.16 ms for a rejected pair and 30.20 ms for an accepted pair. This calibration objective excludes draft time. The live comparisons include it. The shortlist gap is a ranking signal within this particular readout. The calibrated CLI pins its encoder, readout and token map.

With the margin fixed, the previously evaluated v0.3.26 code-test replay accepted 94 of 107 feature proposals. After shuffling eligible margins within each request over 128 deterministic draws, means were 63.6 accepted out of 128.8 proposed. Shuffling preserves how often the margin clears the threshold at available positions. Accepted pairs affect which subsequent positions are visited, so realized proposal counts can differ. This is an offline selection control.

## New Python requests

Six routes ran twice in mirrored launch and prompt order. Each produced all 737 direct output IDs on each pass. The calibrated route spent 572 rounds verifying 294 proposals, 160 of which were accepted. The always-propose student spent 518 rounds verifying 513 proposals, 214 accepted. Skipping 219 pair attempts reduced elapsed time despite requiring 54 additional rounds. Averaged across launches, the gated student spent 0.15 seconds drafting and 13.17 seconds verifying the panel. Native Qwen MTP spent 0.79 and 11.39 seconds respectively and accepted 350 proposals in 382 rounds. The AX student saved 0.64 seconds of draft work but needed another 1.78 seconds for verification. The ordinary copy route reached 41.61 tokens/s. A zero threshold through the new path reached 40.98. Its output and per-request counts for rounds, proposals, copies and acceptances matched the previous student in both passes.

The 16 prompts use distinct tasks from the official sanitized MBPP test split and a 64-token cap. None appears in the 128-request v0.3.26 plan. All target outputs used Markdown fences. Eleven contained a complete reviewed function, five reached the cap without a closing fence, and six of the sixteen passed all three upstream examples (21 of 48 examples). The grader matches the observed syntax trees and exercises their reviewed local implementations. These grades are shared by routes with identical token streams. [MBPP dataset and CC BY 4.0 attribution](https://huggingface.co/datasets/google-research-datasets/mbpp)

## Comparison with deployed alternatives

| Tokens/s | 16 new code prompts | 18 structured workflows |
| --- | ---: | ---: |
| Direct | 43.72 | 39.80 |
| Confidence-gated AX | 42.28 | 38.14 |
| Compatible Tendem | 40.67 | 36.58 |
| Public DFlash2 | 39.83 | 35.51 |
| Native Qwen MTP | 46.19 | 41.63 |

Relative to public DFlash2, confidence measured +6.16% (+4.57% to +7.77%) on code and +7.42% (+5.90% to +8.93%) on workflows. Relative to compatible Tendem the results were +3.96% (+2.56% to +5.47%) and +4.26% (+2.80% to +5.74%). Direct and the confidence student passed 5/18 and 5/18 exact JSON checks respectively. The measurements cover short, single-request greedy decoding on one host. Some CPU-side compilation and QA overlapped the timing runs. The intervals condition on the measured prompts and launches.

## Run and reproduce

Use the [pinned target, MLX toolchain and preparation script](prefix-copy-cli.md#build-and-run) from this release. Extract the v0.3.27 code-encoder and readout bundle. With the new buffered binary, run:

```sh
"$BIN" "$TARGET" --try-confident-feature folded/bundle < request.json
```

Pass a public DFlash2 directory after the bundle to enable public fallback. Direct decoding is available after a recoverable error. The smoke checks compare a complete request to the research runtime, exercise output caps 1–3 and verify direct fallback on a bad basis or altered token map. A separate reference request produces tokenizer ID zero in its final slot and verifies that the calibrated CLI commits it with one singleton step and no accepted proposal.

For research measurements, start from the [v0.3.27 folded research engine](folded-student.md#reproduce-the-comparison), apply the confidence patch and copy the current folded readout source before rebuilding. The v0.3.28 archive contains the frozen experiment plan, calibration, raw runs and grade reports. The original and expanded feature captures and MBPP training plan are described in the [code student reproduction](code-student.md#reproduce). WORKFLOW is the [v0.3.12 archived serving directory](compact-workflow.md) containing the 18-workflow plan and direct reference. FOUR is the existing affine4 native MTP.

```sh
git -C "$ENGINE" apply "$BENCH/confidence-student.patch"
cp "$BENCH/folded_readout.rs" "$ENGINE/crates/ax-engine-mlx/src/"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_expert_precision)
python "$BENCH/confidence_student.py" --bundle folded/bundle --original "$ROWS" --extra "$EXTRA" --plan study/plan.json --rows study/rows --output calibration.json
python "$BENCH/confidence_live.py" --engine "$ENGINE_BIN" --target "$TARGET" --bundle folded/bundle --four "$FOUR" --plan confidence/live/plan.json --calibration calibration.json --output live
python "$BENCH/confidence_comparators.py" --engine "$ENGINE_BIN" --comparator "$PANEL_BIN" --target "$TARGET" --public "$PUBLIC" --tendem "$TENDEM" --four "$FOUR" --bundle folded/bundle --live live --workflow "$WORKFLOW" --output controls
python "$BENCH/folded_cli_smoke.py" --confident --engine "$BIN" --target "$TARGET" --bundle folded/bundle --live live --output smoke.json
python "$BENCH/confidence_token_zero.py" --engine "$BIN" --reference "$ENGINE_BIN" --target "$TARGET" --bundle folded/bundle --output token-zero.json
python "$BENCH/confidence_quality.py" --live live --tokenizer "$TARGET/tokenizer.json" --source "$MBPP_TEST_ARROW" --output quality.json
```

[Raw measurements and calibration](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.28) · [Required v0.3.27 weights](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.27)
