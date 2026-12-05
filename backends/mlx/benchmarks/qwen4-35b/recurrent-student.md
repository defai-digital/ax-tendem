# Does keeping verified history improve the Qwen4 feature drafter?

The [previous matched-prefix audit](student-misses.md) found 213 copy-abstention positions where native Qwen MTP predicted the next token and the independent feature student missed it. This experiment asks whether the student can recover useful information by remembering its earlier predictions' input features. The target is the same quantized Qwen4-35B-A3B throughout. The student uses the released feature checkpoint and the target's vocabulary head.

## Controlled training

Each arm adds a 64-channel gated residual to the frozen student's 128-dimensional coordinate. The input is available before verification: the target hidden row that predicted the anchor, together with the verified anchor's embedding. The carry arm uses its previous state. The reset arm trains the same parameter layout with a zero previous state at each token, so its recurrent matrix has no effect. A third control clears the carry-trained state at inference. This measures dependence on history while holding the learned weights fixed.

The two seeds (7351 and 7352) each use the same 96 requests, 2,967 next-token pairs and 96 AdamW updates per arm. Each minibatch contains eight complete requests with masked padding. Training contrasts the gold token with the target and frozen student's top eight predictions. Evaluation uses the full vocabulary. Each BF16 adapter occupies 66,112 bytes on disk.

| Verification rounds | Parent | Reset 7351 | Carry 7351 | Cleared 7351 | Reset 7352 | Carry 7352 | Cleared 7352 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 272 | 274 | 271 | 275 | 275 | 272 | 274 |
| Confirmation | 294 | 296 | 294 | 294 | 294 | 297 | 295 |
| Evolution | 375 | 373 | 374 | 374 | 374 | 374 | 375 |
| Ranked-head holdout | 769 | 767 | 768 | 770 | 770 | 769 | 769 |

## How serving updates state

Each request starts with zero state. A token nominated by copying also contributes its verified features to the carry arm. When the verifier accepts a proposed token, the student uses the verifier's intermediate target hidden row to advance through that token once. Rejection discards the proposed token. Serving skips state updates after the last opportunity to make a proposal. The audit binary compares states with direct one-token target steps and hashes all vocabulary logits where the student nominates a token. The timing binary omits hash collection.

On 22 requests with the first-seed carry adapter, all 518 checked states (including 140 accepted intermediate states) and all 263 fallback vocabulary-logit hashes matched singleton target execution. All 372 offline validation nominations matched the live scorer. The audit covered copy and student hits and misses, caps of one through four, immediate stop and one-token-before-stop. At the three-token cap, a copied proposal was accepted with two slots left and no later proposal needed the skipped state. [Raw measurement hashes and panel statistics](recurrent-student-results.json)

## Serving on one M2 Ultra

The first seed ran on eight previously measured Python edits and six short function-writing questions new to this study family. Each of the seven routes ran twice. The second pass reversed both route and request order. Rates divide all generated tokens by total request time, including prefill and excluding model loading. Concurrent host compilation and QA during part of this run limit interpretation of small timing differences.

| Route | Eight edits, tokens/s | Rounds per pass | Six functions, tokens/s | Rounds per pass |
| --- | ---: | ---: | ---: | ---: |
| Native Qwen MTP | 44.38 | 229 | 50.68 | 245 |
| Direct | 41.84 | — | 47.00 | — |
| Copy only | 43.27 | 310 | 44.02 | 445 |
| Released feature student with copy | 40.45 | 292 | 38.83 | 389 |
| Trained reset | 40.15 | 293 | 38.03 | 389 |
| Trained carry | 40.02 | 293 | 38.55 | 387 |
| Carry weights with cleared state | 40.25 | 293 | 38.74 | 388 |

Against the released student, carry measured −1.05% on edits (paired prompt bootstrap 95% interval −1.29% to −0.72%) and −0.74% on functions (−1.21% to −0.36%). Against trained reset, carry measured −0.31% on edits (−0.80% to +0.40%) and +1.37% on functions (+0.25% to +2.21%). Both carry-versus-cleared intervals include zero. These comparisons cover the measured prompts and host only.

Every route reproduced the direct stream on both passes (446 edit tokens and 484 function tokens per pass). All six function outputs used Markdown fences despite the raw-function instruction. Five contained complete functions matching reviewed syntax trees and passed all 18 fixed examples. The sixth reached its 128-token cap. The grader compares syntax trees and runs local reviewed implementations on the published examples. The existing independent student remains preferable to this adapter on these panels. Platform qualification on M5 and CUDA is still open.

## Reproduce

Prepare the v0.3.23 [research engine and feature captures](student-misses.md#reproduce), including the student-miss audit patch. RECENT contains the v0.3.22 eight-edit plan and direct output. Use the same target, frozen parent, packed native MTP and pinned engine toolchain as that study. Set WORK to an empty directory, BENCH to this benchmark directory, and BINS to Cargo's release binary directory.

```sh
git -C "$ENGINE" apply "$BENCH/recurrent-student.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_expert_precision)
cp "$BINS/qwen4_expert_precision" "$WORK/serving"
python "$BENCH/recurrent_student.py" --target "$TARGET" --parent "$PARENT" --rows "$ROWS" --extra "$EXTRA" --output "$WORK/models"
python "$BENCH/recurrent_student_live.py" --engine "$WORK/serving" --target "$TARGET" --parent "$PARENT" --four "$FOUR" --models "$WORK/models" --reference "$RECENT" --output "$WORK/live"
git -C "$ENGINE" apply "$BENCH/recurrent-state-audit.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_expert_precision)
python "$BENCH/recurrent_state_audit.py" --engine "$BINS/qwen4_expert_precision" --target "$TARGET" --parent "$PARENT" --models "$WORK/models" --rows "$ROWS" --live "$WORK/live" --output "$WORK/audit"
python "$BENCH/recurrent_transfer_quality.py" --tokenizer "$TARGET/tokenizer.json" --live "$WORK/live" --output "$WORK/quality.json"
```
