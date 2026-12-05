# Where the independent Qwen4 student misses

The released 1.5 MiB AX feature student reads the verified anchor embedding and the target hidden state that produced it. The 560 MB Qwen-native MTP has its own trained prediction block. Both can run independently of DFlash2. We compared their predictions at the same direct-decoding positions, then trained and timed a controlled modification of the small student.

## Identical-prefix comparison

We replayed 31 earlier editing and workflow requests. The table counts every nonterminal next-token label at an anchor where two output slots remain and the released copy policy abstains. Both models must reproduce the same direct target decision at every offset, including the terminal decision. The Rust copy nomination is checked against a separate Python implementation. All counts are position counts, including positions that live speculative decoding can skip after an acceptance.

| Requests | Eligible positions | Both correct | MTP alone correct | Student alone correct | Both missed | MTP-only labels below student rank 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Five historical edits | 40 | 5 | 30 | 0 | 5 | 18 |
| Six prior edits | 28 | 6 | 22 | 0 | 0 | 18 |
| Eight recent edits | 133 | 22 | 102 | 1 | 8 | 74 |
| Twelve workflows | 72 | 10 | 59 | 0 | 3 | 43 |
| Total | 273 | 43 | 213 | 1 | 16 | 153 |

Following only the positions visited by the released feature-copy schedule leaves 239 eligible copy-abstention positions. At those same positions the student predicted 35 labels and MTP predicted 222.

MTP predicted 256 of the 273 labels. The student predicted 44. A reranker limited to the student's current top 16 cannot select the correct token at 153 of the MTP-only positions. Replaying the actual verifier schedule reproduced proposal, acceptance and round counts for both launches of the MTP and copy-only controls on every panel, as well as the single-token feature-copy controls on the two panels that included them. [Raw evidence](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.23)

## Loss weighting on copy abstention

Both continuation arms start from the released BF16 student. Only the encoder is updated. Each sees all 2,967 transitions from the same 96 requests for 48 AdamW updates. One arm doubles the cross-entropy weight on the 2,059 transitions where copying abstains and a nonterminal proposal fits. Each minibatch divides the weighted sum by its sum of weights. The baseline uses unit weights with the same computation. The regularizer, negatives, starting tensors, batch order and optimizer settings are paired within each seed. These are two continuation seeds from one parent checkpoint.

| Panel, verification rounds | Parent | Uniform 7351 | Weighted 7351 | Uniform 7352 | Weighted 7352 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 272 | 272 | 272 | 273 | 272 |
| Confirmation | 294 | 295 | 292 | 296 | 295 |
| Evolution | 375 | 373 | 374 | 374 | 374 |
| Ranked-head holdout | 769 | 769 | 768 | 768 | 769 |

The validation rule retains the parent on ties. Matched-prefix accuracy and offline replay help explain the results. End-to-end comparison uses a separate serving launch with the original target validating every proposal.

## Can the frozen output layer express the missed labels?

The 213 MTP-only positions contain 140 distinct correct token IDs. Using each known label, we searched for a 128-dimensional coordinate that makes the student's frozen BF16 decoder and full vocabulary head select that token. We bounded the coordinate norm at 37.2844, the 95th percentile from the earlier training data, and reloaded the saved coordinates to verify their vocabulary argmax. We found witnesses for **125 of 140 distinct IDs**, covering **193 of 213 positions**. The remaining 15 IDs have inconclusive search results. This offline test uses privileged labels and supplies no inference-time predictor. It identifies a concrete target for future training: predicting an appropriate coordinate from the state available before verification.

## Serving result

Six routes each ran twice on the same eight recent edits on one M2 Ultra. The second pass reversed the route and request order. Every route reproduced all 446 direct output tokens per pass. The measured output rates include prefill and exclude model loading.

| Route | Output tokens/s | Verification rounds per pass |
| --- | ---: | ---: |
| Native MTP | 44.48 | 229 |
| Target-only copy | 43.47 | 310 |
| Direct | 41.90 | — |
| Feature-copy, uniform continuation | 40.39 | 292 |
| Feature-copy, weighted continuation | 40.32 | 293 |
| Released feature-copy | 40.31 | 292 |

The weighted continuation measured −0.18% versus its matched uniform control (paired 95% interval −0.48% to +0.08%) and +0.02% versus the released student (−0.29% to +0.42%). The live comparison used the first prespecified seed. The other seed received the offline evaluation above. These short, single-request, greedy measurements support keeping the released checkpoints. Platform qualification, broader tasks and concurrent serving remain open. [Measurements and checkpoint hashes](student-miss-results.json)

## Reproduce

Start with the v0.3.22 [research engine and data sources](prefix-copy-cli.md#reproduce-the-research-measurements), including its gated-span patch. Set `REPO_EDITS`, `PRIOR`, `RECENT` and `WORKFLOWS` to the archived result directories from v0.3.20, v0.3.21, v0.3.22 and v0.3.19 respectively. Each directory contains its pinned plan and direct outputs. `PARENT` is the v0.3.2 feature bundle and `FOUR` the v0.3.16 native MTP bundle. Set `ROWS` and `EXTRA` to the original and expanded direct feature captures from the [feature-basis study](feature-basis.md). Use separate empty output paths.

```sh
git -C "$ENGINE" apply "$BENCH/student-miss-audit.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_expert_precision)
BIN="$BINS/qwen4_expert_precision"
python "$BENCH/student_miss_audit.py" --engine "$BIN" --target "$TARGET" --four "$FOUR" --parent "$PARENT" --repository "$REPO_EDITS" --prior "$PRIOR" --recent "$RECENT" --workflows "$WORKFLOWS" --output "$WORK/audit"
python "$BENCH/student_miss_fit.py" --target "$TARGET" --parent "$PARENT" --rows "$ROWS" --extra "$EXTRA" --output "$WORK/models"
python "$BENCH/student_miss_live.py" --engine "$BIN" --target "$TARGET" --parent "$PARENT" --four "$FOUR" --models "$WORK/models" --reference "$RECENT" --output "$WORK/live"
python "$BENCH/student_miss_witness.py" --target "$TARGET" --parent "$PARENT" --audit "$WORK/audit" --repository "$REPO_EDITS" --prior "$PRIOR" --recent "$RECENT" --workflows "$WORKFLOWS" --output "$WORK/witness.json"
```
