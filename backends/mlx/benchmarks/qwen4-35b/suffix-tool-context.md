# Qwen4 tool decoding on M2 Ultra

## When the independent drafter has no candidate

On 32 Qwen4 tool requests, bypassing proposal verification when the suffix drafter had nothing to propose increased throughput from **45.44 to 45.94 output tokens/s**. The paired change was **+1.09%** (95% interval +0.29% to +1.95%). The buffered `--try-suffix-copy` and `--try-tool-suffix` commands now advance the target directly on these steps when serving the copy-first table. Their optional `draft.direct_suffix_steps` field counts the actual calls to this path.

The matched comparison used the same executable, MXFP4 target and 620-entry independent table in old/new/new/old order, with 2,538 output tokens per pass. Each pass had 1,742 verification rounds, 1,112 proposals and 790 acceptances. The other 630 rounds averaged 18.69 ms on the original schedule and 18.07 ms on the new schedule. All 128 timed outputs matched the frozen direct references, and every per-request counter agreed with independent replay. An additional 50 runs covered short generation caps and transitions through consecutive abstentions, accepted candidates and rejections. [Frozen protocol](suffix-abstention-protocol.md)

## Transfer to longer tool catalogs

Sixteen fresh ToolACE requests offered 4–8 functions each, with 1,024–1,364 input tokens and up to 128 output tokens per request. The questions and offered tool names were disjoint from the earlier splits. The five routes used the same target, template and requests. Each ran twice in mirrored order on the same M2 Ultra. Throughput divides total emitted tokens by total request time including prefill, after model loading and warm-up. [Frozen protocol](native-tool-context-protocol.md)

| Route | Output tokens/s | Rounds per pass | Independent table relative to this route, paired 95% interval |
| --- | ---: | ---: | --- |
| Direct | 36.72 | — | +1.95% (+0.96% to +2.98%) |
| Public DFlash2 | 31.73 | 572 | +17.99% (+16.08% to +19.62%) |
| Compatible Tendem | 32.96 | 572 | +13.58% (+12.11% to +14.86%) |
| Independent suffix table, original schedule | 37.43 | 1,153 | Reference |
| Qwen affine4 MTP | 38.34 | 862 | −2.37% (−3.19% to −1.45%) |

All 160 timed outputs matched direct. Each pass produced 1,672 tokens. One of 16 responses matched the ordered reference calls and arguments under strict parsing, rising to six when leading narrative was allowed. Nine responses reached the generation cap. The evaluation scored text and did not execute tools. The independent route's peak process footprint was 53.0–54.0 GB, compared with 52.3–53.4 GB for direct. This panel changes both questions and catalog size. It uses the original single-child schedule throughout, so it does not measure the short-panel optimization on longer requests.

The two independent proposal sources both missed the correct successor at 831 of 1,647 eligible positions. Even selecting the correct successor whenever either source offered it would save only seven rounds, from 1,153 to 1,146. In a separate replay, the previously published schema rule supplied 26 correct new proposals in 26 attempts and needed 1,145 rounds. These figures bound or replay proposals on known target histories. The five-route table reports measured request speed.

We also tested a candidate source that copies from the current user question when both independent sources abstain. Validation selected a minimum one-token match. On the separate v0.3.40 test and confirmation splits it correctly added 14/39 and 13/64 proposals, saving 9/1,112 and 8/1,185 rounds respectively. The rule fell below the predeclared 1% round reduction and 80% proposal accuracy on both splits. It stopped at CPU replay. [Selection protocol](native-user-copy-protocol.md)

## Reproduce

Use the [v0.3.44 research checkout](native-tool-chain-results.md) and the pinned model paths from the [five-route setup](native-tool-replication-results.md). STUDY is the extracted v0.3.41 replication directory. SINGLE is the v0.3.44 archive's live/1-single.json. MODEL points to the v0.3.40 suffix.json, also included in this release. The longer workload uses the v0.3.44 research executable with its single-child schedule and the existing context-enabled comparator. All output directories for a new study should be fresh.

```sh
B="$PWD/backends/mlx/benchmarks/qwen4-35b"
git -C "$ENGINE" apply "$B/suffix-abstention.patch"
(cd "$ENGINE" && cargo build --release --locked -p ax-engine-mlx \
  --features qwen4-context-probe --bin qwen4_expert_precision)
python "$B/suffix_abstention.py" --engine "$RUNTIME" --target "$TARGET" \
  --model "$MODEL" --study "$STUDY" --single "$SINGLE" --output short
python "$B/native_tool_context.py" select --source "$TOOLACE" --target "$TARGET" \
  --plan native-tool/toolace-plan.json --confirmation native-tool/original-plan.json \
  --prior "$STUDY/plan.json" --output long-plan.json
python "$B/native_tool_context.py" bench --engine "$V044_RUNTIME" --comparator "$PANEL" \
  --target "$TARGET" --public "$PUBLIC" --tendem "$TENDEM" --four "$MTP4" \
  --model "$MODEL" --source "$TOOLACE" --plan long-plan.json --output long
python "$B/native_user_copy.py" --target "$TARGET" --source "$TOOLACE" \
  --model native-tool --output user-copy.json
```

To build the buffered CLI, prepare the [serving checkout](prefix-copy-cli.md). Its default text budget is 512 total tokens. For the 2,048-token text build use the Cargo feature below and pass the matching limit to the tool-request renderer. The image budget is 512 in both builds.

```sh
(cd "$SERVING_ENGINE" && cargo build --release --locked -p ax-engine-mlx \
  --features qwen4-context-probe --bin qwen4_35b_infer)
python "$B/native_tool_request.py" --target "$TARGET" --context-limit 2048 \
  < input.json > request.json
"$LONG_CLI" "$TARGET" --try-tool-suffix "$MODEL" < request.json
python "$B/suffix_abstention_cli.py" --cli "$DEFAULT_CLI" --target "$TARGET" \
  --model "$MODEL" --first "$FIRST" --study "$STUDY" --output short-serving.json
python "$B/native_tool_context_cli.py" --cli "$LONG_CLI" --default "$DEFAULT_CLI" \
  --target "$TARGET" --model "$MODEL" --source "$TOOLACE" --study long \
  --output long-serving.json
```

FIRST points to precedence/suffix-first.json from the v0.3.41 release. [Per-request timings, reference IDs, task scores and CLI checks](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.45)

The default CLI was exercised on eight buffered requests including malformed-model direct fallback. The text-context build reproduced direct on the 1,364-token prompt with both suffix routes, accepted exactly 2,048 total tokens and rejected 2,049. To run the upstream Rust unit tests in a freshly prepared checkout, install the pinned DFlash2 config fixture as in the [buffered readout test instructions](compact-buffered-tail.md), then run `cargo test --locked -p ax-engine-mlx --features qwen4-context-probe --lib qwen4_moe`.

Measurement archive SHA-256 `87fce68cd79a91ee2424179c51eb81ffbcf312065ca4b1a50341be25c0d981b4`.

## Follow-up on the output cap

All nine responses that reached 128 tokens failed the tool-block parser. We resumed those nine direct responses on the same target with up to 124 additional tokens, rechecking the four tokens preceding each boundary. All nine overlaps matched. The seven naturally stopped responses kept their original grades. Across all 16 requests, tool-block matches rose from six to nine, wrong calls from one to five, and invalid responses fell from nine to two. Strict success stayed at one. One response reached the new effective cap of 252 tokens. This continuation diagnostic uses a second prefill and measures task structure only. It does not establish continuous-generation latency or exact equivalence beyond the overlapping tokens.

Run the diagnostic with the v0.3.44 research executable and the extracted larger-catalog directory from v0.3.45. It writes per-request continuation IDs, overlap checks and both grades.

```sh
python "$B/native_tool_budget_audit.py" --engine "$V044_RUNTIME" --target "$TARGET" \
  --study suffix-tool-context/larger-catalog --source "$TOOLACE" --output budget-audit.json
```
