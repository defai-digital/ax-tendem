# Request-specific candidates for Qwen4 native tool calls

The tool-schema route produced 47.09 tokens/s, compared with 46.77 for the same independent drafter with schema proposals disabled. Its paired change was +0.68% (95% interval -0.02% to +1.44%). The experiment used one M2 Ultra, 32 previously measured requests, greedy decoding and a 128-token cap. Reversing both request and route order gave two measurements per route. All 128 measured outputs matched direct token for token.

At inference, the client tokenizes the function names and parameter names in the offered schemas using the target tokenizer. The drafter first tries request-local copying and its frozen 620-entry table. If both abstain, a four-token or longer match against a verified generated suffix can propose one token from a matching tool fragment. All equally long matches must agree. A complete fragment or ambiguity at the longest match ends the lookup. The target verifies every proposal.

On the older tool-disjoint panels, validation selected a four-token minimum. The new source supplied 65 correct proposals in 65 attempts on the 32 test requests and 55/55 on the earlier 32 confirmation requests. In live serving on the newer panel it supplied **50/50** additional correct proposals per pass. Verifier rounds dropped from **1,742 to 1,716**. Skipping an extra round can change the candidates reached later, so these two counts measure different things.

The request timing includes construction of the lookup table, prefill and decoding. Rendering and tokenizing the extra schema fragments on the client took a median 0.087 ms per request (maximum 0.744 ms). Charging that measured preparation cost to each schema request in each pass gives a paired change of +0.67% (-0.03% to +1.43%). Both intervals include zero. This release makes the source available for opt-in experiments. It does not qualify a faster default or establish throughput on M5 or CUDA.

The token streams preserved the direct target’s tool-call scores reported in the [five-route comparison](native-tool-replication-results.md). The experiment did not execute the referenced tools.

## How to run a request

Build the buffered CLI with the current [Qwen4 setup instructions](prefix-copy-cli.md). Use the request-local-first model supplied with this release or the identical suffix.json from v0.3.40. Each input uses the current question and its offered tool schemas. Tokenization uses the same target as serving. The renderer accepts a JSON object with messages, tools and max_new_tokens. For example:

```json
{"messages":[{"role":"user","content":"Look up the city of Toronto."}],"tools":[{"type":"function","function":{"name":"lookup_city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"max_new_tokens":128}
```

```sh
B="$PWD/backends/mlx/benchmarks/qwen4-35b"
python "$B/native_tool_request.py" --target "$TARGET" < input.json > request.json
"$CLI" "$TARGET" --try-tool-suffix tool-candidates/suffix.json < request.json
```

The CLI buffers the result and can retry direct decoding. The measurement archive includes a real tool request that exercised the new source, exact counter checks, cap boundaries 1–3, a run with empty schema fragments and a deliberately malformed fragment that triggered direct fallback.

## Reproduce the study

Use the [v0.3.40 training receipts](native-tool-results.md) and [v0.3.41 replication archive](native-tool-replication-results.md). Apply the shared table patch and the research patch to the v0.3.41 research checkout before rebuilding. The buffered CLI preparation script already applies the serving overlay.

```sh
git -C "$ENGINE" apply "$B/native-tool-candidates-table.patch"
git -C "$ENGINE" apply "$B/native-tool-candidates.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx \
  --features qwen4-context-probe --bin qwen4_expert_precision)

python "$B/native_tool_candidates.py" --target "$TARGET" --source "$TOOLACE" \
  --model native-tool --dest selection.json
python "$B/native_tool_candidate_live.py" --engine "$RUNTIME" --target "$TARGET" \
  --source "$TOOLACE" --model native-tool/suffix.json \
  --study native-replication/replication --output measured
python "$B/native_tool_serving.py" --cli "$CLI" --target "$TARGET" --source "$TOOLACE" \
  --model native-tool/suffix.json --study native-replication/replication \
  --live measured --output serving.json
```

The [v0.3.42 release](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.42) includes the frozen table and per-request measurements.

Archive SHA-256 `733945dc6cfef5cf046f8ff894066f5029db1946fef4fd0620172633df427ea9`.
