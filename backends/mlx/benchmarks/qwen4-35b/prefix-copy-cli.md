# Run verified copying on Qwen4-35B with MLX

The buffered CLI can propose one token by matching the current suffix against earlier tokens in the request. The target checks each proposal. With `--try-prefix-copy` the target decodes directly when the copy policy abstains. With `--try-feature-copy` a 1.5 MiB independently trained student proposes a token on abstention. Both routes work with just the pinned Qwen4 target trunk and the feature route additionally needs the v0.3.2 student. Both are opt-in.

## Build and run

Use Apple Silicon, Rust, and the AX Engine build environment with MLX 0.32.4. Start at the root of AX Tendem v0.3.22. The preparation script creates a fresh checkout of the pinned engine commit and applies the verified base runtime patch plus the Tendem changes. [MLX build environment](https://huggingface.co/AutomatosX/AX-Qwen4-35B-A3B-MLX-DFlash2-Runtime/tree/5a3b337e86f8e59a123f918a98201a715a756f77)

```sh
BENCH="$PWD/backends/mlx/benchmarks/qwen4-35b"
mkdir copy-run
cd copy-run
hf download AutomatosX/AX-Qwen4-35B-A3B-MLX-AXQ-MXFP4-MTP --revision 1223ed42b237f1b624de66bd8913842a264b6179 --exclude 'mtp*' --local-dir target
hf download AutomatosX/AX-Qwen4-35B-A3B-MLX-DFlash2-Runtime ax-engine-qwen4.patch --revision 5a3b337e86f8e59a123f918a98201a715a756f77 --local-dir runtime
python3 "$BENCH/prepare_copy_cli.py" --runtime-patch runtime/ax-engine-qwen4.patch --output engine
(cd engine && cargo build --locked --release -p ax-engine-mlx --bin qwen4_35b_infer)
BIN="${CARGO_TARGET_DIR:-$PWD/engine/target}/release/qwen4_35b_infer"
jq '.cases[0].request | .max_new_tokens=16' "$BENCH/evolution-panel.json" > request.json
"$BIN" target --try-prefix-copy < request.json

gh release download v0.3.2 --repo defai-digital/ax-tendem --pattern qwen4-35b-feature-drafter-bf16.tar.gz
tar -xzf qwen4-35b-feature-drafter-bf16.tar.gz
"$BIN" target --try-feature-copy qwen4-35b-feature-drafter-bf16 < request.json
```

The buffered CLI smoke test uses a historical edit with a 128-token cap and a natural stop at 81 tokens. It checks caps 1–3, invalid caps 0 and 129, the previous 560 MB MTP route, incorrect student metadata, altered weights with a self-consistent manifest, an explicit verifier conflict with and without a public fallback, and an image request.

The JSON response contains `route` and `token_ids`. A successful copy route also returns `draft` counters for verification rounds, proposals, copies and accepted tokens. Text requests can supply a public DFlash2 directory as the last argument. On failure, the CLI logs the reason and retries with that directory if supplied, then with the target alone. Image requests go directly to the target. Each CLI invocation opens its own model. The tested configuration uses greedy text decoding, up to 128 generated tokens and a 512-token context. [Student provenance](feature-model-card.md)

## Eight new editing tasks on M2 Ultra

Four local edits and four logic edits used English or Traditional Chinese instructions. Each route ran twice with reversed route and prompt order. Throughput is total output tokens divided by total request time, including prefill with the model already loaded. All ten routes reproduced all 446 direct tokens per pass. Four outputs matched the reference AST. Two more matched reviewed alternative implementations. Those six passed all 17 of their behavioral examples. One answer added Markdown fences, and one reached the output cap before completing the function. Both failed the requested raw-function format.

| Route | Output tokens/s | Verification rounds per pass |
| --- | ---: | ---: |
| Native Qwen MTP, 560 MB | 43.91 | 229 |
| Prompt-only single copy | 42.83 | 311 |
| Released single copy, including generated history | 42.53 | 310 |
| Two-token copy gated by suffix length | 42.37 | 277 |
| Unrestricted two-token copy | 41.03 | 270 |
| Direct | 40.01 | — |
| DFlash2-compatible Tendem | 39.25 | 75 |
| Feature student with gated two-token copy | 39.24 | 260 |
| Public DFlash2 | 38.20 | 75 |
| Feature student with unrestricted two-token copy | 38.19 | 253 |

The candidate requires a source suffix match of at least two tokens to propose the second copied token. Against unrestricted two-token copying it gained 3.28% (paired 95% interval +1.59% to +4.79%). Against prompt-only single copy it measured −1.06% (−1.87% to +0.07%). The gated feature student gained 2.76% over its unrestricted counterpart (+0.67% to +4.62%). The released full-history copy route gained 6.32% over direct (+2.97% to +9.45%). The faster native MTP gained 9.75% over direct on these eight tasks. The CLI exposes the previously measured single-token feature policy. The two feature rows above measure different, experimental policies. [Full results](gated-span-results.json) · [Earlier single-token feature comparison](repository-edits.md)

## Cost at the same prefix

At each of 34 archived target checkpoints, we forced each acceptance outcome, warmed each algorithm, rotated the starting arm and repeated the timed sequence in reverse order. The audit checked the next decision, full logits, and text history against singleton target steps. The table reports mean elapsed milliseconds per verification step.

| Accepted of two | One candidate | Two staged | Second deferred |
| --- | ---: | ---: | ---: |
| 0 | 24.92 | 34.66 | 25.05 |
| 1 | 29.88 | 39.26 | 29.93 |
| 2 | 29.92 | 43.89 | 47.47 |

Staging costs an extra 9–10 ms if either candidate misses. It saves 3.59 ms if both are accepted. The one-candidate arm can advance only one proposal in the last row. Only the two-candidate columns compare the same advancement there. These timings isolate one target step. Model loading, prefill, request scheduling, and task quality require separate measurements. Longer contexts, concurrency, CUDA and M5 have yet to qualify these routes.

## Reproduce the research measurements

Prepare the v0.3.21 research engine and comparator as described in the [two-token span study](prompt-spans.md#reproduce). Apply the following additional research patch. The buffered CLI build above is independent of this benchmark build. For the matched-prefix audit use `audit.json` from the [v0.3.21 measurements](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.21).

```sh
git -C "$ENGINE" apply "$BENCH/gated-prompt-span.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_expert_precision)
python "$BENCH/span_verifier_cost.py" --engine "$BINS/qwen4_expert_precision" --target "$TARGET" --audit "$AUDIT" --output "$WORK/matched.json"
python "$BENCH/gated_prompt_spans.py" --engine "$BINS/qwen4_expert_precision" --compatible-engine "$COMPAT_CONTEXT_ENGINE" --target "$TARGET" --four "$FOUR" --parent "$PARENT" --public "$PUBLIC" --tendem "$TENDEM" --output "$WORK/confirmation"
python "$BENCH/span_edit_behavior.py" --gated --directory "$WORK/confirmation" --tokenizer "$TARGET/tokenizer.json" --output "$WORK/behavior.json"
```

The release archive contains all 20 benchmark launches, the fixed plan, 612 timed verification steps, the behavioral checks and a separate smoke test of the ordinary buffered CLI. CPU compilation and automated reviews overlapped part of the warm crossover on this one host. [Measurement archive](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.22/qwen4-35b-copy-cli-measurements.tar.gz)
