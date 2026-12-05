# Combining a fitted suffix table with the Qwen4 feature student

On 16 new Python requests, the independent AX drafter reached 42.85 tokens/s with a fitted suffix table and the released confidence-gated model. The same model alone reached 42.51. Direct decoding reached 43.82, and native Qwen MTP reached 46.58. The two independent AX sources complement each other on this coding panel. The added table did not improve the released feature model on either long retrieval panel.

## What changed

At each eligible verified anchor, the research runtime tries request-local copying, then a suffix table fitted on 96 mixed and 96 Python training requests. When neither proposes a token, it calls the v0.3.28 feature model with its frozen 1.5 logit-gap threshold. The target verifies every candidate. On the same prompts we also timed the fitted table by itself after request-local copying, and the confidence model with copying and no table.

We tested seven combinations of minimum support and purity. Two requests must independently vote for the winning successor, with at least 90% purity, for the selected table. The 1,010 entries landed in an 82,881-byte JSON file. Selection used mixed and code validation trajectories, weighted equally after normalization to the confidence-only baseline. The cost estimate included singleton and pair target times and 0.4 ms per feature call. All throughput results below use full measured request times. [Original table training](suffix-student.md) · [Confidence gate](confidence-student.md)

## M2 Ultra results

Each route ran twice in mirrored launch and request order on one host with a single greedy request in flight. All routes matched direct on every token in both passes. The 16-task sanitized MBPP confirmation used 744 tokens per pass. The retrieval exercise used 802. Input lengths were 874–894 or 1,835–1,849 tokens. Each retrieval requested an ordered JSON array of five identifiers from code logs, tool records or Traditional Chinese records.

| Output tokens per second | 16 Python tasks | 6 shorter retrievals | 6 longer retrievals |
| --- | ---: | ---: | ---: |
| Direct | 43.82 | 33.85 | 24.67 |
| Request-local copy | 41.12 | 35.40 | 25.42 |
| Previous suffix table | 42.33 | — | — |
| New suffix table | 42.52 | — | — |
| Confidence model | 42.51 | 35.23 | 25.39 |
| New table and confidence model | 42.85 | 35.21 | 25.15 |
| Qwen native MTP | 46.58 | 35.70 | 25.48 |

On code the combined route gained 0.79% over the confidence model (paired prompt-bootstrap 95% interval +0.07% to +1.53%) and finished 2.22% below direct (−3.49% to −0.85%). The new table alone gained 0.46% over the previous table (−0.37% to +1.39%). On retrieval the released confidence model gained 4.08% and 2.92% over direct at the shorter and longer lengths respectively. Each length has only six prompts. CPU compilation, QA or offline work overlapped parts of the timing.

Every route passed 3/12 strict whole-output JSON checks. Seven answers surrounded an otherwise complete array with Markdown fences. Two reached the output cap while producing objects. The prompt required raw JSON. Output agreement with direct establishes fidelity on these examples. The low task score limits their value for product qualification. The reference model for both panels is the same quantized Qwen4-35B-A3B target. Testing longer inputs used the opt-in 2,048-token research engine.

## Reproduction

Start from the [v0.3.28 research engine and weights](confidence-student.md), apply the additional patch and rebuild. Extract the current release asset, earlier [mixed captures](feature-basis.md), the [v0.3.26 code study](code-student.md), and the [v0.3.25 original suffix table](suffix-student.md). The current asset contains the frozen plans, fitted table, raw timings, memory, token IDs, fit diagnostics and strict grades.

```sh
git -C "$ENGINE" apply "$BENCH/cascade-student.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx --features qwen4-context-probe --bin qwen4_expert_precision)
python "$BENCH/cascade_fit.py" --original "$ROWS" --extra "$EXTRA" --study study --weights folded/bundle --output rebuilt
python "$BENCH/cascade_live.py" --panel code --engine "$ENGINE_BIN" --target "$TARGET" --bundle folded/bundle --table rebuilt/table.json --prior "$PRIOR_TABLE" --four "$FOUR" --plan cascade/code/plan.json --output code-run
python "$BENCH/cascade_live.py" --panel long --engine "$ENGINE_BIN" --target "$TARGET" --bundle folded/bundle --table rebuilt/table.json --four "$FOUR" --plan cascade/long/plan.json --output long-run
```

[Raw measurements and table](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.30)
