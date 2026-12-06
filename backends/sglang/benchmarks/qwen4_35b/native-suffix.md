# Independent Qwen4 suffix proposals in SGLang

The opt-in NGRAM worker uses the 620-entry AX table trained on native tool requests with Qwen4-35B. Each request has one verified root and one proposed child. The worker replaces the child on a learned suffix hit and keeps the stock corpus child on a miss. It reads the request tail after SGLang has added pending accepted tokens. All acceptance, grammar, recurrent-state commits and KV-cache movement run through the existing SGLang verifier.

## CPU results

We replayed direct target streams with the pinned SGLang C++ corpus, starting with a cold corpus for each request. Each stock and AX trajectory followed its own accepted candidates. The patched Python batch-preparation method agreed with an independent C++ proposal calculation on all 55,810 verification rounds. A separate two-request worker test exercised mixed pending results and a learned child equal to token ID zero.

| Direct reference streams | Requests × passes | Stock NGRAM rounds | AX rounds | Change |
| --- | ---: | ---: | ---: | ---: |
| MLX native-tool queries | 32 × 1 | 1,782 | 1,701 | −4.55% |
| CUDA mixed tasks | 24 × 6 | 9,472 | 9,494 | +0.23% |
| CUDA fresh mixed tasks | 36 × 6 | 16,685 | 16,676 | −0.05% |

On the tool panel the AX trajectory changed 144 child tokens. At those reached positions 117 corrections made the child agree with the reference and six displaced a correct stock proposal. Accepted children increased from 751 to 832 per pass. The two mixed panels together required 13 additional verification rounds. This is a domain-specific signal for the tool workload.

The tool references came from an M2 Ultra target. Its receipts omit the terminal token, so a natural stop contributes an unknown, unmatchable EOS. The CUDA receipts preserve their recorded terminal IDs. Each request starts with the first target token from prefill. The replay omits target computation, queueing across requests and warm corpus reuse. Live CUDA throughput, task scores, device-state correctness and multi-request serving remain unmeasured for this worker. [Frozen protocol](native-suffix-protocol.md) · [Per-request and per-pass results](https://github.com/defai-digital/ax-tendem/releases/download/v0.3.43/qwen4-35b-ngram-replay.json)

## Reproduce the CPU comparison

Use Python 3.11 or later with NumPy, a C++20 compiler and git. LAYER is the SGLang source image layer identified in the [CUDA reproduction instructions](README.md#reproduce-the-serving-comparison). REPLICATION is the extracted native-replication directory from [v0.3.41](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.41). TRACES contains direct-mixed24-rep.json and direct-fresh36-rep.json from [v0.2.17](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.17).

```sh
B="$PWD/backends/sglang/benchmarks/qwen4_35b"
MODEL="$REPLICATION/precedence/suffix-first.json"
python "$B/native_suffix_replay.py" --layer "$LAYER" --model "$MODEL" \
  --replication "$REPLICATION/replication" --traces "$TRACES" --output replay.json
```

## Prepare a CUDA serving smoke test

Use the pinned SGLang checkout (`cd1dc2840977f9a39c731442f09fcee9cabd2225`) imported by the serving interpreter and the published AX Quant Qwen4 NVFP4 CUDA target. The launcher checks the installed worker and helper, target manifest, shard contents, config, tokenizer and table before serving. It uses token-ID inputs, greedy requests for the smoke and a maximum context length of 1,024. A mismatched prerequisite stops the launch. The control process clears any inherited table setting.

```sh
git -C "$SGLANG_SRC" apply --check "$B/native-suffix.patch"
git -C "$SGLANG_SRC" apply "$B/native-suffix.patch"
cp "$B/native_suffix.py" "$SGLANG_SRC/python/sglang/srt/speculative/native_suffix.py"
python "$B/native_suffix_server.py" native --target "$TARGET" --model "$MODEL" --check-only
python "$B/native_suffix_smoke.py" --target "$TARGET" --model "$MODEL" \
  --plan "$REPLICATION/replication/plan.json" --output cuda-smoke
```

The smoke launches direct, stock NGRAM and AX NGRAM sequentially. It sends two concurrent localhost requests at each of four token caps, saves IDs and counters, checks route identity and reports agreement with direct. The results can diagnose runtime errors before starting the six-route performance study. Concurrent requests are submitted together. Actual batch coalescing depends on the scheduler.
