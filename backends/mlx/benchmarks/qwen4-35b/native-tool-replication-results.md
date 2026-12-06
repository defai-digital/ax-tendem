# Qwen4 independent drafter on 32 fresh native tool requests

The independently trained table delivered 46.98 tokens/s on 32 fresh Qwen4 tool-call requests on M2 Ultra. Its paired change versus direct was +2.49% (+0.55% to +4.34%), versus DFlash2 +20.53% (+18.31% to +22.69%) and versus Qwen native MTP -2.55% (-3.63% to -1.38%).

| Route | Output tokens/s | Suffix change versus route (paired 95% interval) | Exact direct streams per pass |
| --- | ---: | --- | --- |
| Direct decoding | 45.84 | +2.49% (+0.55% to +4.34%) | 32 / 32 |
| Public DFlash2 | 38.98 | +20.53% (+18.31% to +22.69%) | 32 / 32 |
| v0.3.40 independent suffix table | 46.98 | Reference | 32 / 32 |
| DFlash2-compatible Tendem | 40.61 | +15.70% (+13.63% to +17.72%) | 32 / 32 |
| Qwen native MTP | 48.21 | -2.55% (-3.63% to -1.38%) | 32 / 32 |

All 320 measured outputs matched direct token for token. Tool names and user turns were disjoint from all four v0.3.40 splits. Each arm ran twice in mirrored order on one M2 Ultra with one request at a time, 512 total tokens and up to 128 generated tokens. Rates divide total emitted tokens by total request time, including prefill. The 95% intervals resample paired prompts. This is a short-context, single-host workload.

The direct target matched the complete ordered reference calls and arguments on 3/32 responses. Allowing leading narrative yielded 16/32. All 32 references parsed, including a function name containing a slash. The scorer now accepts that name when it appears in the declared tool schema. The score covers full argument values and ordering of calls. No tools were invoked.

## Choosing between the two candidate sources

Validation on the previous split selected a minimum learned suffix length of one. The selected policy prefers the learned token when both sources propose. The legacy file format prefers a request-local copy. The new opt-in format records the selected length explicitly. Both policies use the same 620 learned entries.

In a separate four-launch comparison on the same 32 fresh requests, the rebuilt binary delivered **46.81 tokens/s** with local copies first and **47.21 tokens/s** with learned candidates first. The difference was **+0.85% (+0.28% to +1.56%)**. Verifier rounds per pass changed from 1,742 to 1,732, and rejected proposals from 322 to 310. The new ordering improved throughput on this panel. Both passes for both routes matched the direct target and independent per-request replay. The buffered serving CLI reproduced a request with differing schedules under both formats, matched direct at token caps 1, 2 and 3, honored a minimum width of three, and fell back to direct on a malformed width.

## Remaining prediction gap

Across 2,500 nonterminal positions with budget to propose, 1,180 successors were absent from both sources. A reference-only oracle choosing the correct candidate whenever available could reduce the released route's 1,742 verifier rounds to 1,728. Native Qwen MTP used 1,330 on the same requests. The oracle bounds the number of rounds for these two sources and a one-token drafter. It supplies no measured throughput.

We also replayed the frozen proposals on previously captured RTX PRO 6000 direct streams from 24 and 36 mixed-domain prompts, with six passes each. On both panels in all six passes, changing precedence to learned-first increased replayed rounds relative to local-first. This is an offline portability check. No CUDA serving speed was measured in this study. The general serving default remains unchanged.

## Reproduction

The [v0.3.41 archive](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.41) includes both model formats, all per-request timings, structural scores, source counters and the CUDA trace replay. The [v0.3.40 archive](native-tool-results.md) supplies the original split plans and receipts. Use the same pinned MXFP4 target, native affine4 MTP, affine8 compatible drafter and public checkpoint as the [previous comparison](toolcall-results.md). TOOLACE denotes the pinned Team-ACE data.json.

Build the buffered CLI with the current [copy CLI preparation script](prefix-copy-cli.md). To build the research executable, apply the shared table overlay followed by the engine overlay to the [v0.3.35 research checkout](trained-abstention.md). Run these commands from the Tendem repository with ENGINE set to that AX Engine checkout. OLD and NEW refer to the baseline and updated research executables.

```sh
B="$PWD/backends/mlx/benchmarks/qwen4-35b"
git -C "$ENGINE" apply "$B/suffix-precedence-table.patch"
git -C "$ENGINE" apply "$B/suffix-precedence-engine.patch"
(cd "$ENGINE" && cargo build --locked --release -p ax-engine-mlx \
  --features qwen4-context-probe --bin qwen4_expert_precision)
"$CLI" "$TARGET" --try-suffix-copy native-replication/precedence/suffix-first.json < request.json
```

To reproduce both mirrored studies, choose new output directories. The first uses the frozen v0.3.40 table and runner. The second compares both model formats within the updated binary.

```sh
python "$B/native_tool_replication.py" --engine "$OLD" --comparator "$PANEL" \
  --target "$TARGET" --public "$PUBLIC" --tendem "$TENDEM" --four "$MTP4" \
  --suffix native-tool/suffix.json --source "$TOOLACE" --plan native-tool/toolace-plan.json \
  --confirmation native-tool/original-plan.json --output replication
python "$B/suffix_precedence.py" --model native-tool --output screen.json
python "$B/suffix_precedence_live.py" --engine "$NEW" --cli "$CLI" --target "$TARGET" \
  --model native-tool/suffix.json --study replication --screen screen.json --output precedence
```

To reproduce the CUDA replay on CPU, set TRACES to the directory containing direct-mixed24-rep.json and direct-fresh36-rep.json in the [v0.2.17 evidence archive](https://github.com/defai-digital/ax-tendem/releases/tag/v0.2.17).

```sh
python "$B/suffix_cuda_traces.py" --model native-tool/suffix.json --traces "$TRACES" \
  --output cuda-replay.json
```
