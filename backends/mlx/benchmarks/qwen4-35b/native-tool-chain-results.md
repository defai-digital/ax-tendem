# Verifying two learned tokens on Qwen4 tool requests

The two-token chain delivered 45.85 tokens/s on 32 Qwen4 tool requests on one M2 Ultra. It used 1,605 verification rounds per pass, compared with 1,742 for the same table limited to one child. The paired throughput change was +0.42% (-0.20% to +1.05%) versus that single-child control and -2.27% (-3.16% to -1.38%) versus Qwen native MTP.

| Route | Tokens/s | Verify rounds per pass | Chain difference, paired 95% interval |
| --- | ---: | ---: | ---: |
| Direct decoding | 44.94 | — | +2.02% (+0.31% to +3.62%) |
| Single learned or copied token | 45.66 | 1,742 | +0.42% (-0.20% to +1.05%) |
| Two-token chain | 45.85 | 1,605 | Reference |
| Qwen affine4 MTP | 46.91 | 1,330 | -2.27% (-3.16% to -1.38%) |

The first candidate uses request-local copying with fallback to the frozen 620-entry learned table. The drafter appends this unverified candidate to at most four verified token IDs and looks up the second candidate in the same table. Both candidates and a target decision must fit within the token cap. The target checks the first candidate and advances the second state only if its predicted token agrees. For each accepted second proposal the deferred verifier still runs one singleton target forward to advance its state. A smaller round count can therefore coexist with similar total target time. Across the two passes, mean verifier time per round changed from 25.85 to 27.92 ms. Request times include prefill, proposal lookup and verification.

The chain improved on direct in this panel. Its interval against the single-child control includes zero, and native MTP was faster in both passes. Keep the two-token route experimental.

The original validation split chose a minimum suffix width of one. Test and confirmation required 7.28% and 6.50% fewer rounds in replay. Conditional on a correct first token, 132 of 138 and 137 of 142 second proposals respectively matched the reference. The live comparison used the previously studied v0.3.41 panel, in mirrored route and request order, with one request at a time, at most 512 total tokens and a generation cap of 128. Intervals resample complete paired requests. The same host ran the initial CLI reviews during part of the first direct launch.

All 256 timed outputs matched direct decoding token for token. The single-child and chain counters agreed with an independent Python replay on every request in each pass. Eight target prefixes exercised all three acceptance outcomes. Restored cache arrays and continuation logits matched singleton verification. Twenty additional requests tested output caps one through five. The direct reference on this panel achieved 3/32 exact ordered calls with arguments and 16/32 when leading narrative was allowed. Task scoring did not execute tools. M5, CUDA serving and longer contexts remain unmeasured for the learned chain.

## Reproduce

Apply the following patch on top of the [v0.3.42 research checkout](native-tool-candidate-results.md). MODEL is the extracted native-tool directory from [v0.3.40](native-tool-results.md). STUDY is native-replication/replication from [v0.3.41](native-tool-replication-results.md). MTP is the released original Qwen 512-channel affine4 sidecar used for that study. The chain uses the same table weights as its one-child control.

```sh
B="$PWD/backends/mlx/benchmarks/qwen4-35b"
git -C "$ENGINE" apply "$B/native-tool-chain.patch"
(cd "$ENGINE" && cargo build --release --locked -p ax-engine-mlx \
  --features qwen4-context-probe --bin qwen4_expert_precision)
python "$B/native_tool_chain.py" --model "$MODEL" --output screen.json
python "$B/native_tool_chain_live.py" --engine "$RUNTIME" --target "$TARGET" \
  --model "$MODEL/suffix.json" --mtp "$MTP" --study "$STUDY" --output measured
```

[Frozen protocol](native-tool-chain-protocol.md) · [Per-request measurements and verifier checks](https://github.com/defai-digital/ax-tendem/releases/tag/v0.3.44)
